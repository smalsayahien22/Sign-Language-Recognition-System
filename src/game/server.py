"""Game engine + FastAPI server of "إشارتي" (Ishartee).

  python src/game/server.py [--checkpoint best.pt] [--camera 0 | --video clip.mp4] [--dominant-hand left|right] [--port 8765]

The camera, MediaPipe detection, preparation (hand assignment, normalisation, wrist filter, resampling to 30 fps) and the model are the
ones of live_demo.py (imported, not copied): live_demo.Detector / FrameGrabber / predict and sign_logic.AutoSegmenter. The game rules
are in game/logic.py.

An attempt: "ready" countdown (hands relaxed; also used to calibrate the 'raised hand' level) -> "recording" for attempt_seconds ->
the sign is cut out of the recording (AutoSegmenter; the longest segment, or the whole recording when no sign was found) -> the model
-> logic.evaluate -> Round.submit. The camera is opened only while a page is connected.

WebSocket /ws  server -> page, ~15 times per second: {"type":"tick","frame":<base64 JPEG, mirrored, with the keypoints>,"state":{...}};
once per attempt: {"type":"result","result":{...}}; on a bad command: {"type":"error","message":...}.
page -> server: {"cmd":"select_world","world":id} | {"cmd":"start_attempt","word":id?} | {"cmd":"restart"} | {"cmd":"abandon"} | {"cmd":"state"}
HTTP: / (the page), /api/worlds, /api/state.
"""
import argparse
import asyncio
import base64
import contextlib
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # src/: live_demo, sign_logic, prepare_data, game

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import live_demo as ld  # noqa: E402
import sign_logic as sl  # noqa: E402
from game import logic  # noqa: E402

ROOT = HERE.parent.parent
DEFAULT_CHECKPOINT = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"
WEB = HERE / "web"
TOP_K = 10


class Engine:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, cfg=None, camera=0, video=None, dominant_hand="left",
                 progress_path=None, names_path=None, preview_width=320):
        self.cfg = cfg or logic.load_config()
        self.names = ld.load_names(names_path)
        self.worlds = logic.build_worlds(self.cfg, {k: list(v) for k, v in self.names.items()})
        self.progress = logic.Progress(progress_path)
        self.model, self.classes = ld.load_model(checkpoint)
        self.camera, self.video, self.flipped, self.preview_width = camera, video, dominant_hand == "right", preview_width
        self.lock = threading.RLock()
        self.round, self.phase, self.time_left = None, "idle", 0.0
        self.last_result, self.result_seq = None, 0
        self.jpeg, self.error = None, None
        self.info = dict(camera_fps=0.0, shoulders=False)
        self.clients, self._last_client_t = 0, 0.0
        self._attempt, self._recorded, self._stop, self._thread = None, False, False, None
        self.wh = (640, 480)

    # ------------------------------------------------------------------ commands (called from the page handler)
    def handle(self, msg):
        try:
            cmd = msg.get("cmd")
            with self.lock:
                if cmd == "select_world":
                    self.select_world(msg.get("world"))
                elif cmd == "start_attempt":
                    self.start_attempt(msg.get("word"))
                elif cmd == "restart":
                    self.restart()
                elif cmd == "abandon":
                    self.abandon()
                elif cmd != "state":
                    raise ValueError(f"unknown command {cmd!r}")
            return None
        except (ValueError, RuntimeError) as e:
            return {"type": "error", "message": str(e)}

    def _world(self, wid):
        w = next((w for w in self.worlds if w.id == wid), None)
        if w is None:
            raise ValueError(f"unknown world {wid!r}")
        return w

    def select_world(self, wid):
        if self.phase in ("ready", "recording", "evaluating"):
            raise RuntimeError("an attempt is running")
        w = self._world(wid)
        if wid not in self.progress.unlocked(self.worlds, self.cfg):
            raise ValueError(f"world {wid!r} is locked")
        self._close_round()
        self.round, self._recorded, self.phase, self.last_result = logic.Round(w, self.cfg), False, "idle", None

    def restart(self):
        if self.round is None:
            raise ValueError("no round")
        self.select_world(self.round.world.id)

    def abandon(self):
        if self.phase in ("ready", "recording", "evaluating"):
            self._attempt, self.phase = None, "idle"
        self._close_round()
        self.round, self.phase, self.last_result = None, "idle", None

    def start_attempt(self, word=None):
        if self.round is None or self.round.status != "playing":
            raise RuntimeError("no round in progress")
        if self.phase in ("ready", "recording", "evaluating"):
            raise RuntimeError("an attempt is already running")
        if word is not None and word != self.round.current_word.id:
            raise ValueError(f"the current word is {self.round.current_word.id}, not {word}")
        self._attempt = dict(stage="ready", t0=None, t1=None, ready=[], frames=[], word=self.round.current_word)
        self.phase = "ready" if self.cfg.ready_seconds > 0 else "recording"
        self.time_left = self.cfg.ready_seconds or self.cfg.attempt_seconds
        if self.cfg.ready_seconds <= 0:
            self._attempt["stage"] = "recording"

    def _close_round(self):
        """Save the progress of a finished or abandoned round once."""
        if self.round is not None and not self._recorded and self.round.attempts:
            self.progress.record_round(self.round)
            self.progress.save()
        self._recorded = True

    # ------------------------------------------------------------------ state for the page
    def state_dict(self):
        with self.lock:
            r = self.round
            return dict(phase=self.phase, time_left=round(max(self.time_left, 0.0), 1), attempt_seconds=self.cfg.attempt_seconds,
                        round=r.to_dict() if r else None, total_points=self.progress.data["total_points"],
                        camera_fps=round(self.info["camera_fps"], 1), shoulders=self.info["shoulders"], error=self.error)

    def worlds_payload(self):
        with self.lock:
            unlocked = set(self.progress.unlocked(self.worlds, self.cfg))
            return [dict(id=w.id, name_ar=w.name_ar, name_en=w.name_en, unlocked=w.id in unlocked,
                         completion=round(self.progress.world_completion(w), 3),
                         words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=x.challenge, acc=round(x.mean_acc, 3),
                                     best_stars=self.progress.data["best_stars"].get(x.id, 0)) for x in w.words]) for w in self.worlds]

    def _result_dict(self, res, top, seg_frames, found_sign):
        nm = lambda c: dict(id=c, ar=self.names.get(c, (c, c))[0], en=self.names.get(c, (c, c))[1]) if c else None
        return dict(success=res.success, stars=res.stars, points=res.points, challenge=res.challenge, target=nm(res.target),
                    predicted=nm(res.predicted), target_prob=round(res.target_prob, 4), target_rank=res.target_rank,
                    nearest_wrong=nm(res.nearest_wrong), nearest_wrong_prob=round(res.nearest_wrong_prob, 4),
                    top3=[dict(**nm(c), prob=round(p, 4)) for c, p in (top or [])[:3]],
                    sign_found=found_sign, segment_frames=seg_frames, round=self.round.to_dict())

    # ------------------------------------------------------------------ attempt processing (camera thread)
    def _calibrated_level(self, ready_frames):
        frames = ready_frames[-45:]
        if len(frames) < 20:
            return sl.AutoParams().raise_level
        cal, prev, prev_t, level = sl.RestCalibrator(n_frames=len(frames)), None, None, None
        cal.start()
        for f in frames:
            drop = sl.motion_signal(f["pose"], f["hands"], f["found"], self.wh)[0] if f["pose_found"] else np.full(2, np.nan)
            level = cal.push(drop) or level
        default = sl.AutoParams().raise_level
        # the hands were already up during the countdown (level would be nonsense): use the default
        return level if level is not None and 0.4 <= level <= 1.2 else default

    def _cut(self, frames, raise_level):
        """The sign inside the recording: the longest segment of the automatic segmentation, else the whole recording."""
        seg_obj, prev, prev_t, segs = sl.AutoSegmenter(sl.AutoParams(raise_level=raise_level)), None, None, []
        for f in frames:
            if f["pose_found"]:
                drop, prev, speed = sl.motion_signal(f["pose"], f["hands"], f["found"], self.wh, prev,
                                                     None if prev_t is None else f["t"] - prev_t)
            else:
                drop, speed = np.full(2, np.nan, np.float32), 0.0
            prev_t = f["t"]
            s = seg_obj.push(f, drop, speed)
            if s:
                segs.append(s)
        tail = seg_obj.flush()
        if tail:
            segs.append(tail)
        return (max(segs, key=len), True) if segs else (frames, False)

    def _finish_attempt(self, att):
        word, frames = att["word"], att["frames"]
        level = self._calibrated_level(att["ready"])
        seg, found = self._cut(frames, level)
        top = None
        if len(seg) >= 2:
            top = ld.predict(self.model, self.classes, sl.stack_frames(seg, self.wh, 30.0), TOP_K)
        res = logic.evaluate(top or [], word.id, self.cfg, word.challenge)
        with self.lock:
            self.round.submit(res)
            if self.round.status != "playing":
                self._close_round()
            self.last_result = self._result_dict(res, top, len(seg), found)
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    def _advance_attempt(self, att, ts, fr):
        cfg = self.cfg
        if att["stage"] == "ready":
            att["t0"] = ts if att["t0"] is None else att["t0"]
            att["ready"].append(fr)
            self.time_left = cfg.ready_seconds - (ts - att["t0"])
            if ts - att["t0"] >= cfg.ready_seconds:
                att["stage"], att["t1"] = "recording", ts
                with self.lock:
                    self.phase, self.time_left = "recording", cfg.attempt_seconds
        else:
            att["t1"] = ts if att["t1"] is None else att["t1"]
            att["frames"].append(fr)
            self.time_left = cfg.attempt_seconds - (ts - att["t1"])
            if ts - att["t1"] >= cfg.attempt_seconds:
                with self.lock:
                    self.phase = "evaluating"
                self._finish_attempt(att)

    # ------------------------------------------------------------------ camera loop
    def start(self):
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=5)

    def client_connected(self):
        with self.lock:
            self.clients += 1

    def client_disconnected(self):
        with self.lock:
            self.clients = max(0, self.clients - 1)
            self._last_client_t = time.monotonic()

    def _wanted(self):
        return self.clients > 0 or time.monotonic() - self._last_client_t < 2.0

    def _run(self):
        while not self._stop:
            if not self._wanted():
                time.sleep(0.1)
                continue
            try:
                self._stream()
                self.error = None
            except Exception as e:                               # camera busy / unplugged: tell the page and retry
                self.error = f"{type(e).__name__}: {e}"
                time.sleep(1.0)

    def _frames(self, cap):
        """Yield (timestamp seconds, BGR frame): the camera through the grabber thread, or a video file in real time (looping)."""
        if self.video:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            t0, n = time.monotonic(), 0
            while True:
                ok, f = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    t0, n = time.monotonic() - n / fps, n          # keep the clock running, the video starts again
                    continue
                n += 1
                wait = t0 + n / fps - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                yield n / fps, f
        else:
            grab = ld.FrameGrabber(cap)
            grab.start()
            try:
                while True:
                    item = grab.get(1.0)
                    if item is None:
                        if grab.ended:
                            raise RuntimeError("the camera stopped delivering frames")
                        yield None, None
                        continue
                    self.info["camera_fps"] = grab.meter.fps
                    yield item
            finally:
                grab.stop()

    def _stream(self):
        cap = cv2.VideoCapture(self.video if self.video else self.camera)
        if not cap.isOpened():
            raise RuntimeError("cannot open the camera" if not self.video else f"cannot open {self.video}")
        self.wh = (int(cap.get(3)), int(cap.get(4)))
        det = ld.Detector()
        try:
            for ts, raw in self._frames(cap):
                if not self._wanted() or self._stop:
                    break
                if raw is None:
                    continue
                fr = det(cv2.flip(raw, 1) if self.flipped else raw, ts * 1000.0)
                fr["t"] = ts
                self.info["shoulders"] = ld.shoulder_info(fr, self.wh)[0]
                img = raw.copy()
                ld.draw_skeleton(img, fr, self.flipped)
                img = cv2.flip(img, 1)                              # mirror view for the player
                h, w = img.shape[:2]
                img = cv2.resize(img, (self.preview_width, int(h * self.preview_width / w)))
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    self.jpeg = buf.tobytes()
                att = self._attempt
                if att is not None:
                    self._advance_attempt(att, ts, fr)
        finally:
            det.close()
            cap.release()
            self.jpeg = None


# ----------------------------------------------------------------------------- web app
def create_app(engine):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="Ishartee", lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/worlds")
    def worlds():
        return engine.worlds_payload()

    @app.get("/api/state")
    def state():
        return engine.state_dict()

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        engine.client_connected()
        seen = engine.result_seq

        async def sender():
            nonlocal seen
            while True:
                jpeg = engine.jpeg
                await sock.send_json({"type": "tick", "frame": base64.b64encode(jpeg).decode() if jpeg else None,
                                      "state": engine.state_dict()})
                if engine.result_seq != seen:
                    seen = engine.result_seq
                    await sock.send_json({"type": "result", "result": engine.last_result})
                await asyncio.sleep(1 / 15)

        async def receiver():
            while True:
                reply = engine.handle(json.loads(await sock.receive_text()))
                if reply:
                    await sock.send_json(reply)

        tasks = [asyncio.ensure_future(sender()), asyncio.ensure_future(receiver())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            engine.client_disconnected()

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def add_engine_args(a):
    a.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT), help="the final model (best.pt)")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--video", default=None, help="play a video file instead of the camera (tests)")
    a.add_argument("--dominant-hand", choices=["left", "right"], default="left",
                   help="the dataset signers move mostly the LEFT hand; right = flip the frame before MediaPipe")
    a.add_argument("--progress", default=None, help="progress file (default game_data/progress.json)")
    a.add_argument("--port", type=int, default=8765)
    return a


def make_engine(args):
    return Engine(args.checkpoint, camera=args.camera, video=args.video, dominant_hand=args.dominant_hand, progress_path=args.progress)


if __name__ == "__main__":
    import uvicorn
    ap = add_engine_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    uvicorn.run(create_app(make_engine(args)), host=args.host, port=args.port, log_level="warning")
