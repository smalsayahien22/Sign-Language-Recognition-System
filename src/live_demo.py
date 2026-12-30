"""Live Arabic sign recognition demo (camera or video file) with the trained keypoint model.

  python src/live_demo.py --checkpoint <best.pt> [--names models/class_names.json]            # camera, auto segmentation
  python src/live_demo.py --checkpoint <best.pt> --mode manual                                  # SPACE = start / end of a sign
  python src/live_demo.py --checkpoint <best.pt> --dominant-hand right                          # user signs with the right hand
  python src/live_demo.py --checkpoint <best.pt> --video some.mp4 --mode whole --no-display     # test on a video file

Nothing here re-implements the pipeline: the MediaPipe detection is extract_keypoints.detect_frame with run_extraction.CFG (the
same settings and models as the extraction of the dataset; checked bit-identical on stored features) and the preparation is prepare_data.preprocess_arrays + fix_length (hand
assignment, shoulder normalisation, wrist filter 0.7, length 64).

Direction: the frame that goes into MediaPipe / the model is NOT mirrored, like the dataset. Only the picture on the
screen is mirrored (comfortable like a mirror). The signers of the dataset move mostly their LEFT hand, so
--dominant-hand right (default left) flips the frame horizontally BEFORE MediaPipe for a user who signs with the right hand.

Frame rate: the camera may be slower or irregular compared with the 30 fps of the training videos. Every frame carries its
capture time; before the preparation the stream is resampled to 30 fps by these timestamps (prepare_data.resample_stream; switch
off with --no-resample to compare). Frames are grabbed by a separate thread, so a slow detection does not corrupt the timestamps.

Diagnosis: --record DIR saves every cut sign as an .npz in the format of features_v2 (+ timestamps, the real fps, the label given
with --label) for scripts/compare_live_vs_dataset.py; the screen shows fps, shoulders, shoulder width and the moving hand.
--fps-test SECONDS only measures the camera / processing frame rate (nothing is saved or shown).

Keys: SPACE start/end of a sign (manual mode) | m switch auto/manual | r calibrate the 'raised' level (hands relaxed) | u undo last word | c clear sentence | q or ESC quit
Segmentation (auto): a sign starts when a hand is raised above --raise-level AND moves, and ends when both hands are low
or the motion stops (all thresholds are options, see --help).
"""
import argparse
import functools
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_keypoints as ek  # noqa: E402
import models as M  # noqa: E402
import prepare_data as pp  # noqa: E402
import run_extraction as rx  # noqa: E402  (CFG = the detector confidence settings used for the whole dataset)
import sign_logic as sl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]      # indices inside our 7 saved pose points


# ----------------------------------------------------------------------------- model
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = M.build_model(cfg["model"], cfg["n_classes"], **cfg["model_kwargs"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["classes"]


def load_names(path):
    """{class_id: (arabic, english)}; empty dict when the file is missing (ids are shown instead)."""
    p = Path(path) if path else ROOT / "models" / "class_names.json"
    if not p.exists():
        return {}
    return {k: tuple(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}


@torch.no_grad()
def predict(model, classes, raw, topk=3, resample=True):
    """raw: arrays of stack_frames(). Returns [(class_id, probability)] or None when the shoulders were never seen.
    With timestamps in raw (camera) and resample=True the stream is put on the 30 fps time axis of the training videos."""
    ts = raw.get("timestamps") if resample else None
    s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"],
                             raw["hand_label"], timestamps=ts)
    if s is None:
        return None
    o = pp.fix_length(s)
    x = torch.from_numpy(o["x"])[None]
    fm = torch.from_numpy(o["frame_mask"])[None]
    p = torch.softmax(model(x, fm).float(), dim=1)[0]
    v, i = p.topk(min(topk, len(classes)))
    return [(classes[int(k)], float(q)) for q, k in zip(v, i)]


# ----------------------------------------------------------------------------- detection
class Detector:
    """MediaPipe pose + hands with the extraction settings; timestamps are forced to be strictly increasing."""

    def __init__(self):
        self.hand, self.pose = ek.make_landmarkers(rx.CFG)
        self._last = -1

    def __call__(self, bgr, ts_ms):
        self._last = ts_ms = max(int(ts_ms), self._last + 1)
        p, hh, sc, fd, lb, pf = ek.detect_frame(self.hand, self.pose, bgr, ts_ms)
        return dict(pose=p, hands=hh, score=sc, found=fd, label=lb, pose_found=pf)

    def close(self):
        self.hand.close()
        self.pose.close()


RES_16_9 = [(1920, 1080), (1600, 900), (1280, 720), (1024, 576), (960, 540), (854, 480), (640, 360)]


def _fourcc(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    t = "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))
    return t if t.isalnum() else "unknown codec"


def open_camera(index=0, size=(1280, 720), tries=10, backend=0):
    """Open the camera at `size` (default 1280x720; MJPG first, because most webcams only give 30 fps at HD with MJPG).
    If the camera does not give that size, the HIGHEST 16:9 resolution it does give is used. Returns (cap, info) with
    info = dict(requested, actual, fourcc, driver_fps); cap is None when the camera cannot be opened."""
    opener = (lambda: cv2.VideoCapture(index, backend)) if backend else (lambda: cv2.VideoCapture(index))      # backend: the one the index belongs to
    cap = opener()
    for _ in range(tries):                       # the driver needs a moment to release the camera between uses
        if cap.isOpened():
            break
        time.sleep(0.5)
        cap = opener()
    if not cap.isOpened():
        return None, None

    def attempt(w, h):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        for _ in range(3):                       # the first frames after a change can still have the old size
            ok, f = cap.read()
        return (f.shape[1], f.shape[0]) if ok else None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    got = attempt(*size)
    if got != tuple(size):
        for w, h in [r for r in RES_16_9 if r != tuple(size)]:       # highest 16:9 resolution the camera accepts
            got = attempt(w, h)
            if got == (w, h):
                break
    if got is None:                              # "opened" but no picture at all: another program (Zoom, Teams, the browser) holds the camera
        cap.release()
        return None, None
    info = dict(requested=tuple(size), actual=got, fourcc=_fourcc(cap), driver_fps=cap.get(cv2.CAP_PROP_FPS))
    return cap, info


def describe_camera(info):
    return (f"camera: requested {info['requested'][0]}x{info['requested'][1]}, got {info['actual'][0]}x{info['actual'][1]} "
            f"({info['fourcc']}, driver says {info['driver_fps']:.0f} fps)")


class FrameGrabber(threading.Thread):
    """Reads the camera in its own thread and stamps every frame with the time it arrived (seconds since start).
    At most `maxlen` frames wait for the detection; older ones are dropped (counted) - the timestamps of the frames that are
    processed stay correct, and the resampling to 30 fps fills the gaps."""

    def __init__(self, cap, maxlen=6):
        super().__init__(daemon=True)
        self.cap, self.q, self.cv = cap, deque(maxlen=maxlen), threading.Condition()
        self.stop_flag, self.ended, self.n_grabbed, self.n_dropped = False, False, 0, 0
        self.meter, self.t0 = sl.FpsMeter(60), time.monotonic()

    def run(self):
        while not self.stop_flag:
            ok, frame = self.cap.read()
            t = time.monotonic() - self.t0
            with self.cv:
                if not ok:
                    self.ended = True
                    self.cv.notify_all()
                    return
                if len(self.q) == self.q.maxlen:
                    self.n_dropped += 1
                self.q.append((t, frame))
                self.n_grabbed += 1
                self.meter.add(t)
                self.cv.notify()

    def get(self, timeout=1.0):
        with self.cv:
            if not self.q and not self.ended:
                self.cv.wait(timeout)
            return self.q.popleft() if self.q else None

    def stop(self):
        self.stop_flag = True


def save_recording(rec_dir, raw, settings, label, top3, counter):
    """One cut sign -> .npz in the format of features_v2 (extract_keypoints) + timestamps, real fps, label and the prediction."""
    rec_dir = Path(rec_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    f = rec_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{counter:03d}_{label or 'nolabel'}.npz"
    extra = dict(settings=np.array(json.dumps(settings)), label=np.array(label or ""),
                 prediction=np.array(json.dumps([[c, q] for c, q in (top3 or [])])))
    np.savez_compressed(f, **raw, **extra)
    return f


# ----------------------------------------------------------------------------- drawing
@functools.lru_cache(maxsize=16)
def _font(size):
    from PIL import ImageFont
    for f in ("segoeui.ttf", "tahoma.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_texts(img, items):
    """Draw several texts with ONE conversion of the image (OpenCV cannot draw Arabic; PIL can, but converting the frame for every
    text cost ~50 ms per frame). items: [(text, (x, y), size, (b, g, r), arabic)]. img BGR, modified in place."""
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, (x, y), size, color, arabic in items:
        if arabic:
            try:
                import arabic_reshaper
                from bidi.algorithm import get_display
                text = get_display(arabic_reshaper.reshape(str(text)))
            except ImportError:
                pass
        f = _font(size)
        d.text((x + 1, y + 1), str(text), font=f, fill=(0, 0, 0))
        d.text((x, y), str(text), font=f, fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def put_text(img, text, xy, size=26, color=(255, 255, 255), arabic=True):
    draw_texts(img, [(text, xy, size, color, arabic)])


def draw_skeleton(img, fr, flipped_input):
    """Draw the detected points on the RAW frame (the detection may have been made on a flipped copy)."""
    h, w = img.shape[:2]
    fx = (lambda x: 1 - x) if flipped_input else (lambda x: x)
    pt = lambda x, y: (int(fx(x) * w), int(y * h))
    if fr["pose_found"]:
        P = fr["pose"]
        for a, b in POSE_EDGES:
            cv2.line(img, pt(*P[a, :2]), pt(*P[b, :2]), (200, 200, 0), 2)
        for k in range(len(P)):
            cv2.circle(img, pt(*P[k, :2]), 4, (255, 255, 0), -1)
    for k in range(2):
        if fr["found"][k]:
            H = fr["hands"][k]
            col = (0, 200, 255) if k == 0 else (80, 255, 80)
            for a, b in HAND_EDGES:
                cv2.line(img, pt(*H[a, :2]), pt(*H[b, :2]), col, 2)
            for j in range(21):
                cv2.circle(img, pt(*H[j, :2]), 3, (255, 255, 255), -1)


def render(raw, fr, flipped_input, status, top3, sentence_text, names, lang, sentence_words, diag=()):
    img = raw.copy()
    draw_skeleton(img, fr, flipped_input)
    img = cv2.flip(img, 1)                      # mirror view only for the screen
    h, w = img.shape[:2]
    scale = 960 / w
    img = cv2.resize(img, (960, int(h * scale)))
    h, w = img.shape[:2]
    ar = lang == "ar"
    shade = img.copy()
    cv2.rectangle(shade, (0, 0), (w, 44), (0, 0, 0), -1)
    if diag:
        cv2.rectangle(shade, (0, 44), (470, 44 + 26 * len(diag) + 6), (0, 0, 0), -1)
    cv2.rectangle(shade, (w - 330, 44), (w, 44 + 40 * (len(top3) + 1)), (0, 0, 0), -1)
    cv2.rectangle(shade, (0, h - 70), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(shade, 0.55, img, 0.45, 0)
    items = [(status, (10, 8), 24, (255, 255, 255), False)]
    for i, line in enumerate(diag):
        items.append((line, (8, 48 + 26 * i), 19, (255, 230, 120), False))
    items.append(("Top 3", (w - 320, 48), 22, (180, 180, 180), False))
    for i, (cid, p) in enumerate(top3):
        nm = names.get(cid, (cid, cid))[0 if ar else 1]
        items.append((f"{p * 100:4.0f}%  {nm}", (w - 320, 48 + 40 * (i + 1)), 26, (255, 255, 255), ar))
    items.append((sentence_text if sentence_words else "...", (12, h - 62), 40, (120, 255, 120), ar))
    draw_texts(img, items)
    return img


# ----------------------------------------------------------------------------- main loop
def shoulder_info(fr, wh):
    """(detected, width in pixels) of the shoulders in this frame."""
    P = fr["pose"]
    if not fr["pose_found"] or P[sl.L_SH, 3] < sl.VIS_MIN or P[sl.R_SH, 3] < sl.VIS_MIN:
        return False, 0.0
    return True, float(np.linalg.norm((P[sl.L_SH, :2] - P[sl.R_SH, :2]) * np.array(wh, np.float32)))


def run(args):
    model, classes = load_model(args.checkpoint)
    names = load_names(args.names)
    det = Detector()
    sentence = sl.Sentence(args.min_conf)
    params = sl.AutoParams(args.raise_level, args.move_thr, args.start_frames, args.end_frames, args.still_frames,
                           args.min_frames, args.max_frames, args.pre_roll)
    auto, manual = sl.AutoSegmenter(params), sl.ManualSegmenter(args.min_frames)
    mode = args.mode if args.mode in ("auto", "manual") else "whole"
    flipped = args.dominant_hand == "right"
    src = args.video if args.video else args.camera
    if args.video:
        cap = cv2.VideoCapture(src)
    else:
        cap, cam_info = open_camera(src, tuple(args.resolution))
        if cap is not None:
            print(describe_camera(cam_info), flush=True)
    if cap is None or not cap.isOpened():
        sys.exit(f"cannot open {'video ' + str(args.video) if args.video else 'camera ' + str(args.camera)}")
    nominal_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    fps_file = (nominal_fps or 30.0) if args.video else None
    wh = (int(cap.get(3)), int(cap.get(4)))
    grab = None if args.video else FrameGrabber(cap)
    if grab:
        grab.start()
    show = not args.no_display
    win = "Sujood - live sign recognition"
    top3, last_msg, prev_sig, n, rec_n = [], "", None, 0, 0
    calib, tracker, proc_meter = sl.RestCalibrator(), sl.HandMotionTracker(), sl.FpsMeter(30)
    if args.calibrate and not args.video:
        calib.start()
    whole, results, prev_ts = [], [], None
    if show:
        cv2.namedWindow(win)
        cv2.createTrackbar("add-word threshold %", win, int(round(args.min_conf * 100)), 100,
                           lambda v: setattr(sentence, "min_conf", v / 100.0))

    def classify(seg, why):
        nonlocal top3, last_msg, rec_n
        raw = sl.stack_frames(seg, wh, fps_file or 30.0)
        res = predict(model, classes, raw, 3, resample=not args.no_resample)
        if args.record:
            rec_n += 1
            f = save_recording(args.record, raw, dict(
                source="video" if args.video else "camera", frame_wh=list(wh), camera_nominal_fps=nominal_fps,
                real_fps_of_this_sign=float(raw["fps"]), input_flipped_before_mediapipe=flipped, mode=why,
                resample_to_30fps=not args.no_resample, hand_cfg=rx.CFG, format="features_v2 (+timestamps)"), args.label, res, rec_n)
            print(f"  recorded {f.name}: {len(seg)} frames, real fps {float(raw['fps']):.1f}", flush=True)
        if res is None:
            last_msg = "no shoulders detected"
            return
        top3 = res
        cid, p = res[0]
        added = sentence.add(cid, p)
        nm = names.get(cid, (cid, cid))
        last_msg = f"{nm[1]} ({p * 100:.0f}%)" + ("" if added else f" - below {sentence.min_conf * 100:.0f}%, not added")
        print(f"[{why}] {len(seg)} frames, {float(raw['fps']):.1f} fps -> " + " | ".join(
            f"{c} {names.get(c, (c, c))[1]} {q * 100:.0f}%" for c, q in res), "| added" if added else "| NOT added", flush=True)
        results.append(dict(frames=len(seg), fps=float(raw["fps"]), top3=[(c, q) for c, q in res], added=added))

    try:
        while True:
            if args.video:
                ok, raw = cap.read()
                if not ok:
                    break
                ts = n / fps_file
            else:
                item = grab.get(1.0)
                if item is None:
                    if grab.ended:
                        break
                    if show and (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                        break
                    continue
                ts, raw = item
            n += 1
            proc_meter.add(ts)
            fr = det(cv2.flip(raw, 1) if flipped else raw, ts * 1000.0)
            fr["t"] = ts
            ok_sh, sh_px = shoulder_info(fr, wh)
            if mode == "whole":
                whole.append(fr)
                seg = None
            else:
                if fr["pose_found"]:
                    dt = None if prev_ts is None else ts - prev_ts
                    drop, prev_sig, speed = sl.motion_signal(fr["pose"], fr["hands"], fr["found"], wh, prev_sig, dt)
                    tracker.push(prev_sig["wr"])
                else:
                    drop, speed = np.full(2, np.nan, np.float32), 0.0
                new_level = calib.push(drop)
                if new_level is not None:
                    params.raise_level = new_level
                    last_msg = f"calibrated: raise level {new_level:.2f} shoulder widths"
                    print(last_msg, flush=True)
                seg = None if calib.running else (auto if mode == "auto" else manual).push(fr, drop, speed)
            prev_ts = ts
            if seg:
                classify(seg, mode)
            if show:
                rec = (auto if mode == "auto" else manual).recording if mode != "whole" else True
                status = (f"CALIBRATING: keep both hands relaxed ({len(calib.vals)}/{calib.n})" if calib.running
                          else f"mode: {mode}   {'REC' if rec else 'ready'}   {last_msg}")
                mh = tracker.moving_hand()
                diag = [f"fps: camera {(grab.meter.fps if grab else nominal_fps):.1f} | processed {proc_meter.fps:.1f}"
                        + (f" | dropped {grab.n_dropped}" if grab else " (video file)"),
                        f"shoulders: {'detected' if ok_sh else 'NOT detected'} | width {sh_px:.0f} px of {wh[0]} px frame",
                        f"moving hand (model input): {mh or '-'}",
                        f"add-word threshold: {sentence.min_conf * 100:.0f}% (slider, + / -)"]
                cv2.imshow(win, render(raw, fr, flipped, status, top3, sentence.text(names, args.lang), names, args.lang,
                                       sentence.words, diag))
                k = cv2.waitKey(1) & 0xFF
                if k in (27, ord("q")):
                    break
                if k == ord(" ") and mode == "manual":
                    seg = manual.toggle()
                    if seg:
                        classify(seg, "manual")
                elif k == ord("m") and mode in ("auto", "manual"):
                    mode = "manual" if mode == "auto" else "auto"
                    auto.reset(); manual.recording = False
                elif k == ord("r") and mode in ("auto", "manual"):
                    calib.start(); auto.reset()
                elif k in (ord("+"), ord("=")):
                    cv2.setTrackbarPos("add-word threshold %", win, min(100, int(round(sentence.min_conf * 100)) + 5))
                elif k in (ord("-"), ord("_")):
                    cv2.setTrackbarPos("add-word threshold %", win, max(0, int(round(sentence.min_conf * 100)) - 5))
                elif k == ord("u"):
                    sentence.undo()
                elif k == ord("c"):
                    sentence.clear()
    finally:
        if grab:
            grab.stop()
        cap.release()
    if mode == "whole":
        if len(whole) >= 2:
            classify(whole, "whole video")
    else:
        seg = (auto if mode == "auto" else manual).flush()
        if seg:
            classify(seg, mode + " (end of video)")
    det.close()
    if show:
        cv2.destroyAllWindows()
    print("sentence:", sentence.text(names, "en"), "|", sentence.text(names, "ar"))
    return results


def fps_test(args):
    """Measure the real frame rate: (A) the camera alone, (B) read + MediaPipe in one loop, (C) grabber thread + MediaPipe,
    (D) like B plus the drawing of the first version of the demo (6 texts, one image conversion each), (E) like C plus the
    current drawing (one conversion per frame). Frames are discarded: nothing is saved or shown."""
    sec = args.fps_test
    res = {}
    dummy = dict(pose=np.zeros((7, 4), np.float32), hands=np.zeros((2, 21, 3), np.float32), found=np.zeros(2, bool), pose_found=False)
    for tag in ("A camera only", "B sequential read+detect", "C thread + detect", "D sequential + old drawing", "E thread + new drawing"):
        cap, info = open_camera(args.camera, tuple(args.resolution))
        if cap is None:
            sys.exit("cannot open camera")
        if not res:
            print(describe_camera(info), flush=True)
        nominal = cap.get(cv2.CAP_PROP_FPS)
        wh = (int(cap.get(3)), int(cap.get(4)))
        det = Detector() if not tag.startswith("A") else None
        meter, t0, nproc = sl.FpsMeter(10 ** 6), time.monotonic(), 0
        grab = FrameGrabber(cap) if tag[0] in "CE" else None
        if grab:
            grab.start()
        while time.monotonic() - t0 < sec:
            if grab:
                item = grab.get(1.0)
                if item is None:
                    continue
                ts, frame = item
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                ts = time.monotonic() - t0
            meter.add(ts)
            nproc += 1
            if det:
                det(frame, ts * 1000.0)
            if tag[0] == "D":
                big = cv2.resize(frame, (960, 720))
                for _ in range(6):               # status, 'Top 3', 3 words, sentence = what the first version drew
                    put_text(big, "x", (10, 10), 20, arabic=False)
            elif tag[0] == "E":
                render(frame, dummy, False, "status", [("0160", 0.4)] * 3, "x", {}, "en", [], ["a", "b", "c", "d"])
        cam = grab.meter.fps if grab else None
        if grab:
            grab.stop()
        cap.release()
        if det:
            det.close()
        res[tag] = (meter.fps, cam, nominal, wh, grab.n_dropped if grab else 0)
        print(f"{tag:26s}: {meter.fps:5.1f} fps processed" + (f" | camera delivers {cam:.1f} fps, dropped {grab.n_dropped}" if grab else "")
              + f" | driver says {nominal:.0f} fps, {wh[0]}x{wh[1]}", flush=True)
    return res


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", default=None, help="best.pt of a training run (required except for --fps-test)")
    a.add_argument("--names", default=None, help="class_names.json (default: models/class_names.json)")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--resolution", default="1280x720", type=lambda v: tuple(int(x) for x in v.lower().split("x")),
                   help="camera resolution to ask for (default 1280x720; if the camera does not give it, the highest 16:9 one it gives)")
    a.add_argument("--video", default=None, help="video file instead of the camera")
    a.add_argument("--mode", choices=["auto", "manual", "whole"], default="auto",
                   help="auto / manual segmentation; whole = the whole video is one sign (video files only)")
    a.add_argument("--dominant-hand", choices=["left", "right"], default="left",
                   help="hand that signs (the dataset signers use mostly the left); right = flip the frame before MediaPipe")
    a.add_argument("--lang", choices=["ar", "en"], default="ar", help="language of the words on the screen")
    a.add_argument("--min-conf", type=float, default=0.4, help="a word joins the sentence only above this confidence (default 40%%); slider / + - in the window")
    a.add_argument("--no-display", action="store_true", help="no window (video files / tests)")
    a.add_argument("--record", default=None, metavar="DIR", help="save every cut sign as an .npz (format of features_v2 + timestamps + real fps)")
    a.add_argument("--label", default=None, help="class id of the word you are signing (e.g. 0160 = eat): stored in the recordings")
    a.add_argument("--no-resample", action="store_true", help="do not resample the stream to 30 fps (only to compare)")
    a.add_argument("--fps-test", type=float, default=0, metavar="SECONDS", help="only measure the camera / processing frame rate, then exit")
    a.add_argument("--calibrate", action="store_true", help="auto mode: start with a 1.5 s calibration of the 'raised' level (hands relaxed); r repeats it")
    d = sl.AutoParams()
    a.add_argument("--raise-level", type=float, default=d.raise_level, help="auto: hand raised when its wrist is < this many shoulder widths below the shoulder line")
    a.add_argument("--move-thr", type=float, default=d.move_thr, help="auto: shoulder widths per frame below which a hand is still")
    a.add_argument("--start-frames", type=int, default=d.start_frames)
    a.add_argument("--end-frames", type=int, default=d.end_frames, help="auto: frames with both hands low that end a sign")
    a.add_argument("--still-frames", type=int, default=d.still_frames, help="auto: frames without motion that end a sign")
    a.add_argument("--min-frames", type=int, default=d.min_frames)
    a.add_argument("--max-frames", type=int, default=d.max_frames)
    a.add_argument("--pre-roll", type=int, default=d.pre_roll)
    args = a.parse_args(argv)
    if args.fps_test:
        return args
    if not args.checkpoint:
        a.error("--checkpoint is required")
    if args.mode == "whole" and not args.video:
        a.error("--mode whole needs --video")
    return args


if __name__ == "__main__":
    _args = parse_args()
    fps_test(_args) if _args.fps_test else run(_args)
