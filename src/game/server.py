"""Game engine + FastAPI server of "إشارتي" (Ishartee).

  python src/game/server.py [--checkpoint best.pt] [--camera 0 | --video clip.mp4] [--dominant-hand left|right] [--port 8765]

The camera, MediaPipe detection, preparation (hand assignment, normalisation, wrist filter, resampling to 30 fps) and the model are the
ones of live_demo.py (imported, not copied): live_demo.Detector / FrameGrabber / predict and sign_logic.AutoSegmenter. The game rules
are in game/logic.py, the position box in game/readiness.py, the reference sign in game/reference.py.

An attempt: the position box must be green -> "start" -> countdown 3-2-1 (hands relaxed; also used to calibrate the 'raised hand' level;
cancelled when the position is lost) -> recording for attempt_seconds -> the sign is cut out of the recording (AutoSegmenter; the longest
segment, or the whole recording when no sign was found) -> the model -> logic.evaluate -> Round.submit. Every attempt is saved in
game_attempts/*.npz (the recording in the format of features_v2 + the requested word + the result). The camera is opened only while a
page is connected.

WebSocket /ws  server -> page, ~15 times per second: {"type":"tick","frame":<base64 JPEG, mirrored, with the keypoints>,"state":{...}};
once per attempt: {"type":"result","result":{...incl. "diagnostics"}}; on a bad command: {"type":"error","message":...}.
page -> server: {"cmd":"select_world","world":id} | {"cmd":"start_attempt","word":id?} | {"cmd":"restart"} | {"cmd":"abandon"} | {"cmd":"state"}
HTTP: / (the page), /api/worlds, /api/state, /api/config (position box), /api/reference/{word}?mode=video|skeleton (frames of the reference sign).
"""
import argparse
import asyncio
import base64
import contextlib
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                     # src/: live_demo, sign_logic, prepare_data, game

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import live_demo as ld  # noqa: E402
import prepare_data as pp  # noqa: E402
import sign_logic as sl  # noqa: E402
from game import calibration as cal, camera_quality as cq, cameras as cams, logic, readiness, variants  # noqa: E402
from game import profiles as prof, settings as gset, stats as gstats  # noqa: E402

ROOT = HERE.parent.parent
DEFAULT_CHECKPOINT = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"
DEFAULT_ATTEMPTS = ROOT / "game_attempts"
WEB = HERE / "web"
TOP_K = 10


class Engine:
    preview, cli_flip, cal_flip, cam_key, cam_profile = "mirror", False, False, None, None     # defaults (also for an Engine built without __init__)
    calib, calib_active, calib_show_until, flipped = None, False, 0.0, False
    camera_cli, cameras, camera_sel, camera_reason, camera_missing, _reopen = None, [], None, "", None, False
    calib_cfg = dict(dataset_view="mirrored", hold_seconds=2.0, auto_prompt=True)
    profiles, profile, hand_cli = None, None, None            # the player profiles (profiles.py); None = single player without profiles

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, cfg=None, camera=None, video=None, dominant_hand=None,
                 progress_path=None, names_path=None, preview_width=None, attempts_dir=DEFAULT_ATTEMPTS, reference=None,
                 resolution=(1280, 720), jpeg_quality=None, stream_fps=None, auto_tune=None, preview=None, settings_path=None, profiles=None):
        self.cfg = cfg or logic.load_config()
        self.names = ld.load_names(names_path)
        self.worlds = logic.build_worlds(self.cfg, {k: list(v) for k, v in self.names.items()})
        self.progress = logic.Progress(progress_path)
        self.model, self.classes = ld.load_model(checkpoint)
        self.variants = variants.Variants(self.cfg.orientation, self.cfg.duration)
        self.qcfg = cq.with_defaults(self.cfg.camera)
        for k, v in (("preview_width", preview_width), ("jpeg_quality", jpeg_quality), ("stream_fps", stream_fps), ("auto_tune", auto_tune)):
            if v is not None:
                self.qcfg[k] = v
        self.camera_cli, self.video = camera, video                           # camera: None = automatic, int = index, str = (part of) a name
        self.cameras, self.camera_sel, self.camera_reason, self.camera_missing, self._reopen = [], None, "", None, False
        self.settings = gset.SettingsStore(settings_path)
        self.preview = preview or self.settings.preview                      # what the player sees: "mirror" | "normal" (display only)
        # the frame is flipped before MediaPipe when exactly one of cli_flip / cal_flip is true. cli_flip = the right hand: --dominant-hand if it was given,
        # else the dominant hand of the profile that plays (left when there is none)
        self.hand_cli, self.cal_flip, self.cli_flip, self.flipped = dominant_hand, False, False, False
        self.profiles, self.profile = profiles, None
        self._activate_profile()
        self.calib_cfg = dict(dataset_view="mirrored", hold_seconds=2.0, auto_prompt=True)
        self.calib_cfg.update(self.cfg.calibration)
        self.preview_width, self.jpeg_quality, self.stream_fps = int(self.qcfg["preview_width"]), int(self.qcfg["jpeg_quality"]), float(self.qcfg["stream_fps"])
        self.attempts_dir, self.resolution = (Path(attempts_dir) if attempts_dir else None), tuple(resolution)
        self._reference = reference
        self.lock = threading.RLock()
        self.round, self.phase, self.time_left, self.notice = None, "idle", 0.0, None
        self.last_result, self.result_seq = None, 0
        self.error = None
        self._preview, self.preview_seq, self._jpeg_cache = None, 0, (-1, None)
        self.info = dict(camera_fps=0.0, proc_fps=0.0, camera="", luma=0.0, gain=1.0, tune={})
        self._out_hist, self.hand_out_now = deque(maxlen=5), False
        self.checker = readiness.ReadinessChecker(position=self.cfg.position)
        self.ready = readiness.Readiness(False, "no_shoulders", readiness.MESSAGES["no_shoulders"])
        self.clients, self._last_client_t = 0, 0.0
        self._attempt, self._recorded, self._stop, self._thread = None, False, False, None
        self.wh = (640, 480)

    @property
    def jpeg(self):
        """JPEG of the latest preview frame, encoded when asked for (in the web server thread, not in the detection loop) and cached per frame."""
        with self.lock:
            seq, img = self.preview_seq, self._preview
            if self._jpeg_cache[0] == seq:
                return self._jpeg_cache[1]
        if img is None:
            return None
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        data = buf.tobytes() if ok else None
        with self.lock:
            self._jpeg_cache = (seq, data)
        return data

    @property
    def reference(self):
        if self._reference is None:
            from game import reference
            self._reference = reference.ReferenceStore(dataset_view=self.calib_cfg.get("dataset_view", "mirrored"))
        return self._reference

    # ------------------------------------------------------------------ commands (called from the page handler)
    def handle(self, msg):
        try:
            cmd = msg.get("cmd")
            with self.lock:
                if cmd == "select_world":
                    self.select_world(msg.get("world"))
                elif cmd == "start_attempt":
                    self.start_attempt(msg.get("word"))
                elif cmd == "start_practice":
                    self.start_practice(msg.get("word"))
                elif cmd == "restart":
                    self.restart()
                elif cmd == "abandon":
                    self.abandon()
                elif cmd == "select_camera":
                    self.select_camera(msg.get("name"))
                elif cmd == "refresh_cameras":
                    self.refresh_cameras()
                elif cmd == "set_preview":
                    self.set_preview(msg.get("mode"))
                elif cmd == "start_calibration":
                    self.start_calibration()
                elif cmd == "skip_calibration":
                    self.finish_calibration(skipped=True)
                elif cmd != "state":
                    raise ValueError(f"unknown command {cmd!r}")
            return None
        except (ValueError, RuntimeError) as e:
            return {"type": "error", "message": str(e)}

    # ------------------------------------------------------------------ player profiles
    def _activate_profile(self):
        """The profile of the player who plays now: his progress file and his hand (-> the flip before MediaPipe)."""
        if self.profiles is not None:
            self.profile = self.profiles.active()
            self.progress = logic.Progress(self.profiles.progress_path(self.profile["id"])) if self.profile else logic.Progress(load=False)
        self._apply_hand()

    def _apply_hand(self):
        hand = self.hand_cli or (self.profile["dominant_hand"] if self.profile else "left")
        self.cli_flip = hand == "right"
        self._apply_flip()

    def _need_profiles(self):
        if self.profiles is None:
            raise RuntimeError("profiles are off (--no-profiles)")

    def _require_profile(self):
        if self.profiles is not None and self.profile is None:
            raise RuntimeError("اختار اللاعب أول")

    def _switch_player(self, change):
        """Run change() (create / select / delete a profile) between players: a running attempt is refused, an open round of the old player is
        saved into HIS progress first."""
        self._need_profiles()
        with self.lock:
            if self._running():
                raise RuntimeError("في محاولة شغّالة: استني تخلص")
            self.abandon()
            out = change()
            self._activate_profile()
        return out

    def create_profile(self, data):
        return self._switch_player(lambda: self.profiles.create(data))

    def select_profile(self, pid):
        return self._switch_player(lambda: self.profiles.select(pid))

    def delete_profile(self, pid):
        return self._switch_player(lambda: self.profiles.delete(pid))

    def update_profile(self, pid, data):
        self._need_profiles()
        with self.lock:
            p = self.profiles.update(pid, data)
            self.profile = self.profiles.active()
            self._apply_hand()
        return p

    def profiles_payload(self):
        self._need_profiles()
        opts = {k: [dict(key=a, label=b) for a, b in o.items()] for k, o in prof.OPTIONS.items()}
        return dict(enabled=True, active_id=self.profiles.active_id(), profiles=self.profiles.list(), options=opts, labels=prof.FIELD_LABELS, name_max=prof.NAME_MAX)

    def profile_stats(self, pid):
        """The progress page of a player: summary, table per word, the hardest words and the days (stats.py)."""
        self._need_profiles()
        if self.profiles.get(pid) is None:
            raise prof.ProfileError("لاعب غير موجود")
        with self.lock:
            progress = self.progress if self.profile and self.profile["id"] == pid else logic.Progress(self.profiles.progress_path(pid))
            best, pts = dict(progress.data["best_stars"]), progress.data["total_points"]
        return gstats.compute(self.profiles.read_history(pid), self.worlds, best, pts)

    def profile_csv(self, pid):
        self._need_profiles()
        p = self.profiles.get(pid)
        if p is None:
            raise prof.ProfileError("لاعب غير موجود")
        return gstats.csv_text(p, self.profiles.read_history(pid), self.worlds)

    def export_csv_file(self, pid):
        """Save the CSV into game_data/exports/ (the page also offers it as a download). Returns the path."""
        text = self.profile_csv(pid)
        d = self.profiles.dir / "exports"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"ishartee_{pid}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        f.write_text(text, encoding="utf-8")                       # the text already starts with the BOM
        return f

    def _profile_tag(self, public=False):
        p = self.profile
        if p is None:
            return None
        keys = ("id", "name", "age_group", "reason", "sign_level", "dominant_hand") if public else ("id", "age_group", "reason", "sign_level", "dominant_hand")
        return {k: p[k] for k in keys}                              # the recordings get the id and the answers, not the name

    def _log_attempt(self, word, rd):
        if self.profiles is None or self.profile is None:
            return
        practice = self.round.practice
        self.profiles.append_history(self.profile["id"], dict(
            t=time.strftime("%Y-%m-%d %H:%M:%S"), mode="practice" if practice else "play", world=self.round.world.id, word=word.id,
            success=bool(rd["success"]), stars=int(rd["stars"]), points=0 if practice else int(rd["points"]), target_prob=rd["target_prob"],
            target_rank=rd["target_rank"], predicted=(rd["predicted"] or {}).get("id", ""), valid=not rd.get("invalid"), saved_as=rd["saved_as"]))

    # ------------------------------------------------------------------ which camera
    def refresh_cameras(self):
        """Look at the cameras plugged in now (names, built in or external)."""
        found = cams.enumerate_cameras_info()
        with self.lock:
            self.cameras = found
        return found

    def choose_camera(self):
        """The camera to open now: --camera > the player's choice (by name) > an external camera > the first one (cameras.pick_camera)."""
        found = self.refresh_cameras()
        if not found and self.camera_cli is None:                                   # no names available (no enumeration library): index 0
            sel, reason, missing = cams.CameraInfo(0, "camera 0"), "first", None
        else:
            sel, reason, missing = cams.pick_camera(found, self.camera_cli, self.settings.camera_name)
        if sel is None:
            raise RuntimeError("no camera found")
        with self.lock:
            self.camera_sel, self.camera_reason, self.camera_missing = sel, reason, missing
        return sel

    def select_camera(self, name):
        """The player picked a camera in the settings: remembered by NAME, and the stream is reopened with it."""
        if self._running():
            raise RuntimeError("an attempt is running")
        found = self.refresh_cameras()
        c = next((c for c in found if c.name == name), None)
        if c is None:
            raise ValueError(f"camera {name!r} is not plugged in")
        self.settings.set_camera_name(c.name)
        self.camera_cli = None                                                       # the choice in the page wins over the command line
        self._reopen = True

    # ------------------------------------------------------------------ preview mode and camera calibration
    def set_preview(self, mode):
        """Display only: the player sees a mirror picture or a normal one; the frame the model gets does not change. Remembered."""
        if mode not in gset.PREVIEW_MODES:
            raise ValueError(f"preview must be one of {gset.PREVIEW_MODES}")
        self.preview = mode
        self.settings.set_preview(mode)

    def _apply_flip(self):
        self.flipped = self.cli_flip != self.cal_flip

    def start_calibration(self):
        """Ask the player to raise the right hand above the head (calibration.py). Also used by the button 'أعد المعايرة'."""
        if self._running():
            raise RuntimeError("an attempt is running")
        if self.video:
            raise ValueError("no calibration with a video file")
        self.calib = cal.HandRaiseCalibrator(self.calib_cfg.get("hold_seconds", 2.0), dataset_view=self.calib_cfg.get("dataset_view", "mirrored"))
        self.calib_active, self.notice = True, None

    def finish_calibration(self, skipped=False):
        """Store the result for this camera (or the skip) and go on with the game."""
        st = self.calib.state if self.calib is not None else None
        done = st is not None and st.stage == "done"
        if skipped and not done:
            if self.cam_profile is None and self.cam_key is not None:           # first run, skipped: no flip, and do not ask again
                self.cam_profile = dict(skipped=True, raw_mirrored=None, flip_input=False, dataset_view=self.calib_cfg.get("dataset_view"))
                self.settings.set_camera(self.cam_key, **self.cam_profile)
        elif done and self.cam_key is not None:
            self.cam_profile = dict(skipped=False, raw_mirrored=st.raw_mirrored, flip_input=st.flip_input, dataset_view=self.calib_cfg.get("dataset_view"))
            self.settings.set_camera(self.cam_key, **self.cam_profile)
        self.cal_flip = bool(self.cam_profile and self.cam_profile.get("flip_input"))
        self._apply_flip()
        self.calib_active = False
        self.calib_show_until = time.monotonic() + (5.0 if done else 0.0)        # the result stays on the screen for a moment

    def reference_flip(self):
        """Show the reference sign flipped? It is shown in the SAME picture convention as the player's preview, so it can be copied like in a mirror.
        dataset convention: calibration.dataset_view; the preview convention: the camera's raw convention (calibration) and the preview mode."""
        dataset_selfie = self.calib_cfg.get("dataset_view", "mirrored") == "mirrored"
        raw_selfie = bool(self.cam_profile and self.cam_profile.get("raw_mirrored"))
        shown_selfie = raw_selfie != (self.preview == "mirror")
        return shown_selfie != dataset_selfie

    def _world(self, wid):
        w = next((w for w in self.worlds if w.id == wid), None)
        if w is None:
            raise ValueError(f"unknown world {wid!r}")
        return w

    def _running(self):
        return self.phase in ("countdown", "recording", "evaluating")

    def select_world(self, wid):
        if self._running():
            raise RuntimeError("an attempt is running")
        self._require_profile()
        w = self._world(wid)
        if wid not in self.progress.unlocked(self.worlds, self.cfg):
            raise ValueError(f"world {wid!r} is locked")
        self._close_round()
        self.round, self._recorded, self.phase, self.last_result, self.notice = logic.Round(w, self.cfg), False, "idle", None, None

    def restart(self):
        if self.round is None:
            raise ValueError("no round")
        if self.round.practice:
            return self.start_practice(self.round.practice_word.id)
        self.select_world(self.round.world.id)

    def start_practice(self, wid):
        """Free practice of one word (the learning page): the same camera, position box, countdown and judging, but no hearts, no points, no stars,
        no unlocking. Any word can be practised, also one of a locked world."""
        if self._running():
            raise RuntimeError("an attempt is running")
        self._require_profile()
        found = next(((w, wd) for wd in self.worlds for w in wd.words if w.id == wid), None)
        if found is None:
            raise ValueError(f"unknown word {wid!r}")
        self._close_round()
        self.round, self._recorded, self.phase, self.last_result, self.notice = logic.Round(found[1], self.cfg, practice_word=found[0]), False, "idle", None, None

    def abandon(self):
        self._attempt = None
        self._close_round()
        self.round, self.phase, self.last_result, self.notice = None, "idle", None, None

    def start_attempt(self, word=None):
        if self.calib_active:
            raise RuntimeError("المعايرة شغّالة: ارفع إيدك اليمين فوق راسك أو اضغط تخطّي")
        if self.round is None or self.round.status != "playing":
            raise RuntimeError("no round in progress")
        if self._running():
            raise RuntimeError("an attempt is already running")
        if word is not None and word != self.round.current_word.id:
            raise ValueError(f"the current word is {self.round.current_word.id}, not {word}")
        if not self.ready.ok:
            raise ValueError(f"الوضعية مش جاهزة: {self.ready.message}")
        self.notice = None
        self._attempt = dict(stage="countdown", t0=None, t1=None, ready=[], frames=[], word=self.round.current_word, bad_since=None,
                             ready_at_start=self.ready.to_dict())
        self.phase = "countdown"
        self.time_left = self.cfg.countdown_seconds
        if self.cfg.countdown_seconds <= 0:
            self._attempt["stage"], self.phase, self.time_left = "recording", "recording", self.cfg.attempt_seconds

    def _close_round(self):
        """Save the progress of a finished or abandoned round once."""
        if self.round is not None and not self._recorded and self.round.attempts and not self.round.practice:
            self.progress.record_round(self.round)
            self.progress.save()
        self._recorded = True

    # ------------------------------------------------------------------ state for the page
    def state_dict(self):
        with self.lock:
            r = self.round
            return dict(phase=self.phase, time_left=round(max(self.time_left, 0.0), 2), attempt_seconds=self.cfg.attempt_seconds,
                        countdown_seconds=self.cfg.countdown_seconds, ready=self.ready.to_dict(), notice=self.notice,
                        round=r.to_dict() if r else None, total_points=self.progress.data["total_points"],
                        camera_fps=round(self.info["camera_fps"], 1), camera=self.info["camera"], proc_fps=round(self.info["proc_fps"], 1),
                        luma=round(self.info["luma"], 1), gain=round(self.info["gain"], 2), tune=self.info["tune"],
                        hand_out=bool(self.hand_out_now and self.phase == "recording"), error=self.error,
                        preview=self.preview, ref_flip=self.reference_flip(), calibration=self._calibration_dict(), camera_profile=self._profile_dict(),
                        camera_name=self.info.get("camera_name", ""), camera_list=self._camera_list(), camera_reason=self.camera_reason, camera_missing=self.camera_missing,
                        profile=self._profile_tag(public=True), profiles_enabled=self.profiles is not None)

    def _calibration_dict(self):
        show = self.calib_active or (self.calib is not None and time.monotonic() < self.calib_show_until)
        return dict(show=bool(show), active=self.calib_active, **(self.calib.state.to_dict() if self.calib is not None else cal.CalibrationState().to_dict()))

    def _camera_list(self):
        cur = self.camera_sel.name if self.camera_sel else None
        return [dict(c.to_dict(), active=(c.name == cur)) for c in self.cameras]

    def _profile_dict(self):
        p = self.cam_profile
        return dict(known=p is not None, calibrated=bool(p and not p.get("skipped")), skipped=bool(p and p.get("skipped")),
                    raw_mirrored=None if not p else p.get("raw_mirrored"), input_flipped=bool(self.flipped), dataset_view=self.calib_cfg.get("dataset_view"),
                    key=self.cam_key)

    def config_payload(self):
        return dict(silhouette=self.checker.silhouette, attempt_seconds=self.cfg.attempt_seconds,
                    countdown_seconds=self.cfg.countdown_seconds, messages=readiness.MESSAGES)

    def worlds_payload(self):
        with self.lock:
            unlocked = set(self.progress.unlocked(self.worlds, self.cfg))
            return [dict(id=w.id, number=i + 1, name_ar=w.name_ar, name_en=w.name_en, unlocked=w.id in unlocked,
                         completion=round(self.progress.world_completion(w), 3),
                         words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=x.challenge, acc=round(x.mean_acc, 3),
                                     best_stars=self.progress.data["best_stars"].get(x.id, 0)) for x in w.words]) for i, w in enumerate(self.worlds)]

    def _result_dict(self, res, top, diagnostics, saved):
        nm = lambda c: dict(id=c, ar=self.names.get(c, (c, c))[0], en=self.names.get(c, (c, c))[1]) if c else None
        practice = self.round.practice
        return dict(success=res.success, stars=res.stars, points=0 if practice else res.points, practice=practice, challenge=res.challenge, target=nm(res.target),
                    predicted=nm(res.predicted), target_prob=round(res.target_prob, 4), target_rank=res.target_rank,
                    nearest_wrong=nm(res.nearest_wrong), nearest_wrong_prob=round(res.nearest_wrong_prob, 4),
                    top3=[dict(**nm(c), prob=round(p, 4)) for c, p in (top or [])[:3]],
                    sign_found=diagnostics["sign_found"], segment_frames=diagnostics["segment_frames"], diagnostics=diagnostics,
                    saved_as=saved, round=self.round.to_dict())

    # ------------------------------------------------------------------ attempt processing (camera thread)
    def _calibrated_level(self, ready_frames):
        frames = ready_frames[-45:]
        default = sl.AutoParams().raise_level
        if len(frames) < 20:
            return default
        cal, level = sl.RestCalibrator(n_frames=len(frames)), None
        cal.start()
        for f in frames:
            drop = sl.motion_signal(f["pose"], f["hands"], f["found"], self.wh)[0] if f["pose_found"] else np.full(2, np.nan)
            level = cal.push(drop) or level
        # the hands were already up during the countdown (level would be nonsense): use the default
        return level if level is not None and 0.4 <= level <= 1.2 else default

    def _cut(self, frames, raise_level):
        """The sign inside the recording: the longest segment of the automatic segmentation, else the whole recording.
        Returns (segment frames, found, start index, end index)."""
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
        if not segs:
            return frames, False, 0, len(frames)
        best = max(segs, key=len)
        i0 = next(i for i, f in enumerate(frames) if f is best[0])
        return best, True, i0, i0 + len(best)

    def _predict(self, raw, word):
        """Top words of the cut sign for the requested word: with the optional automatic orientation (as played / mirrored: the one that gives the
        requested word the higher probability) and duration normalisation (variants.py). Returns (top list, info for the diagnostics panel)."""
        s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"],
                                 timestamps=raw.get("timestamps"))
        v = self.variants
        info = dict(orientation_auto=v.auto_orientation, duration_normalize=v.normalize, orientation="off", p_as_played=None, p_mirrored=None, warped_to=None)
        if s is None:
            return None, info
        P, orients, vi = v.classify(self.model, s, word)
        k = self.classes.index(word)
        pick = v.pick(P, k)
        p = P[pick]
        top_i = np.argsort(-p)[:TOP_K]
        info.update(orientation=("side" if v.auto_orientation and word in v.side else orients[pick]), warped_to=vi["warped_to"], p_as_played=round(float(P[0, k]), 4),
                    p_mirrored=round(float(P[1, k]), 4) if len(orients) > 1 else None)
        return [(self.classes[int(i)], float(p[i])) for i in top_i], info

    def _diagnostics(self, frames, seg, found, i0, i1, raw_seg):
        """Numbers for the diagnostics panel of the page."""
        ts = np.array([f["t"] for f in frames])
        rec_fps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0
        det = dict(left=0.0, right=0.0)
        if raw_seg is not None:
            s = pp.preprocess_arrays(raw_seg["pose"], raw_seg["hands"], raw_seg["hand_found"], raw_seg["frame_wh"], raw_seg["pose_found"],
                                     raw_seg["hand_label"], timestamps=raw_seg.get("timestamps"))
            if s is not None:
                det = dict(left=float(s["found_assigned"][:, 0].mean() * 100), right=float(s["found_assigned"][:, 1].mean() * 100))
        sh = float(np.mean([f.get("sh_ok", False) for f in frames]) * 100) if frames else 0.0
        out = float(np.mean([f.get("hand_out", False) for f in seg]) * 100) if len(seg) else 0.0
        return dict(frames_recorded=len(frames), segment_frames=len(seg), segment_start=i0, segment_end=i1, sign_found=bool(found),
                    fps=round(rec_fps, 1), camera_fps=round(self.info["camera_fps"], 1), hand_detection_left=round(det["left"], 1),
                    hand_detection_right=round(det["right"], 1), shoulders_visible_pct=round(sh, 1), shoulders_stayed_visible=sh >= 95.0,
                    hands_out_pct=round(out, 1), raise_level=None,
                    raw_camera=self._raw_camera_text(), input_flipped=bool(self.flipped),
                    camera_name=self.info.get("camera_name", ""), camera_size=self.info.get("camera", ""))

    def _raw_camera_text(self):
        p = self.cam_profile
        return "unknown" if not p or p.get("raw_mirrored") is None else ("mirrored" if p["raw_mirrored"] else "normal")

    def _save_attempt(self, word, frames, result_dict, diagnostics, att):
        if self.attempts_dir is None or len(frames) < 2:
            return None
        self.attempts_dir.mkdir(parents=True, exist_ok=True)
        f = self.attempts_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{word.id}_{'ok' if result_dict['success'] else 'fail'}.npz"
        raw = sl.stack_frames(frames, self.wh, 30.0)
        np.savez_compressed(f, **raw, target=np.array(word.id), result=np.array(json.dumps(result_dict, ensure_ascii=False)),
                            diagnostics=np.array(json.dumps(diagnostics)), ready_at_start=np.array(json.dumps(att["ready_at_start"])),
                            segment=np.array([diagnostics["segment_start"], diagnostics["segment_end"]]),
                            profile=np.array(json.dumps(self._profile_tag(), ensure_ascii=False)), mode=np.array("practice" if self.round.practice else "play"),
                            settings=np.array(json.dumps(dict(source="game", input_flipped_before_mediapipe=self.flipped, raw_camera=self._raw_camera_text(),
                                                              frame_wh=list(self.wh), format="features_v2 (+timestamps)"))))
        return f.name

    def _finish_attempt(self, att):
        word, frames = att["word"], att["frames"]
        level = self._calibrated_level(att["ready"])
        seg, found, i0, i1 = self._cut(frames, level)
        out_frac = float(np.mean([f.get("hand_out", False) for f in seg])) if seg else 0.0
        if out_frac >= self.cfg.position.get("hand_out_max_fraction", 0.10):
            return self._invalid_attempt(att, frames, seg, found, i0, i1, out_frac, level)
        top, raw_seg, vinfo = None, None, {}
        if len(seg) >= 2:
            raw_seg = sl.stack_frames(seg, self.wh, 30.0)
            top, vinfo = self._predict(raw_seg, word.id)
        res = logic.evaluate(top or [], word.id, self.cfg, word.challenge)
        diag = self._diagnostics(frames, seg, found, i0, i1, raw_seg)
        diag["raise_level"] = round(level, 2)
        diag.update(vinfo if raw_seg is not None else {})
        with self.lock:
            self.round.submit(res)
            if self.round.status != "playing":
                self._close_round()
            rd = self._result_dict(res, top, diag, None)
        rd["saved_as"] = self._save_attempt(word, frames, rd, diag, att)
        self._log_attempt(word, rd)
        with self.lock:
            self.last_result = rd
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    def _invalid_attempt(self, att, frames, seg, found, i0, i1, out_frac, level):
        """A hand left the picture while signing: the attempt is NOT evaluated (no heart is lost, no points) and the player is told."""
        word = att["word"]
        diag = self._diagnostics(frames, seg, found, i0, i1, None)
        diag.update(raise_level=round(level, 2))
        msg = f"يدك طلعت برا الصورة ({out_frac * 100:.0f}% من الإشارة): ما انحسبت المحاولة، ابعدي شوي أو خلّي إيديك ضمن الصورة"
        with self.lock:
            rd = dict(invalid=True, practice=self.round.practice, message=msg, success=False, stars=0, points=0, challenge=word.challenge,
                      target=dict(id=word.id, ar=word.ar, en=word.en), predicted=None, target_prob=0.0, target_rank=0, nearest_wrong=None,
                      nearest_wrong_prob=0.0, top3=[], sign_found=diag["sign_found"], segment_frames=diag["segment_frames"],
                      diagnostics=diag, saved_as=None, round=self.round.to_dict())
        rd["saved_as"] = self._save_attempt(word, frames, rd, diag, att)
        self._log_attempt(word, rd)
        with self.lock:
            self.last_result = rd
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    def _cancel(self, att, why):
        with self.lock:
            self._attempt, self.phase, self.time_left = None, "idle", 0.0
            self.notice = f"انلغت المحاولة: {why}"

    def _advance_attempt(self, att, ts, fr):
        cfg = self.cfg
        if att["stage"] == "countdown":
            att["t0"] = ts if att["t0"] is None else att["t0"]
            att["ready"].append(fr)
            self.time_left = cfg.countdown_seconds - (ts - att["t0"])
            if self.ready.ok:                                           # the position was lost for too long: cancel
                att["bad_since"] = None
            else:
                att["bad_since"] = ts if att["bad_since"] is None else att["bad_since"]
                if ts - att["bad_since"] >= cfg.position.get("cancel_after_seconds", 0.7):
                    return self._cancel(att, self.ready.message)
            if ts - att["t0"] >= cfg.countdown_seconds:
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

    def _framing(self, P, sh_px):
        """(elbows ok, headroom, wrists inside) from the pose landmarks (x, y, z, visibility), see readiness.py."""
        pos, H = self.cfg.position, self.wh[1]
        m = pos.get("frame_margin", 0.02)
        inside = lambda i, vis_min: bool(P[i, 3] >= vis_min and m <= P[i, 0] <= 1 - m and m <= P[i, 1] <= 1 - m)
        elbows = inside(3, pos.get("elbow_vis_min", 0.5)) and inside(4, pos.get("elbow_vis_min", 0.5))
        wv = pos.get("wrist_vis_min", 0.3)
        wrists = all(P[i, 3] >= wv and m <= P[i, 0] <= 1 - m and m <= P[i, 1] <= 1.0 for i in (sl.L_WR, sl.R_WR))    # bottom edge: just inside
        headroom = float(P[0, 1]) - 0.40 * (sh_px / H)             # top of the head (nose - 0.40 shoulder widths) in frame heights
        return elbows, headroom, wrists

    def _update_ready(self, fr, luma=None, flipped=None):
        ok_sh, sh_px = ld.shoulder_info(fr, self.wh)
        W, H = self.wh
        fr["sh_ok"] = ok_sh
        fr["hand_out"] = sl.hands_out_of_frame(fr["pose"], fr["hands"], fr["found"], fr["pose_found"])
        self._out_hist.append(fr["hand_out"])
        self.hand_out_now = sum(self._out_hist) >= 2                    # out in 2 of the last 5 frames: warn now
        if ok_sh:
            P = fr["pose"]
            flip = self.flipped if flipped is None else flipped
            cx_det = float((P[sl.L_SH, 0] + P[sl.R_SH, 0]) / 2)
            raw_x = 1.0 - cx_det if flip else cx_det                    # the detection ran on a flipped copy when flip: back to the raw picture
            mirror = self.preview == "mirror"
            cx_disp = 1.0 - raw_x if mirror else raw_x                  # x as the player sees it
            cy = float((P[sl.L_SH, 1] + P[sl.R_SH, 1]) / 2)
            elbows, headroom, wrists = self._framing(P, sh_px)
            self.ready = self.checker.update(True, sh_px / H, cx_disp, cy, sh_px / W, elbows, headroom, wrists, luma, mirrored_view=mirror)
        else:
            self.ready = self.checker.update(False, luma=luma)

    def _open_camera_profile(self):
        """The saved calibration of this camera, or (new camera) the calibration prompt. Not for a video file."""
        if self.video:
            return
        self.cam_key = gset.camera_key(self.info.get("camera_name"), self.wh)        # the calibration belongs to THIS camera (by name)
        prof = self.settings.camera(self.cam_key)
        with self.lock:
            self.calib_active = False                                              # a switch of camera cancels a running calibration
            self.cam_profile = prof
            self.cal_flip = bool(prof and prof.get("flip_input"))
            self._apply_flip()
            if prof is None and self.calib_cfg.get("auto_prompt", True):
                self.start_calibration()

    def _calibration_step(self, fr, ts):
        with self.lock:
            if not self.calib_active or self.calib is None:
                return
            st = self.calib.update(fr["pose"], fr["pose_found"], self.wh, ts)
            if st.stage == "done":
                self.finish_calibration()

    def _stream(self):
        if self.video:
            cap = cv2.VideoCapture(self.video)
            self.info["camera"] = f"video {Path(self.video).name}"
        else:
            sel = self.choose_camera()
            cap, cam = ld.open_camera(sel.index, self.resolution, backend=sel.backend)
            if cap is not None:
                self.info["camera"] = f"{cam['actual'][0]}x{cam['actual'][1]}"
                self.info["camera_name"] = sel.name
                print(f"camera '{sel.name}' (index {sel.index}, {self.camera_reason}):", ld.describe_camera(cam), flush=True)
        if cap is None or not cap.isOpened():
            raise RuntimeError("cannot open the camera" if not self.video else f"cannot open {self.video}")
        self.wh = (int(cap.get(3)), int(cap.get(4)))
        self._reopen = False
        self._open_camera_profile()
        det, det_flip = ld.Detector(), None
        self.checker.reset()
        tuner = None
        if not self.video and self.qcfg["auto_tune"]:
            tuner = cq.CameraTuner(cap, self.qcfg)
            self.info["tune"] = tuner.apply()
            print("camera tuning:", self.info["tune"], flush=True)
        meter, luma_ema = sl.FpsMeter(30), None
        try:
            for ts, raw in self._frames(cap):
                if not self._wanted() or self._stop or self._reopen:
                    break
                if raw is None:
                    continue
                luma = cq.mean_luma(raw)                              # measured on the camera picture, before any correction
                luma_ema = luma if luma_ema is None else 0.9 * luma_ema + 0.1 * luma
                if tuner is not None:
                    raw = tuner.correct(raw, luma_ema)
                    self.info["gain"] = tuner.gain
                self.info["luma"] = luma_ema
                meter.add(ts)
                self.info["proc_fps"] = meter.fps
                flip_now = False if self.calib_active else self.flipped    # the calibration looks at the RAW picture
                if det_flip is not None and flip_now != det_flip:          # the tracker of the detector must not see a sudden flip
                    det.close()
                    det = ld.Detector()
                    self.checker.reset()
                det_flip = flip_now
                fr = det(cv2.flip(raw, 1) if flip_now else raw, ts * 1000.0)
                fr["t"] = ts
                if self.calib_active:
                    self._calibration_step(fr, ts)
                else:
                    self._update_ready(fr, luma, flip_now)
                h, w = raw.shape[:2]
                pw = self.preview_width                                # resize first, then draw (cheaper, and the lines stay thin)
                img = cv2.resize(raw, (pw, int(h * pw / w)), interpolation=cv2.INTER_AREA) if pw != w else raw.copy()
                ld.draw_skeleton(img, fr, flip_now)
                if self.preview == "mirror":
                    img = cv2.flip(img, 1)                          # mirror view for the player (display only; the model gets the frame as above)
                with self.lock:
                    self._preview = img
                    self.preview_seq += 1
                att = self._attempt
                if att is not None:
                    self._advance_attempt(att, ts, fr)
        finally:
            det.close()
            cap.release()
            with self.lock:
                self._preview = None
                self.preview_seq += 1
            self.ready = readiness.Readiness(False, "no_shoulders", readiness.MESSAGES["no_shoulders"])


# ----------------------------------------------------------------------------- web app
def create_app(engine):
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import FileResponse, Response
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

    @app.get("/api/config")
    def config_():
        return engine.config_payload()

    def _ref(word, mode):
        """(requested mode, flip, store entry) of the reference of a word; the store caches, so the frame requests after /meta are cheap."""
        mode = mode if mode in ("video", "skeleton") else "video"
        flip = getattr(engine, "reference_flip", lambda: True)()           # same picture convention as the preview (Engine.reference_flip)
        return mode, flip, engine.reference.get(word, mode, flip)

    @app.get("/api/reference/{word}")
    def reference(word: str, mode: str = "video"):
        """All the frames in one JSON (base64 JPEG). Several MB: the page does NOT use it (see /meta); kept for scripts and tests."""
        mode, flip, r = _ref(word, mode)
        info = engine.reference.info(word)
        return dict(word=word, mode=r["mode"], fps=r["fps"], fallback=r["fallback"], reason=r["reason"],
                    video_available=info["video_available"], skeleton_available=info["skeleton_available"],
                    frames=[base64.b64encode(f).decode() for f in r["frames"]],
                    zoom_frames=[base64.b64encode(f).decode() for f in r.get("zoom_frames", [])])

    @app.get("/api/reference/{word}/meta")
    def reference_meta(word: str, mode: str = "video"):
        """What the page needs to play the reference: mode, fps, and the URLs of the frames (each one a small JPEG: see /frame). Building the frames
        (face blur) can take a few seconds the first time. Many small responses instead of one of several MB: a big response that is closed right
        after it is sent (Connection: close, HTTP/1.0 clients) is cut short by uvicorn on Windows."""
        mode, flip, r = _ref(word, mode)
        info = engine.reference.info(word)
        base = f"/api/reference/{word}/frame"
        q = f"mode={mode}&flip={int(bool(flip))}"
        return dict(word=word, mode=r["mode"], fps=r["fps"], fallback=r["fallback"], reason=r["reason"], flip=bool(flip),
                    video_available=info["video_available"], skeleton_available=info["skeleton_available"],
                    frames=[f"{base}/{i}?{q}" for i in range(len(r["frames"]))],
                    zoom_frames=[f"{base}/{i}?{q}&zoom=1" for i in range(len(r.get("zoom_frames", [])))])

    @app.get("/api/reference/{word}/frame/{i}")
    def reference_frame(word: str, i: int, mode: str = "video", flip: int = 1, zoom: int = 0):
        from fastapi import HTTPException
        from fastapi.responses import Response
        mode = mode if mode in ("video", "skeleton") else "video"
        r = engine.reference.get(word, mode, bool(flip))
        frames = r.get("zoom_frames", []) if zoom else r["frames"]
        if not 0 <= i < len(frames):
            raise HTTPException(status_code=404, detail="no such frame")
        return Response(content=frames[i], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})

    # ---- player profiles (profiles.py): the page creates / edits / deletes / picks a player and reads his progress
    def _guard(fn, *a):
        from fastapi import HTTPException
        try:
            return fn(*a)
        except prof.ProfileError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except RuntimeError as e:
            raise HTTPException(status_code=409, detail=str(e))

    async def _body(request):
        from fastapi import HTTPException
        try:
            return await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="بيانات غير صالحة")

    @app.get("/api/profiles")
    def profiles_list():
        return engine.profiles_payload() if getattr(engine, "profiles", None) is not None else dict(enabled=False, active_id=None, profiles=[])

    @app.post("/api/profiles")
    async def profiles_create(request: Request):
        return _guard(engine.create_profile, await _body(request))

    @app.put("/api/profiles/{pid}")
    async def profiles_update(pid: str, request: Request):
        return _guard(engine.update_profile, pid, await _body(request))

    @app.delete("/api/profiles/{pid}")
    def profiles_delete(pid: str):
        _guard(engine.delete_profile, pid)
        return dict(ok=True)

    @app.post("/api/profiles/{pid}/select")
    def profiles_select(pid: str):
        _guard(engine.select_profile, pid)
        return dict(ok=True)

    @app.get("/api/profiles/{pid}/stats")
    def profiles_stats(pid: str):
        return _guard(engine.profile_stats, pid)

    @app.get("/api/profiles/{pid}/export.csv")
    def profiles_csv(pid: str):
        text = _guard(engine.profile_csv, pid)
        return Response(content=text.encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="ishartee_{pid}.csv"'})

    @app.post("/api/profiles/{pid}/export")
    def profiles_export(pid: str):
        f = _guard(engine.export_csv_file, pid)
        return dict(path=str(f), rows=max(0, len(f.read_text(encoding="utf-8").splitlines()) - 1))

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        engine.client_connected()
        seen = engine.result_seq

        async def sender():
            nonlocal seen
            last_seq, period = -1, 1.0 / max(float(getattr(engine, "stream_fps", 15)), 1.0)
            while True:
                seq = getattr(engine, "preview_seq", None)
                jpeg = engine.jpeg if seq is None or seq != last_seq else None      # a new picture only when there is one
                last_seq = seq
                await sock.send_json({"type": "tick", "frame": base64.b64encode(jpeg).decode() if jpeg else None,
                                      "state": engine.state_dict()})
                if engine.result_seq != seen:
                    seen = engine.result_seq
                    await sock.send_json({"type": "result", "result": engine.last_result})
                await asyncio.sleep(period)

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
    a.add_argument("--camera", default=None,
                   help="which camera: a number (index) or a name / part of a name, e.g. --camera UGREEN. Default: the camera chosen in the settings, else an "
                        "external camera if one is plugged in, else the first. Wins for this run.")
    a.add_argument("--resolution", default="1280x720", type=lambda v: tuple(int(x) for x in v.lower().split("x")),
                   help="camera resolution to ask for (default 1280x720; if the camera does not give it, the highest 16:9 one it gives)")
    a.add_argument("--preview-width", type=int, default=None, help="width of the picture shown in the game (default from game_config.json, 960)")
    a.add_argument("--jpeg-quality", type=int, default=None, help="JPEG quality of the shown picture, 1-100 (default 90)")
    a.add_argument("--stream-fps", type=float, default=None, help="pictures per second sent to the page (default 30)")
    a.add_argument("--no-auto-tune", action="store_true", help="do not touch the camera settings (autofocus / auto exposure) and do not brighten a dark picture")
    a.add_argument("--video", default=None, help="play a video file instead of the camera (tests)")
    a.add_argument("--dominant-hand", choices=["left", "right"], default=None,
                   help="the player's dominant hand; right = flip the frame before MediaPipe (on top of the automatic camera calibration, which already decides the "
                        "flip for a camera). Default: the hand in the profile of the player (left without a profile). Given here, it wins for this run")
    a.add_argument("--profiles", default=None, help="player profiles file (default game_data/profiles.json)")
    a.add_argument("--no-profiles", action="store_true", help="one anonymous player (--progress), no registration screen (tests)")
    a.add_argument("--preview", choices=["mirror", "normal"], default=None,
                   help="the picture the player sees: mirror (default, like a mirror) or normal (not mirrored). Display only. The button in the page changes it "
                        "and the choice is remembered (game_data/settings.json); this option wins for this run")
    a.add_argument("--progress", default=None, help="progress file, only with --no-profiles (default game_data/progress.json); with profiles every player has his own")
    a.add_argument("--attempts", default=str(DEFAULT_ATTEMPTS), help="folder where every attempt is saved (default game_attempts/)")
    a.add_argument("--port", type=int, default=8765)
    return a


def make_engine(args):
    cam = int(args.camera) if args.camera is not None and str(args.camera).strip().isdigit() else args.camera
    return Engine(args.checkpoint, camera=cam, video=args.video, dominant_hand=args.dominant_hand, progress_path=args.progress,
                  attempts_dir=args.attempts, resolution=args.resolution, preview_width=args.preview_width, jpeg_quality=args.jpeg_quality,
                  stream_fps=args.stream_fps, auto_tune=False if args.no_auto_tune else None, preview=args.preview,
                  profiles=None if args.no_profiles else prof.ProfileStore(args.profiles))


if __name__ == "__main__":
    import uvicorn
    ap = add_engine_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    uvicorn.run(create_app(make_engine(args)), host=args.host, port=args.port, log_level="warning")
