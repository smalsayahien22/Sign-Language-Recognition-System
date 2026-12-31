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
  sentences: {"cmd":"finish_attempt"} ("خلصت": ends the recording of a sentence) | {"cmd":"start_record","sentence":id} (records a sentence for the measurement)
  free translation: {"cmd":"free_start"} | {"cmd":"free_stop"} | {"cmd":"free_undo"} | {"cmd":"free_clear"} | {"cmd":"free_add","word":id} | {"cmd":"free_replace","index":n,"word":id}

Sentences (sentences.py, the "sentences" world of game_config.json): the recording lasts until "finish" or max_record_seconds (15 s); the signs are found while recording
(AutoSegmenter, the player lowers the hands between the words) and ALL of them are kept, the words of the sentence are matched to them in order (sentences.align),
each word is judged by the star rule of the words. The plan B "word_by_word" (config) gives every word a window of its own. The normal worlds still use only the longest sign.
A sign of a word window (sentences, word by word) and of the free translation is trimmed first (sign_logic.core_by_height, config sentences.trim): the hands rising, the wait with
the hands up and the hands going down are cut off. The free translation writes a word at free_min_conf (40%); every session is saved as keypoints (no pictures) with its signs
and guesses in game_attempts/free_translation/<time>_free_<ok|empty|abandoned>.npz.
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
import traceback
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
from game import ordering, profiles as prof, sentences as sent, settings as gset, stats as gstats  # noqa: E402

ROOT = HERE.parent.parent
DEFAULT_CHECKPOINT = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"
DEFAULT_ATTEMPTS = ROOT / "game_attempts"
DEFAULT_LOG = ROOT / "game_data" / "sentence_log.txt"           # one line per sentence attempt and per free translation session (+ the reason / the traceback when it did not end normally)
FREE_MAX_FRAMES = 6000                                              # the keypoints of one free translation session are kept up to about 4-5 minutes (a longer one is cut)
DEFAULT_RECORDINGS = ROOT / "sentence_recordings"           # keypoints of sentences recorded for the measurement (no pictures), see scripts/sentence_eval.py
WEB = HERE / "web"
TOP_K = 10


class Engine:
    preview, cli_flip, cal_flip, cam_key, cam_profile = "mirror", False, False, None, None     # defaults (also for an Engine built without __init__)
    calib, calib_active, calib_show_until, flipped = None, False, 0.0, False
    camera_cli, cameras, camera_sel, camera_reason, camera_missing, _reopen = None, [], None, "", None, False
    calib_cfg = dict(dataset_view="mirrored", hold_seconds=2.0, auto_prompt=True)
    profiles, profile, hand_cli = None, None, None            # the player profiles (profiles.py); None = single player without profiles
    sentence_world, free, free_text, record_dir = None, None, None, None      # the sentences world (sentences.py), the free translation session and its text
    settings, log_path, sentence_mode_override = None, None, None
    fixed_sentences = {}                                                          # {sentence id: the arranged sentence}, from ordering_fixed.json
    auto_speak_now, ai_order_now, orderer = False, False, None          # the optional sentence arrangement (ordering.py); orderer None = no such feature

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, cfg=None, camera=None, video=None, dominant_hand=None,
                 progress_path=None, names_path=None, preview_width=None, attempts_dir=DEFAULT_ATTEMPTS, reference=None,
                 resolution=(1280, 720), jpeg_quality=None, stream_fps=None, auto_tune=None, preview=None, settings_path=None, profiles=None,
                 recordings_dir=None, log_path=None):
        self.cfg = cfg or logic.load_config()
        self.names = ld.load_names(names_path)
        self.worlds = logic.build_worlds(self.cfg, {k: list(v) for k, v in self.names.items()})
        self.sentence_world = sent.build_world(self.cfg, {w.id: w for wd in self.worlds for w in wd.words})
        self.free, self.free_text = None, sent.FreeText(self.cfg.sentences.get("free_min_conf", 0.5))
        self.record_dir = Path(recordings_dir) if recordings_dir else DEFAULT_RECORDINGS
        self.log_path = Path(log_path) if log_path else DEFAULT_LOG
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
        self.fixed_sentences = ordering.load_fixed(HERE / "ordering_fixed.json")
        oc = self.cfg.sentences.get("ordering") or {}
        self.orderer = ordering.Orderer(url=oc.get("url", ordering.DEFAULT_URL), model=oc.get("model", ordering.DEFAULT_MODEL),
                                        timeout=oc.get("timeout_seconds", 8.0), keep_alive=oc.get("keep_alive", "30m"))
        self.orderer.definite = ordering.definite_signs(self.worlds)          # the nouns must have ال in the arranged sentence
        self.preview = preview or self.settings.preview                      # what the player sees: "mirror" | "normal" (display only)
        # the frame is flipped before MediaPipe when exactly one of cli_flip / cal_flip is true. cal_flip = the camera calibration (a normal camera is flipped: the
        # picture of the dataset is a mirror picture, and there its signers' moving hand is on the right half). cli_flip = an EXTRA flip for a LEFT-handed player:
        # --dominant-hand if it was given, else the dominant hand of the profile that plays (right when there is none). A right-handed player needs no extra flip:
        # the calibration alone already puts the right hand on the right half of the picture (measured: docs/evidence/orientation_vs_calibration.md)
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
                elif cmd == "set_sentence_mode":
                    self.set_sentence_mode(msg.get("mode"))
                elif cmd == "set_auto_speak":
                    self.set_auto_speak(msg.get("on"))
                elif cmd == "set_ai_order":
                    self.set_ai_order(msg.get("on"))
                elif cmd == "finish_attempt":
                    self.finish_attempt()
                elif cmd == "start_record":
                    self.start_record(msg.get("sentence"))
                elif cmd == "free_start":
                    self.free_start()
                elif cmd == "free_stop":
                    self.free_stop()
                elif cmd == "free_undo":
                    self.free_text.undo()
                elif cmd == "free_clear":
                    self.free_text.clear()
                elif cmd == "free_add":
                    self.free_text.add(str(msg.get("word")))
                elif cmd == "free_replace":
                    self.free_text.replace(int(msg.get("index", -1)), str(msg.get("word")))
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
        hand = self.hand_cli or (self.profile["dominant_hand"] if self.profile else "right")
        self.cli_flip = hand == "left"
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
        return gstats.compute(self.profiles.read_history(pid), self.worlds, best, pts, sentences=self.sentence_world)

    def profile_csv(self, pid):
        self._need_profiles()
        p = self.profiles.get(pid)
        if p is None:
            raise prof.ProfileError("لاعب غير موجود")
        return gstats.csv_text(p, self.profiles.read_history(pid), self.worlds, sentences=self.sentence_world)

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
        row = dict(
            t=time.strftime("%Y-%m-%d %H:%M:%S"), mode="practice" if practice else "play", world=self.round.world.id, word=word.id,
            success=bool(rd["success"]), stars=int(rd["stars"]), points=0 if practice else int(rd["points"]), target_prob=rd["target_prob"],
            target_rank=rd["target_rank"], predicted=(rd["predicted"] or {}).get("id", ""), valid=not rd.get("invalid"), saved_as=rd["saved_as"])
        if isinstance(self.round, sent.SentenceRound):                 # a sentence: how many of its words were right, how many signs were found
            row.update(kind="sentence", mode="record" if self.round.record else row["mode"])
            d = rd.get("sentence")
            if d:
                row.update(words_total=d["n"], words_correct=d["n_ok"], segments=d["n_segments"], all_ok=bool(d["all_ok"]),
                           per_word=[dict(id=w["id"], ok=bool(w["ok"]), stars=w["stars"], pred=(w["predicted"] or {}).get("id", "")) for w in d["words"]])
        self.profiles.append_history(self.profile["id"], row)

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
        if self.sentence_world is not None and wid == self.sentence_world.id:
            return self.sentence_world
        w = next((w for w in self.worlds if w.id == wid), None)
        if w is None:
            raise ValueError(f"unknown world {wid!r}")
        return w

    def _running(self):
        return self.phase in ("countdown", "recording", "evaluating")

    def _busy(self):
        return self._running() or self.free is not None

    def select_world(self, wid):
        if self._busy():
            raise RuntimeError("an attempt is running")
        self._require_profile()
        w = self._world(wid)
        is_sentences = self.sentence_world is not None and w is self.sentence_world
        if not is_sentences and wid not in self.progress.unlocked(self.worlds, self.cfg):         # the sentences world is always open
            raise ValueError(f"world {wid!r} is locked")
        self._close_round()
        rnd = sent.SentenceRound(w, self.cfg) if is_sentences else logic.Round(w, self.cfg)
        self.round, self._recorded, self.phase, self.last_result, self.notice = rnd, False, "idle", None, None

    def restart(self):
        if self.round is None:
            raise ValueError("no round")
        if self.round.practice:
            if getattr(self.round, "record", False):
                return self.start_record(self.round.practice_word.id)
            return self.start_practice(self.round.practice_word.id)
        self.select_world(self.round.world.id)

    def start_record(self, sid):
        """Record ONE sentence for the measurement (scripts/sentence_eval.py): the same camera, position box, countdown and judging as the sentences world, but no
        hearts, no points, no stars; the keypoints of every recording (no pictures) are saved into sentence_recordings/ with the right sentence."""
        if self._busy():
            raise RuntimeError("an attempt is running")
        self._require_profile()
        sw = self.sentence_world
        item = sw.by_id(sid) if sw is not None else None
        if item is None:
            raise ValueError(f"unknown sentence {sid!r}")
        self._close_round()
        self.round, self._recorded, self.phase, self.last_result, self.notice = sent.SentenceRound(sw, self.cfg, practice_word=item, record=True), False, "idle", None, None

    def start_practice(self, wid):
        """Free practice of one word (the learning page): the same camera, position box, countdown and judging, but no hearts, no points, no stars,
        no unlocking. Any word can be practised, also one of a locked world."""
        if self._busy():
            raise RuntimeError("an attempt is running")
        self._require_profile()
        found = next(((w, wd) for wd in self.worlds for w in wd.words if w.id == wid), None)
        if found is None:
            raise ValueError(f"unknown word {wid!r}")
        self._close_round()
        self.round, self._recorded, self.phase, self.last_result, self.notice = logic.Round(found[1], self.cfg, practice_word=found[0]), False, "idle", None, None

    def abandon(self):
        att = self._attempt
        if att is not None and att.get("kind") == "sentence":
            self._sentence_event(att, "abandoned", "the player left the screen during the attempt")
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
                             ready_at_start=self.ready.to_dict(), kind="word")
        if isinstance(self.round, sent.SentenceRound):
            self._attempt.update(self._sentence_attempt_fields(self.round.current_word))
        self.phase = "countdown"
        self.time_left = self.cfg.countdown_seconds
        if self.cfg.countdown_seconds <= 0:
            self._begin_recording(self._attempt, 0.0)
            self.phase, self.time_left = "recording", self._attempt_seconds()

    def finish_attempt(self):
        """The player says 'خلصت': the recording of a sentence ends (after min_record_seconds at the earliest)."""
        att = self._attempt
        if att is None or att.get("kind") != "sentence" or att["stage"] != "recording":
            raise RuntimeError("no sentence is being recorded")
        att["finish"] = True

    def _sentence_mode(self):
        """How a sentence is recorded: 'word_by_word' (a window of its own for every word: the default) or 'continuous' (one recording, the signs are cut out of it).
        The choice of the player (settings, game_data/settings.json) wins over game_config.json."""
        m = self.sentence_mode_override or (self.settings.sentence_mode if self.settings is not None else None)
        return m or self.cfg.sentences.get("mode", "word_by_word")

    def set_sentence_mode(self, mode):
        if mode not in gset.SENTENCE_MODES:
            raise ValueError(f"sentence mode must be one of {gset.SENTENCE_MODES}")
        if self._busy():
            raise RuntimeError("an attempt is running")
        self.sentence_mode_override = mode
        if self.settings is not None:
            self.settings.set_sentence_mode(mode)

    def set_auto_speak(self, on):
        """The setting "speak the word when it appears" (off by default). Allowed at any time: it only changes what the page does."""
        if not isinstance(on, bool):
            raise ValueError("auto_speak must be true or false")
        self.auto_speak_now = on
        if self.settings is not None:
            self.settings.set_auto_speak(on)

    def set_ai_order(self, on):
        """The setting "ترتيب الجملة بالذكاء الاصطناعي" (off by default, saved). Switching it on loads the model in the background."""
        if not isinstance(on, bool):
            raise ValueError("ai_order must be true or false")
        self.ai_order_now = on
        if self.settings is not None:
            self.settings.set_ai_order(on)
        if on and self.orderer is not None:
            self.orderer.refresh_available(force=True)
            self.orderer.warmup()

    def _ai_enabled(self):
        return self.orderer is not None and (self.ai_order_now if self.settings is None else self.settings.ai_order)

    def _ai_state(self):
        o = self.orderer
        if o is None:
            return dict(enabled=False, available=False, model="")
        o.refresh_available()                                               # in the background, at most every few seconds
        return dict(enabled=self._ai_enabled(), available=o.available, model=o.model)

    def _order_view(self, words, allowed):
        """What the page shows for the arrangement of these Arabic words: None (feature off / nothing to arrange) or
        dict(status: pending | ok | single | fallback | unavailable, signs, text). A request is made only when `allowed` (never while the player records)."""
        if not self._ai_enabled() or not words:
            return None
        o = self.orderer
        signs = " + ".join(words)
        r = o.peek(words)
        if r is not None:
            return dict(status=r.status, signs=signs, text=r.text, ms=r.ms)
        if o.available is False:
            if allowed:
                o.refresh_available()
            return dict(status="unavailable", signs=signs, text="")
        if allowed:
            o.request(words)
        return dict(status="pending", signs=signs, text="")

    def _sentence_ordered(self):
        """The arranged sentence of the sentence the player just tried: shown and spoken after the result (the evaluation never depends on it).
        The 15 sentences are known, so their arrangement is written once in ordering_fixed.json (reviewed by a person) and read from there: no language model is asked,
        it is instant and always right. It does not depend on the setting of the AI arrangement (that one is for the free translation only)."""
        rd = self.last_result
        if self.phase != "result" or not rd or rd.get("invalid") or not rd.get("sentence") or not rd.get("target"):
            return None
        item = next((x for x in self.sentence_world.words if x.id == rd["target"].get("id")), None) if self.sentence_world is not None else None
        text = self.fixed_sentences.get(item.id) if item is not None else None
        if not text:
            return None
        return dict(id=item.id, status="ok", signs=" + ".join(p["ar"] for p in item.parts), text=text, source="file")

    def _auto_speak(self):
        return self.auto_speak_now if self.settings is None else self.settings.auto_speak

    def _sentence_fix(self):
        """The prepared fix of the continuous cutting (personal resting level, times in seconds, higher motion limit and maximum): None unless it is switched on in the config."""
        f = self.cfg.sentences.get("continuous_fix") or {}
        return f if f.get("enabled") else None

    def _sentence_attempt_fields(self, item):
        return dict(kind="sentence", mode=self._sentence_mode(), n_expected=len(item.word_ids), finish=False, windows=[], win_frames=[], win_t0=None, wi=0, gap_until=None,
                    n_found=0, seg=None, prev=None, prev_t=None, level=None, params=None, last_ts=None)

    def _attempt_seconds(self):
        """Length of the recording shown on the page: the attempt of a word, the maximum of a sentence, or the window of one word of a sentence (plan B)."""
        sc = self.cfg.sentences
        if isinstance(self.round, sent.SentenceRound):
            return float(sc.get("word_window_seconds", 5)) if self._sentence_mode() == "word_by_word" else float(sc.get("max_record_seconds", 15))
        return self.cfg.attempt_seconds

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
            return dict(phase=self.phase, time_left=round(max(self.time_left, 0.0), 2), attempt_seconds=self._attempt_seconds(),
                        countdown_seconds=self.cfg.countdown_seconds, ready=self.ready.to_dict(), notice=self.notice,
                        round=r.to_dict() if r else None, total_points=self.progress.data["total_points"],
                        camera_fps=round(self.info["camera_fps"], 1), camera=self.info["camera"], proc_fps=round(self.info["proc_fps"], 1),
                        luma=round(self.info["luma"], 1), gain=round(self.info["gain"], 2), tune=self.info["tune"],
                        hand_out=bool(self.hand_out_now and self.phase == "recording"), error=self.error,
                        preview=self.preview, ref_flip=self.reference_flip(), calibration=self._calibration_dict(), camera_profile=self._profile_dict(),
                        camera_name=self.info.get("camera_name", ""), camera_list=self._camera_list(), camera_reason=self.camera_reason, camera_missing=self.camera_missing,
                        profile=self._profile_tag(public=True), profiles_enabled=self.profiles is not None,
                        sentence_live=self._sentence_live(), free=self._free_dict(), sentence_mode=self._sentence_mode(), auto_speak=self._auto_speak(),
                        ai_order=self._ai_state(), sentence_ordered=self._sentence_ordered())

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
            out = [dict(id=w.id, number=i + 1, name_ar=w.name_ar, name_en=w.name_en, unlocked=w.id in unlocked,
                        completion=round(self.progress.world_completion(w), 3),
                        words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=x.challenge, acc=round(x.mean_acc, 3),
                                    best_stars=self.progress.data["best_stars"].get(x.id, 0)) for x in w.words]) for i, w in enumerate(self.worlds)]
            sw = self.sentence_world
            if sw is not None:                                                   # the sentences world: always open, its "words" are the sentences
                out.append(dict(id=sw.id, number=len(out) + 1, kind="sentences", name_ar=sw.name_ar, name_en=sw.name_en, unlocked=True,
                                completion=round(self.progress.world_completion(sw), 3), mode=self._sentence_mode(),
                                words=[dict(id=x.id, ar=x.ar, en=x.en, challenge=False, acc=round(x.mean_acc, 3), parts=[dict(p) for p in x.parts],
                                            best_stars=self.progress.data["best_stars"].get(x.id, 0)) for x in sw.words]))
            return out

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

    def _signal(self, f, prev, prev_t):
        """(drop, state, speed) of one frame for the automatic segmentation (sign_logic.motion_signal)."""
        if f["pose_found"]:
            return sl.motion_signal(f["pose"], f["hands"], f["found"], self.wh, prev, None if prev_t is None else f["t"] - prev_t)
        return np.full(2, np.nan, np.float32), prev, 0.0

    def _segments_all(self, frames, raise_level, params=None):
        """ALL the signs of a recording, in order: [(index of the first frame, frames of the sign), ...]. A sentence uses all of them. `params`: the AutoParams of the
        prepared fix of the continuous cutting (times in seconds); None = the usual ones with this raise level."""
        seg_obj, prev, prev_t, segs = sl.AutoSegmenter(params or sl.AutoParams(raise_level=raise_level)), None, None, []
        for f in frames:
            drop, prev, speed = self._signal(f, prev, prev_t)
            prev_t = f["t"]
            s = seg_obj.push(f, drop, speed)
            if s:
                segs.append(s)
        tail = seg_obj.flush()
        if tail:
            segs.append(tail)
        return [(next(i for i, f in enumerate(frames) if f is seg[0]), seg) for seg in segs]

    def _trim_sign(self, seg):
        """Cut the idle parts off a sign of a word window (sentences, word by word) or of the free translation: the hands rising from rest, the wait with the hands up and the
        hands going down (sign_logic.core_by_height). The sign is kept as it is when the trim is switched off (sentences.trim.enabled) or would leave too little."""
        tc = self.cfg.sentences.get("trim") or {}
        if not tc.get("enabled", False) or len(seg) < 2:
            return seg
        prev, prev_t, h = None, None, []
        for f in seg:
            drop, prev, _ = self._signal(f, prev, prev_t)
            prev_t = f["t"]
            drop = np.asarray(drop, np.float32)
            h.append(float(np.nanmin(drop)) if np.isfinite(drop).any() else np.nan)
        ab = sl.core_by_height(h, float(tc.get("offset", 0.15)), int(tc.get("min_frames", 8)))
        return seg if ab is None else seg[ab[0]:ab[1]]

    def _cut(self, frames, raise_level):
        """The sign inside the recording of a word: the longest segment of the automatic segmentation, else the whole recording.
        Returns (segment frames, found, start index, end index)."""
        segs = self._segments_all(frames, raise_level)
        if not segs:
            return frames, False, 0, len(frames)
        i0, best = max(segs, key=lambda x: len(x[1]))
        return best, True, i0, i0 + len(best)

    def _probs(self, raw, word):
        """Probabilities (all classes) of the cut sign for the requested word: with the optional automatic orientation (as played / mirrored: the one that gives
        the requested word the higher probability) and duration normalisation (variants.py). Returns (probabilities or None, info for the diagnostics panel)."""
        s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"],
                                 timestamps=raw.get("timestamps"))
        v = self.variants
        info = dict(orientation_auto=v.auto_orientation, duration_normalize=v.normalize, orientation="off", p_as_played=None, p_mirrored=None, warped_to=None)
        if s is None:
            return None, info
        P, orients, vi = v.classify(self.model, s, word)
        k = self.classes.index(word)
        pick = v.pick(P, k)
        info.update(orientation=("side" if v.auto_orientation and word in v.side else orients[pick]), warped_to=vi["warped_to"], p_as_played=round(float(P[0, k]), 4),
                    p_mirrored=round(float(P[1, k]), 4) if len(orients) > 1 else None)
        return P[pick], info

    def _top(self, p, k=TOP_K):
        return [(self.classes[int(i)], float(p[i])) for i in np.argsort(-p)[:k]]

    def _predict(self, raw, word):
        """Top words of the cut sign for the requested word (see _probs). Returns (top list, info for the diagnostics panel)."""
        p, info = self._probs(raw, word)
        return (None if p is None else self._top(p)), info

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

    def _save_attempt(self, word, frames, result_dict, diagnostics, att, directory=None, extra=None):
        """The keypoints of the attempt (no pictures). A recording for the measurement goes to `directory` (sentence_recordings/) with the right sentence in `extra`."""
        directory = Path(directory) if directory is not None else self.attempts_dir
        if directory is None or len(frames) < 2:
            return None
        directory.mkdir(parents=True, exist_ok=True)
        record = bool(extra) and getattr(self.round, "record", False)
        f = directory / f"{time.strftime('%Y%m%d_%H%M%S')}_{word.id}_{'rec' if record else 'ok' if result_dict['success'] else 'fail'}.npz"
        raw = sl.stack_frames(frames, self.wh, 30.0)
        np.savez_compressed(f, **raw, **(extra or {}), target=np.array(word.id), result=np.array(json.dumps(result_dict, ensure_ascii=False)),
                            diagnostics=np.array(json.dumps(diagnostics)), ready_at_start=np.array(json.dumps(att["ready_at_start"])),
                            segment=np.array([diagnostics["segment_start"], diagnostics["segment_end"]]),
                            profile=np.array(json.dumps(self._profile_tag(), ensure_ascii=False)),
                            mode=np.array("record" if record else "practice" if self.round.practice else "play"),
                            settings=np.array(json.dumps(dict(source="game", input_flipped_before_mediapipe=self.flipped, raw_camera=self._raw_camera_text(),
                                                              frame_wh=list(self.wh), format="features_v2 (+timestamps)"))))
        return f.name

    def _finish_attempt(self, att):
        if att.get("kind") == "sentence":
            return self._finish_sentence(att)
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
        if att.get("kind") == "sentence":
            self._log_line(att, "INVALID", f"a hand left the picture ({out_frac * 100:.0f}% of the signs) | frames={len(frames)} | saved={rd['saved_as']}")
        with self.lock:
            self.last_result = rd
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    def _cancel(self, att, why):
        if att.get("kind") == "sentence":
            self._sentence_event(att, "cancelled", why)
        with self.lock:
            self._attempt, self.phase, self.time_left = None, "idle", 0.0
            self.notice = f"انلغت المحاولة: {why}"

    def _begin_recording(self, att, ts):
        """The countdown is over. A sentence calibrates the 'raised hand' level from the frames of the countdown and starts the live search of the signs."""
        att["stage"], att["t1"] = "recording", ts
        if att.get("kind") == "sentence":
            fix = self._sentence_fix() if att["mode"] != "word_by_word" else None
            if fix:                                                     # personal resting level and times in seconds (not switched on by default)
                drops = [self._signal(f, None, None)[0] for f in att["ready"][-45:]]
                att["level"] = sl.personal_raise_level(drops, fix.get("rest_scale", 0.7), fix.get("level_min", 0.3), fix.get("level_max", 0.9))
                att["params"] = sl.params_in_seconds(self._fps_of(att["ready"]), att["level"], fix.get("move_thr", 0.015), fix.get("start_seconds", 0.1), fix.get("end_seconds", 0.3),
                                                     fix.get("still_seconds", 0.9), fix.get("min_seconds", 0.3), fix.get("pre_roll_seconds", 0.15), fix.get("max_seconds_per_sign", 8.0))
            else:
                att["level"], att["params"] = self._calibrated_level(att["ready"]), None
            att["seg"] = sl.AutoSegmenter(att["params"] or sl.AutoParams(raise_level=att["level"]))

    @staticmethod
    def _fps_of(frames):
        ts = [f["t"] for f in frames if "t" in f]
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 30.0

    def _advance_attempt(self, att, ts, fr):
        if att.get("kind") != "sentence":
            return self._advance_attempt_inner(att, ts, fr)
        try:                                                            # a sentence attempt never ends silently: an error is saved, logged and shown
            self._advance_attempt_inner(att, ts, fr)
        except Exception as e:                                          # noqa: BLE001
            try:
                self._sentence_error(att, e)
            except Exception:                                           # noqa: BLE001
                traceback.print_exc()
                with self.lock:
                    self._attempt, self.phase, self.time_left = None, "idle", 0.0

    def _advance_attempt_inner(self, att, ts, fr):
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
                self._begin_recording(att, ts)
                with self.lock:
                    self.phase, self.time_left = "recording", self._attempt_seconds()
        elif att.get("kind") == "sentence":
            self._advance_sentence(att, ts, fr)
        else:
            att["t1"] = ts if att["t1"] is None else att["t1"]
            att["frames"].append(fr)
            self.time_left = cfg.attempt_seconds - (ts - att["t1"])
            if ts - att["t1"] >= cfg.attempt_seconds:
                with self.lock:
                    self.phase = "evaluating"
                self._finish_attempt(att)

    # ------------------------------------------------------------------ sentences
    def _feed_signs(self, att, fr):
        """Live search of the signs while a sentence is recorded (only to tell the player 'word 2 of 3'; the final signs come from _segments_all)."""
        drop, att["prev"], speed = self._signal(fr, att["prev"], att["prev_t"])
        att["prev_t"] = fr["t"]
        if att["seg"].push(fr, drop, speed):
            att["n_found"] += 1

    def _advance_sentence(self, att, ts, fr):
        sc = self.cfg.sentences
        att["last_ts"] = ts
        att["t1"] = ts if att["t1"] is None else att["t1"]
        att["frames"].append(fr)
        min_s = float(sc.get("min_record_seconds", 1.5))
        if att["mode"] != "word_by_word":                              # one recording for the whole sentence, ended by 'خلصت' or by the maximum
            self._feed_signs(att, fr)
            elapsed = ts - att["t1"]
            limit = float(sc.get("max_record_seconds", 15))
            self.time_left = limit - elapsed
            if elapsed >= limit or (att["finish"] and elapsed >= min_s):
                with self.lock:
                    self.phase = "evaluating"
                self._finish_attempt(att)
            return
        # plan B: a window of its own for every word
        win, gap = float(sc.get("word_window_seconds", 5)), float(sc.get("word_gap_seconds", 1.5))
        if att["gap_until"] is not None:
            if ts < att["gap_until"]:
                self.time_left = win
                return
            att["gap_until"], att["win_t0"], att["finish"] = None, None, False
        att["win_t0"] = ts if att["win_t0"] is None else att["win_t0"]
        att["win_frames"].append(fr)
        elapsed = ts - att["win_t0"]
        self.time_left = win - elapsed
        if elapsed >= win or (att["finish"] and elapsed >= min_s):
            att["windows"].append(att["win_frames"])
            att["win_frames"], att["finish"], att["wi"] = [], False, att["wi"] + 1
            if att["wi"] >= att["n_expected"]:
                with self.lock:
                    self.phase = "evaluating"
                self._finish_attempt(att)
            else:
                att["gap_until"] = ts + gap

    def _sentence_live(self):
        """What the page shows while a sentence is recorded: how many signs were found, which word is next, whether a sign is going on now."""
        att = self._attempt
        if att is None or att.get("kind") != "sentence":
            return None
        n = att["n_expected"]
        if att["mode"] == "word_by_word":
            gap_left = max(0.0, att["gap_until"] - att["last_ts"]) if att["gap_until"] is not None and att["last_ts"] is not None else 0.0
            return dict(mode=att["mode"], n=n, found=att["wi"], current=min(att["wi"] + 1, n), recording=att["stage"] == "recording" and att["gap_until"] is None,
                        gap=att["gap_until"] is not None, gap_left=round(gap_left, 2), stage=att["stage"], can_finish=att["stage"] == "recording" and att["gap_until"] is None)
        seg = att.get("seg")
        found, going = att["n_found"], bool(seg is not None and seg.recording)
        return dict(mode=att["mode"], n=n, found=found, current=min(found + 1, n), recording=going, gap=False, stage=att["stage"], can_finish=att["stage"] == "recording")

    def _nm(self, c):
        return dict(id=c, ar=self.names.get(c, (c, c))[0], en=self.names.get(c, (c, c))[1]) if c else None

    def _finish_sentence(self, att):
        """Judge a sentence: the words are matched, in order, to the signs found; every word is judged by the star rule of the words (logic.evaluate)."""
        item, frames, cfg, sc = att["word"], att["frames"], self.cfg, self.cfg.sentences
        level, ids, n = att["level"], list(item.word_ids), len(item.word_ids)
        if att["mode"] != "word_by_word":
            segs = self._segments_all(frames, level, att.get("params"))
        else:
            segs, whole = [], []
            for w in att["windows"]:
                seg, found, i0, i1 = self._cut(w, level) if len(w) >= 2 else (w, False, 0, len(w))
                a0 = next((i for i, f in enumerate(frames) if seg and f is seg[0]), 0)
                whole.append([a0, a0 + len(seg)])                       # the sign before the idle parts are cut off (the measurement replays both)
                if found:
                    seg = self._trim_sign(seg)
                segs.append((next((i for i, f in enumerate(frames) if seg and f is seg[0]), 0), seg))
            att["signs_untrimmed"] = whole
        seg_all = [f for _, sg in segs for f in sg]
        i0 = segs[0][0] if segs else 0
        i1 = segs[-1][0] + len(segs[-1][1]) if segs else len(frames)
        out_frac = float(np.mean([f.get("hand_out", False) for f in seg_all])) if seg_all else 0.0
        if out_frac >= cfg.position.get("hand_out_max_fraction", 0.10):
            return self._invalid_attempt(att, frames, seg_all, bool(segs), i0, i1, out_frac, level)
        raws = [sl.stack_frames(sg, self.wh, 30.0) if len(sg) >= 2 else None for _, sg in segs]
        m = len(raws)
        probs = {}                                                          # (word i, sign j) -> (probabilities, info): each word has its own orientation choice
        for i, wid in enumerate(ids):
            for j, raw in enumerate(raws):
                if raw is not None and (att["mode"] != "word_by_word" or i == j):
                    probs[i, j] = self._probs(raw, wid)
        P = [[(float(probs[i, j][0][self.classes.index(wid)]) if (i, j) in probs and probs[i, j][0] is not None else 0.0) for j in range(m)] for i, wid in enumerate(ids)]
        pairs = list(range(n)) if att["mode"] == "word_by_word" else sent.align(P)
        results, words_out = [], []
        for i, wid in enumerate(ids):
            part, j = item.parts[i], pairs[i] if pairs[i] is not None and pairs[i] < m else None
            p = probs[i, j][0] if j is not None and (i, j) in probs else None
            if p is None:
                res, top = sent.failed_result(wid, part["challenge"]), []
            else:
                top = self._top(p)
                res = logic.evaluate(top, wid, cfg, part["challenge"])
            results.append(res)
            words_out.append(dict(id=wid, ar=part["ar"], en=part["en"], ok=res.success, stars=res.stars, points=res.points, prob=round(res.target_prob, 4),
                                  rank=res.target_rank, predicted=self._nm(res.predicted), found=p is not None,
                                  segment=None if j is None else [segs[j][0], segs[j][0] + len(segs[j][1])],
                                  top3=[dict(**self._nm(c), prob=round(q, 4)) for c, q in top[:3]]))
        sres, det = sent.score_sentence(item.id, results, sc)
        diag = self._diagnostics(frames, seg_all, bool(segs), i0, i1, None)
        diag.update(raise_level=round(level, 2), signs_found=m, words_expected=n, sentence_mode=att["mode"], segmentation="personal" if att.get("params") else "standard")
        practice, record = self.round.practice, getattr(self.round, "record", False)
        detail = dict(det, words=words_out, n_segments=m, mode=att["mode"], signs=[[a, a + len(sg)] for a, sg in segs])
        with self.lock:
            self.round.submit(sres)
            self.round.detail = detail
            if self.round.status != "playing":
                self._close_round()
            rd = dict(success=sres.success, stars=sres.stars, points=0 if practice else sres.points, practice=practice, record=record, challenge=False,
                      target=dict(id=item.id, ar=item.ar, en=item.en), predicted=None, target_prob=round(sres.target_prob, 4), target_rank=0,
                      nearest_wrong=None, nearest_wrong_prob=0.0, top3=[], sign_found=bool(segs), segment_frames=len(seg_all), diagnostics=diag, saved_as=None,
                      round=self.round.to_dict(), sentence=detail)
        rd["saved_as"] = self._save_attempt(item, frames, rd, diag, att, directory=self.record_dir if record else None,
                                            extra=dict(expected=np.array(json.dumps(ids)), expected_text=np.array(item.ar), signs=np.array(detail["signs"], np.int32).reshape(-1, 2), signs_untrimmed=np.array(att.get("signs_untrimmed") or detail["signs"], np.int32).reshape(-1, 2),
                                                       sentence_mode=np.array(att["mode"]), raise_level=np.float32(level)))
        self._log_attempt(item, rd)
        self._log_line(att, "OK" if sres.success else "WRONG", f"words {det['n_ok']}/{det['n']} signs_found={m} level={level:.2f} saved={rd['saved_as']}")
        with self.lock:
            self.last_result = rd
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    # ------------------------------------------------------------------ the record of a sentence attempt that did not end normally
    def _camera_text(self):
        cp = self.cam_profile
        cal = "none" if cp is None else "skipped" if cp.get("skipped") else "done"
        return f"{self.info.get('camera_name') or '?'} {self.info.get('camera') or ''} flip_before_mediapipe={self.flipped} calibration={cal}".strip()

    def _write_log(self, text):
        if self.log_path is None:
            return
        try:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(text.rstrip("\n") + "\n")
        except OSError:
            pass                                                        # the log must never break the game

    def _log_line(self, att, status, extra=""):
        item = att["word"]
        self._write_log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | {status:9s} | {item.id} {item.ar} | mode={att.get('mode')} | camera={self._camera_text()} | {extra}")

    def _sentence_event(self, att, status, reason, exc=None):
        """An attempt of a sentence that ends WITHOUT a judgement (cancelled, left, error): the keypoints recorded so far and the reason are saved next to the other
        attempts, the reason goes into the log (game_data/sentence_log.txt, with the traceback of an error) and into the history of the player. Returns the file name."""
        item = att["word"]
        frames = list(att.get("ready", [])) + list(att.get("frames", []))
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)) if exc is not None else ""
        record = bool(getattr(self.round, "record", False))
        directory = self.record_dir if record else self.attempts_dir
        saved = None
        if directory is not None:
            try:
                Path(directory).mkdir(parents=True, exist_ok=True)
                f = Path(directory) / f"{time.strftime('%Y%m%d_%H%M%S')}_{item.id}_{status}.npz"
                meta = dict(target=np.array(item.id), expected=np.array(json.dumps(list(item.word_ids))), expected_text=np.array(item.ar), status=np.array(status),
                            reason=np.array(str(reason)), traceback=np.array(tb), sentence_mode=np.array(att.get("mode", "")), mode=np.array("record" if record else "play"),
                            camera=np.array(self._camera_text()), n_ready=np.array(len(att.get("ready", []))),
                            profile=np.array(json.dumps(self._profile_tag(), ensure_ascii=False)))
                raw = {}
                if len(frames) >= 2:
                    try:
                        raw = sl.stack_frames(frames, self.wh, 30.0)
                    except Exception:                                   # noqa: BLE001  (the reason is more important than the frames)
                        raw = {}
                np.savez_compressed(f, **raw, **meta)
                saved = f.name
            except OSError:
                saved = None
        self._log_line(att, status.upper(), f"reason={reason} | frames={len(frames)} | saved={saved}")
        if tb:
            self._write_log("    " + tb.rstrip().replace("\n", "\n    "))
        if self.profiles is not None and self.profile is not None and self.round is not None:
            self.profiles.append_history(self.profile["id"], dict(
                t=time.strftime("%Y-%m-%d %H:%M:%S"), mode="record" if record else "practice" if self.round.practice else "play", world=self.round.world.id, word=item.id,
                success=False, stars=0, points=0, target_prob=0.0, target_rank=0, predicted="", valid=False, saved_as=saved, kind="sentence", status=status, reason=str(reason)))
        return saved

    def _sentence_error(self, att, exc):
        """An error while a sentence attempt runs or is judged: saved + logged with the traceback, and the page is told (no heart is lost)."""
        reason = f"{type(exc).__name__}: {exc}"
        saved = self._sentence_event(att, "error", reason, exc)
        item = att["word"]
        frames = list(att.get("frames", []))
        try:
            diag = self._diagnostics(frames, [], False, 0, len(frames), None)
        except Exception:                                               # noqa: BLE001
            diag = dict(frames_recorded=len(frames), segment_frames=0, sign_found=False)
        msg = "صار خطأ بتقييم الجملة: ما انخسر قلب. انحفظ التسجيل والسبب بملف السجل (game_data/sentence_log.txt). حاول مرة ثانية."
        with self.lock:
            rd = dict(invalid=True, error=reason, practice=bool(self.round and self.round.practice), message=msg, success=False, stars=0, points=0, challenge=False,
                      target=dict(id=item.id, ar=item.ar, en=item.en), predicted=None, target_prob=0.0, target_rank=0, nearest_wrong=None, nearest_wrong_prob=0.0, top3=[],
                      sign_found=False, segment_frames=0, diagnostics=diag, saved_as=saved, round=self.round.to_dict() if self.round else None)
            self.last_result = rd
            self.result_seq += 1
            self._attempt, self.phase, self.time_left = None, "result", 0.0

    # ------------------------------------------------------------------ free translation
    def _free_active(self):
        return self.free is not None

    def free_start(self):
        """'ابدأ': the position box must be green; 3 seconds with relaxed hands (calibrates the raised-hand level), then the signs are found continuously."""
        if self.calib_active:
            raise RuntimeError("المعايرة شغّالة: ارفع إيدك اليمين فوق راسك أو اضغط تخطّي")
        if self._running() or self.free is not None:
            raise RuntimeError("an attempt is already running")
        if self.round is not None:
            raise RuntimeError("اخرج من اللعبة أول")
        if not self.ready.ok:
            raise ValueError(f"الوضعية مش جاهزة: {self.ready.message}")
        self.notice = None
        self.free = dict(stage="countdown", t0=None, time_left=self.cfg.countdown_seconds, ready=[], bad_since=None, seg=None, prev=None, prev_t=None, level=None,
                         frames=[], signs=[], truncated=False, started=time.strftime("%Y%m%d_%H%M%S"), ready_at_start=self.ready.to_dict())

    def free_stop(self):
        fs = self.free
        if fs is None:
            return
        tail = fs["seg"].flush() if fs.get("seg") is not None else None
        self.free = None
        if tail:
            self._free_sign(tail, fs)                                   # the last sign is recorded into the session that just ended
        if fs.get("frames"):
            self._save_free(fs, "ok" if fs["signs"] else "empty")

    def _free_dict(self):
        fs, ft = self.free, self.free_text
        if ft is None:
            return None
        seg = fs.get("seg") if fs else None
        d = ft.to_dict(self.names)
        return dict(d, active=fs is not None, stage=fs["stage"] if fs else "off", time_left=round(max(fs["time_left"], 0.0), 2) if fs else 0.0,
                    recording=bool(seg is not None and seg.recording),
                    ordered=self._order_view([w["ar"] for w in d["words"]], fs is None))      # asked only when the free translation is stopped (never while it listens)

    def _advance_free(self, ts, fr):
        fs, cfg = self.free, self.cfg
        if fs["stage"] == "countdown":
            fs["t0"] = ts if fs["t0"] is None else fs["t0"]
            fs["ready"].append(fr)
            fs["time_left"] = cfg.countdown_seconds - (ts - fs["t0"])
            if self.ready.ok:
                fs["bad_since"] = None
            else:
                fs["bad_since"] = ts if fs["bad_since"] is None else fs["bad_since"]
                if ts - fs["bad_since"] >= cfg.position.get("cancel_after_seconds", 0.7):
                    with self.lock:
                        self.free, self.notice = None, f"انلغى البدء: {self.ready.message}"
                    return
            if ts - fs["t0"] >= cfg.countdown_seconds:
                fs["level"] = self._calibrated_level(fs["ready"])
                fs["seg"], fs["stage"] = sl.AutoSegmenter(sl.AutoParams(raise_level=fs["level"])), "running"
            return
        if len(fs["frames"]) < FREE_MAX_FRAMES:
            fs["frames"].append(fr)                                    # the keypoints of the session are saved when it ends (no pictures)
        else:
            fs["truncated"] = True
        drop, fs["prev"], speed = self._signal(fr, fs["prev"], fs["prev_t"])
        fs["prev_t"] = fr["t"]
        seg = fs["seg"].push(fr, drop, speed)
        if seg:
            self._free_sign(seg)

    def _free_sign(self, seg, fs=None):
        """A sign was found in the free translation: classified as played and mirrored, the clearer orientation is used, the word is added when sure enough."""
        fs = fs if fs is not None else self.free
        whole = seg
        seg = self._trim_sign(seg)                                     # the idle parts (hands rising / waiting / going down) are cut off
        raw = sl.stack_frames(seg, self.wh, 30.0)
        s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"], timestamps=raw.get("timestamps"))
        if s is None:
            if fs is not None:
                fs["signs"].append(dict(span=self._span_in(fs, seg), whole=self._span_in(fs, whole), outcome="unreadable", top3=[], orientation="asis"))
            return
        # as played AND mirrored, the clearer one (the same idea as the levels, which pick by the requested word; here no word is requested: sentences / variants.pick_free)
        v = self.variants
        P = variants.probs_of(self.model, [s, pp.mirror_sample(s)] if v.auto_orientation else [s])
        pick = v.pick_free(P, self.classes)
        top = self._top(P[pick], 3)
        with self.lock:
            outcome = self.free_text.push(top, orientation="mirror" if pick else "asis")
        if fs is not None:
            fs["signs"].append(dict(span=self._span_in(fs, seg), whole=self._span_in(fs, whole), outcome=outcome, orientation="mirror" if pick else "asis",
                                    top3=[dict(id=c, prob=round(q, 4)) for c, q in top]))

    @staticmethod
    def _span_in(fs, seg):
        """[first, end) of a sign among the frames kept for the free translation session (None when its first frame is not there: the session was cut)."""
        if not seg:
            return None
        a = next((i for i, f in enumerate(fs["frames"]) if f is seg[0]), None)
        return None if a is None else [a, a + len(seg)]

    def _save_free(self, fs, status):
        """The keypoints of a free translation session (no pictures) with every sign: the cut, the guesses with their confidence, what was written, and the final text.
        game_attempts/free_translation/<time>_free_<status>.npz (a folder of its own: the readers of game_attempts/*.npz are for the words and the sentences).
        Returns the file name, or None (nothing to save / the folder is not writable)."""
        frames = fs.get("frames") or []
        if self.attempts_dir is None or len(frames) < 2:
            return None
        try:
            d = Path(self.attempts_dir) / "free_translation"
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{fs.get('started') or time.strftime('%Y%m%d_%H%M%S')}_free_{status}.npz"
            raw = sl.stack_frames(frames, self.wh, 30.0)
            spans = np.array([x["span"] for x in fs["signs"] if x.get("span")], np.int32).reshape(-1, 2)
            whole = np.array([x["whole"] for x in fs["signs"] if x.get("whole")], np.int32).reshape(-1, 2)
            with self.lock:
                text = self.free_text.to_dict(self.names)
            np.savez_compressed(f, **raw, signs=spans, signs_untrimmed=whole, sign_results=np.array(json.dumps(fs["signs"], ensure_ascii=False)),
                                text_ids=np.array(json.dumps([w["id"] for w in text["words"]])), text=np.array(json.dumps(text, ensure_ascii=False)),
                                min_conf=np.float32(self.free_text.min_conf), raise_level=np.float32(fs["level"] if fs.get("level") is not None else 0.7),
                                status=np.array(status), truncated=np.array(bool(fs.get("truncated"))), mode=np.array("free"), camera=np.array(self._camera_text()),
                                ready_at_start=np.array(json.dumps(fs.get("ready_at_start"))), profile=np.array(json.dumps(self._profile_tag(), ensure_ascii=False)),
                                trim=np.array(json.dumps(self.cfg.sentences.get("trim") or {})))
            self._write_log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | FREE-{status.upper():9s} | signs={len(fs['signs'])} written={len(text['words'])} | camera={self._camera_text()} | saved={f.name}")
            return f.name
        except Exception as ex:                                        # noqa: BLE001  (saving must never break the game, but the reason goes into the log)
            self._write_log(f"{time.strftime('%Y-%m-%d %H:%M:%S')} | FREE-ERROR | could not save the free translation: {ex!r}")
            return None

    # ------------------------------------------------------------------ camera loop
    def start(self):
        if self.orderer is not None:                                       # the optional AI arrangement: is Ollama there, and load the model when it is switched on
            self.orderer.refresh_available(force=True)
            if self._ai_enabled():
                self.orderer.warmup()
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
            gone = None
            if self.clients == 0:
                gone, self.free = self.free, None                       # the page was closed: the free translation stops (its text stays)
        if gone is not None and gone.get("frames"):
            self._save_free(gone, "abandoned")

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
            raise RuntimeError("cannot open the camera: close the programs that use it (Zoom, Teams, the browser) and start the game again" if not self.video else f"cannot open {self.video}")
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
                if self.free is not None and not self.calib_active:
                    self._advance_free(ts, fr)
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
                   help="the player's dominant hand; left = flip the frame once more before MediaPipe, right = no extra flip (the automatic camera calibration already decides the "
                        "flip for a camera). Default: the hand in the profile of the player (right without a profile). Given here, it wins for this run")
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
