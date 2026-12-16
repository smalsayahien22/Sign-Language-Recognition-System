"""Camera calibration (is the raw picture mirrored?), the saved settings, the preview mode and the flip logic of the engine."""
import json
import threading

import numpy as np
import pytest

from game import calibration as cal
from game import logic, readiness, settings as gset

WH = (1280, 720)


def pose(raised=None, both=False, vis=1.0, swap_shoulders=False, other_up=False):
    """(7, 4) pose of a person facing the camera: 'L' shoulder on the right half of the picture. raised: 'L' | 'R' | None (that wrist above the head)."""
    P = np.zeros((7, 4), np.float32)
    P[:, 3] = vis
    P[0] = (0.5, 0.30, 0, vis)                                              # nose
    P[1] = (0.40, 0.50, 0, vis) if swap_shoulders else (0.60, 0.50, 0, vis)       # L shoulder
    P[2] = (0.60, 0.50, 0, vis) if swap_shoulders else (0.40, 0.50, 0, vis)       # R shoulder
    P[5] = (0.62, 0.80, 0, vis)                                             # L wrist, down
    P[6] = (0.38, 0.80, 0, vis)                                             # R wrist, down
    for slot, wr, x in (("L", 5, 0.62), ("R", 6, 0.38)):
        if raised == slot or both:
            P[wr] = (x, 0.12, 0, vis)                                        # above the head
    if other_up:
        P[5 if raised == "R" else 6] = (0.55, 0.45, 0, vis)                  # the other hand at the chest (not below the shoulder line)
    return P


def feed(c, p, seconds, start=0.0, fps=30):
    st = None
    for i in range(int(seconds * fps)):
        st = c.update(p, True, WH, start + i / fps)
    return st, start + seconds


def test_truth_tables():
    assert cal.raw_is_mirrored("L") is True and cal.raw_is_mirrored("R") is False
    with pytest.raises(ValueError):
        cal.raw_is_mirrored("X")
    # dataset measured as mirrored (the signer's right hand on the right half): a normal camera must be flipped, a driver-mirrored one not
    assert cal.needs_flip(False, "mirrored") is True and cal.needs_flip(True, "mirrored") is False
    assert cal.needs_flip(False, "normal") is False and cal.needs_flip(True, "normal") is True
    with pytest.raises(ValueError):
        cal.needs_flip(True, "sideways")


def test_which_wrist_is_raised_and_the_hints():
    assert cal.raised_slot(pose("R"), WH) == ("R", "keep_up") and cal.raised_slot(pose("L"), WH) == ("L", "keep_up")
    assert cal.raised_slot(pose(None), WH) == (None, "raise_right")
    assert cal.raised_slot(pose(both=True), WH) == (None, "one_hand")
    assert cal.raised_slot(pose("R", other_up=True), WH) == (None, "one_hand")           # the other hand must stay down
    assert cal.raised_slot(pose("R", vis=0.2), WH) == (None, "no_person")
    assert cal.raised_slot(pose("R", swap_shoulders=True), WH) == (None, "face_camera")


def test_two_seconds_with_the_right_hand_on_the_left_half_means_a_normal_camera():
    # why: the raised RIGHT hand shows up as pose slot 'R' (left half of the picture) on a camera that does not mirror
    c = cal.HandRaiseCalibrator(2.0, dataset_view="mirrored")
    st, t = feed(c, pose("R"), 1.0)
    assert st.stage == "holding" and 0.4 < st.progress < 0.6 and st.raw_mirrored is None
    st, t = feed(c, pose("R"), 1.2, t)
    assert st.stage == "done" and st.slot == "R" and st.raw_mirrored is False and st.flip_input is True and "طبيعية" in st.message
    assert c.update(pose(None), True, WH, t + 1).stage == "done"                      # the result stays


def test_right_hand_on_the_right_half_means_the_driver_mirrors_the_picture():
    c = cal.HandRaiseCalibrator(2.0, dataset_view="mirrored")
    st, _ = feed(c, pose("L"), 2.3)
    assert st.stage == "done" and st.raw_mirrored is True and st.flip_input is False and "معكوسة" in st.message
    c2 = cal.HandRaiseCalibrator(2.0, dataset_view="normal")                          # the other dataset convention: the rule is the opposite
    st2, _ = feed(c2, pose("L"), 2.3)
    assert st2.raw_mirrored is True and st2.flip_input is True


def test_short_gaps_are_forgiven_long_ones_and_a_hand_change_start_again():
    c = cal.HandRaiseCalibrator(2.0)
    st, t = feed(c, pose("R"), 1.0)
    p1 = st.progress
    st, t = feed(c, pose(None), 0.2, t)                                              # 0.2 s of nothing: forgiven
    assert st.progress >= p1 - 1e-6
    st, t = feed(c, pose("R"), 0.5, t)
    assert st.progress > p1
    st, t = feed(c, pose(None), 0.8, t)                                              # 0.8 s without the hand: back to zero
    assert st.progress == 0.0 and st.stage == "waiting"
    st, t = feed(c, pose("R"), 1.0, t)
    st, t = feed(c, pose("L"), 0.1, t)                                               # the other hand: start again
    assert st.progress < 0.2
    c.reset()
    assert c.state.stage == "waiting" and c.state.progress == 0.0


def test_no_pose_gives_the_person_hint():
    c = cal.HandRaiseCalibrator(2.0)
    st = c.update(pose("R"), False, WH, 0.0)
    assert st.hint == "no_person" and st.message == cal.HINTS["no_person"]


# ----------------------------------------------------------------------------- settings
def test_settings_roundtrip_and_new_camera_gets_a_new_key(tmp_path):
    f = tmp_path / "game_data" / "settings.json"
    s = gset.SettingsStore(f)
    assert s.preview == "mirror" and s.camera("k") is None                           # defaults
    s.set_preview("normal")
    k = gset.camera_key(0, (1280, 720), "Cam A")
    s.set_camera(k, raw_mirrored=False, flip_input=True, skipped=False)
    s2 = gset.SettingsStore(f)
    assert s2.preview == "normal" and s2.camera(k)["flip_input"] is True and s2.camera(k)["raw_mirrored"] is False and "at" in s2.camera(k)
    assert gset.camera_key(0, (1280, 720), "Cam B") != k and gset.camera_key(1, (1280, 720), "Cam A") != k and gset.camera_key(0, (640, 480), "Cam A") != k
    assert s2.camera(gset.camera_key(0, (1280, 720), "Cam B")) is None               # a new webcam is unknown -> the calibration is asked again
    s2.forget_camera(k)
    assert gset.SettingsStore(f).camera(k) is None
    with pytest.raises(ValueError):
        s2.set_preview("upside-down")


def test_a_broken_settings_file_means_defaults(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text("{not json", encoding="utf-8")
    s = gset.SettingsStore(f)
    assert s.preview == "mirror" and s.data["cameras"] == {}
    f.write_text(json.dumps({"preview": "weird", "cameras": []}), encoding="utf-8")
    assert gset.SettingsStore(f).preview == "mirror"


# ----------------------------------------------------------------------------- readiness: the other view
def test_left_right_messages_swap_in_the_normal_view():
    # why: with a mirror picture a player who is too far left on the screen must go right; on a normal picture it is the other way round
    T = readiness.load_targets()
    W50, Y50 = T["shoulder_width_rel_height"]["p50"], T["shoulder_mid_y"]["p50"]

    def code(cx, mirrored):
        chk = readiness.ReadinessChecker(T, logic.load_config().position)
        r = None
        for _ in range(12):
            r = chk.update(True, W50, cx, Y50, W50 * 0.75, mirrored_view=mirrored)
        return r.code
    assert code(0.25, True) == "move_right" and code(0.75, True) == "move_left"
    assert code(0.25, False) == "move_left" and code(0.75, False) == "move_right"
    assert code(0.5, True) == "ok" and code(0.5, False) == "ok"


# ----------------------------------------------------------------------------- engine logic (no camera, no model)
def engine(tmp_path, cli_flip=False, preview="mirror", dataset_view="mirrored"):
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from game import server
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.phase, e.notice, e.video = logic.load_config(), threading.RLock(), "idle", None, None
    e.settings = gset.SettingsStore(tmp_path / "settings.json")
    e.cli_flip, e.cal_flip, e.preview, e.cam_key, e.cam_profile = cli_flip, False, preview, "0|X|1280x720", None
    e.flipped = cli_flip
    e.calib, e.calib_active, e.calib_show_until = None, False, 0.0
    e.calib_cfg = dict(dataset_view=dataset_view, hold_seconds=2.0, auto_prompt=True)
    return e


def test_preview_mode_is_remembered_and_validated(tmp_path):
    e = engine(tmp_path)
    e.set_preview("normal")
    assert e.preview == "normal" and gset.SettingsStore(tmp_path / "settings.json").preview == "normal"
    with pytest.raises(ValueError):
        e.set_preview("sideways")
    assert e.handle({"cmd": "set_preview", "mode": "bad"})["type"] == "error"
    assert e.handle({"cmd": "set_preview", "mode": "mirror"}) is None and e.preview == "mirror"


def test_finishing_the_calibration_stores_the_profile_and_sets_the_flip(tmp_path):
    e = engine(tmp_path)
    assert e.handle({"cmd": "start_calibration"}) is None and e.calib_active
    st, _ = feed(e.calib, pose("R"), 2.3)                                            # a normal camera
    e.finish_calibration()
    assert not e.calib_active and e.cam_profile["raw_mirrored"] is False and e.cam_profile["flip_input"] is True and e.flipped is True
    assert e.settings.camera("0|X|1280x720")["flip_input"] is True and e._raw_camera_text() == "normal"
    assert e._calibration_dict()["show"] is True and e._profile_dict()["calibrated"] is True and e._profile_dict()["input_flipped"] is True
    # driver-mirrored camera + the command line flip: the two flips cancel
    e2 = engine(tmp_path, cli_flip=True)
    e2.start_calibration()
    feed(e2.calib, pose("L"), 2.3)
    e2.finish_calibration()
    assert e2.cam_profile["flip_input"] is False and e2.flipped is True                # cli_flip True, cal_flip False -> True
    e3 = engine(tmp_path, cli_flip=True)
    e3.start_calibration()
    feed(e3.calib, pose("R"), 2.3)
    e3.finish_calibration()
    assert e3.cal_flip is True and e3.flipped is False                                 # both flip: cancel


def test_skip_on_a_new_camera_is_remembered_but_a_skipped_recalibration_keeps_the_old_profile(tmp_path):
    e = engine(tmp_path)
    e.start_calibration()
    e.handle({"cmd": "skip_calibration"})
    assert e.cam_profile["skipped"] is True and e.flipped is False and not e.calib_active
    assert e.settings.camera("0|X|1280x720")["skipped"] is True                       # not asked again
    e.cam_profile = dict(skipped=False, raw_mirrored=False, flip_input=True)
    e.cal_flip, e.flipped = True, True
    e.start_calibration()
    e.handle({"cmd": "skip_calibration"})                                              # cancel the recalibration
    assert e.cam_profile["flip_input"] is True and e.flipped is True and not e.calib_active


def test_no_attempt_during_the_calibration_and_no_calibration_during_an_attempt_or_a_video(tmp_path):
    e = engine(tmp_path)
    e.start_calibration()
    with pytest.raises(RuntimeError, match="المعايرة"):
        e.start_attempt()
    e.calib_active = False
    e.phase = "recording"
    with pytest.raises(RuntimeError):
        e.start_calibration()
    e.phase, e.video = "idle", "clip.mp4"
    with pytest.raises(ValueError):
        e.start_calibration()


def test_the_reference_follows_the_picture_convention_of_the_preview(tmp_path):
    # why: the reference must look like what the player sees of herself, so she can copy it like in a mirror.
    # dataset mirrored (right hand on the right half); normal camera + mirror preview = a mirror picture: no flip; normal camera + normal preview: flip
    e = engine(tmp_path, preview="mirror")
    e.cam_profile = dict(raw_mirrored=False)
    assert e.reference_flip() is False
    e.preview = "normal"
    assert e.reference_flip() is True
    e.cam_profile = dict(raw_mirrored=True)                                              # driver-mirrored camera
    assert e.reference_flip() is False                                                   # normal preview of a mirrored raw = a mirror picture
    e.preview = "mirror"
    assert e.reference_flip() is True
    e.cam_profile = None                                                                 # not calibrated: treated as a normal camera
    assert e.reference_flip() is False
    assert engine(tmp_path, preview="mirror", dataset_view="normal").reference_flip() is True


def test_the_position_x_is_taken_from_the_raw_picture_whatever_the_flip_and_the_view(tmp_path):
    # why: a player at the camera's left must be told 'move left' (her own left) in both views, with or without the flip before MediaPipe
    from collections import deque
    e = engine(tmp_path)
    e.wh = (1280, 720)
    e._out_hist, e.hand_out_now = deque(maxlen=5), False
    e.checker = readiness.ReadinessChecker(position=e.cfg.position)
    T = readiness.load_targets()
    W50, Y50 = T["shoulder_width_rel_height"]["p50"], T["shoulder_mid_y"]["p50"]

    def run(raw_x, flip, preview):
        e.preview, e.flipped = preview, flip
        e.checker.reset()
        det_x = 1.0 - raw_x if flip else raw_x                                          # where the detector found the player
        P = np.zeros((7, 4), np.float32)
        half = W50 * 720 / 1280 / 2                                                      # shoulder width W50 of the height, as a fraction of the width
        P[0] = (det_x, Y50 - 0.2, 0, 1)
        P[1] = (det_x + half, Y50, 0, 1)
        P[2] = (det_x - half, Y50, 0, 1)
        P[3] = (det_x + half * 1.3, Y50 + 0.2, 0, 1)
        P[4] = (det_x - half * 1.3, Y50 + 0.2, 0, 1)
        P[5] = (det_x + half * 1.2, 0.9, 0, 1)
        P[6] = (det_x - half * 1.2, 0.9, 0, 1)
        fr = dict(pose=P, hands=np.zeros((2, 21, 3), np.float32), found=np.zeros(2, bool), pose_found=True)
        for _ in range(12):
            e._update_ready(fr, None, flip)
        return e.ready.code
    for flip in (False, True):
        for preview in ("mirror", "normal"):
            assert run(0.25, flip, preview) == "move_left", (flip, preview)               # at the camera's left: go to your left
            assert run(0.75, flip, preview) == "move_right", (flip, preview)
            assert run(0.5, flip, preview) in ("ok", "too_low", "too_high", "no_headroom"), (flip, preview)
