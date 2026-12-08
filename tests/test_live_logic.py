"""Tests of the live demo logic (sign_logic.py) and of the shared preprocessing, on generated data."""
import numpy as np
import pytest

import sign_logic as sl
from prepare_data import preprocess_arrays, preprocess_sample


# ---------------------------------------------------------------- motion signal
def pose_with(shoulder_y=0.3, wrist_y=(0.9, 0.9), vis=0.95, wrist_vis=(0.95, 0.95)):
    P = np.zeros((7, 4), np.float32)
    P[:, 3] = vis
    P[1], P[2] = (0.4, shoulder_y, 0, vis), (0.6, shoulder_y, 0, vis)       # shoulders: width 0.2 * 1000 px = 200 px
    P[5], P[6] = (0.4, wrist_y[0], 0, wrist_vis[0]), (0.6, wrist_y[1], 0, wrist_vis[1])
    return P


NO_HANDS = (np.zeros((2, 21, 3), np.float32), np.zeros(2, bool))


def test_motion_signal_measures_height_in_shoulder_widths_and_speed():
    # why: the auto segmentation compares hand height with a level in shoulder widths (independent of camera distance)
    drop, st, speed = sl.motion_signal(pose_with(0.3, (0.9, 0.5)), *NO_HANDS, (1000, 1000))
    assert np.allclose(drop, [3.0, 1.0])            # (0.9-0.3)*1000/200 and (0.5-0.3)*1000/200
    assert speed == 0.0
    _, _, sp = sl.motion_signal(pose_with(0.3, (0.9 - 0.02, 0.5)), *NO_HANDS, (1000, 1000), prev=st)
    assert sp == pytest.approx(0.1)                 # wrist moved 20 px / 200 px


def test_motion_signal_counts_finger_motion_when_the_wrist_is_still():
    # why: signs like "brother" move only the fingers; the wrist alone would make auto segmentation miss them
    hands = np.zeros((2, 21, 3), np.float32)
    hands[0, :, :2] = 0.5
    found = np.array([True, False])
    _, st, _ = sl.motion_signal(pose_with(), hands, found, (1000, 1000))
    hands2 = hands.copy()
    hands2[0, 5:, 0] += 0.01                        # 16 of 21 points move 10 px = 0.05 shoulder widths
    _, _, sp = sl.motion_signal(pose_with(), hands2, found, (1000, 1000), prev=st)
    assert sp == pytest.approx(0.05 * 16 / 21, rel=1e-3)


def test_motion_signal_is_nan_when_not_visible():
    # why: an unseen wrist must not count as raised or moving
    drop, _, _ = sl.motion_signal(pose_with(wrist_vis=(0.1, 0.95)), *NO_HANDS, (1000, 1000))
    assert np.isnan(drop[0]) and np.isfinite(drop[1])
    drop, _, speed = sl.motion_signal(pose_with(vis=0.1), *NO_HANDS, (1000, 1000))
    assert np.isnan(drop).all() and speed == 0.0


def test_rest_calibrator_sets_level_above_the_resting_hands():
    # why: users rest their hands at different heights; the 'raised' level must follow
    c = sl.RestCalibrator(n_frames=10, margin=0.4)
    assert c.push([1.0, 1.2]) is None                # not started: ignored
    c.start()
    out = [c.push([1.0, 1.2]) for _ in range(10)]
    assert out[:-1] == [None] * 9 and out[-1] == pytest.approx(0.6) and not c.running


# ---------------------------------------------------------------- segmentation
LOW, HIGH = np.array([3.0, 3.0]), np.array([0.5, 3.0])


def feed(seg, plan, start=0):
    """plan: list of (n_frames, drop, speed). Frames are ints. Returns the finished segments."""
    out, k = [], start
    for n, drop, speed in plan:
        for _ in range(n):
            s = seg.push(k, drop, speed)
            if s:
                out.append(s)
            k += 1
    return out


def test_auto_segments_one_sign_between_rest_frames():
    # why: a sign must start when a hand rises and moves and end when both hands are low again
    p = sl.AutoParams()
    segs = feed(sl.AutoSegmenter(p), [(20, LOW, 0.0), (30, HIGH, 0.05), (12, LOW, 0.0)])
    assert len(segs) == 1
    s = segs[0]
    assert s[0] == 20 + 2 - p.pre_roll           # starts pre_roll frames before the 3rd raised+moving frame
    assert 20 + 30 <= s[-1] <= 20 + 30 + 2       # ends with at most 2 frames of the low tail
    assert len(s) >= p.min_frames


def test_auto_two_signs_give_two_segments():
    segs = feed(sl.AutoSegmenter(), [(10, LOW, 0), (25, HIGH, 0.05), (10, LOW, 0), (25, HIGH, 0.05), (10, LOW, 0)])
    assert len(segs) == 2


def test_auto_ignores_short_noise_and_a_raised_but_still_hand():
    # why: a flick of the hand or a hand held up without moving must not start a sign
    assert feed(sl.AutoSegmenter(), [(30, LOW, 0), (2, HIGH, 0.05), (30, LOW, 0)]) == []
    assert feed(sl.AutoSegmenter(), [(30, HIGH, 0.0)]) == []


def test_auto_ends_when_motion_stops_with_hands_up():
    segs = feed(sl.AutoSegmenter(), [(5, LOW, 0), (20, HIGH, 0.05), (20, HIGH, 0.0)])
    assert len(segs) == 1 and len(segs[0]) < 5 + 20 + 20


def test_auto_cuts_at_max_frames_and_flush_returns_open_sign():
    p = sl.AutoParams(max_frames=30)
    segs = feed(sl.AutoSegmenter(p), [(5, LOW, 0), (60, HIGH, 0.05)])
    assert len(segs) >= 1 and all(len(s) <= 30 for s in segs)
    a = sl.AutoSegmenter()
    assert feed(a, [(5, LOW, 0), (20, HIGH, 0.05)]) == [] and a.recording
    assert len(a.flush()) >= 20 and not a.recording


def test_manual_segmenter_start_and_end_by_the_user():
    # why: manual mode is the reliable one for the demo: the user decides where the sign starts and ends
    m = sl.ManualSegmenter(min_frames=5)
    assert m.push(0) is None                      # not recording: frames are ignored
    assert m.toggle() is None and m.recording
    for k in range(10):
        m.push(k)
    seg = m.toggle()
    assert seg == list(range(10)) and not m.recording
    m.toggle(); m.push(1); m.push(2)
    assert m.toggle() is None                     # shorter than min_frames: discarded


# ---------------------------------------------------------------- sentence
def test_sentence_threshold_undo_clear_text():
    # why: a word joins the sentence only when the model is confident; the user can undo and clear
    names = {"0160": ("يأكل", "eat"), "0161": ("يشرب", "drink")}
    s = sl.Sentence(min_conf=0.6)
    assert s.add("0160", 0.9) and not s.add("0161", 0.5) and s.add("0161", 0.61)
    assert s.text(names, "en") == "eat drink" and s.text(names, "ar") == "يأكل يشرب"
    assert s.undo() == ("0161", pytest.approx(0.61)) and s.text(names, "en") == "eat"
    s.clear()
    assert s.words == [] and s.undo() is None and s.text(names) == ""


# ---------------------------------------------------------------- shared preprocessing
def test_preprocess_arrays_equals_preprocess_sample_and_stack_frames_layout(synth):
    # why: the live demo feeds frames through preprocess_arrays; it must give exactly what training saw
    f = sorted(synth["features"].rglob("*.npz"))[0]
    z = np.load(f)
    frames = [dict(pose=z["pose"][t], hands=z["hands"][t], score=z["hand_score"][t], found=z["hand_found"][t],
                   label=z["hand_label"][t], pose_found=bool(z["pose_found"][t])) for t in range(len(z["pose"]))]
    raw = sl.stack_frames(frames, tuple(z["frame_wh"]), float(z["fps"]))
    a = preprocess_sample(f)
    b = preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"])
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


# ---------------------------------------------------------------- frame rate
from prepare_data import resample_grid, resample_stream  # noqa: E402


def stream(T=20, fps=30.0):
    t = np.arange(T) / fps
    P = np.zeros((T, 7, 2), np.float32)
    P[:, :, 0] = (t * 10)[:, None]                       # x grows linearly with time: easy to check the interpolation
    Hd = np.zeros((T, 2, 21, 3), np.float32)
    Hd[:, 0, :, 0] = (t * 10)[:, None]
    mask = np.zeros((T, 2), bool)
    mask[:, 0] = True
    return t, P, Hd, mask


def test_resample_of_a_30fps_stream_is_the_identity():
    # why: the training videos are 30 fps, so a camera that already delivers 30 fps must not be changed
    t, P, Hd, mask = stream(20, 30.0)
    P2, Hd2, m2, aux = resample_stream(t, 30.0, P, Hd, mask, np.arange(20))
    assert len(P2) == 20 and np.allclose(P2, P, atol=1e-5) and np.allclose(Hd2, Hd, atol=1e-5) and (m2 == mask).all()
    assert (aux == np.arange(20)).all()


def test_resample_slow_camera_to_30fps_interpolates_by_timestamps():
    # why: a 15 fps camera gives half the frames per second of the dataset; the sign would look twice as fast to the model
    t, P, Hd, mask = stream(10, 15.0)                    # 10 frames over 0.6 s
    P2, Hd2, m2, _ = resample_stream(t, 30.0, P, Hd, mask, np.arange(10))
    assert len(P2) == 19                                 # floor(0.6 * 30) + 1
    assert np.allclose(P2[:, 0, 0], np.arange(19) / 30 * 10, atol=1e-4)    # still linear in time
    assert m2[:, 0].all() and not m2[:, 1].any()


def test_resample_irregular_timestamps_dropped_frames():
    # why: frames dropped by a slow detection leave gaps; the time axis (not the frame index) must be respected
    t, P, Hd, mask = stream(10, 30.0)
    keep = np.array([0, 1, 2, 6, 7, 9])                  # frames 3-5 and 8 were dropped
    P2, *_ = resample_stream(t[keep], 30.0, P[keep], Hd[keep], mask[keep])
    assert len(P2) == 10 and np.allclose(P2[:, 0, 0], np.arange(10) / 30 * 10, atol=1e-4)


def test_resample_hand_only_where_a_neighbouring_frame_has_it():
    # why: a hand is interpolated only between two frames that both see it; elsewhere the nearest frame decides
    t, P, Hd, mask = stream(4, 10.0)                     # 10 fps: 3 new frames between each pair... grid every 1/30 s
    mask[1, 0] = False                                   # the hand is lost in frame 1
    Hd[1] = 0
    _, Hd2, m2 = resample_stream(t, 30.0, P, Hd, mask)
    # grid index k is at t = k/30 s; frames sit at 0, 0.1, 0.2, 0.3 s -> grid 0 and 9 are exact frames 0 and 3
    assert m2[0, 0] and m2[9, 0] and not m2[3, 0]        # at 0.1 s (frame 1) the hand is absent
    assert np.allclose(Hd2[~m2[:, 0], 0], 0)             # absent hands stay exactly zero


def test_preprocess_arrays_with_timestamps_gives_the_dataset_frame_rate(synth):
    # why: a 15 fps recording (every 2nd frame of a 30 fps clip) must come out with about the frame count of the 30 fps clip
    f = sorted(synth["features"].rglob("*.npz"))[0]
    z = np.load(f)
    T = len(z["pose"])
    idx = np.arange(0, T, 2)
    ts = idx / 30.0
    args = (z["pose"][idx], z["hands"][idx], z["hand_found"][idx], z["frame_wh"], z["pose_found"][idx], z["hand_label"][idx])
    raw = preprocess_arrays(*args)
    res = preprocess_arrays(*args, timestamps=ts)
    assert len(raw["pose"]) == len(idx) and len(res["pose"]) == int(np.floor(ts[-1] * 30 + 1e-6)) + 1
    assert abs(len(res["pose"]) - T) <= 2 and len(res["hands"]) == len(res["hand_mask"]) == len(res["pose"])


def test_motion_speed_does_not_depend_on_the_frame_rate():
    # why: the same hand speed must give the same number at 15 and at 30 fps (thresholds are per 1/30 s)
    def speed(dt, step):
        _, st, _ = sl.motion_signal(pose_with(0.3, (0.9, 0.5)), *NO_HANDS, (1000, 1000))
        _, _, sp = sl.motion_signal(pose_with(0.3, (0.9 - step, 0.5)), *NO_HANDS, (1000, 1000), prev=st, dt=dt)
        return sp
    assert speed(1 / 30, 0.01) == pytest.approx(speed(1 / 15, 0.02))


def test_hand_motion_tracker_and_fps_meter_and_real_fps_in_stack_frames():
    # why: the screen shows which hand moves and the real fps; the recording stores the real fps of the sign
    tr = sl.HandMotionTracker(window=10)
    assert tr.moving_hand() is None
    for k in range(12):
        tr.push(np.array([[0.0, 1.0], [0.05 * k, 1.0]]))     # the right wrist moves
    assert tr.moving_hand() == "right"
    m = sl.FpsMeter()
    for k in range(11):
        m.add(k / 20.0)
    assert m.fps == pytest.approx(20.0)
    fr = dict(pose=np.zeros((7, 4)), hands=np.zeros((2, 21, 3)), score=np.zeros(2), found=np.zeros(2, bool),
              label=np.full(2, -1), pose_found=False)
    raw = sl.stack_frames([{**fr, "t": k / 12.5} for k in range(26)], (640, 480))
    assert float(raw["fps"]) == pytest.approx(12.5) and raw["timestamps"].shape == (26,)


def test_sentence_default_threshold_is_40_percent():
    s = sl.Sentence()
    assert s.add("0160", 0.41) and not s.add("0161", 0.39)


def test_hands_out_of_frame():
    # why: during recording the game warns (and does not evaluate) when a hand leaves the picture
    pose = np.zeros((7, 4), np.float32)
    pose[:, :2] = 0.5
    hands, found = np.full((2, 21, 3), 0.5, np.float32), np.array([True, False])
    assert not sl.hands_out_of_frame(pose, hands, found)
    p2 = pose.copy(); p2[sl.R_WR, 0] = 1.2                              # a wrist beyond the right edge
    assert sl.hands_out_of_frame(p2, hands, found)
    p3 = pose.copy(); p3[sl.L_WR, 1] = 0.005                            # on the top border
    assert sl.hands_out_of_frame(p3, hands, found)
    p4 = pose.copy(); p4[sl.R_WR, 1] = 1.2                              # below the picture: a resting hand, ignored (23% of KArSL videos)
    h4 = hands.copy(); h4[0, :, 1] = 1.1
    assert not sl.hands_out_of_frame(p4, h4, found)
    h2 = hands.copy(); h2[0, 5, 1] = -0.05                              # a finger above the picture
    assert sl.hands_out_of_frame(pose, h2, found)
    assert not sl.hands_out_of_frame(pose, h2, np.array([False, False]))   # a hand that was not detected does not count
    assert not sl.hands_out_of_frame(p2, hands, found, pose_found=False)   # no pose: unknown, counts as inside
