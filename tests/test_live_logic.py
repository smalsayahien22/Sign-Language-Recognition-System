"""Tests of the live demo logic (sign_logic.py) and of the shared preprocessing, on generated data."""
import numpy as np
import pytest

import sign_logic as sl
from prepare_data import preprocess_arrays, preprocess_sample


# ---------------------------------------------------------------- wrist signal
def pose_with(shoulder_y=0.3, wrist_y=(0.9, 0.9), vis=0.95, wrist_vis=(0.95, 0.95)):
    P = np.zeros((7, 4), np.float32)
    P[:, 3] = vis
    P[1], P[2] = (0.4, shoulder_y, 0, vis), (0.6, shoulder_y, 0, vis)       # shoulders: width 0.2 * 1000 px = 200 px
    P[5], P[6] = (0.4, wrist_y[0], 0, wrist_vis[0]), (0.6, wrist_y[1], 0, wrist_vis[1])
    return P


def test_wrist_signal_measures_height_in_shoulder_widths():
    # why: the auto segmentation compares hand height with a level in shoulder widths (independent of camera distance)
    drop, wr, speed = sl.wrist_signal(pose_with(0.3, (0.9, 0.5)), (1000, 1000))
    assert np.allclose(drop, [3.0, 1.0])            # (0.9-0.3)*1000/200 and (0.5-0.3)*1000/200
    assert speed == 0.0
    _, _, sp = sl.wrist_signal(pose_with(0.3, (0.9 - 0.02, 0.5)), (1000, 1000), prev_wrists=wr)
    assert sp == pytest.approx(0.1)                 # 20 px / 200 px


def test_wrist_signal_is_nan_when_not_visible():
    # why: an unseen wrist must not count as raised or moving
    drop, _, _ = sl.wrist_signal(pose_with(wrist_vis=(0.1, 0.95)), (1000, 1000))
    assert np.isnan(drop[0]) and np.isfinite(drop[1])
    drop, _, speed = sl.wrist_signal(pose_with(vis=0.1), (1000, 1000))
    assert np.isnan(drop).all() and speed == 0.0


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
