import numpy as np
from prepare_data import (L_WR, N_FEATURES, R_WR, SEQ_LEN, assign_hands, augment, fix_length, interpolate_gaps,
                          preprocess_sample)


def first_npz(synth):
    return sorted(synth["features"].rglob("*.npz"))[0]


def test_preprocess_centers_and_scales_on_shoulders(synth):
    # why: all later features assume shoulder midpoint = origin and shoulder width = 1 (camera/person independent)
    s = preprocess_sample(first_npz(synth))
    assert np.allclose(s["pose"][:, 1, :2].mean(0), [-0.5, 0], atol=0.02)   # left shoulder
    assert np.allclose(s["pose"][:, 2, :2].mean(0), [0.5, 0], atol=0.02)    # right shoulder


def test_preprocess_returns_none_without_shoulders(synth, tmp_path):
    # why: samples with no reliable shoulders cannot be normalised and must be skipped, not crash training
    z = dict(np.load(first_npz(synth)))
    z["pose"][..., 3] = 0.0
    np.savez(tmp_path / "bad.npz", **z)
    assert preprocess_sample(tmp_path / "bad.npz") is None


def test_wrist_filter_drops_far_hand(synth, tmp_path):
    # why: a detection far from every pose wrist is a wrong hand (other person / background) and must be masked out
    z = dict(np.load(first_npz(synth)))
    z["hand_found"][:, 1] = False            # keep one detection only...
    z["hands"][:, 0, :, 1] += 0.5            # ...and move it ~1.8 shoulder widths below its wrist
    np.savez(tmp_path / "far.npz", **z)
    s = preprocess_sample(tmp_path / "far.npz")
    assert s["hand_filtered"].any(axis=1).all() and not s["hand_mask"].any()


def test_assign_hands_uses_wrist_not_mediapipe_label():
    # why: MediaPipe's Left/Right label is unreliable; the hand next to the left wrist must land in slot 0
    T = 3
    P = np.zeros((T, 7, 2), np.float32); P[:, L_WR] = [-1, 0]; P[:, R_WR] = [1, 0]
    vis = np.ones((T, 7), np.float32)
    Hd = np.zeros((T, 2, 21, 3), np.float32)
    Hd[:, 0, :, 0] = 1.0                     # detected hand 0 sits at the RIGHT wrist...
    Hd[:, 1, :, 0] = -1.0                    # ...detected hand 1 at the LEFT wrist
    lab = np.zeros((T, 2), np.int8)          # but MediaPipe called both "Left" (label 0)
    out, found, reassigned = assign_hands(Hd, np.ones((T, 2), bool), lab, P, vis)
    assert (out[:, 0, 0, 0] == -1).all() and (out[:, 1, 0, 0] == 1).all() and found.all()
    assert reassigned[:, 1].all()            # the right-wrist hand had the wrong label


def test_interpolate_only_short_gaps():
    # why: short detection dropouts are bridged, long ones stay empty (inventing 20 frames of motion would be wrong)
    hand = np.zeros((20, 21, 3), np.float32); hand[:, :, 0] = np.arange(20)[:, None]
    mask = np.ones(20, bool); mask[3:6] = False; mask[10:18] = False       # gaps of 3 and 8 frames
    _, out, interp = interpolate_gaps(hand, mask, max_gap=5)
    assert out[3:6].all() and interp[3:6].all()
    assert not out[10:18].any()


def test_fix_length_pads_and_subsamples(synth):
    # why: the model needs exactly 64 frames; short clips are zero-padded WITH a frame mask, long ones subsampled
    s = preprocess_sample(first_npz(synth))
    short = fix_length({k: v[:10] for k, v in s.items() if k in ("pose", "hands", "hand_mask")})
    assert short["x"].shape == (SEQ_LEN, N_FEATURES) and short["frame_mask"].sum() == 10
    assert (short["x"][10:, :140] == 0).all()
    long_ = {k: np.concatenate([v] * 3) for k, v in s.items() if k in ("pose", "hands", "hand_mask")}
    assert fix_length(long_)["frame_mask"].all()


def test_flip_mirrors_x_and_swaps_hands(synth):
    # why: flip augmentation must mirror the sign, i.e. negate x AND swap left/right hands, or labels would be wrong
    s = preprocess_sample(first_npz(synth))
    a = augment(s, np.random.default_rng(0), p_flip=1.0, scale=(1, 1), rot_deg=0.0, crop=(1, 1))
    assert np.allclose(a["pose"][:, 1, 0], -s["pose"][:, 2, 0], atol=1e-5)          # new left shoulder = -old right
    assert np.allclose(a["hands"][:, 0, :, 0], -s["hands"][:, 1, :, 0], atol=1e-5)  # new left hand = mirrored old right
