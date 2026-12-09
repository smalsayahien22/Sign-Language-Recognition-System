"""Automatic orientation and duration normalisation of the game (src/game/variants.py, prepare_data.mirror_sample / warp_sample)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
import prepare_data as pp  # noqa: E402
from game import variants as vr  # noqa: E402


def sample(T=40, seed=0):
    r = np.random.default_rng(seed)
    hm = r.random((T, 2)) > 0.3
    hands = r.normal(size=(T, 2, 21, 3)).astype(np.float32) * hm[:, :, None, None]
    return dict(pose=r.normal(size=(T, 7, 2)).astype(np.float32), hands=hands, hand_mask=hm, hand_interp=np.zeros((T, 2), bool),
                found_assigned=hm.copy())


def test_mirror_twice_is_identity_and_swaps_hands():
    s = sample()
    m = pp.mirror_sample(s)
    assert np.allclose(m["hands"][:, 0, :, 0], -s["hands"][:, 1, :, 0]) and (m["hand_mask"][:, 0] == s["hand_mask"][:, 1]).all()
    assert np.allclose(m["pose"][:, 1, 0], -s["pose"][:, 2, 0])         # left/right shoulder swapped and x negated
    mm = pp.mirror_sample(m)
    for k in ("pose", "hands", "hand_mask"):
        assert np.allclose(mm[k], s[k])


def test_warp_sample_length_ends_and_missing_hands():
    s = sample(100)
    for n in (35, 100, 160):
        w = pp.warp_sample(s, n)
        assert len(w["pose"]) == len(w["hands"]) == len(w["hand_mask"]) == n
        assert np.allclose(w["pose"][0], s["pose"][0]) and np.allclose(w["pose"][-1], s["pose"][-1])
        assert (w["hands"][~w["hand_mask"]] == 0).all()                  # a missing hand stays exactly zero
    assert pp.warp_sample(s, 100) is s


def test_expand_words_and_side_words():
    sw = vr.expand_words(["0259", "0260", "0273-0288"])
    assert len(sw) == 2 + 16 and "0273" in sw and "0288" in sw and "0289" not in sw
    v = vr.Variants({"auto": True, "side_words": ["0259", "0273-0288"]}, {"normalize": False})
    assert v.orientations("0290") == ("asis", "mirror") and v.orientations("0259") == ("asis",) and v.orientations("0280") == ("asis",)
    assert vr.Variants({"auto": False}, {}).orientations("0290") == ("asis",)


class Tiny(torch.nn.Module):
    """probability only depends on the side: the left-hand slot present -> class 0, right-hand slot present -> class 1"""
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, fm):
        left, right = x[:, :, -2].sum(1), x[:, :, -1].sum(1)
        return torch.stack([left * 5, right * 5, torch.zeros_like(left) + self.p], 1)


def test_classify_picks_the_orientation_and_warps(tmp_path):
    s = sample(80)
    s["hand_mask"][:, 0], s["hand_mask"][:, 1] = True, False            # only the left hand is present
    s["hands"][:, 1] = 0
    lengths = {"w0": 35, "w1": 50}
    v = vr.Variants({"auto": True, "side_words": []}, {"normalize": True}, lengths={"0": 35})
    v.lengths = {"0": 35, "1": 50}
    P, orients, info = v.classify(Tiny(), s, "1")
    assert orients == ("asis", "mirror") and info["warped_to"] == 50 and info["segment_frames"] == 80
    assert P.shape == (2, 3) and P[0].argmax() == 0 and P[1].argmax() == 1      # mirrored: the signer's left hand becomes the right hand
    v2 = vr.Variants({"auto": False}, {"normalize": False})
    P2, o2, i2 = v2.classify(Tiny(), s, "1")
    assert o2 == ("asis",) and P2.shape == (1, 3) and i2["warped_to"] is None


def test_pick_strict_needs_the_word_top1_in_the_mirrored_orientation():
    P = np.array([[0.30, 0.40, 0.30],            # as played: class 0 has 0.30
                  [0.35, 0.50, 0.15]])           # mirrored: class 0 has 0.35 (higher) but class 1 is the top-1
    strict, loose = vr.Variants({"auto": True, "strict": True}), vr.Variants({"auto": True, "strict": False})
    assert loose.pick(P, 0) == 1 and strict.pick(P, 0) == 0          # the mirrored one is better for class 0 but class 0 is not its top-1
    P2 = np.array([[0.20, 0.40, 0.40], [0.60, 0.30, 0.10]])
    assert strict.pick(P2, 0) == 1 and loose.pick(P2, 0) == 1        # mirrored: class 0 is the top-1 and higher
    assert strict.pick(P2, 1) == 0 and strict.pick(P2[:1], 0) == 0   # lower in the mirrored one / only one orientation
