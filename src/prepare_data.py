"""Training-data preparation (NOT RUN YET): normalize, filter, interpolate, fix length, augment.

Input : features_v2/<...>.npz from extract_keypoints.py (raw MediaPipe coords, 0-1 image space)
Output: dict per sample (see preprocess_sample) / torch Dataset (see KeypointDataset).

Pipeline (deterministic part, done once per sample):
  1. pixel-space coords (x*W, y*H, z*W) so the 16:9 aspect ratio is not distorted
  2. center = midpoint of the shoulders (x,y only), scale = shoulder width; frames where a shoulder is not
     reliably detected take center/scale from the nearest frame (in time) where both shoulders were detected.
     Hand z is only divided by the shoulder width (no centering: it is already relative to the hand wrist).
     Pose z is dropped (pose = x,y only).
  2b. (format 2 only) hand -> left/right assignment by NEAREST POSE WRIST per frame, not by MediaPipe's label:
     2 hands: pick the permutation with the smaller total wrist distance; 1 hand: nearest trusted pose wrist.
     A pose wrist with visibility < WRIST_VIS_MIN is ignored; with no trusted wrist, MediaPipe's label is used.
  3. wrist filter (safety net after the assignment): hand is "absent" if its wrist is farther than WRIST_MAX_SW shoulder-widths from the pose
     wrist. Not applied when the pose-wrist visibility is < WRIST_VIS_MIN (pose wrist not trustworthy).
  4. gaps of <= MAX_GAP missing frames, bounded on both sides by valid frames, are linearly interpolated
Then (per epoch, train only): augment() -> fix_length(64).
"""
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES = config.features_dir()   # format 2: hands in detection order (assigned to L/R below)

# ---- tunable settings (WRIST_MAX_SW calibrated on all of features_v2, see docs/evidence/wrist_threshold/) ----
N_FEATURES = 14 + 126 + 2
SEQ_LEN = 64
SRC_FPS = 30.0          # frame rate of the training videos (KArSL): live streams are resampled to it
WRIST_MAX_SW = 0.7      # max hand-wrist <-> pose-wrist distance, in shoulder widths (calibrated: scripts/wrist_threshold_analysis.py)
MAX_GAP = 5             # longest gap (frames) that is interpolated
SHOULDER_VIS_MIN = 0.5  # pose visibility needed to trust a shoulder
WRIST_VIS_MIN = 0.5     # below this the pose wrist is not used for the wrist filter
# pose index inside our 7 saved points: 0 nose, 1/2 L/R shoulder, 3/4 L/R elbow, 5/6 L/R wrist
L_SH, R_SH, L_WR, R_WR = 1, 2, 5, 6
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6)]


def nearest_fill(arr, valid):
    """arr: (T, ...) ; frames with valid=False take the value of the nearest valid frame in time."""
    T = len(valid)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return None
    pos = np.searchsorted(idx, np.arange(T))
    left = idx[np.clip(pos - 1, 0, len(idx) - 1)]
    right = idx[np.clip(pos, 0, len(idx) - 1)]
    t = np.arange(T)
    pick = np.where(np.abs(t - left) <= np.abs(right - t), left, right)
    return arr[pick]


def interpolate_gaps(hand, mask, max_gap=MAX_GAP):
    """hand (T,21,3), mask (T,) bool. Linear interpolation over short interior gaps.
    Returns hand, mask_after (observed or interpolated), interp_flag (interpolated only)."""
    T = len(mask)
    hand = hand.copy()
    out = mask.copy()
    interp = np.zeros(T, bool)
    t = 0
    while t < T:
        if mask[t]:
            t += 1
            continue
        a = t
        while t < T and not mask[t]:
            t += 1
        b = t  # gap = [a, b)
        if a > 0 and b < T and (b - a) <= max_gap:
            for k in range(a, b):
                w = (k - (a - 1)) / (b - (a - 1))
                hand[k] = (1 - w) * hand[a - 1] + w * hand[b]
            out[a:b] = True
            interp[a:b] = True
    hand[~out] = 0
    return hand, out, interp


def assign_hands(Hd, found, lab, P, vis):
    """Format 2: Hd (T,2,21,3) normalized, hands in detection order; found (T,2); lab (T,2) MediaPipe labels
    (0=L,1=R); P (T,7,2) normalized pose; vis (T,7) pose visibility.
    Returns hands in [Left, Right] order, found_LR (T,2), reassigned (T,2) = slot differs from MediaPipe label."""
    T = len(Hd)
    out = np.zeros_like(Hd)
    of = np.zeros((T, 2), bool)
    re = np.zeros((T, 2), bool)
    wr = P[:, [L_WR, R_WR]]                              # (T,2 sides,2)
    trust = vis[:, [L_WR, R_WR]] >= WRIST_VIS_MIN
    for t in range(T):
        ks = [k for k in (0, 1) if found[t, k]]
        if not ks:
            continue
        dist = lambda k, sd: float(np.linalg.norm(Hd[t, k, 0, :2] - wr[t, sd]))
        if len(ks) == 2:
            perms = [(0, 1), (1, 0)]                     # (slot of ks[0], slot of ks[1])
            if trust[t].any():
                costs = [sum(dist(k, sd) for k, sd in zip(ks, pm) if trust[t, sd]) for pm in perms]
                pm = perms[int(np.argmin(costs))]
            else:                                        # no pose evidence: fall back to MediaPipe labels
                a, b = int(lab[t, ks[0]]), int(lab[t, ks[1]])
                pm = (a, b) if a != b else perms[0]
            assign = list(zip(ks, pm))
        else:
            k = ks[0]
            cand = [sd for sd in (0, 1) if trust[t, sd]]
            sd = min(cand, key=lambda x: dist(k, x)) if cand else int(lab[t, k])
            assign = [(k, sd)]
        for k, sd in assign:
            out[t, sd] = Hd[t, k]
            of[t, sd] = True
            re[t, sd] = int(lab[t, k]) != sd
    return out, of, re


def preprocess_sample(npz_path):
    """Deterministic preprocessing of one extracted .npz. Returns None if shoulders are never reliably detected."""
    z = np.load(npz_path)
    return preprocess_arrays(z["pose"], z["hands"], z["hand_found"], z["frame_wh"], z["pose_found"],
                             z["hand_label"] if "hand_label" in z.files else None)


def resample_grid(t, fps=SRC_FPS):
    """Uniform time grid (seconds from the first frame) at `fps` covering timestamps t."""
    t = np.maximum.accumulate(np.asarray(t, np.float64))
    return np.arange(int(np.floor((t[-1] - t[0]) * fps + 1e-6)) + 1) / fps


def resample_stream(t, fps, P, Hd, mask, *aux):
    """Resample a keypoint stream with timestamps t (seconds, any frame rate, may have gaps) to `fps`.
    P (T,7,2) pose, Hd (T,2,21,3) hands already assigned to [left, right], mask (T,2) hand present.
    Pose and hands are linearly interpolated in time (a hand only when it is present in BOTH neighbouring frames, otherwise the
    nearest frame is used, and the hand is present only if that frame has it). `aux` arrays (T,...) take the nearest frame.
    A stream that already is at `fps` comes out unchanged. Returns P, Hd, mask, *aux on the new grid."""
    t = np.maximum.accumulate(np.asarray(t, np.float64))
    t = t - t[0]
    g = resample_grid(t, fps)
    i1 = np.clip(np.searchsorted(t, g, side="right"), 1, len(t) - 1)
    i0 = i1 - 1
    w = np.clip((g - t[i0]) / np.maximum(t[i1] - t[i0], 1e-9), 0.0, 1.0)
    near = np.where(w < 0.5, i0, i1)

    def lerp(a):
        ww = w.reshape((-1,) + (1,) * (a.ndim - 1))
        return a[i0] * (1 - ww) + a[i1] * ww
    both = mask[i0] & mask[i1]
    mask2 = mask[near]
    Hd2 = np.where(both[:, :, None, None], lerp(Hd), Hd[near]) * mask2[:, :, None, None]
    return (lerp(P).astype(np.float32), Hd2.astype(np.float32), mask2, *[a[near] for a in aux])


def preprocess_arrays(pose, hands, found, frame_wh, pose_found, hand_label=None, timestamps=None, target_fps=SRC_FPS):
    """The same preprocessing from the arrays themselves (what extract_keypoints writes into the .npz; also used by
    live_demo.py on frames from the camera). Returns None if shoulders are never reliably detected.
    timestamps (seconds per frame, live camera only): the stream is resampled to target_fps (the frame rate of the training
    videos) after the hand assignment and the wrist filter and before the gap interpolation, so a camera that is slower
    (or irregular) than 30 fps gives the model the same time axis as the dataset."""
    W, H = [float(v) for v in frame_wh]
    pose = np.array(pose, np.float32)            # (T,7,4) x,y,z,vis
    hands = np.array(hands, np.float32)          # (T,2,21,3)
    found = np.array(found, bool)                # (T,2)
    T = len(pose)

    px = np.array([W, H, W], np.float32)         # image-space -> pixel-like units
    P = pose[..., :2] * px[:2]                   # pose: x,y only (z dropped)
    Hd = hands * px

    # 2) center & scale from shoulders, with nearest-frame fallback
    sh_ok = (np.asarray(pose_found).astype(bool)
             & (pose[:, L_SH, 3] > SHOULDER_VIS_MIN) & (pose[:, R_SH, 3] > SHOULDER_VIS_MIN))
    center = (P[:, L_SH] + P[:, R_SH]) / 2       # (T,2)
    width = np.linalg.norm(P[:, L_SH] - P[:, R_SH], axis=1)
    sh_ok &= width > 1e-3
    cs = nearest_fill(np.concatenate([center, width[:, None]], axis=1), sh_ok)
    if cs is None:
        return None
    center, width = cs[:, :2], cs[:, 2]
    P = (P - center[:, None, :]) / width[:, None, None]
    Hd[..., :2] = (Hd[..., :2] - center[:, None, None, :]) / width[:, None, None, None]
    Hd[..., 2] = Hd[..., 2] / width[:, None, None]           # z: scale only, no centering

    # 2b) format 2: assign detected hands to left/right by nearest pose wrist
    if hand_label is not None:
        Hd, found, reassigned = assign_hands(Hd, found, hand_label, P, pose[..., 3])
    else:                                                    # format 1: slots already Left/Right (MediaPipe label)
        reassigned = np.zeros((T, 2), bool)

    # 3) wrist filter (distance measured in shoulder widths, xy only)
    mask = found.copy()
    for s, wr in ((0, L_WR), (1, R_WR)):
        d = np.linalg.norm(Hd[:, s, 0, :2] - P[:, wr, :2], axis=1)
        wrist_ok = pose[:, wr, 3] >= WRIST_VIS_MIN          # filter only when the pose wrist is trustworthy
        mask[:, s] &= (d <= WRIST_MAX_SW) | ~wrist_ok
    filtered = found & ~mask                                # detected by MediaPipe but dropped by the filter
    Hd = Hd * mask[:, :, None, None]

    # 3b) live camera: put the stream on the 30 fps time axis of the training videos
    if timestamps is not None and T >= 2:
        P, Hd, mask, found, filtered, sh_ok, reassigned = resample_stream(
            timestamps, target_fps, P, Hd, mask, found, filtered, sh_ok, reassigned)
        T = len(P)

    # 4) interpolation of short gaps (masks kept per hand)
    interp = np.zeros((T, 2), bool)
    for s in (0, 1):
        Hd[:, s], mask[:, s], interp[:, s] = interpolate_gaps(Hd[:, s], mask[:, s])

    return dict(pose=P.astype(np.float32), hands=Hd.astype(np.float32),
                hand_mask=mask, hand_interp=interp, hand_filtered=filtered, shoulders_ok=sh_ok,
                found_assigned=found, hand_reassigned=reassigned)


# ----------------------------- augmentation -----------------------------
def augment(s, rng, p_flip=0.5, scale=(0.9, 1.1), rot_deg=10.0, crop=(0.8, 1.0)):
    """s: output of preprocess_sample (not modified). Returns a new dict."""
    pose, hands = s["pose"].copy(), s["hands"].copy()
    hm, hi = s["hand_mask"].copy(), s["hand_interp"].copy()
    T = len(pose)

    # temporal crop: random contiguous window of 80-100% of the length
    L = max(2, int(round(T * rng.uniform(*crop))))
    a = rng.integers(0, T - L + 1)
    sl = slice(a, a + L)
    pose, hands, hm, hi = pose[sl], hands[sl], hm[sl], hi[sl]

    # horizontal flip: mirror x, swap left/right hands and left/right pose points
    if rng.random() < p_flip:
        pose[..., 0] *= -1
        hands[..., 0] *= -1
        for i, j in FLIP_PAIRS:
            pose[:, [i, j]] = pose[:, [j, i]]
        hands, hm, hi = hands[:, ::-1].copy(), hm[:, ::-1].copy(), hi[:, ::-1].copy()

    # random scale + small in-plane rotation (about the shoulder midpoint = origin)
    k = rng.uniform(*scale)
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    c, sn = np.cos(th), np.sin(th)
    R = np.array([[c, -sn], [sn, c]], np.float32)
    pose = pose * k
    hands = hands * k
    pose = pose @ R.T
    hands[..., :2] = hands[..., :2] @ R.T
    hands = hands * hm[:, :, None, None]          # keep missing hands exactly zero
    return dict(pose=pose, hands=hands, hand_mask=hm, hand_interp=hi)


def mirror_sample(s):
    """Left-right mirror of a preprocessed sample (the flip of augment(): x -> -x, left/right pose points and hand slots swapped). Returns a new dict."""
    pose, hands = s["pose"].copy(), s["hands"].copy()
    pose[..., 0] *= -1
    hands[..., 0] *= -1
    for i, j in FLIP_PAIRS:
        pose[:, [i, j]] = pose[:, [j, i]]
    out = dict(s)
    out.update(pose=pose, hands=hands[:, ::-1].copy())
    for k in ("hand_mask", "hand_interp", "found_assigned", "hand_filtered", "hand_reassigned"):
        if k in s:
            out[k] = s[k][:, ::-1].copy()
    return out


def warp_sample(s, n):
    """Time-warp a preprocessed sample to n frames (the whole sign is stretched / squeezed to n frames, 30 fps grid).
    Pose and hands are linearly interpolated (a hand only between two frames where it is present, else the nearest frame); masks take the nearest frame."""
    T = len(s["pose"])
    n = max(2, int(n))
    if T == n:
        return s
    pos = np.linspace(0, T - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0).astype(np.float32)
    near = np.rint(pos).astype(int)
    pose = s["pose"][i0] * (1 - w)[:, None, None] + s["pose"][i1] * w[:, None, None]
    hm = s["hand_mask"]
    both = (hm[i0] & hm[i1])[:, :, None, None] if hm.dtype == bool else ((hm[i0] > 0) & (hm[i1] > 0))[:, :, None, None]
    lerp = s["hands"][i0] * (1 - w)[:, None, None, None] + s["hands"][i1] * w[:, None, None, None]
    hands = np.where(both, lerp, s["hands"][near])
    out = dict(pose=pose.astype(np.float32), hands=hands.astype(np.float32), hand_mask=hm[near], hand_interp=s["hand_interp"][near])
    return out


def fix_length(s, n=SEQ_LEN):
    """T > n: uniform subsampling. T < n: zero-pad at the end (keeps real speed). Returns arrays + frame_mask."""
    T = len(s["pose"])
    if T >= n:
        idx = np.linspace(0, T - 1, n).round().astype(int)
        pose, hands, hm = s["pose"][idx], s["hands"][idx], s["hand_mask"][idx]
        fm = np.ones(n, bool)
    else:
        pad = n - T
        pose = np.pad(s["pose"], ((0, pad), (0, 0), (0, 0)))
        hands = np.pad(s["hands"], ((0, pad), (0, 0), (0, 0), (0, 0)))
        hm = np.pad(s["hand_mask"], ((0, pad), (0, 0)))
        fm = np.concatenate([np.ones(T, bool), np.zeros(pad, bool)])
    # feature layout per frame: [pose xy x7 = 14 | L hand xyz x21 = 63 | R hand xyz x21 = 63 | hand masks L,R = 2] = 142
    x = np.concatenate([pose.reshape(n, -1), hands.reshape(n, -1), hm.astype(np.float32)], axis=1).astype(np.float32)
    return dict(x=x, hand_mask=hm.astype(np.float32), frame_mask=fm.astype(np.float32))


# ----------------------------- torch dataset -----------------------------
def feat_path(rel, base=None):
    """splits.json entry -> npz path under `base` (default FEATURES)."""
    r = Path(rel)
    return Path(base or FEATURES) / r.parent / ((r.stem if r.suffix.lower() == ".mp4" else r.name) + ".npz")


try:
    import torch
    from torch.utils.data import Dataset

    class KeypointDataset(Dataset):
        """splits.json entry -> (x[64,142], hand_mask[64,2], frame_mask[64], label)."""

        def __init__(self, rels, classes, train=False, seed=0, p_flip=0.5, features_dir=None):
            self.rels, self.train, self.p_flip = list(rels), train, p_flip
            self.features_dir = features_dir          # None -> FEATURES
            self.bad = set()                         # samples where preprocessing failed (skipped)
            self.cls = {c: i for i, c in enumerate(classes)}
            self.rng = np.random.default_rng(seed)
            self.cache = {}

        def __len__(self):
            return len(self.rels)

        def _load(self, rel):
            if rel not in self.cache:
                self.cache[rel] = preprocess_sample(feat_path(rel, self.features_dir))
            return self.cache[rel]

        def __getitem__(self, i):
            for off in range(len(self.rels)):        # skip samples without reliable shoulders
                rel = self.rels[(i + off) % len(self.rels)]
                s = self._load(rel)
                if s is not None:
                    break
                self.bad.add(rel)
            else:
                raise RuntimeError("no usable sample in this dataset")
            if self.train:
                s = augment(s, self.rng, p_flip=self.p_flip)
            o = fix_length(s)
            label = self.cls[rel.split("/")[2]]       # <person>/<split>/<sign>/<name>
            return (torch.from_numpy(o["x"]), torch.from_numpy(o["hand_mask"]),
                    torch.from_numpy(o["frame_mask"]), label)

    def load_fold(name, splits_json=ROOT / "splits" / "splits.json", p_flip=0.5):
        """name: 'holdout_01' | 'holdout_02' | 'holdout_03' | 'official_dedup'."""
        sp = json.loads(Path(splits_json).read_text(encoding="utf-8"))
        classes = sp["meta"]["classes"]
        f = sp["folds"][name] if name in sp["folds"] else sp[name]
        return {part: KeypointDataset(f[part], classes, train=(part == "train"), p_flip=p_flip)
                for part in ("train", "val", "test") if part in f}
except ImportError:  # torch only needed for the Dataset
    pass
