"""Pure logic of live_demo.py (numpy only: no cv2 / mediapipe / torch, so it is unit-tested on generated data).

  motion_signal()  per-frame "how high is each wrist, how fast do the hands move", in shoulder widths
  RestCalibrator   hands relaxed for a moment -> sets the level for "raised"
  AutoSegmenter    starts a sign when a hand is raised AND moving, ends it when both hands are low or the motion stops
  ManualSegmenter  start / end of the sign are given by the user (space bar in the demo)
  stack_frames()   list of per-frame detections -> arrays with the layout of the extracted .npz files (format 2)
  Sentence         the sentence under the camera: add a word only above a confidence threshold, undo, clear

Coordinates: image y grows downwards, so a RAISED hand has a SMALL "drop" (wrist y minus shoulder-line y, divided by the shoulder width).
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

# index inside the 7 saved pose points (same as prepare_data): 0 nose, 1/2 shoulders, 3/4 elbows, 5/6 wrists
L_SH, R_SH, L_WR, R_WR = 1, 2, 5, 6
VIS_MIN = 0.5


def motion_signal(pose, hands, found, wh, prev=None, dt=None):
    """Per-frame signal for the automatic segmentation.
    pose (7,4) raw MediaPipe values (x, y, z, visibility), hands (2,21,3), found (2,) bool, wh = (width, height) of the frame.
    Returns (drop, state, speed):
      drop  (2,) = (wrist y - shoulder-line y) / shoulder width for [left, right]; NaN when the wrist or a shoulder is not
            visible. Small = hand high (image y grows downwards).
      state = what the next call needs as `prev`.
      speed = how fast the hands move since `prev`, in shoulder widths per 1/30 s: the larger of the wrist displacement and the
            mean displacement of the 21 hand points (so finger-only signs, where the wrist hardly moves, still count).
            dt = seconds since the previous frame; with it the speed does not depend on the camera frame rate
            (None: the frames are 1/30 s apart)."""
    px = np.array([wh[0], wh[1]], np.float32)
    P = np.asarray(pose, np.float32)
    xy = P[:, :2] * px
    vis = P[:, 3]
    nan_state = dict(wr=np.full((2, 2), np.nan, np.float32), hp=np.full((2, 21, 2), np.nan, np.float32))
    if vis[L_SH] < VIS_MIN or vis[R_SH] < VIS_MIN:
        return np.full(2, np.nan, np.float32), nan_state, 0.0
    width = float(np.linalg.norm(xy[L_SH] - xy[R_SH]))
    if width < 1e-3:
        return np.full(2, np.nan, np.float32), nan_state, 0.0
    centre = (xy[L_SH] + xy[R_SH]) / 2
    wr = (xy[[L_WR, R_WR]] - centre) / width
    ok = vis[[L_WR, R_WR]] >= VIS_MIN
    drop = np.where(ok, wr[:, 1], np.nan).astype(np.float32)
    wr = np.where(ok[:, None], wr, np.nan).astype(np.float32)
    hp = np.where(np.asarray(found, bool)[:, None, None], np.asarray(hands, np.float32)[:, :, :2] * px / width, np.nan)
    state = dict(wr=wr, hp=hp.astype(np.float32))
    speed = 0.0
    if prev is not None:
        d = [np.linalg.norm(wr - prev["wr"], axis=1), np.linalg.norm(hp - prev["hp"], axis=2).mean(1)]
        v = np.concatenate(d)
        if np.isfinite(v).any():
            speed = float(np.nanmax(v))
            if dt is not None and dt > 1e-4:
                speed *= (1.0 / 30.0) / dt
    return drop, state, speed


def hands_out_of_frame(pose, hands, found, pose_found=True, margin=0.01):
    """True when a hand is (partly) outside the picture on the left, the right or the TOP: a pose wrist beyond the border (MediaPipe
    still returns the coordinates, with a low visibility, when the wrist is outside) or a detected hand with a point outside.
    The BOTTOM edge is ignored on purpose: in 23% of the KArSL videos the resting hand is cut by the bottom edge all the time (checked on 1500
    videos; with the bottom edge counted a quarter of the dataset would be rejected, without it 0.6%), and a resting hand does not matter.
    pose (7,4), hands (2,21,3), found (2,). Unknown (no pose) counts as inside."""
    if not pose_found:
        return False
    w = np.asarray(pose, np.float32)[[L_WR, R_WR], :2]
    if ((w[:, 0] < margin) | (w[:, 0] > 1 - margin) | (w[:, 1] < margin)).any():
        return True
    for k in range(2):
        if bool(found[k]):
            h = np.asarray(hands, np.float32)[k, :, :2]
            if ((h[:, 0] < 0.0) | (h[:, 0] > 1.0) | (h[:, 1] < 0.0)).any():
                return True
    return False


class HandMotionTracker:
    """Which hand moves more (over the last `window` frames): path length of the two pose wrists, in shoulder widths.
    'left'/'right' are the LEFT/RIGHT of the person in the frame the model sees (the dataset signers move mostly the left)."""

    def __init__(self, window=20):
        self.w = deque(maxlen=window)
        self._prev = None

    def push(self, wrists):
        """wrists (2,2) from motion_signal()['wr'] (NaN when not visible)."""
        wrists = np.asarray(wrists, np.float32)
        if self._prev is not None:
            d = np.linalg.norm(wrists - self._prev, axis=1)
            self.w.append(np.where(np.isfinite(d), d, 0.0))
        self._prev = wrists

    def moving_hand(self, min_path=0.15):
        """'left', 'right', or None when neither hand moved at least min_path shoulder widths in the window."""
        if not self.w:
            return None
        tot = np.sum(self.w, axis=0)
        return None if tot.max() < min_path else ("left" if tot[0] >= tot[1] else "right")


class FpsMeter:
    """Frame rate from timestamps (seconds) of the last `window` frames."""

    def __init__(self, window=30):
        self.t = deque(maxlen=window)

    def add(self, ts):
        self.t.append(float(ts))

    @property
    def fps(self):
        return (len(self.t) - 1) / (self.t[-1] - self.t[0]) if len(self.t) >= 2 and self.t[-1] > self.t[0] else 0.0


class RestCalibrator:
    """Hands relaxed for a moment -> the level for 'raised': a margin above the resting hands.
    (The dataset signers' resting hand is about 1.0 shoulder widths below the shoulder line, signing hands about 0.2.)
    start(); then push(drop) every frame; push() returns the new raise level when n_frames frames were collected."""

    def __init__(self, n_frames=45, margin=0.4):
        self.n, self.margin = n_frames, margin
        self.running = False
        self.vals = []

    def start(self):
        self.running, self.vals = True, []

    def push(self, drop):
        if not self.running:
            return None
        d = np.asarray(drop, np.float32)
        if np.isfinite(d).any():
            self.vals.append(float(np.nanmin(d)))              # the higher of the two hands
        if len(self.vals) >= self.n:
            self.running = False
            return float(np.median(self.vals)) - self.margin
        return None


@dataclass
class AutoParams:
    raise_level: float = 0.7   # a hand is "raised" when its wrist is less than this many shoulder widths below the shoulder line
                               # (resting hands of the dataset signers: ~1.0; signing hands: ~0.2; press r in the demo to calibrate)
    move_thr: float = 0.01     # shoulder widths per frame; below this the hands count as still (rest jitter is ~0.005)
    start_frames: int = 3      # consecutive frames "raised and moving" to start a sign
    end_frames: int = 6        # consecutive frames with both hands low to end it
    still_frames: int = 20     # consecutive frames without motion to end it (0.7 s at 30 fps: pauses inside a sign are allowed)
    min_frames: int = 8        # shorter segments are discarded (noise)
    max_frames: int = 150      # a sign is cut here at the latest
    pre_roll: int = 4          # frames kept from before the start


class AutoSegmenter:
    """push(frame, drop, speed) -> a finished segment (list of frames) or None. `frame` is any object (kept as is)."""

    def __init__(self, p=None):
        self.p = p or AutoParams()
        self.reset()

    def reset(self):
        self.recording = False
        self._pre = deque(maxlen=self.p.pre_roll)
        self._seg = []
        self._run_start = 0
        self._run_low = 0
        self._run_still = 0

    def toggle(self):                       # same interface as ManualSegmenter; automatic mode ignores it
        return None

    def flush(self):
        """End of a video file: the sign that is still being recorded is finished."""
        seg = self._seg if self.recording else []
        self.reset()
        return seg if len(seg) >= self.p.min_frames else None

    def push(self, frame, drop, speed):
        p = self.p
        drop = np.asarray(drop, np.float32)
        raised = bool(np.any(np.isfinite(drop) & (drop < p.raise_level)))
        moving = speed > p.move_thr
        if not self.recording:
            self._run_start = self._run_start + 1 if (raised and moving) else 0
            if self._run_start >= p.start_frames:
                self._seg = list(self._pre) + [frame]
                self.recording = True
                self._run_low = self._run_still = 0
            else:
                self._pre.append(frame)
            return None
        self._seg.append(frame)
        self._run_low = 0 if raised else self._run_low + 1
        self._run_still = 0 if moving else self._run_still + 1
        end = None
        if self._run_low >= p.end_frames:
            end = self._run_low
        elif self._run_still >= p.still_frames:
            end = self._run_still
        elif len(self._seg) >= p.max_frames:
            end = 0
        if end is None:
            return None
        keep = max(0, len(self._seg) - max(0, end - 2))     # drop the idle tail, keep 2 frames of it
        seg = self._seg[:keep]
        self.reset()
        return seg if len(seg) >= p.min_frames else None


def core_by_height(drops, offset=0.15, min_frames=8):
    """The part of a cut sign where the hands are really up: from the first to the last frame whose hand height (the `drop` of motion_signal, the higher hand, in shoulder
    widths below the shoulder line) is within `offset` of the MEDIAN height of the sign. The hands rising from rest and going back down are cut off, and so is the time the
    player waits with the hands up (a player's sign is 2-3x longer than a dataset sign because of those parts). Returns (start, end) as slice bounds, or None when the sign is too
    short / has no usable heights / would be cut below `min_frames` (then the sign is kept as it is).
    Measured on 34 words of real attempts: top-1 30 -> 32 of 34, free translation 6 -> 7 exact sentences of 12 (docs/evidence/sentence_eval.md)."""
    d = np.asarray(drops, np.float32)
    ok = np.isfinite(d)
    if len(d) < 2 * min_frames or ok.sum() < min_frames:
        return None
    idx = np.where(ok & (d <= np.median(d[ok]) + float(offset)))[0]
    if len(idx) < min_frames:
        return None
    a, b = int(idx[0]), int(idx[-1]) + 1
    return (a, b) if b - a >= min_frames and (a > 0 or b < len(d)) else None


def personal_raise_level(drops, scale=0.7, lo=0.3, hi=0.9, default=0.7, min_frames=20):
    """The level of 'raised' from the player's own relaxed hands (instead of the fixed 0.7): `scale` x the median height of the higher hand while the hands are relaxed
    (drops = the (2,) drop of every frame of the countdown), kept between lo and hi. A relaxed hand of the dataset signers is ~1.0 below the shoulder line -> 0.7 (the old
    level); a player whose relaxed hands hang at 0.69 gets 0.48, so lowering the hands between two words is seen. Too few frames / hands not seen -> default."""
    vals = []
    for d in drops:
        d = np.asarray(d, np.float32)
        if np.isfinite(d).any():
            vals.append(float(np.nanmin(d)))
    if len(vals) < min_frames:
        return default
    return float(min(hi, max(lo, scale * float(np.median(vals)))))


def params_in_seconds(fps, raise_level=0.7, move_thr=0.015, start_s=0.1, end_s=0.3, still_s=0.9, min_s=0.3, pre_s=0.15, max_s=8.0):
    """AutoParams whose times are given in SECONDS and converted with the real frame rate of the camera (a camera of 22 fps made every limit in frames 1.35x longer in time).
    move_thr is already per 1/30 s (motion_signal), so it does not depend on the frame rate."""
    fps = max(5.0, float(fps))
    fr = lambda sec, lowest: max(lowest, int(math.ceil(sec * fps - 1e-9)))
    return AutoParams(raise_level=raise_level, move_thr=move_thr, start_frames=fr(start_s, 2), end_frames=fr(end_s, 2), still_frames=fr(still_s, 3), min_frames=fr(min_s, 4),
                      max_frames=fr(max_s, 30), pre_roll=fr(pre_s, 1))


class ManualSegmenter:
    """The user marks the start and the end of the sign (space bar). toggle() starts/stops; push() collects frames."""

    def __init__(self, min_frames=8, max_frames=300):
        self.min_frames, self.max_frames = min_frames, max_frames
        self.recording = False
        self._seg = []

    def toggle(self):
        if not self.recording:
            self.recording, self._seg = True, []
            return None
        self.recording = False
        seg, self._seg = self._seg, []
        return seg if len(seg) >= self.min_frames else None

    def flush(self):
        return self.toggle() if self.recording else None

    def push(self, frame, drop=None, speed=None):
        if self.recording:
            self._seg.append(frame)
            if len(self._seg) >= self.max_frames:
                return self.toggle()
        return None


def stack_frames(frames, wh, fps=30.0):
    """frames: list of dicts with pose (7,4), hands (2,21,3), score (2,), found (2,), label (2,), pose_found (bool) and
    optionally t (capture time in seconds). Returns the same arrays extract_keypoints.extract() writes into the .npz files
    (format 2); with timestamps also `timestamps` (T,) and `fps` = the REAL mean frame rate (T-1)/(duration)."""
    ts = None
    if all("t" in f for f in frames) and len(frames) >= 2:
        ts = np.array([f["t"] for f in frames], np.float64)
        if ts[-1] > ts[0]:
            fps = (len(ts) - 1) / (ts[-1] - ts[0])
    out = dict(pose=np.stack([f["pose"] for f in frames]).astype(np.float32),
                hands=np.stack([f["hands"] for f in frames]).astype(np.float32),
                hand_score=np.stack([f["score"] for f in frames]).astype(np.float32),
                hand_found=np.stack([f["found"] for f in frames]).astype(bool),
                hand_label=np.stack([f["label"] for f in frames]).astype(np.int8),
                pose_found=np.array([f["pose_found"] for f in frames], bool),
                frame_wh=np.array(wh), fps=np.float32(fps))
    if ts is not None:
        out["timestamps"] = ts
    return out


class Sentence:
    """Words under the camera. A word is added only when its confidence >= min_conf."""

    def __init__(self, min_conf=0.4):
        self.min_conf = min_conf
        self.words = []                     # list of (class_id, confidence)

    def add(self, class_id, conf):
        if conf < self.min_conf:
            return False
        self.words.append((class_id, float(conf)))
        return True

    def undo(self):
        return self.words.pop() if self.words else None

    def clear(self):
        self.words = []

    def text(self, names, lang="ar"):
        """names: {class_id: (arabic, english)}"""
        k = 0 if lang == "ar" else 1
        return " ".join(str(names.get(c, (c, c))[k]) for c, _ in self.words)
