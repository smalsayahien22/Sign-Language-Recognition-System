"""Camera calibration of the game: is the RAW picture of this camera mirrored (the driver flips it)?

The player is asked to raise the RIGHT hand above the head for `hold_seconds`. The pose of the RAW frame (never flipped) tells the side:
MediaPipe pose names the points by their place in the picture for a person facing the camera (slot 'L' = the shoulder / wrist on the right half of
the picture, slot 'R' = on the left half). A camera that shows the scene like a camera does (not mirrored) puts the player's right hand on the LEFT
half of the picture: slot 'R'. A camera whose driver mirrors the picture (selfie view) puts it on the right half: slot 'L'.

    raised slot 'R'  ->  raw picture normal       (right hand on the left half)
    raised slot 'L'  ->  raw picture mirrored     (right hand on the right half)

What the model needs depends on the picture convention of the KArSL videos (`dataset_view`, game_config.json "calibration"): measured with the
signs 'right' / 'left' (scripts/dataset_handedness_check.py, docs/evidence/camera_orientation.md) the dataset is MIRRORED (the signer's right hand is on
the right half), so a normal camera needs the frame flipped before MediaPipe and a driver-mirrored camera does not. With dataset_view "normal" it is the
other way round. Pure logic, no camera: the engine feeds update() with the pose of every raw frame.
"""
from dataclasses import dataclass

L_SH, R_SH, NOSE, L_WR, R_WR = 1, 2, 0, 5, 6          # pose landmark indices (7-point pose of the project)

HINTS = {
    "no_person": "اجلس قدام الكاميرا وخلّي كتافك ظاهرين",
    "face_camera": "واجه الكاميرا",
    "raise_right": "ارفع إيدك اليمين فوق راسك",
    "one_hand": "ارفع إيد وحدة بس (اليمين)",
    "keep_up": "ممتاز، خلّيها فوق…",
}


def raw_is_mirrored(raised_slot):
    """The player raised the RIGHT hand: slot 'L' (right half of the picture) means the raw picture is mirrored."""
    if raised_slot not in ("L", "R"):
        raise ValueError(raised_slot)
    return raised_slot == "L"


def needs_flip(raw_mirrored, dataset_view="mirrored"):
    """Flip the frame before MediaPipe so that it has the picture convention of the dataset?"""
    if dataset_view not in ("mirrored", "normal"):
        raise ValueError(dataset_view)
    return (not raw_mirrored) if dataset_view == "mirrored" else bool(raw_mirrored)


def raised_slot(pose, wh, vis_min=0.5, up_margin=0.3):
    """Which wrist is above the head in one frame: ('L' | 'R' | None, hint code). pose: (7, 4) = x, y, z, visibility of the RAW frame (fractions of
    the width / height), wh: (width, height) in pixels. A wrist counts as raised when it is higher than the nose by at least `up_margin` shoulder
    widths; the other wrist must stay below the shoulder line (only one hand up)."""
    W, H = float(wh[0]), float(wh[1])
    if min(pose[L_SH, 3], pose[R_SH, 3], pose[NOSE, 3]) < vis_min:
        return None, "no_person"
    sw = abs(float(pose[L_SH, 0] - pose[R_SH, 0])) * W
    if sw < 1e-3:
        return None, "no_person"
    if pose[L_SH, 0] <= pose[R_SH, 0]:                      # a person facing the camera: the 'L' shoulder is on the right half
        return None, "face_camera"
    nose_y = float(pose[NOSE, 1]) * H
    sh_y = float((pose[L_SH, 1] + pose[R_SH, 1]) / 2) * H
    up = {}
    for slot, wr in (("L", L_WR), ("R", R_WR)):
        vis = pose[wr, 3] >= vis_min * 0.6
        y = float(pose[wr, 1]) * H
        up[slot] = vis and y < nose_y - up_margin * sw
    down = {slot: (pose[wr, 3] < vis_min * 0.6) or float(pose[wr, 1]) * H > sh_y for slot, wr in (("L", L_WR), ("R", R_WR))}
    if up["L"] and up["R"]:
        return None, "one_hand"
    for slot, other in (("L", "R"), ("R", "L")):
        if up[slot]:
            return (slot, "keep_up") if down[other] else (None, "one_hand")
    return None, "raise_right"


@dataclass
class CalibrationState:
    stage: str = "waiting"           # waiting | holding | done
    progress: float = 0.0            # 0..1 of the hold time
    hint: str = "raise_right"
    message: str = HINTS["raise_right"]
    slot: str = ""                   # the slot that was held up
    raw_mirrored: object = None      # result: True / False (None until done)
    flip_input: object = None

    def to_dict(self):
        return dict(stage=self.stage, progress=round(self.progress, 3), hint=self.hint, message=self.message, slot=self.slot,
                    raw_mirrored=self.raw_mirrored, flip_input=self.flip_input)


class HandRaiseCalibrator:
    def __init__(self, hold_seconds=2.0, gap_seconds=0.4, dataset_view="mirrored"):
        self.hold, self.gap, self.dataset_view = float(hold_seconds), float(gap_seconds), dataset_view
        self.reset()

    def reset(self):
        self.state = CalibrationState()
        self._slot, self._held, self._last_t, self._missing = None, 0.0, None, 0.0

    def update(self, pose, pose_found, wh, t):
        """One raw frame (pose array, whether a pose was found, (width, height), timestamp in seconds). Returns the CalibrationState."""
        s = self.state
        if s.stage == "done":
            return s
        dt = 0.0 if self._last_t is None else max(min(t - self._last_t, 0.5), 0.0)
        self._last_t = t
        slot, hint = raised_slot(pose, wh) if pose_found else (None, "no_person")
        if slot is not None and slot == self._slot:
            self._held += dt
            self._missing = 0.0
        elif slot is not None:                                # a different hand than before: start again
            self._slot, self._held, self._missing = slot, 0.0, 0.0
        else:
            self._missing += dt
            if self._missing > self.gap:
                self._slot, self._held = None, 0.0
        s.hint, s.message = hint, HINTS[hint]
        s.progress = min(self._held / self.hold, 1.0)
        s.stage = "holding" if self._slot is not None and self._held > 0 else "waiting"
        if self._held >= self.hold:
            s.slot, s.stage, s.progress = self._slot, "done", 1.0
            s.raw_mirrored = raw_is_mirrored(self._slot)
            s.flip_input = needs_flip(s.raw_mirrored, self.dataset_view)
            s.message = "الكاميرا الخام: " + ("معكوسة" if s.raw_mirrored else "طبيعية") + (" ← رح نعكسها قبل المودل" if s.flip_input else " ← بدون عكس")
        return s
