"""Position box of the game: is the player sitting where the KArSL signers sat? Pure logic (no camera, no cv2).

Checked every frame from the pose landmarks:
  0. enough light: the smoothed mean brightness of the camera picture (0-255, before any correction) is at least `low_light_luma`
     (70; the KArSL videos are 130-144); the warning clears at `low_light_clear` (80), so it does not flicker
  1. both shoulders detected (in at least `shoulders_min_fraction` of the last `shoulders_window` frames)
  2. shoulder width relative to the frame HEIGHT: not smaller than the KArSL p5 (minus `width_margin`) and not larger than
     `width_max_h` (0.45). The keypoints are normalised by the shoulder width, so the distance itself does not matter for the model;
     what matters is that everything the sign needs is in the picture, hence the next three checks instead of a narrow width range.
     (The height is used because a webcam is 4:3 or 16:9 and KArSL 16:9.)
  3. both elbows visible and inside the frame
  4. room above the head (head top = nose minus 0.40 shoulder widths, at least `headroom_min` of the frame height from the top edge)
  5. both wrists inside the frame
  6. the middle of the shoulders near the middle of the picture (x within center_x_tol of center_x_target, y inside the KArSL range
     widened by center_y_margin)
The position of the shoulders is judged as the player SEES it (the picture is a mirror), so "move right" means: move to your right.
Values are smoothed (exponential average), the limits come from game_config.json ("position") and pose_targets.json.
"""
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

TARGETS = Path(__file__).with_name("pose_targets.json")

MESSAGES = {
    "ok": "تمام، ابقَ هيك",
    "low_light": "الإضاءة ضعيفة، زيّد الإضاءة",
    "no_shoulders": "خلّي كتافك ظاهرين",
    "too_far": "قرّب شوي",
    "too_close": "ارجع لورا",
    "no_elbows": "خلّي كوعينك ظاهرين",
    "no_headroom": "اترك مسافة فوق راسك",
    "wrists_out": "خلّي إيديك ضمن الصورة",
    "move_right": "تحرّك لليمين",
    "move_left": "تحرّك لليسار",
    "too_low": "اجلس أعلى شوي",
    "too_high": "انزل شوي",
}


@dataclass(frozen=True)
class Readiness:
    ok: bool
    code: str
    message: str
    width_h: float = 0.0        # shoulder width / frame height (smoothed), 0 = unknown
    width_w: float = 0.0        # shoulder width / frame width (for the diagnostics)
    cx: float = 0.0             # middle of the shoulders, as displayed (mirror), fraction of the frame width
    cy: float = 0.0             # fraction of the frame height
    luma: float = 0.0           # smoothed mean brightness of the picture (0 = not measured)

    def to_dict(self):
        return dict(ok=self.ok, code=self.code, message=self.message, width_h=round(self.width_h, 3), width_w=round(self.width_w, 3),
                    cx=round(self.cx, 3), cy=round(self.cy, 3), luma=round(self.luma, 1))


def load_targets(path=None):
    return json.loads(Path(path or TARGETS).read_text(encoding="utf-8"))


class ReadinessChecker:
    def __init__(self, targets=None, position=None):
        t = targets or load_targets()
        p = dict(width_margin=0.10, center_x_target=0.5, center_x_tol=0.12, center_y_margin=0.08, smooth=0.3,
                 shoulders_window=10, shoulders_min_fraction=0.8)
        p.update(position or {})
        self.p = p
        w, y = t["shoulder_width_rel_height"], t["shoulder_mid_y"]
        self.w_lo = w["p5"] * (1 - p["width_margin"])
        self.w_hi = p.get("width_max_h", w["p95"] * (1 + p["width_margin"]))
        self.y_lo, self.y_hi = y["p5"] - p["center_y_margin"], y["p95"] + p["center_y_margin"]
        self.silhouette = dict(      # for the page: the pose to take, as fractions of the frame (height units for the sizes)
            cx=p["center_x_target"], cy=y["p50"], shoulder_width_h=w["p50"], nose_dx_sw=t["nose_dx_sw"]["p50"],
            nose_dy_sw=t["nose_dy_sw"]["p50"], width_range_h=[self.w_lo, self.w_hi])
        self.reset()

    def reset(self):
        self._vis = deque(maxlen=int(self.p["shoulders_window"]))
        self._w = self._cx = self._cy = self._ww = None
        self._luma, self._dark = None, False

    def _ema(self, old, new):
        a = self.p["smooth"]
        return new if old is None else (1 - a) * old + a * new

    def update(self, shoulders, width_h=0.0, cx=0.0, cy=0.0, width_w=0.0, elbows_ok=True, headroom=1.0, wrists_in=True, luma=None, mirrored_view=True):
        """shoulders: both detected in this frame; width_h / width_w: shoulder width in pixels / frame height / frame width;
        cx, cy: middle of the shoulders as fractions of the DISPLAYED (mirrored) frame; elbows_ok: both elbows visible and inside the frame;
        headroom: distance from the top of the head to the top edge (fraction of the frame height); wrists_in: both wrists inside;
        luma: mean brightness of this frame (0-255), None = not measured (no light check);
        mirrored_view: the player sees a mirror picture (default). In a normal camera view left and right are the other way round, so the
        'move right / move left' messages are swapped."""
        if luma is not None:
            self._luma = luma if self._luma is None else 0.9 * self._luma + 0.1 * luma
            lo, hi = self.p.get("low_light_luma", 70), self.p.get("low_light_clear", 80)
            self._dark = self._luma < lo or (self._dark and self._luma < hi)
        self._vis.append(bool(shoulders))
        if self._dark:
            return self._r("low_light")
        if shoulders:
            self._w, self._ww = self._ema(self._w, width_h), self._ema(self._ww, width_w)
            self._cx, self._cy = self._ema(self._cx, cx), self._ema(self._cy, cy)
        frac = sum(self._vis) / max(len(self._vis), 1)
        if self._w is None or frac < self.p["shoulders_min_fraction"] or len(self._vis) < min(3, self._vis.maxlen):
            return self._r("no_shoulders")
        if self._w < self.w_lo:
            return self._r("too_far")
        if self._w > self.w_hi:
            return self._r("too_close")
        if not elbows_ok:
            return self._r("no_elbows")
        if headroom < self.p.get("headroom_min", 0.03):
            return self._r("no_headroom")
        if not wrists_in:
            return self._r("wrists_out")
        tx, tol = self.p["center_x_target"], self.p["center_x_tol"]
        if self._cx < tx - tol:                      # mirror view: the player is too far left on the screen: go right (normal view: the other way)
            return self._r("move_right" if mirrored_view else "move_left")
        if self._cx > tx + tol:
            return self._r("move_left" if mirrored_view else "move_right")
        if self._cy > self.y_hi:
            return self._r("too_low")
        if self._cy < self.y_lo:
            return self._r("too_high")
        return self._r("ok")

    def _r(self, code):
        return Readiness(code == "ok", code, MESSAGES[code], self._w or 0.0, self._ww or 0.0, self._cx or 0.0, self._cy or 0.0, self._luma or 0.0)
