"""Camera quality helpers of the game: brightness measure, automatic camera tuning, software brightness correction.

 - mean_luma(bgr): mean brightness (0-255) of a frame, from a strided sample (about 0.05 ms).
 - CameraTuner: on open it asks the camera for autofocus / auto exposure / auto white balance and checks by reading the property back
   whether the driver accepted it (many webcams are fixed focus; OpenCV cannot always read back auto exposure). If the picture stays dark
   it brightens the frames in software (a lookup table, ~1 ms on 720p) toward the brightness of the KArSL videos (mean 130-144).
   The measure for the "low light" warning is taken BEFORE this correction, so the player is still told to add light.
"""
import cv2
import numpy as np

DEFAULTS = dict(preview_width=960, jpeg_quality=90, stream_fps=30, auto_tune=True, software_brightness=True, target_luma=125, max_gain=2.2)


def with_defaults(d=None):
    out = dict(DEFAULTS)
    out.update(d or {})
    return out


def mean_luma(bgr):
    g = bgr[::8, ::8].astype(np.float32)
    return float((0.114 * g[..., 0] + 0.587 * g[..., 1] + 0.299 * g[..., 2]).mean())


class CameraTuner:
    def __init__(self, cap, cfg=None):
        self.cap, self.cfg = cap, with_defaults(cfg)
        self.status = {}
        self.gain = 1.0
        self._luts = {}

    def _try(self, prop, values, name):
        """Set prop to each value in turn; 'on' when the driver reads the value back, 'accepted' when set() worked but cannot be read back,
        'unsupported' otherwise."""
        accepted = False
        for v in values:
            ok = self.cap.set(prop, v)
            back = self.cap.get(prop)
            if ok and back == v:
                self.status[name] = "on"
                return
            accepted = accepted or bool(ok and back != -1)
        self.status[name] = "accepted (not confirmed)" if accepted else "unsupported"

    def apply(self):
        """Ask the camera for autofocus, auto exposure and auto white balance. Returns {name: status}."""
        self._try(cv2.CAP_PROP_AUTOFOCUS, (1,), "autofocus")
        self._try(cv2.CAP_PROP_AUTO_EXPOSURE, (0.75, 1.0), "auto_exposure")     # 0.75 = auto on DirectShow, 1 = auto on some other drivers
        self._try(cv2.CAP_PROP_AUTO_WB, (1,), "auto_white_balance")
        self.status["software_brightness"] = "on" if self.cfg["software_brightness"] else "off"
        return dict(self.status)

    def _lut(self, gain):
        k = round(gain * 20)                                   # gains in steps of 0.05: a few tables only
        if k not in self._luts:
            self._luts[k] = np.clip(np.arange(256) * (k / 20.0), 0, 255).astype(np.uint8)
        return self._luts[k]

    def correct(self, bgr, luma):
        """The frame brightened toward target_luma when it is darker (gain smoothed, at most max_gain), else unchanged."""
        if not self.cfg["software_brightness"]:
            return bgr
        want = min(max(self.cfg["target_luma"] / max(luma, 1.0), 1.0), self.cfg["max_gain"])
        self.gain += 0.1 * (want - self.gain)
        if self.gain < 1.05:
            return bgr
        return cv2.LUT(bgr, self._lut(self.gain))


_NAMES = {}


def camera_names(timeout=8.0):
    """Names of the cameras plugged in (Windows: PnP devices of the Camera / Image class), '' when unknown. Cached. Used to tell a NEW webcam
    from the old one (src/game/settings.py camera_key), not to select a camera."""
    if "v" in _NAMES:
        return _NAMES["v"]
    names = ""
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | Sort-Object FriendlyName | "
                              "ForEach-Object { $_.FriendlyName }"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=timeout, stdin=subprocess.DEVNULL).stdout
        names = ";".join(x.strip() for x in out.splitlines() if x.strip())
    except Exception:
        names = ""
    _NAMES["v"] = names
    return names
