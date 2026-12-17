"""The cameras plugged in, by NAME (the index changes when a camera is unplugged and plugged again), and the choice of the camera to use.

  enumerate_cameras_info()  ->  [CameraInfo(index, name, builtin, ...)]     (Windows / MSMF: names from `cv2-enumerate-cameras`, built-in or external
                                                                            from the Windows removal policy of the device: 1 = cannot be removed = built in)
  pick_camera(cameras, cli, saved)  ->  (CameraInfo, reason)                 the rule below

Rule (pick_camera):
  1. `--camera` on the command line: a number = that index, a text = the camera whose name is (or contains) the text. Wins for this run. A name
     that is not found is an error that lists the names.
  2. the camera the player chose in the settings (remembered BY NAME; when it is not plugged in the game falls back to the rule below and tells so);
  3. else an external camera if one is plugged in (the laptop's built-in camera is the last choice);
  4. else the first camera.
The calibration (calibration.py) is stored per camera name (settings.camera_key), so another camera asks for its own calibration.
"""
import re
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str
    builtin: object = None      # True: built into the computer, False: plugged in, None: unknown
    backend: int = 0            # OpenCV backend of the index (CAP_MSMF on Windows), 0 = default
    vid: int = 0
    pid: int = 0

    def to_dict(self):
        return dict(index=self.index, name=self.name, builtin=self.builtin)


# ----------------------------------------------------------------------------- built-in or external (Windows)
PNP_SCRIPT = ("Get-PnpDevice -PresentOnly -Class Camera,Image -ErrorAction SilentlyContinue | ForEach-Object { "
              "$p = (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_RemovalPolicy -ErrorAction SilentlyContinue).Data; "
              "\"$($_.InstanceId)|$p\" }")
_POLICY_CACHE = {}


def parse_removal_policies(text):
    """'USB\\VID_13D3&PID_56A2&MI_00\\6&C91C3A9&0&0000|1' lines -> {(vid, pid): True if built in (policy 1 = ExpectNoRemoval), False if removable}."""
    out = {}
    for line in str(text).splitlines():
        m = re.search(r"VID_([0-9A-Fa-f]{4})&PID_([0-9A-Fa-f]{4}).*\|\s*(\d*)\s*$", line)
        if m and m.group(3):
            out[(int(m.group(1), 16), int(m.group(2), 16))] = m.group(3) == "1"
    return out


def removal_policies(timeout=10.0):
    """One PowerShell call (cached per run): {(vid, pid): builtin}. Empty when it cannot be asked (not Windows, no PowerShell)."""
    if "v" not in _POLICY_CACHE:
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", PNP_SCRIPT], capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=timeout, stdin=subprocess.DEVNULL).stdout
            _POLICY_CACHE["v"] = parse_removal_policies(out)
        except Exception:
            _POLICY_CACHE["v"] = {}
    return _POLICY_CACHE["v"]


def enumerate_cameras_info(backend=None, lister=None, policies=None):
    """The cameras with index (valid for `backend`), name and built-in / external. `lister` / `policies` can be given (tests)."""
    if lister is None:
        try:
            import cv2
            from cv2_enumerate_cameras import enumerate_cameras
            backend = cv2.CAP_MSMF if backend is None else backend
            lister = lambda: list(enumerate_cameras(backend))
        except Exception:
            return []                                           # no names available: the caller uses index 0 (see Engine)
    pol = removal_policies() if policies is None else policies
    out = []
    for c in lister():
        out.append(CameraInfo(int(c.index), str(c.name), pol.get((c.vid, c.pid)), int(getattr(c, "backend", 0) or 0), int(c.vid or 0), int(c.pid or 0)))
    return sorted(out, key=lambda c: c.index)


# ----------------------------------------------------------------------------- the choice
def find_by_name(cameras, text):
    """The camera whose name equals `text` (case-insensitive), else the first whose name contains it. None when there is none."""
    t = str(text).strip().lower()
    for c in cameras:
        if c.name.lower() == t:
            return c
    return next((c for c in cameras if t and t in c.name.lower()), None)


def pick_camera(cameras, cli=None, saved=None, prefer_external=True):
    """(CameraInfo | None, reason, missing_saved). reason: 'cli' | 'saved' | 'external' | 'first' | 'none'. missing_saved: the remembered name that is not plugged in."""
    if cli is not None:
        if isinstance(cli, int) or str(cli).strip().isdigit():
            i = int(cli)
            c = next((c for c in cameras if c.index == i), None) or CameraInfo(i, f"camera {i}")
            return c, "cli", None
        c = find_by_name(cameras, cli)
        if c is None:
            names = ", ".join(f"'{x.name}'" for x in cameras) or "none found"
            raise ValueError(f"camera '{cli}' not found; plugged in: {names}")
        return c, "cli", None
    missing = None
    if saved:
        c = next((c for c in cameras if c.name == saved), None)
        if c is not None:
            return c, "saved", None
        missing = saved
    if not cameras:
        return None, "none", missing
    if prefer_external:
        ext = next((c for c in cameras if c.builtin is False), None)
        if ext is not None:
            return ext, "external", missing
    return cameras[0], "first", missing
