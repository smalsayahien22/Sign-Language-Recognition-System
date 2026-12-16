"""Local settings of the game (game_data/settings.json, not in git): the preview mode and the calibration of every camera.

    {"preview": "mirror" | "normal",
     "cameras": {"<camera key>": {"raw_mirrored": true|false|null, "flip_input": bool, "skipped": bool, "dataset_view": "...", "at": "2026-..."}}}

The camera key (camera_key()) = index + the names of the cameras plugged in + the picture size, so a NEW webcam gives a new key and the game
asks for the calibration again. The preview mode is only about the picture the player sees; it never changes the frame the model gets.
"""
import json
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SETTINGS = ROOT / "game_data" / "settings.json"
PREVIEW_MODES = ("mirror", "normal")


def camera_key(index, size, names=""):
    """Stable identity of a camera setup: index, the plugged-in camera names (Windows), and the picture size."""
    return f"{int(index)}|{names or '-'}|{int(size[0])}x{int(size[1])}"


class SettingsStore:
    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_SETTINGS)
        self.data = dict(preview="mirror", cameras={})
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if d.get("preview") in PREVIEW_MODES:
                    self.data["preview"] = d["preview"]
                if isinstance(d.get("cameras"), dict):
                    self.data["cameras"] = d["cameras"]
            except (OSError, ValueError):
                pass                                         # a broken file = defaults (it is rewritten on the next change)

    @property
    def preview(self):
        return self.data["preview"]

    def set_preview(self, mode):
        if mode not in PREVIEW_MODES:
            raise ValueError(f"preview must be one of {PREVIEW_MODES}")
        self.data["preview"] = mode
        self.save()

    def camera(self, key):
        return self.data["cameras"].get(key)

    def set_camera(self, key, **fields):
        self.data["cameras"][key] = dict(fields, at=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.save()

    def forget_camera(self, key):
        self.data["cameras"].pop(key, None)
        self.save()

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)
