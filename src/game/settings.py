"""Local settings of the game (game_data/settings.json, not in git): the preview mode and the calibration of every camera.

    {"preview": "mirror" | "normal",
     "sentence_mode": "word_by_word" | "continuous" | null,   how the sentences world records (null = the default of game_config.json)
     "ai_order": false,                                    "ترتيب الجملة بالذكاء الاصطناعي" (Ollama on this computer, optional, off by default)
     "auto_speak": false,                                  speak every word when it appears (off by default; never during the countdown / recording)
     "camera_name": "UGREEN Camera",                       the camera the player chose, BY NAME (the index changes when it is unplugged)
     "cameras": {"<camera key>": {"raw_mirrored": true|false|null, "flip_input": bool, "skipped": bool, "dataset_view": "...", "at": "2026-..."}}}

The camera key (camera_key()) = the camera NAME + the picture size (not the index), so another camera gives another key and the game asks for
its calibration, and the same camera keeps its calibration when its index changes. The preview mode is only about the picture the player sees; it never changes the frame the model gets.
"""
import json
import os
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SETTINGS = ROOT / "game_data" / "settings.json"
PREVIEW_MODES = ("mirror", "normal")
SENTENCE_MODES = ("word_by_word", "continuous")


def camera_key(name, size):
    """Stable identity of a camera setup: its name and the picture size (never the index)."""
    return f"{name or '-'}|{int(size[0])}x{int(size[1])}"


class SettingsStore:
    def __init__(self, path=None):
        self.path = Path(path or DEFAULT_SETTINGS)
        self.data = dict(preview="mirror", camera_name=None, cameras={}, sentence_mode=None, auto_speak=False, ai_order=False)
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if d.get("preview") in PREVIEW_MODES:
                    self.data["preview"] = d["preview"]
                if d.get("sentence_mode") in SENTENCE_MODES:
                    self.data["sentence_mode"] = d["sentence_mode"]
                if isinstance(d.get("ai_order"), bool):
                    self.data["ai_order"] = d["ai_order"]
                if isinstance(d.get("auto_speak"), bool):
                    self.data["auto_speak"] = d["auto_speak"]
                if isinstance(d.get("camera_name"), str) and d["camera_name"]:
                    self.data["camera_name"] = d["camera_name"]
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

    @property
    def sentence_mode(self):
        return self.data.get("sentence_mode")

    def set_sentence_mode(self, mode):
        if mode not in SENTENCE_MODES:
            raise ValueError(f"sentence mode must be one of {SENTENCE_MODES}")
        self.data["sentence_mode"] = mode
        self.save()

    @property
    def ai_order(self):
        return bool(self.data.get("ai_order", False))

    def set_ai_order(self, on):
        if not isinstance(on, bool):
            raise ValueError("ai_order must be true or false")
        self.data["ai_order"] = on
        self.save()

    @property
    def auto_speak(self):
        return bool(self.data.get("auto_speak", False))

    def set_auto_speak(self, on):
        if not isinstance(on, bool):
            raise ValueError("auto_speak must be true or false")
        self.data["auto_speak"] = on
        self.save()

    @property
    def camera_name(self):
        return self.data["camera_name"]

    def set_camera_name(self, name):
        self.data["camera_name"] = str(name) if name else None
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
