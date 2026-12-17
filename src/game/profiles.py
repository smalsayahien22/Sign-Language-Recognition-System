"""Player profiles of the game (game_data/profiles.json, not in git) and the attempt history of every player.

    profiles.json   {"version": 1, "last_id": "<id of the player who played last>", "legacy_adopted": bool,
                     "profiles": [{"id", "name", "age_group", "reason", "sign_level", "dominant_hand", "created_at"}]}
    progress_<id>.json   points / best stars / completed worlds of one player (logic.Progress)
    history_<id>.jsonl   one line per attempt (append_history), read by stats.py for the progress page and the CSV export

The answers are stored as short English keys (the Arabic labels are in OPTIONS and are what the page shows). Nothing here leaves the
computer: game_data/ is in .gitignore.

The first profile that is ever created adopts the old single-player progress file (game_data/progress.json) by copying it, so the points
earned before profiles existed are not lost.
"""
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PROFILES = ROOT / "game_data" / "profiles.json"

# key -> Arabic label, in the order the form shows them
# the ranges get a left-to-right mark around the dash: inside an Arabic line "18–30" would otherwise be drawn as "30–18"
AGE_GROUPS = {"lt12": "أقل من 12", "12-17": "12\u200e–\u200e17", "18-30": "18\u200e–\u200e30", "31-50": "31\u200e–\u200e50", "gt50": "أكثر من 50"}
REASONS = {"deaf_hoh": "أصم أو ضعيف سمع", "family": "فرد من عائلة شخص أصم", "friend": "صديق", "teacher": "معلّم أو مختص",
           "learn": "بدي أتعلّم", "prefer_not": "أفضّل عدم القول"}
SIGN_LEVELS = {"beginner": "مبتدئ", "some": "بعرف شوية", "advanced": "متقدّم"}
HANDS = {"right": "يمين", "left": "يسار"}
OPTIONS = dict(age_group=AGE_GROUPS, reason=REASONS, sign_level=SIGN_LEVELS, dominant_hand=HANDS)
FIELD_LABELS = dict(name="الاسم", age_group="الفئة العمرية", reason="سبب الاستخدام", sign_level="مستوى لغة الإشارة", dominant_hand="اليد المفضّلة")
NAME_MAX = 30
_ID = re.compile(r"^[0-9a-f]{8}$")


class ProfileError(ValueError):
    """A bad answer in the form (the message is Arabic and goes to the player)."""


def clean_fields(data, name_taken=None):
    """Validate the five answers of the form. Returns the cleaned dict or raises ProfileError.
    name_taken(name) -> True when another profile already has this name."""
    if not isinstance(data, dict):
        raise ProfileError("بيانات غير صالحة")
    name = " ".join(str(data.get("name") or "").split())
    if not name:
        raise ProfileError("اكتب الاسم")
    if len(name) > NAME_MAX:
        raise ProfileError(f"الاسم طويل (الحد الأعلى {NAME_MAX} حرف)")
    if name_taken is not None and name_taken(name):
        raise ProfileError("في لاعب بنفس الاسم، اختار اسم ثاني")
    out = dict(name=name)
    for key, options in OPTIONS.items():
        v = data.get(key)
        if v not in options:
            raise ProfileError(f"اختار: {FIELD_LABELS[key]}")
        out[key] = v
    return out


class ProfileStore:
    def __init__(self, path=None, legacy_progress=None):
        self.path = Path(path or DEFAULT_PROFILES)
        self.legacy_progress = Path(legacy_progress) if legacy_progress else self.path.parent / "progress.json"
        self.data = dict(version=1, last_id=None, legacy_adopted=False, profiles=[])
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                good = [p for p in d.get("profiles", []) if isinstance(p, dict) and _ID.match(str(p.get("id", ""))) and p.get("name")]
                self.data.update(profiles=good, last_id=d.get("last_id"), legacy_adopted=bool(d.get("legacy_adopted")))
            except (OSError, ValueError, AttributeError):
                pass                                          # a broken file = no profiles (it is rewritten on the next change)

    # ------------------------------------------------------------ reading
    @property
    def dir(self):
        return self.path.parent

    def list(self):
        return [dict(p) for p in self.data["profiles"]]

    def get(self, pid):
        return next((dict(p) for p in self.data["profiles"] if p["id"] == pid), None)

    def active_id(self):
        """The player who played last, if the profile still exists."""
        return self.data["last_id"] if self.get(self.data["last_id"]) else None

    def active(self):
        return self.get(self.active_id())

    def progress_path(self, pid):
        return self.dir / f"progress_{self._checked(pid)}.json"

    def history_path(self, pid):
        return self.dir / f"history_{self._checked(pid)}.jsonl"

    @staticmethod
    def _checked(pid):
        if not _ID.match(str(pid)):                           # the id goes into a file name: only what we generate is accepted
            raise ProfileError("لاعب غير موجود")
        return pid

    def _name_taken(self, name, except_id=None):
        return any(p["name"].casefold() == name.casefold() and p["id"] != except_id for p in self.data["profiles"])

    # ------------------------------------------------------------ changing
    def create(self, data):
        f = clean_fields(data, self._name_taken)
        pid = uuid.uuid4().hex[:8]
        p = dict(id=pid, **f, created_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        first = not self.data["profiles"] and not self.data["legacy_adopted"]
        if first and self.legacy_progress.exists():
            try:
                shutil.copyfile(self.legacy_progress, self.progress_path(pid))      # the points of the single-player days
            except OSError:
                pass
        if first:
            self.data["legacy_adopted"] = True
        self.data["profiles"].append(p)
        self.data["last_id"] = pid
        self.save()
        return dict(p)

    def update(self, pid, data):
        p = next((p for p in self.data["profiles"] if p["id"] == pid), None)
        if p is None:
            raise ProfileError("لاعب غير موجود")
        p.update(clean_fields(data, lambda n: self._name_taken(n, pid)))
        self.save()
        return dict(p)

    def select(self, pid):
        if self.get(pid) is None:
            raise ProfileError("لاعب غير موجود")
        self.data["last_id"] = pid
        self.save()

    def delete(self, pid):
        """Remove the profile and its progress and history. (The recordings in game_attempts/ stay: they are keypoints, no pictures.)"""
        if self.get(pid) is None:
            raise ProfileError("لاعب غير موجود")
        self.data["profiles"] = [p for p in self.data["profiles"] if p["id"] != pid]
        if self.data["last_id"] == pid:
            self.data["last_id"] = None
        self.save()
        for f in (self.progress_path(pid), self.history_path(pid)):
            try:
                f.unlink()
            except OSError:
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    # ------------------------------------------------------------ attempt history
    def append_history(self, pid, row):
        """One line per attempt (also the invalid ones and the free-practice ones; the 'mode' and 'valid' fields tell them apart)."""
        f = self.history_path(pid)
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def read_history(self, pid):
        f = self.history_path(pid)
        rows = []
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                                    # a half-written last line is skipped, never a crash
                if isinstance(r, dict) and r.get("word"):
                    rows.append(r)
        return rows
