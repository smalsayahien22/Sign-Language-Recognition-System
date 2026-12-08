"""Checks that the face blur works for the reference clip of every word (words where no face is found are shown as a skeleton).

  python scripts/check_reference_faces.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from game import reference  # noqa: E402

store = reference.ReferenceStore()
bad, t0 = [], time.time()
for i, w in enumerate(sorted(store.clips), 1):
    r = store.get(w, "video")
    if r["mode"] != "video":
        bad.append((w, r["reason"]))
    store.cache.clear()
print(f"{len(store.clips) - len(bad)} of {len(store.clips)} reference clips shown as video (face blurred); "
      f"{len(bad)} fall back to the skeleton: {bad}  [{time.time() - t0:.0f} s]")
