"""Would the saved game attempts have been judged differently for a player who signs with the OTHER hand? (offline)

  python scripts/mirror_attempts_check.py [--attempts game_attempts] [--checkpoint best.pt]

Each attempt (only the cut sign) is classified as played and mirrored left-right (x -> 1 - x, left/right pose points and hand labels
swapped; this is what live_demo / the game do with --dominant-hand right before MediaPipe). Prints the top-1 and the probability of the requested word.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import live_demo as ld  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--attempts", default=str(ROOT / "game_attempts"))
ap.add_argument("--checkpoint", default=str(ROOT / "outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt"))
a = ap.parse_args()
model, classes = ld.load_model(a.checkpoint)
names = {k: v[1] for k, v in json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8")).items()}
SEG_KEYS = ("pose", "hands", "hand_found", "hand_label", "hand_score", "pose_found", "timestamps")


def mirror(z):
    z = dict(z)
    P = z["pose"].copy()
    P[..., 0] = 1 - P[..., 0]
    for i, j in ((1, 2), (3, 4), (5, 6)):
        P[:, [i, j]] = P[:, [j, i]]
    z["pose"] = P
    H = z["hands"].copy()
    H[..., 0] = 1 - H[..., 0]
    z["hands"] = H
    lab = z["hand_label"].copy()
    m = lab >= 0
    lab[m] = 1 - lab[m]
    z["hand_label"] = lab
    return z


rows = []
for f in sorted(Path(a.attempts).glob("*.npz")):
    z = dict(np.load(f))
    i0, i1 = [int(v) for v in z["segment"]]
    w = str(z["target"])
    seg = {k: (v[i0:i1] if k in SEG_KEYS else v) for k, v in z.items()}
    out = []
    for r in (seg, mirror(seg)):
        top = ld.predict(model, classes, r, len(classes))
        out.append((top[0][0], top[0][1], next(p for c, p in top if c == w)))
    rows.append((f.name, w, out))
print("| attempt | word | as played: top-1 (probability of the word) | mirrored: top-1 (probability of the word) | more confident orientation |")
print("|---|---|---|---|---|")
for n, w, (o, m) in rows:
    pick = "as played" if o[1] >= m[1] else "mirrored"
    print(f"| `{n}` | {w} {names[w]} | {names[o[0]]} {o[1] * 100:.0f}% ({o[2] * 100:.1f}%) | {names[m[0]]} {m[1] * 100:.0f}% ({m[2] * 100:.1f}%) | {pick} |")
