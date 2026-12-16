"""Which picture convention do the KArSL videos have: normal (like a camera) or mirrored (like a selfie / mirror)?

  python scripts/dataset_handedness_check.py [--every 2] [--out docs/evidence/camera_orientation.md]

Idea: the signs "right" (0288 يمين) and "left" (0287 يسار) are made toward the signer's OWN right / left. In a normal camera picture the signer's right
hand is on the LEFT half of the picture; in a mirrored picture on the RIGHT half. For every video of the two words the most extreme x of the moving
wrist (in shoulder widths from the middle of the shoulders; + = right half of the picture) is taken, per person.
Second hint: the share of videos in which the pose 'L' wrist (right half of the picture) is the moving one (people are mostly right-handed).
The result decides calibration.dataset_view in src/game/game_config.json (see src/game/calibration.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import prepare_data as pp  # noqa: E402


def moving_wrist(f):
    s = pp.preprocess_sample(f)
    if s is None:
        return None
    wr = s["pose"][:, [pp.L_WR, pp.R_WR]]
    mv = int(np.argmax(np.abs(np.diff(wr, axis=0)).sum(axis=(0, 2))))
    x = wr[:, mv, 0]
    return mv, float(x[np.argmax(np.abs(x))])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "camera_orientation.md"))
    a = ap.parse_args()
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    fd = config.features_dir()
    L = ["# Picture convention of the KArSL videos (normal or mirrored?)", "",
         "Made by `scripts/dataset_handedness_check.py`. Pose slots: 'L' = the pose points on the RIGHT half of the picture for a person facing the camera "
         "(checked: the preprocessed x of the 'L' shoulder is +0.50 and of the 'R' shoulder -0.50 shoulder widths in the dataset).", "",
         "## The signs 'right' and 'left'", "",
         "Both are made toward the signer's own side. Most extreme x of the moving wrist, in shoulder widths from the middle of the shoulders (+ = right half of the picture):", "",
         "| word | person | videos | mean extreme x | videos toward the right half |", "|---|---|---|---|---|"]
    tot = {}
    for w in ("0288", "0287"):
        for p in ("01", "02", "03"):
            xs = [r[1] for r in (moving_wrist(f) for f in sorted(fd.glob(f"{p}/*/{w}/*.npz"))[::a.every]) if r]
            if not xs:
                continue
            xs = np.array(xs)
            tot.setdefault(w, []).extend(xs.tolist())
            L.append(f"| {w} {names[w][0]} ({names[w][1]}) | {p} | {len(xs)} | {xs.mean():+.2f} | {(xs > 0).mean() * 100:.0f}% |")
    for w in ("0288", "0287"):
        x = np.array(tot[w])
        L.append(f"| **{w} {names[w][0]}** | all | {len(x)} | **{x.mean():+.2f}** | **{(x > 0).mean() * 100:.0f}%** |")
    # moving hand statistics
    mvs = {p: [] for p in ("01", "02", "03")}
    for p in mvs:
        for w in sorted(names)[::5]:
            for f in sorted(fd.glob(f"{p}/*/{w}/*.npz"))[::6]:
                r = moving_wrist(f)
                if r:
                    mvs[p].append(r[0] == 0)
    L += ["", "## Which wrist moves", "", "Share of videos (a sample of words) in which the pose 'L' wrist (right half of the picture) is the moving one:", "",
          "| person | videos | 'L' wrist moves |", "|---|---|---|"]
    for p, v in mvs.items():
        L.append(f"| {p} | {len(v)} | {np.mean(v) * 100:.0f}% |")
    right = np.mean(tot["0288"]) > 0 and np.mean(tot["0287"]) < 0
    L += ["", "## Reading", "",
          f"- 'right' (يمين) goes toward the {'RIGHT' if np.mean(tot['0288']) > 0 else 'LEFT'} half of the picture and 'left' (يسار) toward the "
          f"{'LEFT' if np.mean(tot['0287']) < 0 else 'RIGHT'} half, for every signer.",
          "- If the signs are made toward the signer's own side, the signer's right hand is on the RIGHT half of the picture: **the dataset pictures are MIRRORED "
          "(selfie view)** and the signers move mostly their RIGHT hand (the usual handedness), not the left one as first assumed.",
          "- Consequence (src/game/calibration.py): the frames of a normal camera (right hand on the left half) must be flipped before MediaPipe to look like the "
          "dataset; the picture of a camera whose driver mirrors it already looks like the dataset. `calibration.dataset_view` = \"mirrored\".",
          "- Limit: this assumes the signs are made toward the signer's own side. It cannot be proven from the pictures alone; if a player on a normal camera does "
          "the sign 'right' toward her own right hand side and the game shows 'left', set `calibration.dataset_view` to \"normal\" (one line) and calibrate again.",
          f"- Check passed in this run: {'yes' if right else 'NO - read the numbers'}."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
