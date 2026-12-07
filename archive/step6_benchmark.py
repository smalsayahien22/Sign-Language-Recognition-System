"""Step 6: counts, speed/detection benchmark (1920x1080 vs 960x540), handedness visual check."""
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_keypoints import extract, POSE_IDS  # noqa: E402

DATA = Path(r"c:\Users\Asus\Desktop\Graduation project cs2\KArSLn")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 30

# 1) counts
print("== mp4 counts ==")
allv = {}
for a in ("01", "02", "03"):
    for s in ("train", "test"):
        v = sorted((DATA / a / s).rglob("*.mp4"))
        allv[(a, s)] = v
        print(f"{a}/{s}: {len(v)}")
print("total mp4:", sum(len(v) for v in allv.values()))

# 2) sample: 10 per person from train, random signs
random.seed(1)
sample = []
for a in ("01", "02", "03"):
    sample += random.sample(allv[(a, "train")], N // 3)

res = {}
for name, size in (("1920x1080", None), ("960x540", (960, 540))):
    rows = []
    for v in sample:
        t = time.time()
        d = extract(v, size)
        dt = time.time() - t
        T = len(d["pose"])
        rows.append((v, T, dt, d["hand_found"][:, 0].mean(), d["hand_found"][:, 1].mean(),
                     d["hand_found"].all(1).mean(), d["pose_found"].mean(), d))
    res[name] = rows
    T = sum(r[1] for r in rows); dt = sum(r[2] for r in rows)
    print(f"\n== {name} ({len(rows)} videos) ==")
    print(f"time/video {dt/len(rows):.2f}s | {T/dt:.1f} frames/s | total {dt:.0f}s")
    print(f"Left {np.mean([r[3] for r in rows])*100:.1f}% | Right {np.mean([r[4] for r in rows])*100:.1f}% | "
          f"Both {np.mean([r[5] for r in rows])*100:.1f}% | Pose {np.mean([r[6] for r in rows])*100:.1f}%")
    per = {}
    for r in rows:
        per.setdefault(r[0].parts[-4], []).append(r)
    for k, rs in sorted(per.items()):
        print(f"  person {k}: Left {np.mean([r[3] for r in rs])*100:.0f}% Right {np.mean([r[4] for r in rs])*100:.0f}%")

# per-video difference
print("\n== per-video hand detection diff (960 minus 1080), pct points ==")
diffs = []
for r1, r2 in zip(res["1920x1080"], res["960x540"]):
    dl, dr = (r2[3] - r1[3]) * 100, (r2[4] - r1[4]) * 100
    diffs.append((dl, dr))
diffs = np.array(diffs)
print(f"mean dLeft {diffs[:,0].mean():+.1f} | mean dRight {diffs[:,1].mean():+.1f} | "
      f"max abs {np.abs(diffs).max():.0f} | videos differing >10pt: {(np.abs(diffs).max(1) > 10).sum()}")

# 3) visual check on 3 videos (one per person), middle frame, full-res detection
print("\n== annotated frames ==")
CONN = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]  # indices into POSE_IDS list
for i, a in enumerate(("01", "02", "03")):
    row = next(r for r in res["1920x1080"] if r[0].parts[-4] == a and r[3] + r[4] > 0)
    v, d = row[0], row[7]
    cap = cv2.VideoCapture(str(v)); T = len(d["pose"]); m = T // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, m); ok, img = cap.read(); cap.release()
    h, w = img.shape[:2]
    p = d["pose"][m]
    for x, y in [(c[0] * w, c[1] * h) for c in p]:
        cv2.circle(img, (int(x), int(y)), 8, (255, 200, 0), -1)
    for a_, b_ in CONN:
        cv2.line(img, (int(p[a_][0] * w), int(p[a_][1] * h)), (int(p[b_][0] * w), int(p[b_][1] * h)), (255, 200, 0), 3)
    for s, (lab, col) in enumerate((("Left", (0, 0, 255)), ("Right", (0, 255, 0)))):
        if d["hand_found"][m, s]:
            pts = d["hands"][m, s]
            for x, y, _ in pts:
                cv2.circle(img, (int(x * w), int(y * h)), 6, col, -1)
            cv2.putText(img, f"MP:{lab}", (int(pts[0][0] * w), int(pts[0][1] * h) - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, col, 5)
    cv2.putText(img, f"person {a} | {v.parent.name} | frame {m}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 255), 4)
    f = OUT / f"check_{a}.jpg"
    cv2.imwrite(str(f), cv2.resize(img, (960, 540)))
    print(f, "| hands in frame:", d["hand_found"][m].tolist())
