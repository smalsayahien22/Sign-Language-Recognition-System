"""Step 6b: compare HandLandmarker confidence settings on the same 30 videos."""
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_keypoints import extract  # noqa: E402

DATA = Path(r"c:\Users\Asus\Desktop\Graduation project cs2\KArSLn")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

CFGS = {
    "1 default": dict(det=None, pres=None, trk=None),
    "2 all 0.3": dict(det=0.3, pres=0.3, trk=0.3),
    "3 det0.2/0.3/0.3": dict(det=0.2, pres=0.3, trk=0.3),
}

# same sample as step 6 (seed 1, 10 train videos per person)
random.seed(1)
sample = []
for a in ("01", "02", "03"):
    sample += random.sample(sorted((DATA / a / "train").rglob("*.mp4")), 10)

extract(sample[0])  # warm-up so the first config is not penalized

R = {k: [] for k in CFGS}
for i, v in enumerate(sample):
    for name, cfg in CFGS.items():  # interleave configs per video to reduce order bias
        t = time.time(); d = extract(v, None, cfg); dt = time.time() - t
        R[name].append((dt, d))
    print(f"{i+1}/{len(sample)}", flush=True)

# moving hand = the one whose pose-wrist path is longer (pose idx 5=left wrist(15), 6=right wrist(16))
def moving_slot(d):
    w = d["pose"][:, 5:7, :2]                      # (T, 2 sides, xy)
    path = np.abs(np.diff(w, axis=0)).sum(axis=(0, 2))
    return int(np.argmax(path))                    # 0=Left, 1=Right

print("\n| config | s/video | fps | Left | Right | Both | moving hand | static hand |")
print("|---|---|---|---|---|---|---|---|")
for name, rows in R.items():
    T = sum(len(d["pose"]) for _, d in rows); dt = sum(x for x, _ in rows)
    L = np.mean([d["hand_found"][:, 0].mean() for _, d in rows])
    Rr = np.mean([d["hand_found"][:, 1].mean() for _, d in rows])
    B = np.mean([d["hand_found"].all(1).mean() for _, d in rows])
    mv = np.mean([d["hand_found"][:, moving_slot(d)].mean() for _, d in rows])
    st = np.mean([d["hand_found"][:, 1 - moving_slot(d)].mean() for _, d in rows])
    print(f"| {name} | {dt/len(rows):.2f} | {T/dt:.1f} | {L*100:.1f}% | {Rr*100:.1f}% | {B*100:.1f}% | {mv*100:.1f}% | {st*100:.1f}% |")
ms = [moving_slot(d) for _, d in R["1 default"]]
print("moving hand = Left in", ms.count(0), "videos, Right in", ms.count(1))

# sanity: hands found only by new settings -> is the hand wrist near the pose wrist?
names = list(CFGS)
base = R[names[0]]
for name in names[1:]:
    dists, n_new, n_all_mv_missing = [], 0, 0
    for (_, d0), (_, d1) in zip(base, R[name]):
        s = moving_slot(d0)
        new = d1["hand_found"][:, s] & ~d0["hand_found"][:, s]
        n_new += int(new.sum())
        n_all_mv_missing += int((~d0["hand_found"][:, s]).sum())
        if new.any():
            hw = d1["hands"][new, s, 0, :2]                 # hand wrist xy
            pw = d1["pose"][new, 5 + s, :2]                 # pose wrist xy
            dists += list(np.linalg.norm(hw - pw, axis=1))
    dists = np.array(dists)
    print(f"\n{name}: moving-hand frames recovered {n_new} of {n_all_mv_missing} missed by default")
    if len(dists):
        print(f"  wrist distance hand-vs-pose (normalized img units): median {np.median(dists):.3f}, "
              f"p90 {np.percentile(dists,90):.3f}, >0.1 : {(dists>0.1).mean()*100:.1f}%")
    # same check for frames found by BOTH (reference)
ref = []
for (_, d0) in base:
    for s in (0, 1):
        f = d0["hand_found"][:, s]
        if f.any():
            ref += list(np.linalg.norm(d0["hands"][f, s, 0, :2] - d0["pose"][f, 5 + s, :2], axis=1))
ref = np.array(ref)
print(f"\nreference (default-found frames): median {np.median(ref):.3f}, p90 {np.percentile(ref,90):.3f}, >0.1 : {(ref>0.1).mean()*100:.1f}%")

# two images: frames where the moving hand was missed by default but found by config 3
best = names[-1]
cands = []
for vi, ((_, d0), (_, d1)) in enumerate(zip(base, R[best])):
    s = moving_slot(d0)
    new = np.where(d1["hand_found"][:, s] & ~d0["hand_found"][:, s])[0]
    if len(new):
        cands.append((len(new), vi, s, new))
cands.sort(key=lambda x: -x[0])
chosen, seen = [], set()
for n, vi, s, new in cands:
    if sample[vi].parts[-4] in seen: continue      # different persons
    seen.add(sample[vi].parts[-4]); chosen.append((vi, s, new[len(new) // 2]))
    if len(chosen) == 2: break
for k, (vi, s, fr) in enumerate(chosen):
    d1 = R[best][vi][1]; v = sample[vi]
    cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr)); ok, img = cap.read(); cap.release()
    h, w = img.shape[:2]
    for x, y, _ in d1["hands"][fr, s]:
        cv2.circle(img, (int(x * w), int(y * h)), 7, (0, 0, 255), -1)
    px, py = d1["pose"][fr, 5 + s, :2]
    cv2.circle(img, (int(px * w), int(py * h)), 14, (255, 200, 0), 3)   # pose wrist (ring)
    cv2.putText(img, f"{best} found, default MISSED | {'Left' if s==0 else 'Right'} (moving) | person {v.parts[-4]} sign {v.parent.name} frame {fr}",
                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
    f = OUT / f"recovered_{k+1}.jpg"; cv2.imwrite(str(f), cv2.resize(img, (960, 540))); print(f)

# check settings are saved inside the npz
np.savez_compressed(OUT / "settings_check.npz", **R[best][0][1])
z = np.load(OUT / "settings_check.npz")
print("\nsaved settings:", json.loads(str(z["settings"])))
