"""What a slower camera does to the model, and what the resampling to 30 fps repairs (offline, on stored features).

  python scripts/simulate_slow_camera.py --checkpoint outputs/runs/holdout_03_cnn_transformer_noflip_s0/best.pt --fold holdout_03 [--n 300]

Takes stored KArSL features of the held-out person (30 fps), keeps every k-th frame (k = 2: 15 fps, k = 3: 10 fps) with the matching
timestamps, and classifies them (a) without resampling (the model sees the slow stream as if it were 30 fps) and (b) with the resampling
to 30 fps by timestamps. Only the TIME AXIS is simulated (detections of the stored frames are kept), a real slow camera also changes
the tracking of MediaPipe.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import live_demo as ld  # noqa: E402
import prepare_data as pp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--fold", default="holdout_03")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None, help="write the table as markdown")
a = ap.parse_args()
model, classes = ld.load_model(a.checkpoint)
sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
rels = sp["folds"][a.fold]["test"]
rels = random.Random(a.seed).sample(rels, min(a.n, len(rels)))
ks = (1, 2, 3)
ok = {(k, r): 0 for k in ks for r in (False, True)}
n = 0
for rel in rels:
    z = np.load(pp.feat_path(rel))
    truth = rel.split("/")[2]
    n += 1
    for k in ks:
        idx = np.arange(0, len(z["pose"]), k)
        if len(idx) < 3:
            continue
        raw = dict(pose=z["pose"][idx], hands=z["hands"][idx], hand_found=z["hand_found"][idx], frame_wh=z["frame_wh"],
                   pose_found=z["pose_found"][idx], hand_label=z["hand_label"][idx], timestamps=idx / 30.0)
        for r in (False, True):
            if k == 1 and r:
                continue
            res = ld.predict(model, classes, raw, 1, resample=r)
            ok[(k, r)] += bool(res and res[0][0] == truth)
ok[(1, True)] = ok[(1, False)]
rows = [("30 fps (original)", 1, False), ("15 fps, no resampling", 2, False), ("15 fps, resampled to 30 fps", 2, True),
        ("10 fps, no resampling", 3, False), ("10 fps, resampled to 30 fps", 3, True)]
L = [f"Top-1 on {n} videos of the held-out person ({a.fold}), model {Path(a.checkpoint).parent.name}:", "",
     "| stream | top-1 % |", "|---|---|"]
for name, k, r in rows:
    L.append(f"| {name} | {ok[(k, r)] / n * 100:.1f} |")
print("\n".join(L))
if a.out:
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
