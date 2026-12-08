"""src/game/pose_targets.json: how the signers of KArSL sit in the frame (for the position box of the game).

  python scripts/make_pose_targets.py [--n 3000]

Per video (median over the frames with both shoulders detected): shoulder width in pixels relative to the frame HEIGHT and WIDTH, the shoulder
midpoint (x, y as fractions of the frame) and the nose position relative to the shoulder midpoint in shoulder widths. The game compares the
live camera with the p5-p95 range of these values. The width is judged relative to the frame HEIGHT because a webcam is 4:3 and KArSL is
16:9 (the same distance gives a different fraction of the WIDTH, the same fraction of the HEIGHT = the same vertical framing).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as pp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
a = ap.parse_args()
sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
rels = sp["official_dedup"]["train"] + sp["official_dedup"]["test"]
rels = random.Random(0).sample(rels, min(a.n, len(rels)))
rows = []
for r in rels:
    z = np.load(pp.feat_path(r))
    P, wh = z["pose"], np.array(z["frame_wh"], float)
    ok = (P[:, pp.L_SH, 3] > pp.SHOULDER_VIS_MIN) & (P[:, pp.R_SH, 3] > pp.SHOULDER_VIS_MIN) & z["pose_found"].astype(bool)
    if ok.sum() < 3:
        continue
    L, R, N = P[ok, pp.L_SH, :2] * wh, P[ok, pp.R_SH, :2] * wh, P[ok, 0, :2] * wh
    w = np.linalg.norm(L - R, axis=1)
    mid = (L + R) / 2
    rows.append([np.median(w) / wh[1], np.median(w) / wh[0], np.median(mid[:, 0]) / wh[0], np.median(mid[:, 1]) / wh[1],
                 np.median((N[:, 0] - mid[:, 0]) / w), np.median((N[:, 1] - mid[:, 1]) / w)])
rows = np.array(rows)
names = ["shoulder_width_rel_height", "shoulder_width_rel_width", "shoulder_mid_x", "shoulder_mid_y", "nose_dx_sw", "nose_dy_sw"]
out = {"source": f"{len(rows)} KArSL videos (all persons, random sample)", "frame": "1920x1080", "note": "widths relative to the frame height are the ones used by the game"}
for i, n in enumerate(names):
    p5, p50, p95 = np.percentile(rows[:, i], [5, 50, 95])
    out[n] = dict(p5=round(float(p5), 4), p50=round(float(p50), 4), p95=round(float(p95), 4))
(ROOT / "src" / "game" / "pose_targets.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
