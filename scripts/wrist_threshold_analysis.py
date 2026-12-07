"""Calibration of the wrist filter (WRIST_MAX_SW in src/prepare_data.py).

For every detected hand (after assignment to the nearest pose wrist) it measures the distance between the
hand's wrist and the pose wrist, in shoulder widths, with the filter switched off. It writes to
docs/evidence/wrist_threshold/: percentiles.csv, thresholds.csv, histogram.png, summary.md
(the raw distances are not kept: rerun the script to regenerate everything).

  python scripts/wrist_threshold_analysis.py [--features DIR] [--out DIR] [--workers 6]
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import prepare_data as pdm  # noqa: E402

PERCENTILES = (50, 90, 95, 99, 99.9)
THRESHOLDS = (0.5, 0.7, 1.0)


def _one(path):
    pdm.WRIST_MAX_SW = 1e9                      # filter off: we want the raw distribution
    s = pdm.preprocess_sample(path)
    if s is None:
        return None
    vis = np.load(path)["pose"][..., 3]
    ds = []
    for side, wr in ((0, pdm.L_WR), (1, pdm.R_WR)):
        d = np.linalg.norm(s["hands"][:, side, 0, :2] - s["pose"][:, wr, :2], axis=1)
        ok = s["found_assigned"][:, side] & (vis[:, wr] >= pdm.WRIST_VIS_MIN)
        ds.append(d[ok])
    return np.concatenate(ds).astype(np.float32), int(s["found_assigned"].sum())


def main():
    ap = argparse.ArgumentParser()
    config.add_path_args(ap)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "wrist_threshold"))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    config.apply_args(a)
    files = sorted(str(f) for f in Path(config.features_dir()).rglob("*.npz"))
    print(len(files), "files", flush=True)

    dists, vid_max, no_shoulders, detected = [], [], 0, 0
    with Pool(a.workers) as pool:
        for r in pool.imap(_one, files, chunksize=50):
            if r is None:
                no_shoulders += 1
                continue
            d, n = r
            dists.append(d); detected += n
            vid_max.append(d.max() if len(d) else 0.0)
    d, vm = np.concatenate(dists), np.array(vid_max)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "percentiles.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["percentile", "distance_shoulder_widths"])
        for q in PERCENTILES:
            w.writerow([q, round(float(np.percentile(d, q)), 4)])
        w.writerow(["max", round(float(d.max()), 4)])
    rows = []
    with open(out / "thresholds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "hand_frames_removed", "pct_of_trusted_hand_frames", "videos_affected", "pct_of_videos"])
        for th in THRESHOLDS:
            n = int((d > th).sum()); v = int((vm > th).sum())
            rows.append((th, n, 100 * n / len(d), v, 100 * v / len(vm)))
            w.writerow([th, n, round(100 * n / len(d), 4), v, round(100 * v / len(vm), 2)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(np.clip(d, 0, 2.0), bins=100, color="#4c78a8")
    ax.set_yscale("log")
    for th, c in zip(THRESHOLDS, ("#f58518", "#e45756", "#54a24b")):
        ax.axvline(th, color=c, ls="--", label=f"{th}")
    ax.set_xlabel("distance hand wrist <-> pose wrist (shoulder widths; values > 2 clipped to 2)")
    ax.set_ylabel("hand-frames (log scale)")
    ax.set_title("Wrist distance distribution (all of features_v2)")
    ax.legend(title="threshold")
    fig.savefig(out / "histogram.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    md = [f"# Wrist threshold analysis", "",
          f"- videos: {len(files)} (without shoulders: {no_shoulders})",
          f"- detected hand-frames: {detected} | with trusted pose wrist: {len(d)} ({len(d)/detected:.1%})", "",
          "| percentile | distance (shoulder widths) |", "|---|---|"]
    md += [f"| p{q} | {np.percentile(d, q):.3f} |" for q in PERCENTILES] + [f"| max | {d.max():.2f} |", "",
           "| threshold | hand-frames removed | % of trusted | videos affected |", "|---|---|---|---|"]
    md += [f"| {t} | {n} | {p:.3f}% | {v} ({pv:.1f}%) |" for t, n, p, v, pv in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
