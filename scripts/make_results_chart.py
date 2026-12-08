"""Summary chart for the meeting: cnn_transformer with flip vs without flip (split v2_time_block, seed 0).
Reads outputs/runs/holdout_0X_cnn_transformer_{flip,noflip}_s0 (test_metrics.json, confusion_matrix.npy).
Usage: python scripts/make_results_chart.py OUT.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FOLDS = ("01", "02", "03")
classes = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))["meta"]["classes"]
run = lambda f, m: ROOT / "outputs" / "runs" / f"holdout_{f}_cnn_transformer_{m}_s0"
top1 = {m: [json.loads((run(f, m) / "test_metrics.json").read_text())["test_top1"] * 100 for f in FOLDS] for m in ("flip", "noflip")}
CM = {(f, m): np.load(run(f, m) / "confusion_matrix.npy") for f in FOLDS for m in ("flip", "noflip")}


def pooled(words, m):
    ids = [classes.index(w) for w in words]
    return sum(CM[f, m][i, i] for f in FOLDS for i in ids) / sum(CM[f, m][i].sum() for f in FOLDS for i in ids) * 100


groups = {"left / right\n(0287, 0288)": ["0287", "0288"], "light / heavy\n(0259, 0260)": ["0259", "0260"],
          "here / there\n(0285, 0286)": ["0285", "0286"]}
C = {"flip": "#d95f02", "noflip": "#1b9e77"}
fig, axs = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(4)
for k, m in enumerate(("flip", "noflip")):
    v = top1[m] + [np.mean(top1[m])]
    b = axs[0].bar(x + (k - .5) * .38, v, .38, color=C[m], label="with flip" if m == "flip" else "no flip")
    for r, val in zip(b, v):
        axs[0].text(r.get_x() + r.get_width() / 2, val + 1, f"{val:.1f}", ha="center", fontsize=9)
axs[0].set_xticks(x, [f"held-out\nperson {f}" for f in FOLDS] + ["mean"])
axs[0].set_ylim(0, 100)
axs[0].set_ylabel("test top-1 accuracy %")
axs[0].set_title("Test accuracy on the unseen person")
axs[0].legend()
x = np.arange(len(groups))
for k, m in enumerate(("flip", "noflip")):
    v = [pooled(g, m) for g in groups.values()]
    b = axs[1].bar(x + (k - .5) * .38, v, .38, color=C[m], label="with flip" if m == "flip" else "no flip")
    for r, val in zip(b, v):
        axs[1].text(r.get_x() + r.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=9)
axs[1].set_xticks(x, list(groups))
axs[1].set_ylim(0, 100)
axs[1].set_ylabel("accuracy % (all test videos, 3 folds pooled)")
axs[1].set_title("Side-dependent words")
axs[1].legend()
for a in axs:
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle("cnn_transformer: flip augmentation vs none (split v2_time_block, seed 0)")
fig.tight_layout()
fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "results_flip_vs_noflip.png", dpi=130)
