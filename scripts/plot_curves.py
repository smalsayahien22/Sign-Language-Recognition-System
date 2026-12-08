"""Training curves (loss and accuracy, train and val) from log.csv of runs; optionally logged as MLflow artifacts.

  python scripts/plot_curves.py --runs holdout_01_cnn_transformer_noflip_s0 ... [--out-dir DIR] [--log-mlflow]

One PNG per run (curves.png in the run folder) + one combined PNG with the three folds side by side.
Note: with split v2 the validation set (last 15% of each (person, word) of the TRAINING persons) is easy, so val accuracy
is optimistic; the held-out person is only used at the end (test).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
C_TRAIN, C_VAL = "#d95f02", "#1b9e77"


def read(run):
    rows = list(csv.DictReader(open(run / "log.csv", encoding="utf-8")))
    f = lambda k: [float(r[k]) for r in rows]
    return f("epoch"), f("train_loss"), f("val_loss"), f("train_acc"), f("val_acc")


def draw(axs, run, title):
    ep, trl, vl, tra, va = read(run)
    best = None
    tm = run / "test_metrics.json"
    if tm.exists():
        best = json.loads(tm.read_text())["best_epoch"]
    axs[0].plot(ep, trl, color=C_TRAIN, label="train")
    axs[0].plot(ep, vl, color=C_VAL, label="val")
    axs[1].plot(ep, [a * 100 for a in tra], color=C_TRAIN, label="train")
    axs[1].plot(ep, [a * 100 for a in va], color=C_VAL, label="val")
    for a in axs:
        if best:
            a.axvline(best, color="#555", ls="--", lw=1, label=f"best epoch {best}")
        a.set_xlabel("epoch")
        a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("loss (label smoothing 0.1)")
    axs[1].set_ylabel("accuracy %")
    axs[0].set_title(f"{title}: loss")
    axs[1].set_title(f"{title}: accuracy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folder names under outputs/runs")
    ap.add_argument("--out-dir", default=None, help="where to write the combined figure (default: first run folder)")
    ap.add_argument("--log-mlflow", action="store_true")
    a = ap.parse_args()
    runs = [ROOT / "outputs" / "runs" / r for r in a.runs]
    for r in runs:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        draw(axs, r, r.name.replace("_cnn_transformer", "").replace("_s0", ""))
        fig.tight_layout()
        fig.savefig(r / "curves.png", dpi=130)
        plt.close(fig)
    fig, axs = plt.subplots(len(runs), 2, figsize=(11, 3.6 * len(runs)), squeeze=False)
    for r, ax in zip(runs, axs):
        draw(ax, r, r.name.replace("_cnn_transformer", "").replace("_s0", ""))
    fig.tight_layout()
    out = Path(a.out_dir) if a.out_dir else runs[0]
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "curves_all_folds.png", dpi=130)
    print("wrote", out / "curves_all_folds.png", "and curves.png in each run folder")
    if a.log_mlflow:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        cl = mlflow.MlflowClient()
        for r in runs:
            rid = (r / "mlflow_run_id.txt").read_text().strip()
            cl.log_artifact(rid, str(r / "curves.png"), "curves")
            print("logged curves.png to MLflow run", rid)


if __name__ == "__main__":
    main()
