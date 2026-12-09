"""Tables and figures of section 1 of the meeting pack, straight from MLflow (experiment sujood-ksl, the no-flip runs of cnn_transformer and gru).

  python scripts/make_meeting_assets.py [--out meeting_pack]

Writes <out>/01_model_comparison_ar.png, 02_curves_cnn_transformer_noflip_ar.png, 03_curves_gru_noflip_ar.png and <out>/_results_table.md
(per fold: train acc and val acc at the best epoch, test top-1 / top-5 / macro-F1, best epoch; mean and sample std over the 3 folds).
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("cnn_transformer", "CNN + Transformer", "#2B8A3E"), ("gru", "GRU", "#E8590C")]
FOLDS = ("holdout_01", "holdout_02", "holdout_03")
MPL_SHAPES_ARABIC = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)


def shape(t):
    if MPL_SHAPES_ARABIC:
        return str(t)
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(str(t)))


def font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(f for f in ("Segoe UI", "Tahoma", "Arial") if f in have)


def load(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    runs = {}
    for rid, name in c.execute("select run_uuid, name from runs where experiment_id=1 and status='FINISHED'"):
        if name.endswith("_noflip_s0") and name.startswith("holdout_"):
            fold, model = name.split("_", 2)[:2], name[len("holdout_01_"):-len("_noflip_s0")]
            hist = {}
            for k in ("train_acc", "val_acc", "train_loss", "val_loss"):
                hist[k] = {int(s): v for s, v in c.execute("select step, value from metrics where run_uuid=? and key=? order by step", (rid, k))}
            one = lambda k: c.execute("select value from metrics where run_uuid=? and key=? order by timestamp desc limit 1", (rid, k)).fetchone()[0]
            be = int(one("best_epoch"))
            runs[(name[:len("holdout_01")], model)] = dict(
                run=rid, best=be, train=hist["train_acc"][be], val=hist["val_acc"][be], top1=one("test_top1"), top5=one("test_top5"), f1=one("test_macro_f1"), hist=hist,
                epochs=max(hist["train_acc"]))
    return runs


def stats(v):
    v = np.array(v, float) * 100
    return v.mean(), v.std(ddof=1)


def table(runs):
    L = ["| الموديل | fold (الشخص الغائب) | Train acc | Val acc | Test top-1 | Top-5 | Macro-F1 | أفضل epoch (من عدد epochs المنفّذة) |", "|---|---|---|---|---|---|---|---|"]
    for m, label, _ in MODELS:
        for f in FOLDS:
            r = runs[(f, m)]
            L.append(f"| {label} | {f} | {r['train'] * 100:.1f}% | {r['val'] * 100:.1f}% | **{r['top1'] * 100:.1f}%** | {r['top5'] * 100:.1f}% | {r['f1'] * 100:.1f}% | {r['best']} (من {r['epochs']}) |")
        cells = []
        for k in ("train", "val", "top1", "top5", "f1"):
            mu, sd = stats([runs[(f, m)][k] for f in FOLDS])
            cells.append(f"{mu:.1f} ± {sd:.1f}")
        be = [runs[(f, m)]["best"] for f in FOLDS]
        L.append(f"| **{label}** | **المتوسط ± الانحراف** | {cells[0]} | {cells[1]} | **{cells[2]}** | {cells[3]} | {cells[4]} | {np.mean(be):.1f} (±{np.std(be, ddof=1):.1f}) |")
    L.append("")
    L.append("Train acc و Val acc عند أفضل epoch (الـ train acc محسوب أثناء التدريب مع augmentation و dropout و label smoothing). الانحراف = الانحراف المعياري للعيّنة (n-1) على الـ 3 folds. المصدر: MLflow، experiment `sujood-ksl`، تجارب `holdout_0X_{cnn_transformer,gru}_noflip_s0`.")
    L.append("")
    L.append("Run IDs: " + "، ".join(f"`{runs[(f, m)]['run'][:8]}` ({m} {f[-2:]})" for m, _, _ in MODELS for f in FOLDS))
    return "\n".join(L)


def fig_models(runs, path):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, (k, title) in zip(axs, (("top1", "Top-1"), ("top5", "Top-5"), ("f1", "Macro-F1"))):
        x = np.arange(4)
        for j, (m, label, col) in enumerate(MODELS):
            vals = [runs[(f, m)][k] * 100 for f in FOLDS]
            mu, sd = stats([runs[(f, m)][k] for f in FOLDS])
            ys = vals + [mu]
            ax.bar(x + (j - .5) * .38, ys, .38, color=col, label=label)
            ax.errorbar([x[3] + (j - .5) * .38], [mu], yerr=[sd], color="black", capsize=4, lw=1.5)
            for xi, y in zip(x + (j - .5) * .38, ys):
                ax.text(xi, y + (sd + 1.2 if xi > 2.5 else 1.2), f"{y:.1f}", ha="center", fontsize=9)
        ax.set_xticks(x, [shape("الشخص الغائب 01"), shape("الشخص الغائب 02"), shape("الشخص الغائب 03"), shape("المتوسط ± الانحراف")], fontsize=9)
        ax.set_ylim(50, 100)
        ax.set_title(title, fontsize=14)
        ax.grid(axis="y", alpha=.3)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=11, frameon=False)
    axs[0].set_ylabel(shape("%  (على شخص ما شافه الموديل بالتدريب)"))
    fig.suptitle(shape("المودلين بدون flip: اختبار على الشخص الغائب"), fontsize=16)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_curves(runs, model, label, path):
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharex="col")
    for j, f in enumerate(FOLDS):
        r = runs[(f, model)]
        h = r["hist"]
        for i, (k1, k2, yl) in enumerate((("train_acc", "val_acc", "accuracy"), ("train_loss", "val_loss", "loss"))):
            ax = axs[i, j]
            e = sorted(h[k1])
            ax.plot(e, [h[k1][s] for s in e], color="#E8590C", label="train")
            ax.plot(e, [h[k2][s] for s in e], color="#2B8A3E", label="validation")
            ax.axvline(r["best"], color="gray", ls="--", lw=1)
            ax.grid(alpha=.3)
            if i == 0:
                ax.set_title(shape("الشخص الغائب " + f[-2:]) + "\n" + f"best epoch {r['best']}  |  test top-1 {r['top1'] * 100:.1f}%", fontsize=11)
                ax.set_ylim(0, 1.02)
                ax.axhline(r["top1"], color="#1971C2", ls=":", lw=1.5, label="test (top-1)")
            if j == 0:
                ax.set_ylabel(yl)
            if i == 1:
                ax.set_xlabel("epoch")
    axs[0, 0].legend(loc="lower right", fontsize=9)
    fig.suptitle(shape("منحنيات التدريب") + f": {label}, no flip", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_orientation(md_path):
    """Numbers of docs/evidence/orientation_duration.md: {'attempts': [(correct, false) x 5 cases], 'dataset': [...], 'same_world': [...], 'cases': [names]}"""
    import re
    t = Path(md_path).read_text(encoding="utf-8").splitlines()
    pair = lambda row: [tuple(float(x) for x in re.findall(r"([\d.]+)%", c)) for c in row.split("|")[3:-1]]
    att = next(r for r in t if r.startswith("| all 8 attempts"))
    ds = next(r for r in t if r.startswith("| all three") and "/" in r.split("|")[3] and "top-1" not in r)
    rows_all = [r for r in t if r.startswith("| all three")]
    head = next(r for r in t if r.startswith("| group | n |"))
    cases = [c.split(":")[0].strip() for c in head.split("|")[3:-1]]
    same = [tuple(float(x) for x in re.findall(r"([\d.]+)%", c)) for c in rows_all[1].split("|")[2:-1]]
    return dict(cases=cases, attempts=pair(att), dataset=pair(rows_all[0]), same_world=[x[1] for x in same])


def fig_orientation(o, path):
    names = [shape("بدون شي"), shape("(أ) معكوس عادي"), shape("(أ') معكوس مشدّد"), shape("(ب) توحيد المدة"), shape("(أ')+(ب)")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6))
    x, w = np.arange(5), 0.38
    ax = axs[0]
    for j, (key, lab, col) in enumerate((("attempts", "محاولاتي (8)", "#1971C2"), ("dataset", "الداتا (شخص غائب)", "#2B8A3E"))):
        v = [p[0] for p in o[key]]
        ax.bar(x + (j - .5) * w, v, w, color=col, label=shape(lab))
        for xi, y in zip(x + (j - .5) * w, v):
            ax.text(xi, y + 1.2, f"{y:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_title(shape("القبول الصحيح %  (كلما أعلى أحسن)"), fontsize=13)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=.3)
    ax = axs[1]
    series = (("attempts", [p[1] for p in o["attempts"]], "محاولاتي: كل الكلمات الغلط", "#1971C2"),
              ("dataset", [p[1] for p in o["dataset"]], "الداتا: كل الكلمات الغلط", "#2B8A3E"),
              ("same", o["same_world"], "الداتا: كلمات غلط من نفس العالم", "#E8590C"))
    w = 0.27
    for j, (_k, v, lab, col) in enumerate(series):
        ax.bar(x + (j - 1) * w, v, w, color=col, label=shape(lab))
        for xi, y in zip(x + (j - 1) * w, v):
            ax.text(xi, y + .08, f"{y:.1f}", ha="center", fontsize=8)
    ax.axhline(3.0, color="red", ls="--", lw=1.5)
    ax.text(-0.48, 3.06, shape("حد 3%"), color="red", ha="left", fontsize=10)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_title(shape("القبول الغلط %  (كلما أقل أحسن)"), fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(axis="y", alpha=.3)
    fig.suptitle(shape("الاتجاه التلقائي وتوحيد المدة: القبول الصحيح والغلط"), fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "meeting_pack"))
    ap.add_argument("--db", default=str(ROOT / "mlflow.db"))
    a = ap.parse_args()
    font()
    out = Path(a.out)
    runs = load(a.db)
    assert len(runs) == 6, sorted(runs)
    fig_models(runs, out / "01_model_comparison_ar.png")
    fig_curves(runs, "cnn_transformer", "CNN + Transformer", out / "02_curves_cnn_transformer_noflip_ar.png")
    fig_curves(runs, "gru", "GRU", out / "03_curves_gru_noflip_ar.png")
    md = ROOT / "docs" / "evidence" / "orientation_duration.md"
    if md.exists():
        fig_orientation(parse_orientation(md), out / "23_orientation_results_ar.png")
    t = table(runs)
    (out / "_results_table.md").write_text(t, encoding="utf-8")
    print(t)


if __name__ == "__main__":
    main()
