"""The final figures of the report -> docs/report_figures/  (every figure twice: *_en.png for the report, *_ar.png for the team).

  python scripts/make_report_figures.py            # all figures
  python scripts/make_report_figures.py fig06      # only figures whose name starts with this

Sources (nothing is trained here):
 - splits/ (duplicates.json, excluded.txt, splits.json)                         -> fig01 data
 - outputs/runs/holdout_0X_<model>_<flip|noflip>_s0 (log.csv, test_metrics.json, confusion_matrix.npy) -> fig02 .. fig05
 - word / video features of the dataset (read only, config.local.json)           -> fig06, fig07 (cached in outputs/report_cache/)
 - game_mode_probs.npz (made by scripts/game_mode_accuracy.py)                    -> fig08
No picture of a person is drawn anywhere: only numbers, words and points.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "docs" / "report_figures"
RUNS = ROOT / "outputs" / "runs"
CACHE_DIR = ROOT / "outputs" / "report_cache"
FOLDS = ["01", "02", "03"]
SEED = 0
MPL_SHAPES_ARABIC = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)

# ----------------------------------------------------------------------------- shared data
NAMES = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))   # id -> [arabic, english]
CLASSES = sorted(NAMES)                                                                  # the 151 ids, the row order of every confusion matrix
CFG = json.loads((ROOT / "src" / "game" / "game_config.json").read_text(encoding="utf-8"))
WORLDS = CFG["worlds"]                                                                   # the 11 worlds, in the order of the game
WORLD_OF = {}
for k, w in enumerate(WORLDS):
    for a, b in w["ranges"]:
        for i in range(int(a), int(b) + 1):
            WORLD_OF[f"{i:04d}"] = k
assert set(WORLD_OF) == set(CLASSES), "the 11 worlds must cover the 151 words exactly"
WORLD_IDX = np.array([WORLD_OF[c] for c in CLASSES])

# 11 clearly different colors + 11 different marker shapes (readable also in gray / for color-blind readers)
WORLD_COLORS = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#00A5A5", "#9A6324", "#F032E6", "#7F7F00", "#000000", "#6EC1FF"]
WORLD_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h"]


def setup_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Segoe UI", "Tahoma", "Arial") if f in have), None)
    assert font, "no Arabic-capable font found"
    plt.rcParams.update({"font.family": font, "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13, "legend.fontsize": 12,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})


def shape(t):
    if MPL_SHAPES_ARABIC:
        return str(t)
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(str(t)))


class Lang:
    def __init__(self, code):
        self.code = code
        self.ar = code == "ar"

    def t(self, ar, en):
        return shape(ar) if self.ar else en

    def word(self, c):
        i = 0 if self.ar else 1
        txt = NAMES[c][i]
        if sum(v[i] == txt for v in NAMES.values()) > 1:          # the same name for two ids (e.g. two kinds of nephew): add the id
            txt = f"{txt} ({c})"
        return shape(txt) if self.ar else txt

    def world(self, k):
        return shape(WORLDS[k]["name_ar"]) if self.ar else WORLDS[k]["name_en"]


def save(fig, name, lg):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}_{lg.code}.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", p.relative_to(ROOT))


def run_dir(fold, model="cnn_transformer", flip="noflip"):
    return RUNS / f"holdout_{fold}_{model}_{flip}_s0"


def pooled_cm(model="cnn_transformer", flip="noflip"):
    """151 x 151 confusion matrix summed over the 3 held-out signers (rows = true word, columns = predicted word)."""
    return sum(np.load(run_dir(f, model, flip) / "confusion_matrix.npy") for f in FOLDS)


def metrics(model="cnn_transformer", flip="noflip"):
    return [json.loads((run_dir(f, model, flip) / "test_metrics.json").read_text()) for f in FOLDS]


def mean_std(v):
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=1)        # sample std: the same convention as docs/evidence/experiments_log.md


# ----------------------------------------------------------------------------- fig01: data counts
def fig01_data(lg):
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    kept = list(sp["official_dedup"]["train"]) + list(sp["official_dedup"]["test"])
    dups = [r for d in json.loads((ROOT / "splits" / "duplicates.json").read_text(encoding="utf-8")) for r in d["removed"]]
    wrong = [ln.split("\t")[0] for ln in (ROOT / "splits" / "excluded.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert not (set(kept) & set(dups)) and not (set(kept) & set(wrong)) and not (set(dups) & set(wrong))
    assert len(kept) == 17569 and len(kept) + len(dups) + len(wrong) == 18731, (len(kept), len(dups), len(wrong))
    person = lambda r: r.split("/")[0]
    world = lambda r: WORLD_OF[r.split("/")[2]]
    cat = [("kept", kept, "#2A9D8F"), ("dup", dups, "#F4A261"), ("wrong", wrong, "#D62828")]
    lab = {"kept": lg.t("مستخدمة بعد التنظيف", "Kept (used for training / testing)"),
           "dup": lg.t("محذوفة: فيديو مكرّر", "Removed: duplicate video"),
           "wrong": lg.t("محذوفة: اسم الملف غير مطابق للمجلد (تسمية غلط)", "Removed: wrong label (file name does not match its folder)")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 7.5), gridspec_kw={"width_ratios": [1, 1.5]})
    # (a) per person
    bottom = np.zeros(3)
    for key, items, col in cat:
        v = np.array([sum(person(r) == p for r in items) for p in FOLDS])
        a1.bar([f"{lg.t('الشخص', 'Person')} {p}" for p in FOLDS], v, bottom=bottom, color=col, width=.6)
        for i, x in enumerate(v):
            if x >= 60:
                a1.text(i, bottom[i] + x / 2, f"{x:,}", ha="center", va="center", color="white" if key != "dup" else "black", fontsize=12)
        bottom += v
    for i, p in enumerate(FOLDS):
        n_after = sum(person(r) == p for r in kept)
        a1.text(i, bottom[i] + 120, lg.t(f"قبل {int(bottom[i]):,}  ←  بعد {n_after:,}", f"before {int(bottom[i]):,} → after {n_after:,}"), ha="center", fontsize=12)
    a1.set_ylim(0, bottom.max() * 1.12)
    a1.set_ylabel(lg.t("عدد الفيديوهات (فيديو)", "Number of videos (videos)"))
    a1.set_xlabel(lg.t("المُشير (الشخص الذي صوّر الإشارات)", "Signer (person who performed the signs)"))
    a1.set_title(lg.t("(أ) لكل شخص", "(a) Per person"))
    # (b) per world
    left = np.zeros(len(WORLDS))
    for key, items, col in cat:
        v = np.array([sum(world(r) == k for r in items) for k in range(len(WORLDS))])
        a2.barh(range(len(WORLDS)), v, left=left, color=col, height=.68)
        left += v
    n_after = np.array([sum(world(r) == k for r in kept) for k in range(len(WORLDS))])
    for k in range(len(WORLDS)):
        a2.text(left[k] + 40, k, lg.t(f"{int(left[k]):,} ← {n_after[k]:,}", f"{int(left[k]):,} → {n_after[k]:,}"), va="center", fontsize=11)
    a2.set_yticks(range(len(WORLDS)))
    a2.set_yticklabels([lg.world(k) for k in range(len(WORLDS))])
    a2.invert_yaxis()
    a2.set_xlim(0, left.max() * 1.22)
    a2.set_xlabel(lg.t("عدد الفيديوهات (فيديو)", "Number of videos (videos)"))
    a2.set_ylabel(lg.t("العالم (مجموعة كلمات بمعنى متقارب)", "World (group of words with a similar meaning)"))
    a2.set_title(lg.t("(ب) لكل عالم من العوالم الـ 11", "(b) Per world (11 worlds)"))
    fig.legend(handles=[Patch(color=c, label=lab[k]) for k, _, c in cat], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(lg.t(f"الداتا: {len(kept) + len(dups) + len(wrong):,} فيديو قبل التنظيف، {len(kept):,} بعده (حُذف {len(dups):,} مكرّر و{len(wrong)} تسمية غلط)",
                      f"Dataset: {len(kept) + len(dups) + len(wrong):,} videos before cleaning, {len(kept):,} after ({len(dups):,} duplicates and {len(wrong)} wrong labels removed)"),
                 fontsize=16, y=1.0)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    save(fig, "fig01_data_counts", lg)


# ----------------------------------------------------------------------------- fig02: training curves
def fig02_curves(lg):
    fig, axs = plt.subplots(2, 3, figsize=(18, 9), sharey="row")
    C_TR, C_VA, C_BEST, C_TEST = "#1D70B8", "#F28E2B", "#555555", "#8E44AD"
    for j, f in enumerate(FOLDS):
        log = pd.read_csv(run_dir(f) / "log.csv")
        tm = json.loads((run_dir(f) / "test_metrics.json").read_text())
        be = int(tm["best_epoch"])
        for i, (ctr, cva, ylab) in enumerate((("train_loss", "val_loss", lg.t("الخسارة (cross-entropy)", "Loss (cross-entropy)")),
                                              ("train_acc", "val_acc", lg.t("الدقة (%)", "Accuracy (%)")))):
            ax = axs[i, j]
            k = 1 if i == 0 else 100
            ax.plot(log.epoch, log[ctr] * k, color=C_TR, lw=2)
            ax.plot(log.epoch, log[cva] * k, color=C_VA, lw=2)
            ax.axvline(be, color=C_BEST, ls="--", lw=1.4)
            ax.scatter([be], [log.loc[log.epoch == be, cva].iloc[0] * k], marker="*", s=260, color=C_VA, edgecolor="black", zorder=5)
            if i == 1:
                ax.scatter([be], [tm["test_top1"] * 100], marker="D", s=110, color=C_TEST, edgecolor="black", zorder=5)
                ax.set_ylim(0, 102)
            ax.set_ylabel(ylab)
            ax.set_xlabel(lg.t("رقم الدورة التدريبية (epoch)", "Training epoch (epoch number)"))
            if i == 0:
                ax.set_title(lg.t(f"الشخص {f} خارج التدريب (أفضل epoch = {be})", f"Held-out signer {f} (best epoch = {be})"))
    handles = [Line2D([], [], color=C_TR, lw=2, label=lg.t("تدريب (Train)", "Train")),
               Line2D([], [], color=C_VA, lw=2, label=lg.t("تحقق (Validation): أشخاص شافهم الموديل", "Validation (signers seen in training)")),
               Line2D([], [], color=C_BEST, ls="--", label=lg.t("أفضل epoch (المحفوظ)", "Best epoch (the saved model)")),
               Line2D([], [], marker="*", color="w", markerfacecolor=C_VA, markeredgecolor="black", markersize=17, label=lg.t("قيمة التحقق عند أفضل epoch", "Validation value at the best epoch")),
               Line2D([], [], marker="D", color="w", markerfacecolor=C_TEST, markeredgecolor="black", markersize=11, label=lg.t("اختبار على شخص جديد (Top-1)", "Test on the new signer (Top-1)"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(lg.t("منحنيات التدريب (ConvTransformer بدون flip): التحقق سهل (~99%) والاختبار على شخص جديد أقل بكثير",
                      "Training curves (ConvTransformer, no flip): validation is easy (~99%), the test on a new signer is much lower"), fontsize=16)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    save(fig, "fig02_training_curves", lg)


# ----------------------------------------------------------------------------- fig03: model comparison
def fig03_models(lg):
    C = {"cnn_transformer": "#0072B2", "gru": "#D55E00"}
    nm = {"cnn_transformer": "ConvTransformer", "gru": "GRU"}
    keys = [("test_top1", "Top-1"), ("test_top5", "Top-5"), ("test_macro_f1", "Macro-F1")]
    fig, ax = plt.subplots(figsize=(11, 7))
    w = .36
    for m_i, m in enumerate(("cnn_transformer", "gru")):
        ms = metrics(m)
        for k_i, (key, _) in enumerate(keys):
            v = np.array([x[key] for x in ms]) * 100
            mu, sd = mean_std(v)
            x = k_i + (m_i - .5) * w
            ax.bar(x, mu, w * .92, color=C[m], yerr=sd, capsize=7, error_kw={"lw": 2})
            ax.scatter([x] * 3, v, color="white", edgecolor="black", s=36, zorder=4)
            ax.text(x, mu + sd + 1.3, f"{mu:.1f} ± {sd:.1f}", ha="center", fontsize=12, weight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([k for _, k in keys])
    ax.set_ylim(0, 118)
    ax.set_ylabel(lg.t("الدقة على الشخص الجديد (%)", "Accuracy on the new signer (%)"))
    ax.set_xlabel(lg.t("المقياس", "Metric"))
    ax.set_title(lg.t("ConvTransformer أدق من GRU على أشخاص ما شافهم الموديل بالتدريب\n(المتوسط ± الانحراف المعياري على 3 تجارب، كل تجربة تغيّب شخصاً كاملاً)",
                      "ConvTransformer beats GRU on signers never seen in training\n(mean ± standard deviation over 3 folds, each fold leaves one signer out)"))
    ax.legend(handles=[Patch(color=C["cnn_transformer"], label="ConvTransformer"), Patch(color=C["gru"], label="GRU"),
                       Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", label=lg.t("كل تجربة (fold)", "Each fold"))],
              loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, "fig03_model_comparison", lg)


# ----------------------------------------------------------------------------- fig04: flip vs no flip
SIDE_GROUPS = [("left / right", "يسار / يمين", ["0287", "0288"]), ("light / heavy", "خفيف / ثقيل", ["0259", "0260"]), ("here / there", "هنا / هناك", ["0285", "0286"])]


def group_acc(cm, ids):
    idx = [CLASSES.index(i) for i in ids]
    return 100 * cm[idx, idx].sum() / cm[idx].sum()


def fig04_flip(lg):
    C = {"flip": "#CC79A7", "noflip": "#009E73"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1, 1.5]})
    for i, fl in enumerate(("flip", "noflip")):
        v = np.array([x["test_top1"] for x in metrics("cnn_transformer", fl)]) * 100
        mu, sd = mean_std(v)
        a1.bar(i, mu, .6, color=C[fl], yerr=sd, capsize=8, error_kw={"lw": 2})
        a1.scatter([i] * 3, v, color="white", edgecolor="black", s=40, zorder=4)
        a1.text(i, mu + sd + 1.3, f"{mu:.1f} ± {sd:.1f}", ha="center", fontsize=13, weight="bold")
    a1.set_xticks([0, 1])
    a1.set_xticklabels([lg.t("مع flip\n(قبل)", "With flip\n(before)"), lg.t("بدون flip\n(بعد)", "Without flip\n(after)")])
    a1.set_ylim(0, 100)
    a1.set_ylabel(lg.t("الدقة الكلية Top-1 على الشخص الجديد (%)", "Overall Top-1 accuracy on the new signer (%)"))
    a1.set_xlabel(lg.t("طريقة التدريب", "Training setting"))
    a1.set_title(lg.t("(أ) الدقة الكلية", "(a) Overall accuracy"))
    cms = {fl: pooled_cm("cnn_transformer", fl) for fl in ("flip", "noflip")}
    x = np.arange(len(SIDE_GROUPS))
    for i, fl in enumerate(("flip", "noflip")):
        v = [group_acc(cms[fl], g[2]) for g in SIDE_GROUPS]
        a2.bar(x + (i - .5) * .38, v, .36, color=C[fl])
        for xi, vi in zip(x, v):
            a2.text(xi + (i - .5) * .38, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=13, weight="bold")
    a2.set_xticks(x)
    a2.set_xticklabels([lg.t(g[1], g[0]) for g in SIDE_GROUPS])
    a2.set_ylim(0, 100)
    a2.set_ylabel(lg.t("دقة كلمات الاتجاه (%)", "Accuracy of the side-dependent words (%)"))
    a2.set_xlabel(lg.t("أزواج الكلمات التي معناها يعتمد على اليد (اليمين / اليسار)", "Word pairs whose meaning depends on the hand side"))
    a2.set_title(lg.t("(ب) كلمات الاتجاه (كل الفيديوهات الثلاثة مجمّعة)", "(b) Side-dependent words (all 3 held-out signers pooled)"))
    fig.legend(handles=[Patch(color=C["flip"], label=lg.t("مع flip (قلب أفقي أثناء التدريب)", "With flip (horizontal mirroring in training)")),
                        Patch(color=C["noflip"], label=lg.t("بدون flip (القرار النهائي)", "Without flip (final choice)")),
                        Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor="black", label=lg.t("كل تجربة (fold)", "Each fold"))],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(lg.t("إلغاء الـ flip حسّن كلمات الاتجاه (يسار/يمين من 52% إلى 88%) والدقة الكلية قليلاً (تجربة واحدة لكل إعداد)",
                      "Removing flip fixed the side words (left/right 52% → 88%) and slightly raised overall accuracy (one seed per setting)"), fontsize=15)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig04_flip_effect", lg)


# ----------------------------------------------------------------------------- fig05: confusion matrices
def heatmap(ax, M, xl, yl, fs_num=11, vmax=100, hide_below=0.5, fmt="{:.0f}"):
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=vmax, aspect="equal")
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    ax.set_xticklabels(xl, rotation=90 if max(len(str(s)) for s in xl) > 6 else 0)
    ax.set_yticklabels(yl)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= hide_below:
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=fs_num, color="white" if M[i, j] > vmax * .55 else "black")
    ax.spines[:].set_visible(False)
    return im


def fig05a_world_cm(lg):
    cm = pooled_cm()
    W = len(WORLDS)
    wc = np.zeros((W, W))
    for i in range(151):
        for j in range(151):
            wc[WORLD_IDX[i], WORLD_IDX[j]] += cm[i, j]
    n = wc.sum(1)
    P = 100 * wc / n[:, None]
    assert np.allclose(P.sum(1), 100)
    fig, ax = plt.subplots(figsize=(13, 11.5))
    im = heatmap(ax, P, [lg.world(k) for k in range(W)], [f"{lg.world(k)}  (n={int(n[k]):,})" for k in range(W)], fs_num=13)
    ax.set_xlabel(lg.t("العالم المتوقَّع (ما قاله الموديل)", "Predicted world (what the model said)"))
    ax.set_ylabel(lg.t("العالم الحقيقي (الإشارة الفعلية)", "True world (the sign actually made)"))
    cb = fig.colorbar(im, ax=ax, fraction=.045, pad=.02)
    cb.set_label(lg.t("% من فيديوهات العالم الحقيقي (كل صف = 100%)", "% of the videos of the true world (each row = 100%)"))
    ax.set_title(lg.t(f"مصفوفة الالتباس حسب العالم: القُطر = التنبؤ الصحيح (متوسط القُطر {100 * np.trace(wc) / wc.sum():.0f}%)\nالفيديوهات الـ {int(wc.sum()):,} لأشخاص خارج التدريب، الخانات الفارغة أقل من 0.5%",
                      f"Confusion matrix by world: the diagonal = correct prediction ({100 * np.trace(wc) / wc.sum():.0f}% of all videos)\nAll {int(wc.sum()):,} videos of held-out signers; empty cells are below 0.5%"), pad=14)
    fig.tight_layout()
    save(fig, "fig05a_confusion_by_world", lg)
    return P, n


def hardest_words(cm, k=20):
    acc = np.diag(cm) / cm.sum(1)
    order = np.argsort(acc)[:k]
    return sorted((CLASSES[i] for i in order), key=lambda c: (WORLD_OF[c], c))     # sorted by world so that similar words are neighbors


def fig05b_word_cm(lg):
    cm = pooled_cm()
    ids = hardest_words(cm)
    idx = [CLASSES.index(c) for c in ids]
    n = cm[idx].sum(1)
    P = 100 * cm[np.ix_(idx, idx)] / n[:, None]
    other = 100 - P.sum(1)
    fig, ax = plt.subplots(figsize=(15, 13))
    im = heatmap(ax, P, [lg.word(c) for c in ids], [lg.word(c) for c in ids], fs_num=11)
    # separators and world names (the words are grouped by world)
    wl = [WORLD_OF[c] for c in ids]
    b = [i for i in range(1, len(ids)) if wl[i] != wl[i - 1]]
    n_w = len(ids)
    for i in b:                                              # separators between worlds, drawn only over the matrix itself
        ax.plot([-.5, n_w - .5], [i - .5] * 2, color="black", lw=1.2)
        ax.plot([i - .5] * 2, [-.5, n_w - .5], color="black", lw=1.2)
    ax.set_xlim(-.5, n_w - .5)
    ax.set_ylim(n_w - .5, -.5)
    starts = [0] + b + [len(ids)]
    for s, e in zip(starts[:-1], starts[1:]):
        ax.text(-.30, (s + e - 1) / 2, lg.world(wl[s]), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=11, weight="bold", color="#333333",
                bbox=dict(boxstyle="round,pad=.25", fc="#EEEEEE", ec="none"))
    ax.set_xlabel(lg.t("الكلمة المتوقَّعة (نفس الكلمات بنفس الترتيب)", "Predicted word (same words, same order)"))
    ax.set_ylabel(lg.t("الكلمة الحقيقية", "True word"))
    ax.yaxis.set_label_coords(-.6, .5)
    # NOT part of the matrix: the share of the videos that went to words outside these 20 words, as a plain column of numbers with a clear gap
    gap = len(ids) + 1.3
    ax.text(gap, -.8, lg.t("خارج المصفوفة:\nنسبة التنبؤات لكلمات\nغير الـ 20 (%)", "Outside the matrix:\n% predicted as words\nnot among the 20"), ha="center", va="bottom", fontsize=11, color="#444444", clip_on=False)
    for i, v in enumerate(other):
        ax.text(gap, i, f"{v:.0f}", ha="center", va="center", fontsize=12, color="#444444", clip_on=False)
    fig.colorbar(im, ax=ax, fraction=.04, pad=.17).set_label(lg.t("% من فيديوهات الكلمة الحقيقية (النسبة الباقية لكلمات خارج الـ 20 مكتوبة جنب المصفوفة)", "% of the videos of the true word (the remainder went to words outside the 20, written beside the matrix)"))
    fig.suptitle(lg.t("مصفوفة الالتباس لأصعب 20 كلمة (القُطر = التنبؤ الصحيح)، مرتّبة حسب العالم", "Confusion matrix of the 20 hardest words (diagonal = correct), grouped by world"), fontsize=16, y=.93)
    ax.text(.5, -.235, lg.t(f"في المتوسط {other.mean():.0f}% من فيديوهات هالكلمات راحت لكلمات برا الـ 20؛ ما انرسمت بالمصفوفة (لهيك الصفوف مجموعها أقل من 100%).",
                           f"On average {other.mean():.0f}% of the videos of these words were predicted as words outside the 20; they are not drawn in the matrix (so rows sum to less than 100%)."), ha="center", transform=ax.transAxes, fontsize=12, color="#333333")
    save(fig, "fig05b_confusion_hardest_words", lg)
    return ids, np.diag(P)


def top_pairs(k=10):
    cm = pooled_cm()
    n = cm.sum(1)
    pairs = []
    for i in range(151):
        for j in range(i + 1, 151):
            pairs.append((cm[i, j] + cm[j, i], i, j))
    pairs.sort(reverse=True)
    rows = []
    for tot, i, j in pairs[:k]:
        if cm[j, i] > cm[i, j]:
            i, j = j, i
        rows.append(dict(a=CLASSES[i], b=CLASSES[j], a_to_b=100 * cm[i, j] / n[i], b_to_a=100 * cm[j, i] / n[j], total=int(tot), same_world=WORLD_OF[CLASSES[i]] == WORLD_OF[CLASSES[j]]))
    return rows


def fig05c_pairs(lg):
    rows = top_pairs()
    fig, ax = plt.subplots(figsize=(15, 6.8))
    ax.axis("off")
    hdr = [lg.t("#", "#"), lg.t("الكلمة (أ)", "Word A"), lg.t("الكلمة (ب)", "Word B"), lg.t("% أ سمّاها ب", "A called B (%)"), lg.t("% ب سمّاها أ", "B called A (%)"),
           lg.t("مجموع الفيديوهات الملتبسة", "Confused videos (total)"), lg.t("نفس العالم؟", "Same world?")]
    cells = [[str(i + 1), lg.word(r["a"]), lg.word(r["b"]), f"{r['a_to_b']:.0f}", f"{r['b_to_a']:.0f}", str(r["total"]),
              lg.t("نعم", "yes") if r["same_world"] else lg.t("لا", "no")] for i, r in enumerate(rows)]
    tb = ax.table(cellText=cells, colLabels=hdr, loc="center", cellLoc="center", colWidths=[.05, .17, .17, .15, .15, .22, .12])
    tb.auto_set_font_size(False)
    tb.set_fontsize(14)
    tb.scale(1, 2.05)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#BBBBBB")
        if r == 0:
            cell.set_facecolor("#1D70B8")
            cell.set_text_props(color="white", weight="bold")
        elif c in (3, 4):
            v = float(cells[r - 1][c])
            cell.set_facecolor(plt.cm.Blues(min(v / 40, 1) * .75 + .1))
    ax.set_title(lg.t("أكثر 10 أزواج كلمات بيخلط بينهم الموديل (3 أشخاص خارج التدريب مجمّعين)\n«أ سمّاها ب» = نسبة فيديوهات الكلمة أ التي سمّاها الموديل ب",
                      "The 10 word pairs the model confuses most (3 held-out signers pooled)\n'A called B' = share of the videos of word A that the model called B"), pad=10)
    save(fig, "fig05c_top10_confused_pairs", lg)
    return rows


# ----------------------------------------------------------------------------- features for fig06 / fig07
def load_vectors():
    """word means (151 x 4480) of all unique videos; cached (the first run reads ~17,500 videos, about 10 minutes)."""
    import word_clustering as wc
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wc.CACHE = CACHE_DIR / "word_vectors_cache.npz"
    return wc.collect()


TEN_WORDS = ["0264", "0257", "0189", "0271", "0229", "0183", "0301", "0217", "0215", "0288"]      # the 10 most different words (data_analysis.py, farthest-point)


def load_ten_words():
    cache = CACHE_DIR / "ten_words_cache.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["X"], d["y"], d["person"]
    import word_clustering as wc
    import prepare_data as pp
    from build_splits import feat_path, list_items
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    uniq = set(sp["official_dedup"]["train"]) | set(sp["official_dedup"]["test"])
    X, y, pe = [], [], []
    for it in list_items():
        if it["rel"] not in uniq or it["sign"] not in TEN_WORDS:
            continue
        s = pp.preprocess_sample(feat_path(it["rel"]))
        if s is None:
            continue
        T = len(s["pose"])
        X.append(wc.resample(np.concatenate([s["pose"].reshape(T, -1), s["hands"].reshape(T, -1)], axis=1)).ravel())
        y.append(it["sign"])
        pe.append(it["person"])
    X, y, pe = np.stack(X), np.array(y), np.array(pe)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, person=pe)
    return X, y, pe


def place_labels(ax, xy, texts, fontsize=8.5, color="#222222"):
    """Greedy label placement: for every point the first of several offsets whose box overlaps no placed label (and no point)."""
    from matplotlib.transforms import Bbox
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(xy)
    placed = [Bbox.from_extents(x - 7, y - 7, x + 7, y + 7) for x, y in pts]
    offs = [(9, 3), (-9, 3), (9, -12), (-9, -12), (0, 11), (0, -16), (16, 8), (-16, 8), (16, -18), (-16, -18), (24, 0), (-24, 0), (0, 22), (0, -28)]
    for i, (p, s) in enumerate(zip(pts, texts)):
        best = None
        for dx, dy in offs:
            t = ax.annotate(s, xy[i], xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color=color, ha="left" if dx >= 0 else "right", va="bottom", zorder=6)
            bb = t.get_window_extent(rend).expanded(1.03, 1.1)
            hit = sum(bb.overlaps(q) for j, q in enumerate(placed) if j != i)
            if hit == 0:
                best = bb
                break
            t.remove()
        if best is None:                       # nothing free: take the first offset anyway
            dx, dy = offs[0]
            t = ax.annotate(s, xy[i], xytext=(dx, dy), textcoords="offset points", fontsize=fontsize, color=color, ha="left", va="bottom", zorder=6)
            best = t.get_window_extent(rend)
        placed.append(best)


def nmi_with_chance(P, labels, k, n_perm=500):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    km = KMeans(k, n_init=20, random_state=SEED).fit(P)
    nmi = normalized_mutual_info_score(labels, km.labels_)
    rng = np.random.default_rng(SEED)
    chance = np.mean([normalized_mutual_info_score(rng.permutation(labels), km.labels_) for _ in range(n_perm)])
    return nmi, chance, adjusted_rand_score(labels, km.labels_)


_TSNE6 = {}


def tsne_words():
    if "z" not in _TSNE6:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        d = load_vectors()
        words = [str(w) for w in d["words"]]
        assert words == CLASSES
        M = d["means"] - d["means"].mean(0)
        P = PCA(50, random_state=SEED).fit_transform(M)
        Z = TSNE(2, perplexity=20, init="pca", random_state=SEED).fit_transform(P)
        _TSNE6["z"] = (Z, nmi_with_chance(P, WORLD_IDX, len(WORLDS)))
    return _TSNE6["z"]


def fig06_tsne_worlds(lg):
    Z, (nmi, chance, ari) = tsne_words()
    fig, ax = plt.subplots(figsize=(17, 13.5))
    for k in range(len(WORLDS)):
        m = WORLD_IDX == k
        ax.scatter(Z[m, 0], Z[m, 1], s=95, color=WORLD_COLORS[k], marker=WORLD_MARKERS[k], edgecolor="white", linewidth=.6, zorder=3,
                   label=f"{lg.world(k)} ({m.sum()} {lg.t('كلمة', 'words')})")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel(lg.t("المحور الأفقي (t-SNE 1، بدون وحدة): المحاور ما إلها معنى بحد ذاتها، المهم المسافة بين النقاط", "t-SNE 1 (no unit): the axes have no meaning by themselves, only the distances between points matter"))
    ax.set_ylabel(lg.t("المحور العمودي (t-SNE 2، بدون وحدة)", "t-SNE 2 (no unit)"))
    ax.spines[:].set_visible(True)
    ax.margins(.06)
    place_labels(ax, Z, [lg.word(c) for c in CLASSES], fontsize=9.5)
    ax.legend(title=lg.t("العالم (المعنى): اللون + الشكل", "World (meaning): color + shape"), loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, markerscale=1.6, fontsize=12, title_fontsize=13)
    ax.set_title(lg.t("خريطة t-SNE لمتوسط حركة كل كلمة (151 نقطة، نقطة لكل كلمة) ملوّنة حسب العالم (المعنى)\nالكلمات القريبة من بعض = حركاتها متشابهة", "t-SNE of the mean motion of each word (151 points, one per word), colored by world (meaning)\nNearby words = similar movements"), pad=12)
    ax.text(.5, -.235, lg.t(f"قيمة NMI = {nmi:.2f}  (مقارنة مجموعات K-Means بعدد 11 مع العوالم الـ 11؛ 0 = صدفة، 1 = تطابق كامل؛ مستوى الصدفة ≈ {chance:.2f})",
                            f"NMI = {nmi:.2f}  (K-Means with k=11 groups vs the 11 worlds; 0 = chance, 1 = perfect match; chance level ≈ {chance:.2f})"),
             ha="center", transform=ax.transAxes, fontsize=15, weight="bold", bbox=dict(boxstyle="round", fc="white", ec="#444444"))
    save(fig, "fig06_tsne_words_by_world", lg)
    return nmi, chance, ari


def fig07_ten_words(lg):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.metrics import normalized_mutual_info_score
    X, y, pe = load_ten_words()
    Xc = X - X.mean(0)
    P = PCA(50, random_state=SEED).fit_transform(Xc)
    km = KMeans(10, n_init=10, random_state=SEED).fit(P)
    nmi_w, nmi_p = normalized_mutual_info_score(y, km.labels_), normalized_mutual_info_score(pe, km.labels_)
    Z = TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(P)
    cmap = plt.get_cmap("tab10")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(19, 9.5))
    for j, c in enumerate(TEN_WORDS):
        m = y == c
        a1.scatter(*Z[m].T, s=22, color=cmap(j), alpha=.8, label=f"{lg.word(c)} ({m.sum()})")
    PCOL = {"01": "#0072B2", "02": "#E69F00", "03": "#CC3311"}
    for p in FOLDS:
        m = pe == p
        a2.scatter(*Z[m].T, s=22, color=PCOL[p], alpha=.75, label=f"{lg.t('الشخص', 'Person')} {p} ({m.sum()} {lg.t('فيديو', 'videos')})")
    for ax, ttl, nm, lab in ((a1, lg.t("(أ) ملوّنة حسب الكلمة", "(a) Colored by word"), nmi_w, lg.t("NMI مع الكلمة", "NMI with the word")),
                             (a2, lg.t("(ب) ملوّنة حسب الشخص", "(b) Colored by signer"), nmi_p, lg.t("NMI مع الشخص", "NMI with the signer"))):
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(True)
        ax.set_xlabel(lg.t("المحور الأفقي (t-SNE 1، بدون وحدة؛ المحاور بلا معنى، المهم المسافة بين النقاط)", "t-SNE 1 (no unit; axes have no meaning, only distances matter)"))
        ax.set_ylabel(lg.t("المحور العمودي (t-SNE 2، بدون وحدة)", "t-SNE 2 (no unit)"))
        ax.set_title(ttl)
        ax.text(.5, -.16, f"{lab} = {nm:.2f}", transform=ax.transAxes, ha="center", fontsize=15, weight="bold", bbox=dict(boxstyle="round", fc="white", ec="#444444"))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2 if ax is a1 else 3, frameon=False, markerscale=2, fontsize=11,
                  title=lg.t("الكلمة (عدد الفيديوهات)", "Word (number of videos)") if ax is a1 else lg.t("المُشير", "Signer"))
    fig.suptitle(lg.t(f"10 كلمات مختلفة الحركة ({len(y):,} فيديو): النقاط تتجمّع حسب الكلمة وليس حسب الشخص",
                      f"10 words with very different movements ({len(y):,} videos): points group by word, not by signer"), fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, "fig07_tsne_ten_words", lg)
    return len(y), nmi_w, nmi_p


# ----------------------------------------------------------------------------- fig08: game acceptance
def game_rule(p, r):
    """Star rule of the game (game_config.json) for the requested word r: 3 = first and >= 50%, 2 = first, 1 = in the top 3, 0 = rejected."""
    order = np.argsort(-p)
    if order[0] == r:
        return 3 if p[r] >= CFG["stars"]["three_stars_min_prob"] else 2
    return 1 if r in order[:CFG["stars"]["one_star_top_k"]] else 0


def game_numbers():
    z = np.load(ROOT / "archive" / "2026-12-cleanup" / "GP1_clone" / "outputs" / "game_mode_probs.npz") if not (ROOT / "outputs" / "game_mode_probs.npz").exists() \
        else np.load(ROOT / "outputs" / "game_mode_probs.npz")
    P = np.concatenate([z[f"probs_{f}"] for f in FOLDS])
    Y = np.concatenate([z[f"y_{f}"] for f in FOLDS])
    right, wrong_any, wrong_world = np.zeros(4), np.zeros(4), np.zeros(4)
    for p, y in zip(P, Y):
        right[game_rule(p, y)] += 1
        others = [r for r in range(151) if r != y]
        a = np.zeros(4)
        for r in others:
            a[game_rule(p, r)] += 1
        wrong_any += a / len(others)
        same = [r for r in others if WORLD_IDX[r] == WORLD_IDX[y]]
        b = np.zeros(4)
        for r in same:
            b[game_rule(p, r)] += 1
        wrong_world += b / len(same)
    n = len(Y)
    return 100 * right / n, 100 * wrong_any / n, 100 * wrong_world / n, n


def fig08_game(lg):
    right, wany, wworld, n = game_numbers()
    rows = [(lg.t("الكلمة الصحيحة (الموديل يقيّم إشارة صحيحة)", "The right word is signed"), right),
            (lg.t("كلمة غلط من نفس العالم (الأصعب)", "A wrong word from the same world (hardest case)"), wworld),
            (lg.t("كلمة غلط، أي كلمة من الـ 150", "A wrong word, any of the other 150"), wany)]
    C = {3: "#1B7F3B", 2: "#5FB36A", 1: "#B7DFB0", 0: "#C9C9C9"}
    lab = {3: lg.t("مقبولة بـ 3 نجوم", "Accepted, 3 stars"), 2: lg.t("مقبولة بنجمتين", "Accepted, 2 stars"), 1: lg.t("مقبولة بنجمة (ضمن أول 3)", "Accepted, 1 star (within top 3)"), 0: lg.t("مرفوضة", "Rejected")}
    fig, ax = plt.subplots(figsize=(16, 6.2))
    for i, (name, v) in enumerate(rows):
        left = 0
        for s in (3, 2, 1, 0):
            ax.barh(i, v[s], left=left, color=C[s], height=.58, edgecolor="white")
            if v[s] >= 4:
                ax.text(left + v[s] / 2, i, f"{v[s]:.1f}", ha="center", va="center", fontsize=13, color="white" if s == 3 else "black", weight="bold")
            left += v[s]
        acc = v[1:].sum()
        ax.text(102, i, lg.t(f"مقبولة: {acc:.1f}%", f"accepted: {acc:.1f}%"), va="center", fontsize=14, weight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(lg.t("% من الفيديوهات", "% of the videos"))
    ax.set_ylabel(lg.t("الكلمة المطلوبة في اللعبة", "The word the game asks for"))
    ax.legend(handles=[Patch(color=C[s], label=lab[s]) for s in (3, 2, 1, 0)], loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.45, -0.3))
    acc_r, acc_w = right[1:].sum(), wany[1:].sum()
    ax.set_title(lg.t(f"اللعبة تقبل الإشارة الصحيحة بنسبة {acc_r:.1f}% وتقبل كلمة غلط بنسبة {acc_w:.1f}% فقط", f"The game accepts the right word {acc_r:.1f}% of the time and a wrong word only {acc_w:.1f}%")
                 + "\n" + lg.t(f"(اختبار على {n:,} فيديو لأشخاص خارج التدريب، فيديو كامل بدون كاميرا حية)", f"(offline test on {n:,} videos of held-out signers, whole videos, not the live camera)"), pad=12)
    fig.tight_layout()
    save(fig, "fig08_game_acceptance", lg)
    return right, wany, wworld, n


# ----------------------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    setup_font()
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    todo = [("fig01", fig01_data), ("fig02", fig02_curves), ("fig03", fig03_models), ("fig04", fig04_flip), ("fig05a", fig05a_world_cm), ("fig05b", fig05b_word_cm),
            ("fig05c", fig05c_pairs), ("fig06", fig06_tsne_worlds), ("fig07", fig07_ten_words), ("fig08", fig08_game)]
    for key, fn in todo:
        if not key.startswith(only):
            continue
        print(key)
        for code in ("en", "ar"):
            res = fn(Lang(code))
        if res is not None:
            print("   ->", res if not isinstance(res, tuple) else tuple(np.round(r, 3) if isinstance(r, (np.ndarray, float)) else r for r in res))


if __name__ == "__main__":
    main()
