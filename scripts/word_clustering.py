"""Clustering of the 151 WORDS (one point per word = the mean features of its videos) + K-Means of all videos (k=151) against the words.

  python scripts/word_clustering.py          # figures (Arabic + English) -> outputs/analysis/, numbers -> outputs/analysis/tables/

Features: every unique video (after dedup, like data_analysis.py) -> prepare_data.preprocess_sample -> pose + hands resampled to 32 frames -> 4480 numbers.
 - Words: the mean vector of the videos of each word (151 points) -> centered -> PCA(50) -> t-SNE (2-D) and K-Means (k=7) on the same 50-d input.
   Left panel: true category (the 7 categories of CATEGORIES_7: the first version of the game worlds), right panel: K-Means group. ARI / NMI between the K-Means groups and the categories.
 - Videos: all videos, centered, PCA(50), K-Means k=151, ARI / NMI against the words (numbers only).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import prepare_data as pp  # noqa: E402
from build_splits import feat_path, list_items  # noqa: E402

OUT = ROOT / "outputs" / "analysis"
CACHE = OUT / "tables" / "word_vectors_cache.npz"
SEED, N_RES = 0, 32
MPL_SHAPES_ARABIC = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
COLORS = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#008080", "#9A6324"]


def shape(t):
    if MPL_SHAPES_ARABIC:
        return str(t)
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(str(t)))


def resample(arr, n=N_RES):
    T = len(arr)
    flat = arr.reshape(T, -1)
    pos = np.linspace(0, T - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None]
    return ((1 - w) * flat[i0] + w * flat[i1]).astype(np.float32)


def load_names():
    ws = openpyxl.load_workbook(config.karsl_dir() / "KARSL-150_Labels.xlsx").active
    return {f"{int(r[0]):04d}": (r[1], r[2]) for r in ws.iter_rows(values_only=True) if isinstance(r[0], (int, float))}


# the 7 categories of the analysis (the first version of the game worlds). Fixed here on purpose: the figures and the ARI / NMI numbers of the meeting pack
# are about these 7 categories and must not change when the worlds of the game are rearranged (the game has 11 worlds now, game_config.json).
CATEGORIES_7 = [("التحيات", "Greetings", [(289, 291), (293, 293)]), ("العائلة", "Family", [(192, 223)]), ("الأفعال", "Verbs", [(160, 191)]),
                ("العلاقات", "Relations", [(292, 292), (294, 298)]), ("الأماكن والاتجاهات", "Places and directions", [(273, 288)]), ("البيت", "Home", [(299, 310)]),
                ("الصفات والمشاعر", "Adjectives and feelings", [(224, 272)])]


def categories():
    """word id -> category index (0..6) and the names."""
    cat = {}
    for k, (_, _, ranges) in enumerate(CATEGORIES_7):
        for a, b in ranges:
            for i in range(a, b + 1):
                cat[f"{i:04d}"] = k
    return cat, [c[0] for c in CATEGORIES_7], [c[1] for c in CATEGORIES_7]


def collect():
    """One pass over the unique videos: class means (151 x 4480), PCA(50) of all videos, labels."""
    if CACHE.exists():
        return dict(np.load(CACHE, allow_pickle=True))
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    uniq_rel = set(sp["official_dedup"]["train"]) | set(sp["official_dedup"]["test"])
    items = [it for it in list_items() if it["rel"] in uniq_rel]
    X, y = [], []
    for k, it in enumerate(items):
        s = pp.preprocess_sample(feat_path(it["rel"]))
        if s is None:
            continue
        T = len(s["pose"])
        X.append(resample(np.concatenate([s["pose"].reshape(T, -1), s["hands"].reshape(T, -1)], axis=1)).ravel())
        y.append(it["sign"])
        if (k + 1) % 3000 == 0:
            print(f"  {k + 1}/{len(items)}", flush=True)
    X, y = np.stack(X), np.array(y)
    words = sorted(set(y))
    means = np.stack([X[y == w].mean(0) for w in words])
    Xc = X - X.mean(0)
    P = PCA(50, random_state=SEED).fit_transform(Xc)
    out = dict(words=np.array(words), means=means, P_videos=P.astype(np.float32), y=y, n_videos=np.array(len(y)))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


def draw(Z, words, true_k, km_k, cat_names, lang, names, ari, nmi, path):
    ar = lang == "ar"
    if ar:
        from matplotlib import font_manager
        have = {f.name for f in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next(f for f in ("Segoe UI", "Tahoma", "Arial", "Dubai") if f in have)
    lab = (lambda w: shape(names[w][0])) if ar else (lambda w: str(names[w][1]))
    T = (lambda a, e: shape(a) if ar else e)
    fig, axs = plt.subplots(1, 2, figsize=(21, 10.5))
    for ax, ks, title in ((axs[0], true_k, T("حسب الفئة الحقيقية (7 فئات)", "By true category (7 categories)")),
                          (axs[1], km_k, T("بعد K-Means (k=7): ملوّنة حسب المجموعة", "After K-Means (k=7): colored by group"))):
        for j in range(7):
            m = ks == j
            if ax is axs[0]:
                name = cat_names[j]
                lbl = f"{shape(name) if ar else name} ({m.sum()})"
            else:
                lbl = T(f"المجموعة {j + 1}", f"Group {j + 1}") + f" ({m.sum()})"
            ax.scatter(Z[m, 0], Z[m, 1], s=46, color=COLORS[j], label=lbl, edgecolor="white", linewidth=.5, zorder=3)
        for i, w in enumerate(words):
            ax.annotate(lab(w), Z[i], fontsize=6.5, xytext=(3, 3), textcoords="offset points", alpha=.85, zorder=4)
        ax.set_title(title, fontsize=15)
        ax.set_xticks([]), ax.set_yticks([])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=10, frameon=False)
    fig.suptitle(T("t-SNE لمتوسط features كل كلمة (151 كلمة، نقطة لكل كلمة)", "t-SNE of the mean features of each word (151 words, one point per word)"), fontsize=17)
    fig.text(0.5, 0.925, f"K-Means vs " + T("الفئات الحقيقية", "true categories") + f":  ARI = {ari:.3f}   |   NMI = {nmi:.3f}", ha="center", fontsize=14,
             bbox=dict(boxstyle="round", fc="white", ec="#444"))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = collect()
    names, (cat, cat_ar, cat_en) = load_names(), categories()
    words = [str(w) for w in d["words"]]
    assert len(words) == 151 and set(words) == set(cat), "the 151 words and the 7 categories must match"
    true_k = np.array([cat[w] for w in words])

    # ---- 151 points: t-SNE + K-Means(7) on the same 50-d PCA input
    M = d["means"] - d["means"].mean(0)
    P = PCA(50, random_state=SEED).fit_transform(M)
    km = KMeans(7, n_init=20, random_state=SEED).fit(P)
    ari, nmi = adjusted_rand_score(true_k, km.labels_), normalized_mutual_info_score(true_k, km.labels_)
    Z = TSNE(2, perplexity=20, init="pca", random_state=SEED).fit_transform(P)
    for lang, cn in (("ar", cat_ar), ("en", cat_en)):
        draw(Z, words, true_k, km.labels_, cn, lang, names, ari, nmi, OUT / f"clustering_151words_{lang}.png")
    cont = np.zeros((7, 7), int)
    for t, k in zip(true_k, km.labels_):
        cont[t, k] += 1
    print(f"words: ARI {ari:.3f} NMI {nmi:.3f}; K-Means group sizes {np.bincount(km.labels_).tolist()}; category sizes {np.bincount(true_k).tolist()}")

    # ---- all videos: K-Means k=151 against the words (numbers only)
    y = d["y"]
    kv = KMeans(151, n_init=3, random_state=SEED).fit(d["P_videos"])
    ari_v, nmi_v = adjusted_rand_score(y, kv.labels_), normalized_mutual_info_score(y, kv.labels_)
    print(f"videos: {int(d['n_videos'])} videos, K-Means k=151 vs the words: ARI {ari_v:.3f} NMI {nmi_v:.3f}")
    res = dict(words=dict(n_points=151, k=7, ari=ari, nmi=nmi, contingency_category_x_group=cont.tolist(), categories_ar=cat_ar, categories_en=cat_en),
               videos=dict(n_videos=int(d["n_videos"]), k=151, ari=ari_v, nmi=nmi_v, input="centered, PCA(50), K-Means n_init=3, seed 0"))
    (OUT / "tables" / "clustering_151words_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(cont, index=cat_ar, columns=[f"group {i + 1}" for i in range(7)]).to_csv(OUT / "tables" / "clustering_151words_contingency.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
