"""Dataset analysis (tables + plots). Reads features_v2/ (format 2) via prepare_data.preprocess_sample (nearest-wrist hand assignment).
Full run: after extraction and build_splits.py (splits/) finished. --smoke (or missing splits.json): only the npz
that exist in features_v2, no dedup information (before == after).

Outputs -> outputs/analysis/ : tables/*.csv, tables.md, *.png
Plot label language: --lang en (default, English words from KARSL-150_Labels.xlsx) or --lang ar (Arabic words,
PNG files get an _ar suffix). CSVs and printed pairs always show both.
Arabic shaping: matplotlib >= 3.10 shapes and orders Arabic text itself, so raw strings are passed to it (running
arabic-reshaper + python-bidi on top of that double-processes the text and REVERSES the letters). Older matplotlib
versions need arabic-reshaper + python-bidi; shape() below picks the right way.
Options: --smoke (only existing npz), --max-per-class N (quick check on N videos per word).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_data as pp                       # noqa: E402
import config  # noqa: E402
from build_splits import list_items, feat_path  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
LANG = "en"
for i, a in enumerate(sys.argv):
    if a == "--lang" and i + 1 < len(sys.argv):
        LANG = sys.argv[i + 1]
    elif a.startswith("--lang="):
        LANG = a.split("=", 1)[1]
assert LANG in ("en", "ar"), "--lang must be en or ar"
SUF = "_ar" if LANG == "ar" else ""
MAXPC = None
for i, a in enumerate(sys.argv):
    if a == "--max-per-class" and i + 1 < len(sys.argv):
        MAXPC = int(sys.argv[i + 1])
MPL_SHAPES_ARABIC = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)


def shape(text):
    """Arabic string ready for matplotlib (see module docstring)."""
    if MPL_SHAPES_ARABIC:
        return str(text)
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(str(text)))


if LANG == "ar":
    from matplotlib import font_manager
    _have = {f.name for f in font_manager.fontManager.ttflist}
    _font = next((f for f in ("Segoe UI", "Tahoma", "Arial", "Dubai", "Noto Naskh Arabic") if f in _have), None)
    assert _font, "no Arabic-capable font found"
    plt.rcParams["font.family"] = _font
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "analysis"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
N_RES = 32          # frames per sample for class means / t-SNE
TSNE_N = 3000
SEED = 0
PERSONS = ("01", "02", "03")


def resample(arr, n=N_RES):
    """Linear interpolation along time to n frames. arr (T, ...)."""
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


def save_table(df, name, md, title):
    df.to_csv(OUT / "tables" / f"{name}.csv", encoding="utf-8-sig")
    md.append(f"\n### {title}\n\n```\n{df.to_string()}\n```\n")
    print(f"\n== {title} ==\n{df.to_string()}")


def pick_distinct_words(S, classes, k=10):
    """k words that differ most in motion: greedy farthest-point sampling on the class-mean cosine distance
    (1 - centered cosine). Start = the word least similar to all others. Deterministic."""
    D = 1 - S
    first = int(np.argmax(D.mean(1)))
    chosen = [first]
    while len(chosen) < min(k, len(classes)):
        dmin = D[:, chosen].min(1)
        dmin[chosen] = -1
        chosen.append(int(np.argmax(dmin)))
    return [classes[i] for i in chosen]


def clustering_figure(X_all, sgn_all, pers_all, classes, S_cen, lab, both):
    """Doctor's request: 10 words, ALL their videos. Panels: before clustering (gray) | after K-Means (k=10, fitted on
    the 50-d PCA features, the same input t-SNE gets) | true word labels with ARI and NMI of K-Means vs the words |
    colored by person (is the split of a word into several groups caused by the signer?)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    if len(classes) < 3:
        print("clustering figure skipped (too few classes)")
        return
    pick = pick_distinct_words(S_cen, classes)
    k = len(pick)
    sel = np.isin(sgn_all, pick)
    X, y, pe = X_all[sel], sgn_all[sel], pers_all[sel]
    X = X - X.mean(0)
    P = PCA(min(50, X.shape[0] - 1, X.shape[1]), random_state=SEED).fit_transform(X)
    km = KMeans(k, n_init=10, random_state=SEED).fit(P)
    ari, nmi = adjusted_rand_score(y, km.labels_), normalized_mutual_info_score(y, km.labels_)
    Z = TSNE(2, perplexity=min(30, max(2, (len(P) - 1) / 3)), init="pca", random_state=SEED).fit_transform(P)
    ari_p, nmi_p = adjusted_rand_score(pe, km.labels_), normalized_mutual_info_score(pe, km.labels_)
    # signer effect inside a word: mean distance (50-d PCA space) between videos of the same word, same person vs different person
    from scipy.spatial.distance import pdist, squareform
    D = squareform(pdist(P))
    prow = []
    for c in pick:
        m = np.where(y == c)[0]
        Dm, pm = D[np.ix_(m, m)], pe[m]
        same = (pm[:, None] == pm[None, :]) & ~np.eye(len(m), dtype=bool)
        diff = pm[:, None] != pm[None, :]
        prow.append(dict(word=f"{c} {both(c)}", videos=len(m), persons=len(set(pm)), same_person_dist=Dm[same].mean(),
                         other_person_dist=Dm[diff].mean() if diff.any() else np.nan))
    pdf = pd.DataFrame(prow).round(2)
    pdf["ratio"] = (pdf.other_person_dist / pdf.same_person_dist).round(2)
    print(f"\n== signer effect inside each word (distance in PCA space) ==\n{pdf.to_string()}")
    pdf.to_csv(OUT / "tables" / "clustering_10words_person_effect.csv", index=False, encoding="utf-8-sig")
    print(f"K-Means vs PERSON: ARI {ari_p:.3f} NMI {nmi_p:.3f} (vs word: ARI {ari:.3f} NMI {nmi:.3f})")
    print(f"\n== clustering: {k} words, {len(y)} videos | ARI {ari:.3f} | NMI {nmi:.3f} ==")
    for c in pick:
        print(f"  {c} {both(c)}: {(y == c).sum()} videos")
    cmap = plt.get_cmap("tab10")
    fig, axs = plt.subplots(1, 4, figsize=(28, 8.2))
    axs[0].scatter(*Z.T, s=9, c="#9a9a9a", alpha=.7)
    axs[0].set_title("Before clustering (no labels)")
    for j in range(k):
        m = km.labels_ == j
        axs[1].scatter(*Z[m].T, s=9, color=cmap(j), alpha=.75)
    for j in range(k):                                  # cluster centers drawn at the mean t-SNE position of the cluster
        cx, cy = Z[km.labels_ == j].mean(0)
        axs[1].scatter([cx], [cy], marker="X", s=260, color=cmap(j), edgecolor="black", linewidth=1.6, zorder=5)
        axs[1].text(cx, cy, str(j + 1), ha="center", va="center", fontsize=7, color="white", zorder=6, weight="bold")
    axs[1].set_title(f"After K-Means (k={k}); X = cluster center (mean position in the t-SNE plane)")
    for j, c in enumerate(pick):
        m = y == c
        axs[2].scatter(*Z[m].T, s=9, color=cmap(j), alpha=.75, label=f"{c} {lab(c)}")
    axs[2].set_title("True word labels")
    axs[2].text(0.02, 0.98, f"K-Means vs true words\nARI = {ari:.3f}\nNMI = {nmi:.3f}", transform=axs[2].transAxes,
                va="top", fontsize=12, bbox=dict(boxstyle="round", fc="white", ec="#444", alpha=.9))
    axs[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, fontsize=9, markerscale=2.2, frameon=False)
    pcol = {"01": "#1f77b4", "02": "#ff7f0e", "03": "#2ca02c"}
    for q in PERSONS:
        m = pe == q
        axs[3].scatter(*Z[m].T, s=9, color=pcol[q], alpha=.7, label=f"person {q} ({m.sum()} videos)")
    axs[3].set_title("Colored by person (signer)")
    axs[3].legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=1, fontsize=9, markerscale=2.2, frameon=False)
    axs[3].text(0.02, 0.98, f"K-Means vs person\nARI = {ari_p:.3f}\nNMI = {nmi_p:.3f}", transform=axs[3].transAxes,
                va="top", fontsize=12, bbox=dict(boxstyle="round", fc="white", ec="#444", alpha=.9))
    for a in axs:
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlabel("t-SNE 1")
        a.set_ylabel("t-SNE 2")
    fig.suptitle(f"{k} words that differ most in motion - {len(y)} videos (all persons) - K-Means on 50-d PCA of the keypoint features",
                 fontsize=13)
    fig.savefig(OUT / f"tsne_clustering_10words{SUF}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    ct = pd.crosstab(pd.Series([f"{c} {both(c)}" for c in y], name="word"), pd.Series(km.labels_ + 1, name="cluster"))
    ct.to_csv(OUT / "tables" / "clustering_10words_contingency.csv", encoding="utf-8-sig")
    pd.DataFrame([dict(words=" | ".join(f"{c} {both(c)}" for c in pick), videos=len(y), k=k, ARI=round(ari, 4),
                       NMI=round(nmi, 4), ARI_vs_person=round(ari_p, 4), NMI_vs_person=round(nmi_p, 4))]).to_csv(OUT / "tables" / "clustering_10words_metrics.csv", index=False, encoding="utf-8-sig")


def main():
    names = load_names()
    en = lambda s: names.get(s, ("", s))[1]
    both = lambda s: f"{names[s][0]} ({names[s][1]})" if s in names else s
    lab = (lambda s: shape(names[s][0])) if LANG == "ar" else en
    md = ["# Data analysis"]

    # ---------------- items before / after dedup ----------------
    allit = list_items()
    sp_f = ROOT / "splits" / "splits.json"
    smoke = "--smoke" in sys.argv or not sp_f.exists()
    if smoke:
        print("SMOKE MODE: only items that already have an npz; no dedup info (before == after); not a final result.")
        allit = [it for it in allit if feat_path(it["rel"]).exists()]
        uniq = [it for it in allit if it["name_sign"] == it["sign"]]
    else:
        sp = json.loads(sp_f.read_text(encoding="utf-8"))
        uniq_rel = set(sp["official_dedup"]["train"]) | set(sp["official_dedup"]["test"])
        uniq = [it for it in allit if it["rel"] in uniq_rel]
    if MAXPC:
        seen = Counter()
        keep = []
        for it in uniq:
            seen[it["sign"]] += 1
            if seen[it["sign"]] <= MAXPC:
                keep.append(it)
        uniq = keep
        print(f"--max-per-class {MAXPC}: using {len(uniq)} videos (quick check, not a result)")
    print(f"items before dedup: {len(allit)} | after (unique, excl. mislabeled): {len(uniq)}")
    md.append("\n> " + ("SMOKE MODE (partial data, no dedup info)" if smoke else "full run") + "\n")

    def count_table(items):
        df = pd.DataFrame([(i["sign"], i["person"], i["split"]) for i in items], columns=["sign", "person", "split"])
        t = df.pivot_table(index="sign", columns=["person", "split"], aggfunc="size", fill_value=0)
        t = t.reindex(sorted(names), fill_value=0)
        t["total"] = t.sum(axis=1)
        return t
    before, after = count_table(allit), count_table(uniq)
    save_table(before.assign(word=[both(s) for s in before.index]), "samples_per_class_before_dedup", md,
               "Samples per class / person / split - BEFORE dedup")
    save_table(after.assign(word=[both(s) for s in after.index]), "samples_per_class_after_dedup", md,
               "Samples per class / person / split - AFTER dedup")
    summ = pd.DataFrame({
        "before": pd.Series(Counter((i["person"], i["split"]) for i in allit)),
        "after": pd.Series(Counter((i["person"], i["split"]) for i in uniq))}).fillna(0).astype(int)
    summ["removed"] = summ["before"] - summ["after"]
    save_table(summ, "summary_before_after", md, "Totals per person/split, before vs after dedup")

    # ---------------- one pass over unique npz ----------------
    rng = np.random.default_rng(SEED)
    tsne_set = set(rng.choice(len(uniq), size=min(TSNE_N, len(uniq)), replace=False).tolist())
    rows, cls_sum, cls_n = [], {}, Counter()
    tsne_X, tsne_meta, missing, failed = [], [], 0, 0
    all_X, all_sign, all_pers = [], [], []                                              # every video (for the clustering figure)
    for k, it in enumerate(uniq):
        f = feat_path(it["rel"])
        if not f.exists():
            missing += 1
            continue
        with np.load(f) as z:
            T = len(z["pose"])
        s = pp.preprocess_sample(f)
        if s is None:
            failed += 1
            continue
        found = s["found_assigned"]                                   # detected hands assigned to left/right (before wrist filter)
        wr = s["pose"][:, [pp.L_WR, pp.R_WR]]                         # (T,2,2) normalized wrist xy
        path = np.abs(np.diff(wr, axis=0)).sum(axis=(0, 2)) if T > 1 else np.zeros(2)
        mv = int(np.argmax(path))
        rows.append(dict(person=it["person"], split=it["split"], sign=it["sign"], T=T,
                         raw_L=found[:, 0].mean(), raw_R=found[:, 1].mean(), raw_both=found.all(1).mean(),
                         prep_L=s["hand_mask"][:, 0].mean(), prep_R=s["hand_mask"][:, 1].mean(),
                         moving=("L" if mv == 0 else "R"), moving_raw=found[:, mv].mean(),
                         moving_prep=s["hand_mask"][:, mv].mean(),
                         filtered=int(s["hand_filtered"].sum()), interp=int(s["hand_interp"].sum())))
        vec = resample(np.concatenate([s["pose"].reshape(T, -1), s["hands"].reshape(T, -1)], axis=1)).ravel()
        cls_sum[it["sign"]] = cls_sum.get(it["sign"], 0) + vec
        cls_n[it["sign"]] += 1
        all_X.append(vec)
        all_sign.append(it["sign"])
        all_pers.append(it["person"])
        if k in tsne_set:
            tsne_X.append(vec)
            tsne_meta.append((it["person"], it["sign"]))
        if (k + 1) % 3000 == 0:
            print(f"  processed {k+1}/{len(uniq)}", flush=True)
    print(f"processed {len(rows)} | npz missing {missing} | preprocess failed {failed}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / "per_video_stats.csv", index=False)

    # ---------------- tables from the pass ----------------
    def tdesc(x):
        return pd.Series(dict(videos=len(x), min=x.min(), p5=x.quantile(.05), median=x.median(),
                              mean=x.mean(), p95=x.quantile(.95), max=x.max()))
    fr = df.groupby("person")["T"].apply(tdesc).unstack()
    fr.loc["all"] = tdesc(df["T"])
    save_table(fr.round(1), "frame_count_distribution", md, "Frames per video (after dedup)")
    det = (df.groupby("person")[["raw_L", "raw_R", "raw_both", "prep_L", "prep_R"]].mean() * 100).round(1)
    det.columns = ["raw Left %", "raw Right %", "raw Both %", "after prep Left %", "after prep Right %"]
    save_table(det, "hand_detection_per_person", md, "Hand detection rate per person (mean of per-video rates)")
    mvt = pd.DataFrame({
        "videos": df.groupby("person").size(),
        "moving=Left %": df.groupby("person").moving.apply(lambda m: (m == "L").mean() * 100),
        "moving=Right %": df.groupby("person").moving.apply(lambda m: (m == "R").mean() * 100),
        "moving hand detected raw %": df.groupby("person").moving_raw.mean() * 100,
        "moving hand detected after prep %": df.groupby("person").moving_prep.mean() * 100}).round(1)
    save_table(mvt, "moving_hand_per_person", md, "Moving hand (longer pose-wrist path) per person")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for p in PERSONS:
        ax.hist(df[df.person == p]["T"], bins=np.arange(10, 130, 3), alpha=.55, label=f"person {p}")
    ax.set_xlabel("frames per video")
    ax.set_ylabel("videos")
    ax.set_title("Video length distribution (after dedup)")
    ax.legend()
    fig.savefig(OUT / f"hist_video_lengths{SUF}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    cnt = pd.DataFrame([(i["sign"], i["person"]) for i in uniq], columns=["sign", "person"]).pivot_table(
        index="sign", columns="person", aggfunc="size", fill_value=0).reindex(sorted(names), fill_value=0)
    fig, ax = plt.subplots(figsize=(24, 6))
    cnt.plot(kind="bar", stacked=True, ax=ax, width=.9)
    ax.set_xticks(range(len(cnt)))
    ax.set_xticklabels([lab(s) for s in cnt.index], rotation=90, fontsize=6)
    ax.set_ylabel("unique videos")
    ax.set_title("Samples per class (after dedup, stacked by person)")
    fig.savefig(OUT / f"bar_samples_per_class{SUF}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # ---------------- class means + cosine similarity ----------------
    classes = sorted(cls_sum)
    M = np.stack([cls_sum[c] / cls_n[c] for c in classes])                   # (151, 32*140)
    labels = [lab(c) for c in classes]
    labels_csv = [f"{c} {both(c)}" for c in classes]

    def cosine(A):
        A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        return A @ A.T
    S_raw = cosine(M)
    S_cen = cosine(M - M.mean(axis=0, keepdims=True))                       # global mean removed
    for S, tag in ((S_raw, "raw"), (S_cen, "centered")):
        if len(classes) < 3:
            print(f"only {len(classes)} classes available - clustermap/top pairs skipped")
            break
        pd.DataFrame(S, index=labels_csv, columns=labels_csv).to_csv(
            OUT / "tables" / f"class_cosine_{tag}.csv", encoding="utf-8-sig")
        d = pd.DataFrame(S, index=labels, columns=labels)
        g = sns.clustermap(d, cmap="viridis", figsize=(26, 26), xticklabels=True, yticklabels=True,
                           dendrogram_ratio=0.08, cbar_pos=(0.02, 0.85, 0.02, 0.1))
        g.ax_heatmap.tick_params(labelsize=4.5)
        g.figure.suptitle(f"Class-mean cosine similarity ({tag}) - {len(classes)} classes", y=0.995)
        g.savefig(OUT / f"clustermap_cosine_{tag}{SUF}.png", dpi=110)
        plt.close(g.figure)
        iu = np.triu_indices(len(classes), 1)
        vals = S[iu]
        top = np.argsort(-vals)[:10]
        print(f"\n== top 10 most similar word pairs ({tag} cosine) ==")
        pair_rows = []
        for r, t in enumerate(top, 1):
            a, b = classes[iu[0][t]], classes[iu[1][t]]
            pair_rows.append(dict(rank=r, cosine=round(float(vals[t]), 4), word_a=f"{a} {names[a][0]} ({names[a][1]})",
                                  word_b=f"{b} {names[b][0]} ({names[b][1]})"))
            print(f"{r:2d}. {vals[t]:.3f} | {a} {names[a][0]} ({names[a][1]})  <->  {b} {names[b][0]} ({names[b][1]})")

        pd.DataFrame(pair_rows).to_csv(OUT / "tables" / f"top10_similar_pairs_{tag}.csv", index=False, encoding="utf-8-sig")

    # ---------------- clustering figure (10 words) ----------------
    clustering_figure(np.stack(all_X), np.array(all_sign), np.array(all_pers), classes, S_cen, lab, both)

    # ---------------- t-SNE ----------------
    X = np.stack(tsne_X)
    X = X - X.mean(0)
    nc = min(50, X.shape[0] - 1, X.shape[1])
    Z = TSNE(2, perplexity=min(30, max(2, (len(X) - 1) / 3)), init="pca", random_state=SEED).fit_transform(
        PCA(nc, random_state=SEED).fit_transform(X))
    pers = np.array([m[0] for m in tsne_meta])
    sgn = np.array([m[1] for m in tsne_meta])
    fig, ax = plt.subplots(figsize=(8, 7))
    for p in PERSONS:
        ax.scatter(*Z[pers == p].T, s=6, alpha=.6, label=f"person {p}")
    ax.legend()
    ax.set_title(f"t-SNE ({len(Z)} videos) colored by person")
    fig.savefig(OUT / f"tsne_by_person{SUF}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    pick = list(np.random.default_rng(SEED).choice(classes, min(10, len(classes)), replace=False))
    fig, ax = plt.subplots(figsize=(9, 7))
    other = ~np.isin(sgn, pick)
    ax.scatter(*Z[other].T, s=4, c="lightgray", label="other classes")
    for c in pick:
        m = sgn == c
        ax.scatter(*Z[m].T, s=14, label=f"{c} {lab(c)}")
    ax.legend(fontsize=7, loc="best")
    ax.set_title("t-SNE colored by 10 selected classes")
    fig.savefig(OUT / f"tsne_by_class{SUF}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\nall outputs in", OUT)


if __name__ == "__main__":
    main()
