"""Dataset analysis (tables + plots). Reads features_v2/ (format 2) via prepare_data.preprocess_sample (nearest-wrist hand assignment).
Full run: after extraction and build_splits.py (splits/) finished. --smoke (or missing splits.json): only the npz
that exist in features_v2, no dedup information (before == after).

Outputs -> outputs/analysis/ : tables/*.csv, tables.md, *.png
Plot label language: --lang en (default, English words from KARSL-150_Labels.xlsx) or --lang ar (Arabic words,
shaped with arabic-reshaper + python-bidi; PNG files get an _ar suffix). CSVs and printed pairs always show both.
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
if LANG == "ar":
    import arabic_reshaper
    from bidi.algorithm import get_display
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


def main():
    names = load_names()
    en = lambda s: names.get(s, ("", s))[1]
    both = lambda s: f"{names[s][0]} ({names[s][1]})" if s in names else s
    lab = (lambda s: get_display(arabic_reshaper.reshape(str(names[s][0])))) if LANG == "ar" else en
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
        for r, t in enumerate(top, 1):
            a, b = classes[iu[0][t]], classes[iu[1][t]]
            print(f"{r:2d}. {vals[t]:.3f} | {a} {names[a][0]} ({names[a][1]})  <->  {b} {names[b][0]} ({names[b][1]})")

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
