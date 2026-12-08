"""Weak-word analysis of one finished run (confusion matrix + motion-space evidence).

  python scripts/analyze_confusion.py --run-dir outputs/runs/<name> [--out docs/evidence/<name>] [--log-mlflow]

Writes weak_words.csv, weak_words.md, confusion_worst15.png, analysis_summary.json to --out; with --log-mlflow the
PNG/CSV/MD are also logged as artifacts (folder "analysis") of the MLflow run of that training run.
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import prepare_data as pdm  # noqa: E402

K = 15          # words to report
T_DESC = 16     # time steps of the motion descriptor


def descriptor(path):
    s = pdm.preprocess_sample(path)
    if s is None:
        return None
    o = pdm.fix_length(s)
    x, fm = o["x"], o["frame_mask"].astype(bool)
    xv = x[fm]
    idx = np.linspace(0, len(xv) - 1, T_DESC).round().astype(int)
    return xv[idx].reshape(-1)


def names():
    import openpyxl
    ws = openpyxl.load_workbook(config.karsl_dir() / "KARSL-150_Labels.xlsx").active
    return {f"{int(r[0]):04d}": (r[1], r[2]) for r in ws.iter_rows(values_only=True) if isinstance(r[0], (int, float))}


def main():
    ap = argparse.ArgumentParser()
    config.add_path_args(ap)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--splits", default=None, help="splits.json the run was trained on (default: path stored in the run's config)")
    ap.add_argument("--log-mlflow", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cache", default=None, help="npz cache of descriptors")
    a = ap.parse_args(); config.apply_args(a)
    run = Path(a.run_dir); cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    fold = cfg["fold"]
    out = Path(a.out) if a.out else ROOT / "docs" / "evidence" / run.name
    out.mkdir(parents=True, exist_ok=True)

    sp = json.loads(Path(a.splits or cfg["splits"]).read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]; C = len(classes); ci = {c: i for i, c in enumerate(classes)}
    f = sp["folds"][fold]
    nm = names()
    cm = np.load(run / "confusion_matrix.npy")
    n_i = cm.sum(1); acc = np.diag(cm) / np.maximum(n_i, 1)
    held = {r.split("/")[0] for r in f["test"]}
    print("held-out persons:", held, "| test videos:", int(cm.sum()))

    # ---- worst words (ties broken by more videos first) ----
    order = sorted(range(C), key=lambda i: (acc[i], -n_i[i]))
    order = [i for i in order if n_i[i] > 0][:K]

    # ---- motion descriptors of every video of the fold (train+val persons vs held-out person) ----
    rels = [(r, "other") for k in ("train", "val") for r in f.get(k, [])] + [(r, "held") for r in f["test"]]
    cache = Path(a.cache) if a.cache else None
    if cache and cache.exists():
        z = np.load(cache, allow_pickle=True); D, meta = z["D"], list(map(tuple, z["meta"]))
    else:
        paths = [str(pdm.feat_path(r)) for r, _ in rels]
        with Pool(a.workers) as p:
            ds = p.map(descriptor, paths, chunksize=40)
        keep = [i for i, d in enumerate(ds) if d is not None]
        D = np.stack([ds[i] for i in keep]).astype(np.float32)
        meta = [(rels[i][0].split("/")[0], rels[i][0].split("/")[2], rels[i][1]) for i in keep]
        if cache:
            np.savez(cache, D=D, meta=np.array(meta, dtype=object))
    person = np.array([m[0] for m in meta]); lab = np.array([ci[m[1]] for m in meta]); grp = np.array([m[2] for m in meta])
    oth = [p for p in sorted(set(person[grp == "other"]))]
    print("training persons:", oth)

    mu_oth = np.full((C, D.shape[1]), np.nan, np.float32)      # class means over all non-held-out persons
    mu_held = np.full((C, D.shape[1]), np.nan, np.float32)
    mu_p = {p: np.full((C, D.shape[1]), np.nan, np.float32) for p in oth}
    for c in range(C):
        m = (lab == c) & (grp == "other")
        if m.any(): mu_oth[c] = D[m].mean(0)
        m = (lab == c) & (grp == "held")
        if m.any(): mu_held[c] = D[m].mean(0)
        for p in oth:
            m = (lab == c) & (person == p)
            if m.any(): mu_p[p][c] = D[m].mean(0)
    dist = lambda u, v: float(np.linalg.norm(u - v))
    # baseline: how far does the held-out person drift from the others, in general?
    drift = np.array([dist(mu_held[c], mu_oth[c]) for c in range(C)])
    # how far apart are the two training persons (same word)?
    pair = np.array([dist(mu_p[oth[0]][c], mu_p[oth[1]][c]) if len(oth) > 1 else np.nan for c in range(C)])

    # model accuracy per word on the validation part (persons seen in training, other recording days)
    import torch
    from torch.utils.data import DataLoader
    import evaluate as ev
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck_classes, _ = ev.load_checkpoint(run / "best.pt", dev)
    vds = pdm.KeypointDataset(f["val"], classes, train=False)
    lg, yv = ev.predict(model, DataLoader(vds, batch_size=128, num_workers=0), dev)
    pv = lg.argmax(1).numpy(); yv = yv.numpy()
    val_acc = np.array([(pv[yv == c] == c).mean() if (yv == c).any() else np.nan for c in range(C)])
    # model-free check: nearest class mean (training persons) for every held-out video
    hi = np.where(grp == "held")[0]
    M_oth = np.nan_to_num(mu_oth, nan=1e9)
    nn_pred = np.array([np.argmin(((M_oth - D[i]) ** 2).sum(1)) for i in hi]); nn_y = lab[hi]
    tm_acc = np.array([(nn_pred[nn_y == c] == c).mean() if (nn_y == c).any() else np.nan for c in range(C)])
    print(f"template-matching top-1 on held-out person: {(nn_pred == nn_y).mean():.3f} | model val top-1 {(pv == yv).mean():.3f}")

    rows = []
    for c in order:
        row = cm[c].copy(); row[c] = 0
        q = int(row.argmax()); share = row[q] / max(n_i[c], 1)
        # (1) motion similarity between c and its partner among the training persons
        d_cq = dist(mu_oth[c], mu_oth[q]); dists = np.array([dist(mu_oth[c], mu_oth[j]) for j in range(C)]); dists[c] = np.inf
        rank_q = int((dists < d_cq).sum()) + 1                    # 1 = nearest word in motion space
        # does the partner also get confused with c (symmetric confusion)?
        back = cm[q, c] / max(n_i[q], 1)
        # (2) held-out person vs others for this word
        drift_c = drift[c]; drift_pct = float((drift < drift_c).mean())   # percentile among all words
        # (3) does the held-out person's c look more like partner q (as performed by others) than like c?
        closer_to_q = dist(mu_held[c], mu_oth[q]) < dist(mu_held[c], mu_oth[c])
        # (4) cross-person consistency among the training persons (same word)
        rows.append(dict(
            class_id=classes[c], arabic=nm[classes[c]][0], english=nm[classes[c]][1], n_test=int(n_i[c]),
            acc=float(acc[c]), top_confused_id=classes[q], top_confused_ar=nm[classes[q]][0], top_confused_en=nm[classes[q]][1],
            confused_share=float(share), reverse_share=float(back), partner_motion_rank=rank_q,
            heldout_drift=float(drift_c), heldout_drift_percentile=drift_pct,
            train_persons_distance=float(pair[c]) if len(oth) > 1 else None, heldout_looks_like_partner=bool(closer_to_q),
            val_acc=float(val_acc[c]), template_match_acc=float(tm_acc[c])))
    # classification (all failing words, not only the printed ones)
    def verdict(c, q, rank_q):
        similar = rank_q <= 3
        seen_ok = val_acc[c] >= 0.7                     # the model does recognise this word for the persons it was trained on
        personal = seen_ok and tm_acc[c] < 0.5          # ... and even a template matcher fails on the held-out person
        return ("both" if similar and personal else "similar-motion" if similar else
                "person-specific" if personal else "unclear")
    allz = [c for c in range(C) if n_i[c] > 0 and acc[c] == 0]
    zero_v = {}
    for c in allz:
        row = cm[c].copy(); row[c] = 0; q = int(row.argmax())
        d_cq = dist(mu_oth[c], mu_oth[q]); dd = np.array([dist(mu_oth[c], mu_oth[j]) for j in range(C)]); dd[c] = np.inf
        zero_v[classes[c]] = verdict(c, q, int((dd < d_cq).sum()) + 1)
    for r in rows:
        r["verdict"] = zero_v.get(r["class_id"]) or verdict(ci[r["class_id"]], ci[r["top_confused_id"]], r["partner_motion_rank"])
    med_drift = float(np.median(drift))

    import csv
    with open(out / "weak_words.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    md = [f"# Weakest {K} words — {run.name}", "",
          f"Held-out person(s): {sorted(held)} · test videos: {int(cm.sum())} · overall top-1: {np.diag(cm).sum()/cm.sum():.3f}", "",
          "| # | word | English | n | acc | most confused with | share | reverse | partner motion rank | val acc | template acc | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        md.append(f"| {i} | {r['arabic']} ({r['class_id']}) | {r['english']} | {r['n_test']} | {r['acc']:.0%} | "
                  f"{r['top_confused_ar']} ({r['top_confused_id']}) | {r['confused_share']:.0%} | {r['reverse_share']:.0%} | "
                  f"{r['partner_motion_rank']} | {r['val_acc']:.0%} | {r['template_match_acc']:.0%} | {r['verdict']} |")
    from collections import Counter
    cnt = Counter(r["verdict"] for r in rows)
    cnt_all = Counter(zero_v.values())
    md += ["", f"verdicts (worst {K} printed): {dict(cnt)}",
           f"verdicts for ALL {len(allz)} words with 0% test accuracy: {dict(cnt_all)}", "",
           "Columns: *share* = fraction of this word's test videos predicted as the partner; *reverse* = fraction of the partner's "
           "videos predicted as this word; *partner motion rank* = rank of the partner among the nearest words to this one in "
           "motion space measured on the training persons only (1 = nearest); *val acc* = the model's accuracy for this word on the "
           "validation videos (persons seen in training, other days); *template acc* = accuracy of a model-free nearest-class-mean "
           "matcher (training persons' means) on the held-out person. Verdict: similar-motion = partner rank <= 3; "
           "person-specific = val acc >= 70% and template acc < 50% (recognised for seen persons, but the held-out person's "
           "version does not match); both = both conditions; unclear = neither."]
    (out / "weak_words.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # ---- mini confusion matrix (worst K words, + "other" column) ----
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # matplotlib >= 3.10 shapes Arabic itself (raqm): pass the raw text, no arabic_reshaper / bidi
    try:
        from matplotlib import font_manager
        have = {x.name for x in font_manager.fontManager.ttflist}
        plt.rcParams["font.family"] = next(x for x in ("Segoe UI", "Tahoma", "Arial", "Dubai") if x in have)
        lab_fn = lambda c: str(nm[classes[c]][0])
    except Exception:
        lab_fn = lambda c: nm[classes[c]][1]
    # rows = the K weakest words; columns = the words they are mostly predicted as (their top-1 partners) + "other"
    sel = order
    partners = []
    for c in sel:
        r = cm[c].copy(); r[c] = 0
        q = int(r.argmax())
        if q not in partners:
            partners.append(q)
    cols = partners
    M = np.zeros((len(sel), len(cols) + 2))                 # [partners..., itself, other]
    for r_i, c in enumerate(sel):
        for c_i, c2 in enumerate(cols):
            M[r_i, c_i] = cm[c, c2]
        M[r_i, len(cols)] = cm[c, c]
        M[r_i, len(cols) + 1] = cm[c].sum() - M[r_i, :len(cols) + 1].sum()
    Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    im = ax.imshow(Mn, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] > 0:
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if Mn[i, j] < .6 else "black")
    ax.set_xticks(range(len(cols) + 2))
    ax.set_xticklabels([f"{lab_fn(c)} ({classes[c]})" for c in cols] + ["(the word itself)", "other words"], rotation=90, fontsize=9)
    ax.set_yticks(range(len(sel)))
    # two lines: mixing Arabic, digits and "%" in one line makes the bidi algorithm print "%0" reversed
    ax.set_yticklabels([f"{lab_fn(c)} ({classes[c]}){chr(10)}acc {acc[c]:.0%}" for c in sel], fontsize=8)
    ax.set_xlabel("predicted as"); ax.set_ylabel("true word (test accuracy)")
    ax.set_title(f"Where the {K} weakest words go - {run.name}" + chr(10) + "cells = video counts, colour = row share")
    fig.colorbar(im, fraction=0.04); fig.savefig(out / "confusion_worst15.png", dpi=130, bbox_inches="tight"); plt.close(fig)

    summ = dict(run=run.name, heldout=sorted(held), overall_top1=float(np.diag(cm).sum() / cm.sum()),
                worst15_mean_acc=float(np.mean([acc[c] for c in order])), median_word_acc=float(np.median(acc[n_i > 0])),
                words_below_50pct=int(((acc < .5) & (n_i > 0)).sum()), verdicts_worst15=dict(cnt), verdicts_all_zero=dict(cnt_all), n_zero_acc_words=len(allz),
                template_top1=float((nn_pred == nn_y).mean()), val_top1=float((pv == yv).mean()),
                median_heldout_drift=med_drift, median_train_persons_distance=float(np.nanmedian(pair)) if len(oth) > 1 else None)
    (out / "analysis_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summ, indent=1, ensure_ascii=False)); print("\n".join(md[:25]))

    if a.log_mlflow:
        import mlflow
        rid = (run / "mlflow_run_id.txt").read_text().strip()
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        with mlflow.start_run(run_id=rid):
            for fn in ("confusion_worst15.png", "weak_words.csv", "weak_words.md", "analysis_summary.json"):
                mlflow.log_artifact(str(out / fn), artifact_path="analysis")
        print("logged to MLflow run", rid)


if __name__ == "__main__":
    main()
