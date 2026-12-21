"""The evaluation of the ConvTransformer (no flip) for the comparison with the models of the team (Conv1D+BiGRU, SiFormer). Nothing is trained: the checkpoints
outputs/runs/holdout_0X_cnn_transformer_noflip_s0 are evaluated on the same leave-one-signer-out folds (splits/splits.json).

  python scripts/evaluate_for_comparison.py [--out evaluation_for_comparison] [--skip-games]

Writes into the output folder: summary.json (everything), per_fold.csv, clustering.json, game_attempts.json + game_attempts.csv, split_and_exclusions.json (the split and the videos left
out, ONE file for the colleagues) and README.md. See the README there for the definitions.

Per fold: counts (train / validation / test videos), best epoch and the train / validation loss and accuracy of that epoch (as logged during the training: train = augmented, dropout on,
label smoothing 0.1 in its loss; validation = the last 15% of every (person, word) in time, never seen by the optimiser), then on the held-out signer: test loss (plain cross-entropy), top-1, top-5,
macro precision / recall / F1, weighted F1, correct videos, mean confidence (max softmax), time of ONE sample through the model on the CPU and on the GPU.
Aggregates: mean and std over the 3 folds (sample std, ddof = 1), the accuracy weighted by test videos, the best and the weakest fold, the generalization gaps.
Clustering: the embeddings (the pooled vector before the classification layer) of all videos of 10 words -> Standardize -> PCA 50 -> K-Means k = 10 -> ARI / NMI with the word and the person.
Game attempts: the real attempts of the player (game_attempts/): the requested word as top-1 / within the top 3.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as pp  # noqa: E402
import sign_logic as sl  # noqa: E402
from evaluate import compute_metrics, load_checkpoint  # noqa: E402
from game import logic, variants  # noqa: E402
from models import count_params  # noqa: E402

FOLDS = ["01", "02", "03"]
RUN = lambda f: ROOT / "outputs" / "runs" / f"holdout_{f}_cnn_transformer_noflip_s0"            # noqa: E731
FINAL = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"
CLUSTER_WORDS = ["0261", "0288", "0264", "0178", "0305", "0218", "0200", "0291", "0289", "0231"]
SEED = 20261209
GPU_PY = ROOT.parent / "Graduation project cs2" / ".venv_gpu" / "Scripts" / "python.exe"        # an environment with a CUDA torch (only executed; nothing is written there)


def sd(v):
    return float(np.std(np.asarray(v, float), ddof=1)) if len(v) > 1 else 0.0


def ms(v):
    return dict(mean=float(np.mean(v)), std=sd(v), min=float(np.min(v)), max=float(np.max(v)))


# ----------------------------------------------------------------------------- one fold
@torch.no_grad()
def run_loader(model, rels, classes, embeddings=False, batch=128):
    """logits (N, C), labels (N,), embeddings (N, D) or None, number of videos whose preparation failed."""
    ds = pp.KeypointDataset(rels, classes, train=False)
    cap = {}
    h = model.head.register_forward_pre_hook(lambda m, inp: cap.__setitem__("e", inp[0].detach().cpu())) if embeddings else None
    logits, ys, emb = [], [], []
    model.eval()
    for x, _hm, fm, y in DataLoader(ds, batch_size=batch, shuffle=False):
        logits.append(model(x, fm).float())
        ys.append(y)
        if embeddings:
            emb.append(cap["e"])
    if h:
        h.remove()
    return torch.cat(logits), torch.cat(ys), (torch.cat(emb).numpy() if embeddings else None), len(ds.bad)


def time_one(ckpt, sample_file, device):
    py = sys.executable if device == "cpu" else str(GPU_PY)
    if device == "cuda" and not Path(py).exists():
        return None
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([py, str(ROOT / "scripts" / "time_inference.py"), "--ckpt", str(ckpt), "--device", device, "--sample", str(sample_file)], capture_output=True, text=True, env=env)
    return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None


def evaluate_fold(f, sp, classes, tmp):
    run = RUN(f)
    model, cls, ck = load_checkpoint(run / "best.pt", torch.device("cpu"))
    assert cls == classes
    rels = sp["folds"][f"holdout_{f}"]
    log = pd.read_csv(run / "log.csv")
    tm = json.loads((run / "test_metrics.json").read_text())
    be = int(tm["best_epoch"])
    row = log[log.epoch == be].iloc[0]
    t0 = time.time()
    logits, y, _, bad = run_loader(model, rels["test"], classes)
    m = compute_metrics(logits, y, len(classes))
    prob = torch.softmax(logits, 1)
    conf = prob.max(1).values.numpy()
    pred, yy = m["pred"], m["y"]
    P, R, F1, _ = precision_recall_fscore_support(yy, pred, average="macro", zero_division=0)
    wF1 = float(precision_recall_fscore_support(yy, pred, average="weighted", zero_division=0)[2])
    correct = int((pred == yy).sum())
    persons = np.array([r.split("/")[0] for r in rels["test"]])
    # one real sample for the timing
    ds = pp.KeypointDataset(rels["test"][:1], classes)
    x, _h, fm, _y = ds[0]
    np.savez(tmp / f"sample_{f}.npz", x=x.numpy(), frame_mask=fm.numpy())
    cpu, gpu = time_one(run / "best.pt", tmp / f"sample_{f}.npz", "cpu"), time_one(run / "best.pt", tmp / f"sample_{f}.npz", "cuda")
    sizes = {k: len(rels[k]) for k in ("train", "val", "test")}
    out = dict(
        fold=f"holdout_{f}", held_out_person=f, n_train=sizes["train"], n_val=sizes["val"], n_test=sizes["test"], n_test_skipped_bad=bad, best_epoch=be, epochs_run=int(log.epoch.max()),
        train_loss=float(row.train_loss), train_acc=float(row.train_acc), val_loss=float(row.val_loss), val_acc=float(row.val_acc), val_top5=float(row.val_top5), val_macro_f1=float(row.val_f1),
        test_loss=m["loss"], top1=m["top1"], top5=m["top5"], macro_precision=float(P), macro_recall=float(R), macro_f1=float(F1), weighted_f1=wF1, correct=correct, total=int(len(yy)),
        mean_confidence=float(conf.mean()), mean_confidence_correct=float(conf[pred == yy].mean()), mean_confidence_wrong=float(conf[pred != yy].mean()),
        generalization_gap_train_minus_test=float(row.train_acc) - m["top1"], generalization_gap_val_minus_test=float(row.val_acc) - m["top1"],
        inference_ms_cpu=cpu, inference_ms_gpu=gpu, per_person_test={p: dict(videos=int((persons == p).sum())) for p in sorted(set(persons))},
        agrees_with_training_log=bool(abs(correct - round(tm["test_top1"] * len(yy))) <= 2 and abs(m["top5"] - tm["test_top5"]) < 2.5 / len(yy) and abs(m["loss"] - tm["test_loss"]) < 5e-3),
        training_log_test_top1=tm["test_top1"], training_log_test_top5=tm["test_top5"], training_log_test_loss=tm["test_loss"],
        note_log="the training evaluated on the GPU with mixed precision; this evaluation is fp32 on the CPU: a difference of 1-2 videos (<= 0.03%) is expected",
        checkpoint=str(run.relative_to(ROOT) / "best.pt"), checkpoint_size_mb=(run / "best.pt").stat().st_size / 1e6, checkpoint_size_mib=(run / "best.pt").stat().st_size / 2 ** 20,
        parameters=count_params(model), evaluation_seconds=round(time.time() - t0, 1))
    return out, model


# ----------------------------------------------------------------------------- clustering
def clustering(models, sp, classes):
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    uniq = sp["official_dedup"]["train"] + sp["official_dedup"]["test"]
    rels = [r for r in uniq if r.split("/")[2] in CLUSTER_WORDS]
    word = np.array([r.split("/")[2] for r in rels])
    person = np.array([r.split("/")[0] for r in rels])
    per_fold = {}
    for f, model in models.items():
        _, _, E, bad = run_loader(model, rels, classes, embeddings=True)
        Z = StandardScaler().fit_transform(E)
        Zp = PCA(50, random_state=SEED).fit_transform(Z)
        lab = KMeans(10, n_init=10, random_state=SEED).fit_predict(Zp)
        unseen = person == f
        per_fold[f"holdout_{f}"] = dict(
            n_videos=len(rels), embedding_dim=int(E.shape[1]), pca_explained_variance=float(PCA(50, random_state=SEED).fit(Z).explained_variance_ratio_.sum()),
            ari_word=float(adjusted_rand_score(word, lab)), nmi_word=float(normalized_mutual_info_score(word, lab)),
            ari_person=float(adjusted_rand_score(person, lab)), nmi_person=float(normalized_mutual_info_score(person, lab)),
            unseen_person_only=dict(n_videos=int(unseen.sum()), ari_word=float(adjusted_rand_score(word[unseen], lab[unseen])), nmi_word=float(normalized_mutual_info_score(word[unseen], lab[unseen]))),
            skipped_bad=bad)
    keys = ["ari_word", "nmi_word", "ari_person", "nmi_person"]
    return dict(words=[dict(id=w, ar=names[w][0], en=names[w][1], videos=int((word == w).sum())) for w in CLUSTER_WORDS], n_videos=len(rels), persons={p: int((person == p).sum()) for p in sorted(set(person))},
                method="the pooled embedding before the classification layer (192-d, from each fold's checkpoint) of every unique video of the 10 words of the 3 persons -> StandardScaler -> PCA(50, random_state=seed) "
                       "-> KMeans(k=10, n_init=10, random_state=seed)", seed=SEED, per_fold=per_fold,
                mean={k: float(np.mean([v[k] for v in per_fold.values()])) for k in keys}, std={k: sd([v[k] for v in per_fold.values()]) for k in keys})


# ----------------------------------------------------------------------------- the real attempts of the player
def load_attempts():
    out = []
    for f in sorted(glob.glob(str(ROOT / "game_attempts" / "*.npz"))):
        z = np.load(f, allow_pickle=True)
        d = {k: z[k] for k in z.files}
        if "segment" not in d or "settings" not in d:
            continue
        tgt = str(d["target"])
        if not tgt.isdigit():
            continue                                                    # a sentence attempt
        i0, i1 = (int(x) for x in d["segment"])
        wh = tuple(int(x) for x in d["frame_wh"])
        seg = [dict(pose=d["pose"][i], hands=d["hands"][i], score=d["hand_score"][i], found=d["hand_found"][i], label=d["hand_label"][i], pose_found=bool(d["pose_found"][i]), t=float(d["timestamps"][i]))
               for i in range(i0, i1)]
        if len(seg) < 2:
            continue
        raw = sl.stack_frames(seg, wh, 30.0)
        s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"], timestamps=raw.get("timestamps"))
        if s is None:
            continue
        pr = json.loads(str(d["profile"])) if "profile" in d else None
        st = json.loads(str(d["settings"]))
        out.append(dict(file=os.path.basename(f), word=tgt, sample=s, hand=(pr or {}).get("dominant_hand") or "no profile", flipped=bool(st.get("input_flipped_before_mediapipe")),
                        stored=bool(json.loads(str(d["result"]))["success"])))
    return out


def rank_of(p, k):
    return int((p > p[k]).sum()) + 1


def game_attempts(models, final_model, classes):
    atts = load_attempts()
    cfg = logic.load_config()
    v = variants.Variants(cfg.orientation, cfg.duration)
    allm = {**{f"holdout_{f}": m for f, m in models.items()}, "final_all_persons": final_model}
    rows, per_model = [], {}
    for name, model in allm.items():
        res = []
        for a in atts:
            k = classes.index(a["word"])
            P = variants.probs_of(model, [a["sample"], pp.mirror_sample(a["sample"])])
            # the rule of the game at the time: the frame as it was recorded, the mirrored sign tried strictly (never for side words); and the CURRENT rule of the hand
            # (a "right" profile no longer flips on top of the calibration, so the model gets the mirror image of what was recorded)
            now = P[::-1] if a["hand"] == "right" else P
            r = dict(file=a["file"], word=a["word"], hand=a["hand"], model=name)
            for tag, M in (("recorded", P), ("current_rule", now)):
                idx = v.pick(M, k) if v.auto_orientation and a["word"] not in v.side else 0
                r[f"{tag}_played_rank"] = rank_of(M[0], k)
                r[f"{tag}_auto_rank"] = rank_of(M[idx], k)
            res.append(r)
        rows += res
        n = len(res)
        stat = lambda key, top, sel=lambda r: True: dict(  # noqa: E731
            n=sum(1 for r in res if sel(r)), top1=sum(1 for r in res if sel(r) and r[key] == 1), top3=sum(1 for r in res if sel(r) and r[key] <= top))
        per_model[name] = {tag: {how: {**stat(f"{tag}_{how}_rank", 3)} for how in ("played", "auto")} for tag in ("recorded", "current_rule")}
        per_model[name]["by_profile_current_rule_auto"] = {h: stat("current_rule_auto_rank", 3, lambda r, h=h: r["hand"] == h) for h in sorted({a["hand"] for a in atts})}
    n = len(atts)
    fold_names = [f"holdout_{f}" for f in models]
    mean = lambda tag, how, key: float(np.mean([per_model[m][tag][how][key] / n for m in fold_names]))      # noqa: E731
    summary = {tag: {how: dict(top1_mean=mean(tag, how, "top1"), top3_mean=mean(tag, how, "top3"), top1_std=sd([per_model[m][tag][how]["top1"] / n for m in fold_names]),
                               top3_std=sd([per_model[m][tag][how]["top3"] / n for m in fold_names])) for how in ("played", "auto")} for tag in ("recorded", "current_rule")}
    return dict(n_attempts=n, words=sorted({a["word"] for a in atts}), files=[a["file"] for a in atts],
                note="the cut sign of every attempt (game_attempts/*.npz, a player the models never saw). 'recorded' = the frame as the game fed it at the time; 'current_rule' = as the game feeds it now "
                     "(the rule of the hand changed: a 'right' profile no longer flips on top of the camera calibration, so for those attempts the model gets the mirror image of the recorded sign); "
                     "'played' = only that sign, 'auto' = the mirrored sign is also tried and used only if the requested word is its top-1 (strict) and not a side word, like the game. "
                     "Top-3 = the requested word is among the 3 most probable words (the game accepts it with one star).",
                per_model=per_model, mean_over_the_3_folds=summary, rows=rows)


# ----------------------------------------------------------------------------- the split and the videos left out (ONE file)
def split_file(sp, out):
    meta = sp["meta"]
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    excl = [dict(path=p, reason=r) for p, r in (ln.split("\t", 1) for ln in (ROOT / "splits" / "excluded.txt").read_text(encoding="utf-8").splitlines() if ln.strip())]
    dups = json.loads((ROOT / "splits" / "duplicates.json").read_text(encoding="utf-8"))
    removed = [r for d in dups for r in d["removed"]]
    folds = {k: dict(train=v["train"], val=v["val"], test=v["test"]) for k, v in sp["folds"].items()}
    doc = dict(
        description="The split of the KArSL words (151 isolated words, 3 signers) used for the comparison of the models, and the videos that were left out. Paths are relative to the KArSLn/ folder of the dataset: "
                    "<person>/<train|test>/<sign folder>/<file>.mp4 (the folder name is the label: 0160..0310). Every video is used at most once per fold; train, val and test of a fold are disjoint.",
        split_version=meta.get("split_version"), val_rule=meta.get("val_rule"), classes=[dict(id=c, ar=names[c][0], en=names[c][1]) for c in meta["classes"]],
        folds=dict(**folds, **{"_note": "holdout_0X = leave-one-signer-out: the test videos are ALL the unique videos of person X, train / val are the other two persons (val = the last 15% in time of every (person, word) pair)."}),
        official_dedup=dict(train=sp["official_dedup"]["train"], test=sp["official_dedup"]["test"], _note="the official KArSL train / test split with the duplicates and the mislabeled files removed (not used for the leave-one-signer-out results)."),
        left_out=dict(
            mislabeled=dict(count=len(excl), reason="the file name says another sign than the folder it is stored in (label conflict): the label is not trustworthy", videos=excl),
            duplicates=dict(count=len(removed), reason="a byte-identical video (md5) that exists more than once: one copy is kept (train is kept over test, then the lowest person), the others are removed so that no video is in train and test",
                            kinds=sorted({k for d in dups for k in d["kind"]}), groups=dups)),
        counts=dict(unique_videos_used=len(sp["official_dedup"]["train"]) + len(sp["official_dedup"]["test"]), mislabeled_removed=len(excl), duplicates_removed=len(removed),
                    raw_videos=len(sp["official_dedup"]["train"]) + len(sp["official_dedup"]["test"]) + len(excl) + len(removed), folds={k: {p: len(v[p]) for p in v} for k, v in folds.items()}))
    assert not set(removed) & (set(sp["official_dedup"]["train"]) | set(sp["official_dedup"]["test"]))
    assert not {e["path"] for e in excl} & (set(sp["official_dedup"]["train"]) | set(sp["official_dedup"]["test"]))
    for k, v in folds.items():
        assert not (set(v["train"]) & set(v["test"])) and not (set(v["train"]) & set(v["val"])) and not (set(v["val"]) & set(v["test"])), k
    text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
    Path(out).write_text(text, encoding="utf-8")
    return dict(file=Path(out).name, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), size_mb=round(len(text.encode("utf-8")) / 1e6, 2), counts=doc["counts"])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "evaluation_for_comparison"))
    ap.add_argument("--skip-games", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]
    torch.manual_seed(0)
    models, folds = {}, []
    with tempfile.TemporaryDirectory() as t:
        for f in FOLDS:
            print(f"fold {f} ...", file=sys.stderr, flush=True)
            r, m = evaluate_fold(f, sp, classes, Path(t))
            folds.append(r)
            models[f] = m
    keys = ["top1", "top5", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "test_loss", "val_loss", "val_acc", "train_loss", "train_acc", "mean_confidence", "best_epoch",
            "generalization_gap_train_minus_test", "generalization_gap_val_minus_test"]
    agg = {k: dict(mean=float(np.mean([r[k] for r in folds])), std=sd([r[k] for r in folds]), values=[r[k] for r in folds]) for k in keys}
    tot = sum(r["total"] for r in folds)
    best, worst = max(folds, key=lambda r: r["top1"]), min(folds, key=lambda r: r["top1"])
    cpu_ms, gpu_ms = [r["inference_ms_cpu"]["mean_ms"] for r in folds if r["inference_ms_cpu"]], [r["inference_ms_gpu"]["mean_ms"] for r in folds if r["inference_ms_gpu"]]
    summary = dict(
        model=dict(name="ConvTransformer (1D-CNN + Transformer encoder), no flip augmentation", architecture="LayerNorm -> 2 x [Conv1d(k=5) + LayerNorm + GELU] (192 ch) -> + learned positions -> 3 x Transformer encoder layer "
                   "(pre-norm, 4 heads, ff 512, GELU, dropout 0.2) -> masked mean pooling over the real frames -> Linear(192, 151)", parameters=folds[0]["parameters"],
                   checkpoint_size_mb=float(np.mean([r["checkpoint_size_mb"] for r in folds])), checkpoint_size_mib=float(np.mean([r["checkpoint_size_mib"] for r in folds])),
                   input_shape=dict(x=[64, 142], frame_mask=[64], batch="(B, 64, 142) and (B, 64)", layout="per frame: pose x,y of 7 points (14) + left hand x,y,z of 21 points (63) + right hand x,y,z (63) + 2 hand-present flags = 142; "
                                                                                                  "64 frames (longer videos are resampled, shorter ones padded and masked); coordinates normalised by the shoulders",
                                    keypoints="MediaPipe pose (7 upper-body points) and hands (2 x 21)"),
                   output="151 classes (the words 0160..0310)", training=dict(epochs_max=100, batch_size=64, lr=1e-3, weight_decay=0.05, label_smoothing=0.1, early_stopping_patience=10, monitor="val_acc", amp=True, seed=0, flip=False)),
        protocol=dict(evaluation="leave-one-signer-out, 3 folds; the test set of a fold = ALL unique videos of the held-out person; nothing was trained for this evaluation (the checkpoints of the training runs are evaluated)",
                      split_file="split_and_exclusions.json", checkpoints=[f["checkpoint"] for f in folds], std="sample standard deviation over the 3 folds (ddof = 1)",
                      precision_recall="macro = mean over the classes present in the labels or the predictions of the test set; weighted F1 weights by the number of test videos of each class; zero_division = 0",
                      confidence="the maximum softmax probability of the prediction", inference="forward pass of ONE sample (batch 1), mean of 300 runs after 30 warm-up runs; CPU = %s threads of this machine, GPU = NVIDIA GeForce MX330 (2 GB); "
                                                                                                "preprocessing and MediaPipe are NOT included" % folds[0]["inference_ms_cpu"]["threads"] if folds[0]["inference_ms_cpu"] else "see per fold",
                      logged_train_metrics="train loss / accuracy are the values logged by the training at the best epoch (augmented, dropout on, the loss with label smoothing 0.1)", environment=dict(torch=torch.__version__)),
        folds=folds, aggregate=dict(metrics=agg, weighted_accuracy=float(sum(r["correct"] for r in folds) / tot), total_test_videos=tot, correct_total=int(sum(r["correct"] for r in folds)),
                                    best_fold=dict(fold=best["fold"], top1=best["top1"]), weakest_fold=dict(fold=worst["fold"], top1=worst["top1"]),
                                    generalization_gap=dict(train_minus_test_mean=agg["generalization_gap_train_minus_test"]["mean"], val_minus_test_mean=agg["generalization_gap_val_minus_test"]["mean"],
                                                            note="gap = accuracy on the training / validation data minus top-1 on the unseen signer (validation is from the SAME signers as training, so it is a small gap by design)"),
                                    inference_ms=dict(cpu_mean=float(np.mean(cpu_ms)) if cpu_ms else None, gpu_mean=float(np.mean(gpu_ms)) if gpu_ms else None)))
    summary["clustering"] = clustering(models, sp, classes)
    print("clustering done", file=sys.stderr, flush=True)
    if not a.skip_games:
        fm, _, _ = load_checkpoint(FINAL, torch.device("cpu"))
        g = game_attempts(models, fm, classes)
        rows = g.pop("rows")
        summary["game_attempts"] = g
        pd.DataFrame(rows).to_csv(out / "game_attempts.csv", index=False)
        (out / "game_attempts.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    summary["split_file"] = split_file(sp, out / "split_and_exclusions.json")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "clustering.json").write_text(json.dumps(summary["clustering"], ensure_ascii=False, indent=1), encoding="utf-8")
    flat = [{k: (v if not isinstance(v, dict) else json.dumps(v, ensure_ascii=False)) for k, v in r.items()} for r in folds]
    with open(out / "per_fold.csv", "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(flat[0]))
        wr.writeheader()
        wr.writerows(flat)
    print("wrote", out, file=sys.stderr)
    ag = summary["aggregate"]
    print(json.dumps(dict(top1=agg["top1"], top5=agg["top5"], macro_f1=agg["macro_f1"], weighted_accuracy=ag["weighted_accuracy"], best=ag["best_fold"], weakest=ag["weakest_fold"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
