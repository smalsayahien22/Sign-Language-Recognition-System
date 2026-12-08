"""Train / evaluate a sign classifier on one split fold.

Example:
  python src/train.py --fold holdout_03 --model cnn_transformer          (flip is OFF by default; add --flip to enable)
  python src/train.py --fold official_dedup --model gru --no-flip --epochs 40

Each run writes outputs/runs/<name>/ : config.json, train.log, log.csv, best.pt, test_metrics.json,
confusion_matrix.npy / .png, per_person_test.json.
Needs splits/splits.json (build_splits.py) and features_v2/ (run_extraction.py).
Every run is logged to MLflow (metadata: mlflow.db, artifacts: mlruns/, experiment "sujood-ksl"): params (config + git commit),
per-epoch metrics, final test metrics, artifacts, model. The run id is printed and saved in mlflow_run_id.txt.
--limit N : quick pipeline check on N ready files of features_v2 with a random 70/15/15 split (ignores splits.json).
"""
import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from evaluate import evaluate_loader, per_person_accuracy  # noqa: E402  (metrics shared with evaluate.py)
from models import build_model, count_params  # noqa: E402
from prepare_data import FEATURES, KeypointDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATE = re.compile(r"\((\d+_\d+_\d+)_\d+_\d+_\d+\)")


def parse_args(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--fold", required=True, choices=["holdout_01", "holdout_02", "holdout_03", "official_dedup"])
    a.add_argument("--model", default="cnn_transformer", choices=["cnn_transformer", "gru"])
    a.add_argument("--all-data", action="store_true",
                   help="with --final-fit: train on ALL videos of the fold (train+val+test; --fold official_dedup = every unique "
                        "video of the 3 persons). There is NO test set, so no test metrics: the official numbers come from the "
                        "leave-one-signer-out folds. MLflow tag all_persons=true")
    a.add_argument("--flip", action=argparse.BooleanOptionalAction, default=False,
                   help="horizontal-flip augmentation (default OFF: it turns left/right signs into each other, see docs/evidence/flip_vs_noflip.md)")
    a.add_argument("--epochs", type=int, default=60)
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--weight-decay", type=float, default=0.05)
    a.add_argument("--warmup-epochs", type=int, default=3)
    a.add_argument("--label-smoothing", type=float, default=0.1)
    a.add_argument("--patience", type=int, default=10, help="early stopping on --monitor")
    a.add_argument("--monitor", default="val_acc", choices=["val_acc", "val_f1", "val_loss"])
    a.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    a.add_argument("--val-from-train", type=float, default=0.10,
                   help="only for folds without a val part (official_dedup): fraction of train kept as val, split by recording day")
    a.add_argument("--d-model", type=int, default=192)
    a.add_argument("--layers", type=int, default=3)
    a.add_argument("--dropout", type=float, default=0.2)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=0, help="0 = main process (datasets cache preprocessed samples in RAM)")
    a.add_argument("--name", default=None)
    a.add_argument("--splits", default=str(ROOT / "splits" / "splits.json"))
    a.add_argument("--final-fit", type=int, default=0, metavar="N",
                   help="final run: train on train+val for exactly N epochs (no early stopping, no val), evaluate the "
                        "last epoch on test; overrides --epochs; MLflow tag stage=final (normal runs: stage=selection)")
    a.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="auto = GPU if available")
    a.add_argument("--tag-smoke", action="store_true",
                   help="log this run in the sujood-smoke experiment even without --limit (timing/benchmark runs)")
    a.add_argument("--limit", type=int, default=None, help="smoke test: use N ready files, random 70/15/15 split")
    a.add_argument("--experiment", default="sujood-ksl", help="MLflow experiment name")
    a.add_argument("--features", default=None, help="folder with .npz keypoints (default: features_v2/)")
    a.add_argument("--runs-dir", default=str(ROOT / "outputs" / "runs"), help="where run folders are written")
    a.add_argument("--mlflow-dir", default=str(ROOT), help="folder holding mlflow.db and mlruns/")
    return a.parse_args(argv)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def split_version(path):
    """Version label stored in splits.json meta by build_splits.py (v1_day_based runs predate the label)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))["meta"].get("split_version", "unknown")
    except Exception:
        return "unknown"


def carve_val(rels, frac, seed):
    """Hold out whole (person, recording-day) groups until ~frac of the videos: avoids same-day leakage."""
    groups = defaultdict(list)
    for r in rels:
        m = DATE.search(r)
        groups[(r.split("/")[0], m.group(1) if m else r)].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val, n = [], 0
    for k in keys:
        if n >= frac * len(rels):
            break
        val += groups[k]; n += len(groups[k])
    vs = set(val)
    return [r for r in rels if r not in vs], val


def git_state():
    """(commit hash, dirty?) ; dirty = uncommitted/untracked changes (ignored files don't count)."""
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return h, dirty
    except Exception:
        return "unknown", True


def git_commit():
    h, dirty = git_state()
    return h + ("-dirty" if dirty else "")


def smoke_split(args):
    feats = Path(args.features) if args.features else FEATURES
    xlsx = config.karsl_dir() / "KARSL-150_Labels.xlsx"
    fs = sorted(feats.rglob("*.npz"))
    if xlsx.exists():
        import openpyxl
        ws = openpyxl.load_workbook(xlsx).active
        classes = sorted(f"{int(r[0]):04d}" for r in ws.iter_rows(values_only=True) if isinstance(r[0], (int, float)))
    else:   # no dataset folder (e.g. CI): classes = sign folders found in the features
        classes = sorted({p.parent.name for p in fs})
    random.Random(args.seed).shuffle(fs)
    rels = [p.relative_to(feats).with_suffix(".mp4").as_posix() for p in fs[: args.limit]]
    n = len(rels)
    return {"train": rels[: int(.7 * n)], "val": rels[int(.7 * n): int(.85 * n)], "test": rels[int(.85 * n):]}, classes


def merge_val(parts):
    """--final-fit: the validation videos join the training set (the epoch count was chosen on them earlier)."""
    parts = dict(parts)
    parts["train"] = parts["train"] + parts.pop("val")
    return parts


def use_all_data(parts):
    """--all-data: train+val+test become one training set."""
    return {"train": parts["train"] + parts.get("val", []) + parts["test"]}


def make_data(args):
    if args.limit:
        parts, classes = smoke_split(args)
        if args.final_fit:
            parts = merge_val(parts)
        if args.all_data:
            parts = use_all_data(parts)
        p_flip = 0.5 if args.flip else 0.0
        return {k: KeypointDataset(v, classes, train=(k == "train"), seed=args.seed, p_flip=p_flip,
                                features_dir=args.features) for k, v in parts.items()}, classes
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]
    f = sp["folds"][args.fold] if args.fold in sp["folds"] else sp[args.fold]
    parts = {k: list(f[k]) for k in ("train", "val", "test") if k in f}
    if "val" not in parts:
        parts["train"], parts["val"] = carve_val(parts["train"], args.val_from_train, args.seed)
    if args.final_fit:
        parts = merge_val(parts)
    if args.all_data:
        parts = use_all_data(parts)
    p_flip = 0.5 if args.flip else 0.0
    ds = {k: KeypointDataset(v, classes, train=(k == "train"), seed=args.seed, p_flip=p_flip, features_dir=args.features)
          for k, v in parts.items()}
    return ds, classes


def save_confusion(y, pred, classes, out_dir):
    cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
    np.save(out_dir / "confusion_matrix.npy", cm)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xlabel("predicted class index"); ax.set_ylabel("true class index")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.colorbar(im)
    fig.savefig(out_dir / "confusion_matrix.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    _, dirty = git_state()
    if not (args.limit or args.tag_smoke) and dirty:
        sys.exit("ERROR: uncommitted changes in the working tree. A real run must be reproducible from a commit: "
                 "run `git status`, commit, then train again. (Smoke runs with --limit / --tag-smoke are exempt.)")
    if (args.limit or args.tag_smoke) and args.experiment == "sujood-ksl":
        args.experiment = "sujood-smoke"   # smoke runs never pollute the real experiment
    if args.all_data and not args.final_fit:
        sys.exit("ERROR: --all-data needs --final-fit N (there is no validation set to choose the epoch count)")
    if args.final_fit:
        args.epochs = args.final_fit
    seed_all(args.seed)
    want = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(want)
    amp = args.amp and device.type == "cuda"
    name = args.name or f"{args.fold}_{args.model}_{'flip' if args.flip else 'noflip'}_s{args.seed}"
    out = Path(args.runs_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    # MLflow 3.x: metadata in a local sqlite db (the file store is deprecated), artifacts under mlruns/
    mdir = Path(args.mlflow_dir)
    mlflow.set_tracking_uri("sqlite:///" + (mdir / "mlflow.db").as_posix())
    if mlflow.get_experiment_by_name(args.experiment) is None:
        mlflow.create_experiment(args.experiment, artifact_location=(mdir / "mlruns").as_uri())
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("smoke_test", str(bool(args.limit or args.tag_smoke)))
        mlflow.set_tag("stage", "final" if args.final_fit else "selection")
        mlflow.set_tag("all_persons", str(bool(args.all_data)).lower())
        mlflow.set_tag("split_version", "smoke" if args.limit else split_version(args.splits))
        mlflow.set_tag("git_dirty", str(dirty).lower())
        _train(args, device, amp, name, out, log, run)
    logf.close()


def _train(args, device, amp, name, out, log, run):
    ds, classes = make_data(args)
    C = len(classes)
    miss = {k: sorted(set(classes) - {r.split("/")[2] for r in v.rels}) for k, v in ds.items()}
    log(f"run {name} | device {device} | amp {amp} | classes {C} | mlflow run {run.info.run_id}")
    log("sizes:", {k: len(v) for k, v in ds.items()}, "| classes missing:", {k: len(m) for k, m in miss.items()})
    for k, m in miss.items():
        if m and k != "test":
            log(f"WARNING: classes with no {k} sample: {m}")
    kw = dict(d_model=args.d_model, n_layers=args.layers, dropout=args.dropout) if args.model == "cnn_transformer" \
        else dict(dropout=args.dropout)
    model = build_model(args.model, C, **kw).to(device)
    n_params = count_params(model)
    log(f"parameters: {n_params:,}")
    commit = git_commit()
    cfg = dict(vars(args), model_kwargs=kw, n_classes=C, classes_missing=miss, device=str(device), amp=amp,
               sizes={k: len(v) for k, v in ds.items()}, n_parameters=n_params, git_commit=commit)
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    params = {**{k: v for k, v in vars(args).items()}, **{f"model.{k}": v for k, v in kw.items()},
              "n_classes": C, "device": str(device), "amp": amp, "n_parameters": n_params, "git_commit": commit,
              **{f"size_{k}": len(v) for k, v in ds.items()},
              **{f"classes_missing_{k}": len(m) for k, m in miss.items()}}
    mlflow.log_params({k: str(v)[:250] for k, v in params.items()})

    pin = device.type == "cuda"
    dl = {k: DataLoader(v, batch_size=args.batch_size, shuffle=(k == "train"), num_workers=args.workers,
                        pin_memory=pin, drop_last=(k == "train" and len(v) > args.batch_size))
          for k, v in ds.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(dl["train"])
    total, warm = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    final = args.final_fit > 0
    if final:
        log(f"FINAL FIT: {'ALL videos' if args.all_data else 'train+val together'} ({len(ds['train'])} videos), exactly {args.epochs} epochs, "
            "no early stopping; " + ("there is no test set" if args.all_data else "the last epoch is evaluated on test"))
    sign = -1 if args.monitor == "val_loss" else 1
    best, best_ep, bad = -1e9, -1, 0
    with open(out / "log.csv", "w", newline="") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "val_top5", "val_f1", "sec"])
        for ep in range(1, args.epochs + 1):
            t0 = time.time(); model.train()
            tl = tc = tn = 0
            for x, _hm, fm, y in dl["train"]:
                x, fm, y = x.to(device), fm.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    outp = model(x, fm)
                loss = crit(outp.float(), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                tl += loss.item() * len(y); tc += (outp.argmax(1) == y).sum().item(); tn += len(y)
            nan = float("nan")
            v = dict(loss=nan, top1=nan, top5=nan, macro_f1=nan) if final                 else evaluate_loader(model, dl["val"], device, C, amp)
            row = [ep, opt.param_groups[0]["lr"], tl / tn, tc / tn, v["loss"], v["top1"], v["top5"], v["macro_f1"],
                   time.time() - t0]
            w.writerow(row); fcsv.flush()
            m = {"lr": row[1], "train_loss": row[2], "train_acc": row[3], "epoch_sec": row[8]}
            if not final:
                m.update(val_loss=row[4], val_acc=row[5], val_top5=row[6], val_f1=row[7])
            mlflow.log_metrics(m, step=ep)
            log(f"ep {ep:3d} lr {row[1]:.2e} | train loss {row[2]:.3f} acc {row[3]:.3f} | val loss {row[4]:.3f} "
                f"acc {row[5]:.3f} top5 {row[6]:.3f} f1 {row[7]:.3f} | {row[8]:.0f}s")
            if final:                      # no val set: keep the last epoch
                if ep == args.epochs:
                    torch.save(dict(model=model.state_dict(), config=cfg, epoch=ep, classes=classes, val=None),
                               out / "best.pt")
                continue
            score = sign * {"val_acc": v["top1"], "val_f1": v["macro_f1"], "val_loss": v["loss"]}[args.monitor]
            if score > best:
                best, best_ep, bad = score, ep, 0
                torch.save(dict(model=model.state_dict(), config=cfg, epoch=ep, classes=classes,
                                val=dict(top1=v["top1"], top5=v["top5"], macro_f1=v["macro_f1"], loss=v["loss"])),
                           out / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    log(f"early stopping at epoch {ep} (best epoch {best_ep}, {args.monitor})")
                    break

    if args.all_data:     # every video was used for training: there is no held-out set and no test metric
        log("ALL-DATA FINAL FIT finished: no test set, no test metrics (official numbers = leave-one-signer-out folds)")
        for f in ("config.json", "log.csv", "train.log"):
            mlflow.log_artifact(str(out / f))
        ck = torch.load(out / "best.pt", map_location=device)
        mlflow.log_metrics({"final_epoch": ck["epoch"]})
        mlflow.pytorch.log_model(model.cpu(), artifact_path="model", serialization_format="pickle",
                                 code_paths=[str(ROOT / "src" / "models.py")])
        rid = run.info.run_id
        (out / "mlflow_run_id.txt").write_text(rid + "\n", encoding="utf-8")
        log(f"MLflow run ID: {rid}")
        print(rid)
        return

    # ---- test with the best (by val) checkpoint ----
    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    t = evaluate_loader(model, dl["test"], device, C, amp)
    per = per_person_accuracy(ds["test"].rels, t["y"], t["pred"])
    res = dict(best_epoch=ck["epoch"], test_top1=t["top1"], test_top5=t["top5"], test_macro_f1=t["macro_f1"],
               test_loss=t["loss"], test_videos=len(t["y"]), val_at_best=ck["val"])
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "per_person_test.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    save_confusion(t["y"], t["pred"], classes, out)
    log(f"TEST ({'final fit, last' if final else 'best'} epoch {ck['epoch']}): top1 {t['top1']:.4f} top5 {t['top5']:.4f} macro-F1 {t['macro_f1']:.4f}")
    log("per-person test accuracy:", per)

    # ---- MLflow: final metrics, artifacts, model, run id ----
    mlflow.log_metrics({"test_top1": t["top1"], "test_top5": t["top5"], "test_macro_f1": t["macro_f1"],
                        "test_loss": t["loss"], "best_epoch": ck["epoch"],
                        **{f"test_acc_person_{p}": d["top1"] for p, d in per.items()}})
    for f in ("config.json", "log.csv", "confusion_matrix.png", "per_person_test.json", "test_metrics.json", "train.log"):
        mlflow.log_artifact(str(out / f))
    # pickle format (MLflow 3.x default 'pt2' needs a traced example input; our model takes (x, frame_mask));
    # models.py is shipped with the model so it can be unpickled elsewhere
    mlflow.pytorch.log_model(model.cpu(), artifact_path="model", serialization_format="pickle",
                             code_paths=[str(ROOT / "src" / "models.py")])
    rid = run.info.run_id
    (out / "mlflow_run_id.txt").write_text(rid + "\n", encoding="utf-8")
    log(f"MLflow run ID: {rid}")
    print(rid)


if __name__ == "__main__":
    main()
