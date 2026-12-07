"""Train / evaluate a sign classifier on one split fold.

Example:
  python src/train.py --fold holdout_03 --model cnn_transformer --flip
  python src/train.py --fold official_dedup --model gru --no-flip --epochs 40

Each run writes outputs/runs/<name>/ : config.json, train.log, log.csv, best.pt, test_metrics.json,
confusion_matrix.npy / .png, per_person_test.json.
Needs splits/splits.json (build_splits.py) and features_v2/ (run_extraction.py).
"""
import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, count_params  # noqa: E402
from prepare_data import KeypointDataset      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATE = re.compile(r"\((\d+_\d+_\d+)_\d+_\d+_\d+\)")


def parse_args(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--fold", required=True, choices=["holdout_01", "holdout_02", "holdout_03", "official_dedup"])
    a.add_argument("--model", default="cnn_transformer", choices=["cnn_transformer", "gru"])
    a.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True, help="horizontal-flip augmentation")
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
    return a.parse_args(argv)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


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


def make_data(args):
    sp = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    classes = sp["meta"]["classes"]
    f = sp["folds"][args.fold] if args.fold in sp["folds"] else sp[args.fold]
    parts = {k: list(f[k]) for k in ("train", "val", "test") if k in f}
    if "val" not in parts:
        parts["train"], parts["val"] = carve_val(parts["train"], args.val_from_train, args.seed)
    p_flip = 0.5 if args.flip else 0.0
    ds = {k: KeypointDataset(v, classes, train=(k == "train"), seed=args.seed, p_flip=p_flip) for k, v in parts.items()}
    return ds, classes


def evaluate(model, loader, device, n_classes, amp, criterion=None):
    model.eval()
    logits_all, y_all, loss_sum, n = [], [], 0.0, 0
    with torch.no_grad():
        for x, _hm, fm, y in loader:
            x, fm, y = x.to(device), fm.to(device), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x, fm)
            out = out.float()
            if criterion is not None:
                loss_sum += criterion(out, y).item() * len(y)
            n += len(y)
            logits_all.append(out.cpu()); y_all.append(y.cpu())
    logits, y = torch.cat(logits_all), torch.cat(y_all)
    top1 = (logits.argmax(1) == y).float().mean().item()
    k = min(5, n_classes)
    top5 = (logits.topk(k, 1).indices == y[:, None]).any(1).float().mean().item()
    pred = logits.argmax(1).numpy()
    # macro-F1 over the classes that occur in the labels or predictions of this split
    f1 = f1_score(y.numpy(), pred, average="macro", zero_division=0)
    ce = nn.functional.cross_entropy(logits, y).item()
    return dict(loss=ce, top1=top1, top5=top5, macro_f1=float(f1), y=y.numpy(), pred=pred)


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
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = args.amp and device.type == "cuda"
    name = args.name or f"{args.fold}_{args.model}_{'flip' if args.flip else 'noflip'}_s{args.seed}"
    out = ROOT / "outputs" / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a", encoding="utf-8")

    def log(*a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    ds, classes = make_data(args)
    C = len(classes)
    miss = {k: sorted(set(classes) - {r.split("/")[2] for r in v.rels}) for k, v in ds.items()}
    log(f"run {name} | device {device} | amp {amp} | classes {C}")
    log("sizes:", {k: len(v) for k, v in ds.items()}, "| classes missing:", {k: len(m) for k, m in miss.items()})
    for k, m in miss.items():
        if m and k != "test":
            log(f"WARNING: classes with no {k} sample: {m}")
    kw = dict(d_model=args.d_model, n_layers=args.layers, dropout=args.dropout) if args.model == "cnn_transformer" \
        else dict(dropout=args.dropout)
    model = build_model(args.model, C, **kw).to(device)
    log(f"parameters: {count_params(model):,}")
    cfg = dict(vars(args), model_kwargs=kw, n_classes=C, classes_missing=miss, device=str(device), amp=amp,
               sizes={k: len(v) for k, v in ds.items()})
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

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
            v = evaluate(model, dl["val"], device, C, amp, nn.CrossEntropyLoss())
            row = [ep, opt.param_groups[0]["lr"], tl / tn, tc / tn, v["loss"], v["top1"], v["top5"], v["macro_f1"],
                   time.time() - t0]
            w.writerow(row); fcsv.flush()
            log(f"ep {ep:3d} lr {row[1]:.2e} | train loss {row[2]:.3f} acc {row[3]:.3f} | val loss {row[4]:.3f} "
                f"acc {row[5]:.3f} top5 {row[6]:.3f} f1 {row[7]:.3f} | {row[8]:.0f}s")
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

    # ---- test with the best (by val) checkpoint ----
    ck = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(ck["model"])
    t = evaluate(model, dl["test"], device, C, amp, nn.CrossEntropyLoss())
    persons = np.array([r.split("/")[0] for r in ds["test"].rels])
    per = {p: dict(videos=int((persons == p).sum()), top1=float((t["pred"][persons == p] == t["y"][persons == p]).mean()))
           for p in sorted(set(persons))}
    res = dict(best_epoch=ck["epoch"], test_top1=t["top1"], test_top5=t["top5"], test_macro_f1=t["macro_f1"],
               test_loss=t["loss"], test_videos=len(t["y"]), val_at_best=ck["val"])
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "per_person_test.json").write_text(json.dumps(per, indent=1), encoding="utf-8")
    save_confusion(t["y"], t["pred"], classes, out)
    log(f"TEST (best epoch {ck['epoch']}): top1 {t['top1']:.4f} top5 {t['top5']:.4f} macro-F1 {t['macro_f1']:.4f}")
    log("per-person test accuracy:", per)
    logf.close()


if __name__ == "__main__":
    main()
