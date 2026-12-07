"""Evaluate a trained checkpoint on one split, and the metric functions shared with train.py.

Example:
  python src/evaluate.py --ckpt outputs/runs/<name>/best.pt --features features_v2 --split test
Prints ONE JSON object on stdout: top-1, top-5, macro-F1, loss and per-person accuracy
(logs go to stderr, so stdout can be piped). --out FILE also writes the JSON to a file.

The split lists come from splits.json (build_splits.py). The fold defaults to the one stored in the checkpoint.
This module must not import mlflow: train.py imports its metric functions from here (single implementation).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model  # noqa: E402
from prepare_data import FEATURES, KeypointDataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ----------------------------- metrics (shared with train.py) -----------------------------
@torch.no_grad()
def predict(model, loader, device, amp=False):
    """Run the model over a loader -> (logits [N,C] float32 on CPU, labels [N])."""
    model.eval()
    logits, ys = [], []
    for x, _hand_mask, frame_mask, y in loader:
        x, frame_mask = x.to(device), frame_mask.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x, frame_mask)
        logits.append(out.float().cpu()); ys.append(y)
    return torch.cat(logits), torch.cat(ys)


def compute_metrics(logits, y, n_classes):
    """top-1, top-5, macro-F1 and cross-entropy from logits [N,C] and integer labels [N]."""
    pred = logits.argmax(1)
    top1 = (pred == y).float().mean().item()
    k = min(5, n_classes)
    top5 = (logits.topk(k, 1).indices == y[:, None]).any(1).float().mean().item()
    # macro-F1 over the classes that occur in the labels or predictions of this split
    f1 = f1_score(y.numpy(), pred.numpy(), average="macro", zero_division=0)
    loss = torch.nn.functional.cross_entropy(logits, y).item()
    return dict(loss=loss, top1=top1, top5=top5, macro_f1=float(f1), y=y.numpy(), pred=pred.numpy())


def evaluate_loader(model, loader, device, n_classes, amp=False):
    logits, y = predict(model, loader, device, amp)
    return compute_metrics(logits, y, n_classes)


def per_person_accuracy(rels, y, pred):
    """rels are '<person>/<split>/<sign>/<file>' entries -> {person: {videos, top1}}."""
    persons = np.array([r.split("/")[0] for r in rels])
    return {str(p): dict(videos=int((persons == p).sum()),
                         top1=float((pred[persons == p] == y[persons == p]).mean()))
            for p in sorted(set(persons))}


# ----------------------------- CLI -----------------------------
def load_checkpoint(path, device):
    """-> (model in eval mode, classes list, checkpoint dict). Config comes from the checkpoint itself."""
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = ck["config"]
    model = build_model(cfg["model"], len(ck["classes"]), **cfg["model_kwargs"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["classes"], ck


def get_rels(splits_json, fold, split):
    sp = json.loads(Path(splits_json).read_text(encoding="utf-8"))
    f = sp["folds"][fold] if fold in sp.get("folds", {}) else sp[fold]
    if split not in f:
        raise SystemExit(f"fold {fold!r} has no {split!r} part (available: {sorted(k for k in f if k in ('train', 'val', 'test'))})")
    return list(f[split])


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ckpt", required=True, help="best.pt written by train.py")
    a.add_argument("--features", default=str(FEATURES), help="folder with the .npz keypoint files")
    a.add_argument("--split", default="test", choices=["train", "val", "test"])
    a.add_argument("--splits", default=str(ROOT / "splits" / "splits.json"))
    a.add_argument("--fold", default=None, help="default: the fold stored in the checkpoint")
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a.add_argument("--out", default=None, help="also write the JSON here")
    args = a.parse_args(argv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device in ("auto", "cpu") else "cuda")
    model, classes, ck = load_checkpoint(args.ckpt, device)
    fold = args.fold or ck["config"]["fold"]
    rels = get_rels(args.splits, fold, args.split)
    ds = KeypointDataset(rels, classes, train=False, features_dir=args.features)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    m = evaluate_loader(model, dl, device, len(classes))
    res = dict(ckpt=str(args.ckpt), fold=fold, split=args.split, n_videos=len(rels),
               n_skipped_bad=len(ds.bad), checkpoint_epoch=ck.get("epoch"),
               top1=m["top1"], top5=m["top5"], macro_f1=m["macro_f1"], loss=m["loss"],
               per_person=per_person_accuracy(rels, m["y"], m["pred"]))
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return res


if __name__ == "__main__":
    main()
