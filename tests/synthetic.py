"""Synthetic keypoint data in the real 'format 2' npz layout, a matching splits.json and a random-weight checkpoint.

Used by the pytest suite and by CI (no real KArSL data or trained model is available there).
  python tests/synthetic.py --out /tmp/synth      -> /tmp/synth/{features_v2/, splits.json, ckpt.pt}
The signal is trivial (each class moves the right wrist differently) so tiny models can learn it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

PERSONS = ("01", "02", "03")


def make_sample(path, cls_idx, rng, swap_order=False):
    """One npz like run_extraction.py writes: pose (T,7,4), hands (T,2,21,3) in detection order, labels, flags."""
    T = int(rng.integers(30, 60))
    t = np.arange(T)
    pose = np.zeros((T, 7, 4), np.float32)
    pose[:, :, 3] = 0.95                                          # visibility
    base = {0: (0.5, 0.3), 1: (0.42, 0.5), 2: (0.58, 0.5), 3: (0.38, 0.62), 4: (0.62, 0.62),
            5: (0.40, 0.72), 6: (0.60, 0.72)}                     # nose, shoulders, elbows, wrists (normalized x,y)
    for k, (x, y) in base.items():
        pose[:, k, 0], pose[:, k, 1] = x, y
    pose[:, 6, 0] += 0.06 * np.sin(2 * np.pi * (cls_idx + 1) * t / T)      # class-specific right-wrist motion
    pose[:, 6, 1] -= 0.03 * (cls_idx + 1) * np.cos(np.pi * t / T)
    pose[:, :, :2] += rng.normal(0, 0.002, (T, 7, 2))
    shape = np.random.default_rng(1000 + cls_idx).normal(0, 0.02, (21, 3))   # fixed hand shape per class
    hand_L = np.zeros((T, 21, 3), np.float32)
    hand_R = np.zeros((T, 21, 3), np.float32)
    for hand, wrist in ((hand_L, 5), (hand_R, 6)):
        hand[:, :, :2] = pose[:, wrist:wrist + 1, :2] + shape[None, :, :2]
        hand[:, :, 2] = shape[None, :, 2]
    hands = np.stack([hand_L, hand_R], 1)                          # (T,2,21,3): slot 0 = left side
    labels = np.tile(np.array([0, 1], np.int8), (T, 1))
    if swap_order:                                                 # detection order is not Left/Right
        hands, labels = hands[:, ::-1].copy(), labels[:, ::-1].copy()
    np.savez_compressed(
        path, pose=pose, hands=hands.astype(np.float32), hand_label=labels,
        hand_score=np.full((T, 2), 0.9, np.float32), hand_found=np.ones((T, 2), bool),
        pose_found=np.ones(T, bool), frame_wh=np.array([1920, 1080], np.int32), fps=np.float32(30.0),
        settings=json.dumps(dict(format=2, synthetic=True)))


def make_dataset(out, n_classes=4, per_class_train=4, per_class_test=2, seed=0):
    """Writes out/features_v2/<person>/<split>/<sign>/<name>.npz + out/splits.json. Returns a dict of paths."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    classes = [f"{160 + i:04d}" for i in range(n_classes)]
    rels = {p: {"train": [], "test": []} for p in PERSONS}
    for p in PERSONS:
        for split, n in (("train", per_class_train), ("test", per_class_test)):
            for ci, c in enumerate(classes):
                d = out / "features_v2" / p / split / c
                d.mkdir(parents=True, exist_ok=True)
                for i in range(n):
                    name = f"{p}_{p}_{c}_(0{1 + i % 3}_01_20_10_00_00)_c"
                    make_sample(d / f"{name}.npz", ci, rng, swap_order=bool(rng.integers(0, 2)))
                    rels[p][split].append(f"{p}/{split}/{c}/{name}.mp4")
    flat = lambda ps, sp: [r for p in ps for r in rels[p][sp]]
    splits = {"meta": {"classes": classes},
              "folds": {"holdout_03": {"train": flat(("01", "02"), "train"), "val": flat(("01", "02"), "test"),
                                       "test": rels["03"]["train"] + rels["03"]["test"]}},
              "official_dedup": {"train": flat(PERSONS, "train"), "test": flat(PERSONS, "test")}}
    (out / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    return dict(root=out, features=out / "features_v2", splits=out / "splits.json", classes=classes)


def make_random_checkpoint(path, classes, fold="holdout_03"):
    """A small ConvTransformer with random weights, saved in the same layout as train.py's best.pt."""
    import torch
    from models import build_model
    kw = dict(d_model=32, n_layers=1, dropout=0.1)
    model = build_model("cnn_transformer", len(classes), **kw)
    cfg = dict(model="cnn_transformer", model_kwargs=kw, fold=fold, n_classes=len(classes))
    torch.save(dict(model=model.state_dict(), config=cfg, epoch=0, classes=classes, val={}), path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-ckpt", action="store_true")
    a = ap.parse_args()
    info = make_dataset(a.out)
    if not a.no_ckpt:
        make_random_checkpoint(Path(a.out) / "ckpt.pt", info["classes"])
    print(f"synthetic data in {a.out}")
