"""src/game/reference_clips.json: for every word the most representative KArSL video (the game shows it as the reference sign).

  python scripts/make_reference_clips.py [--workers 3]

Descriptor of a video = the preprocessed pose (x, y) and hands (x, y, z, hand masks) resampled to 32 frames (as in data_analysis.py).
The most representative video of a word = the one closest (Euclidean) to the MEAN descriptor of all unique videos of the word (all persons).
Only the relative path of the video (person/split/word/file.mp4) is stored, never the video.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_data as pp  # noqa: E402

N = 32


def descriptor(rel):
    s = pp.preprocess_sample(pp.feat_path(rel))
    if s is None:
        return rel, None
    T = len(s["pose"])
    x = np.concatenate([s["pose"].reshape(T, -1), s["hands"].reshape(T, -1), s["hand_mask"].astype(np.float32)], axis=1)
    pos = np.linspace(0, T - 1, N)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (pos - i0)[:, None]
    return rel, ((1 - w) * x[i0] + w * x[i1]).astype(np.float32).ravel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    rels = sp["official_dedup"]["train"] + sp["official_dedup"]["test"]
    with Pool(a.workers) as pool:
        res = pool.map(descriptor, rels, chunksize=64)
    by = {}
    for rel, d in res:
        if d is not None:
            by.setdefault(rel.split("/")[2], []).append((rel, d))
    out = {}
    for word in sorted(by):
        rels_w, D = zip(*by[word])
        D = np.stack(D)
        out[word] = rels_w[int(np.argmin(np.linalg.norm(D - D.mean(0), axis=1)))]
    (ROOT / "src" / "game" / "reference_clips.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(len(out), "words ->", ROOT / "src" / "game" / "reference_clips.json")
