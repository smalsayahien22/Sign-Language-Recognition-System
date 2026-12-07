"""Step 7: batch keypoint extraction with resume, atomic writes, error log, progress.

Usage: python run_extraction.py [--limit N] [--workers 3] [--karsl-dir D] [--features-dir D]
Output: features_v2/<person>/<split>/<sign>/<name>.npz  (mirrors KArSLn/; format 2 = all detected hands)
Items: every .mp4, plus every folder of .jpg frames (the 160 samples in 02/test).
"""
import argparse
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402  (data paths: --karsl-dir/--features-dir > config.local.json > defaults)

ROOT = Path(__file__).resolve().parent.parent
DATA = config.karsl_dir()
OUT = config.features_dir()   # format 2: all detected hands, detection order
LOG = OUT / "failed.log"
CFG = dict(det=0.3, pres=0.3, trk=0.3)  # agreed setting #2
REQUIRED = ("pose", "hands", "hand_label", "hand_score", "hand_found", "pose_found", "frame_wh", "fps", "settings")


def list_items():
    items = []
    for a in ("01", "02", "03"):
        for s in ("train", "test"):
            for sign in sorted(os.listdir(DATA / a / s)):
                d = DATA / a / s / sign
                for e in sorted(os.listdir(d)):
                    p = d / e
                    if e.lower().endswith(".mp4") or p.is_dir():
                        items.append(p)
    return items


def out_path(p):
    rel = p.relative_to(DATA)
    name = p.stem if p.is_file() else p.name
    return OUT / rel.parent / (name + ".npz")


def is_valid(f):
    try:
        with np.load(f) as z:
            if any(k not in z.files for k in REQUIRED):
                return False
            T = z["pose"].shape[0]
            return T > 0 and z["hands"].shape == (T, 2, 21, 3) and z["pose"].shape == (T, 7, 4)
    except Exception:
        return False


def work(p):
    from extract_keypoints import extract  # import inside worker (mediapipe per process)
    f = out_path(p)
    if f.exists() and is_valid(f):
        return p, "skip", None
    t = time.time()
    try:
        d = extract(p, None, CFG)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as fh:           # file handle: np.savez would append .npz to the name
            np.savez_compressed(fh, **d)
        os.replace(tmp, f)                     # atomic rename
        return p, "ok", time.time() - t
    except Exception as e:
        return p, "fail", f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    config.add_path_args(ap)
    a = ap.parse_args()
    assert a.workers <= 3
    global DATA, OUT, LOG
    config.apply_args(a)                         # exported via env, so spawned workers use the same paths
    DATA, OUT = config.karsl_dir(), config.features_dir()
    LOG = OUT / "failed.log"
    OUT.mkdir(parents=True, exist_ok=True)
    items = list_items()
    for t in OUT.rglob("*.tmp*"):               # leftovers from an interrupted run
        t.unlink()
    if a.limit:
        items = items[: a.limit]
    print(f"items: {len(items)} | workers: {a.workers} | cfg: {CFG}", flush=True)
    t0 = time.time(); n = ok = skip = fail = 0; done_work = 0
    with Pool(a.workers) as pool, open(LOG, "a", encoding="utf-8") as log:
        for p, st, info in pool.imap_unordered(work, items, chunksize=1):
            n += 1
            if st == "ok": ok += 1; done_work += 1
            elif st == "skip": skip += 1
            else:
                fail += 1
                log.write(f"{time.strftime('%F %T')}\t{p}\t{info}\n"); log.flush()
            if n % 25 == 0 or n == len(items):
                el = time.time() - t0
                rate = done_work / el if done_work else 0
                left = len(items) - n
                eta = f"{left / rate / 60:.0f} min" if rate else "?"
                print(f"{n}/{len(items)} | ok {ok} skip {skip} fail {fail} | "
                      f"{rate*60:.1f} videos/min | ETA ~{eta}", flush=True)
    print("done", f"ok={ok} skip={skip} fail={fail} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
