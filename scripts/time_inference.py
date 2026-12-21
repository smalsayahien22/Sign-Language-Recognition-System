"""Time of ONE sample through the model (the forward pass only, batch size 1), on the device asked for. Needs only torch + numpy, so it also runs with the GPU environment.

  python scripts/time_inference.py --ckpt best.pt --device cpu|cuda [--sample sample.npz] [--warmup 30] [--runs 300]

Prints one JSON line: device name, threads, mean / median / std / p95 in milliseconds. The sample (x [64,142], frame_mask [64]) comes from --sample (an .npz with x and frame_mask);
without it a synthetic one of the same shape is used (40 real frames).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import build_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--sample", default=None)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--runs", type=int, default=300)
    a = ap.parse_args()
    dev = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=True)
    cfg = ck["config"]
    model = build_model(cfg["model"], len(ck["classes"]), **cfg["model_kwargs"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    if a.sample:
        z = np.load(a.sample)
        x, fm = z["x"], z["frame_mask"]
    else:
        x = np.random.default_rng(0).normal(size=(64, 142)).astype(np.float32)
        fm = np.concatenate([np.ones(40), np.zeros(24)]).astype(np.float32)
    x, fm = torch.from_numpy(x)[None].to(dev), torch.from_numpy(fm)[None].to(dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    ts = []
    with torch.no_grad():
        for i in range(a.warmup + a.runs):
            sync()
            t0 = time.perf_counter()
            model(x, fm)
            sync()
            if i >= a.warmup:
                ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    print(json.dumps(dict(device=a.device, name=torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU", threads=torch.get_num_threads(), torch=torch.__version__,
                          runs=a.runs, mean_ms=statistics.mean(ts), median_ms=statistics.median(ts), std_ms=statistics.pstdev(ts), p95_ms=ts[int(0.95 * len(ts))])))


if __name__ == "__main__":
    main()
