"""How much do the preview quality settings cost? Runs the game engine on the real camera for a few seconds per setting and prints the processing fps
(frames per second the detection loop really handles), with a fake page client that asks for the JPEG at the stream rate.

  python scripts/camera_speed_test.py [--seconds 8]
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from game import server  # noqa: E402

SETTINGS = [
    ("old: preview 320, q70, no tuning", dict(preview_width=320, jpeg_quality=70, stream_fps=15, auto_tune=False)),
    ("preview 960, q90, 30/s, no tuning", dict(preview_width=960, jpeg_quality=90, stream_fps=30, auto_tune=False)),
    ("new default: preview 960, q90, 30/s, tuning", dict()),
    ("preview 1280, q95, 30/s, tuning", dict(preview_width=1280, jpeg_quality=95, stream_fps=30)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=8)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for name, kw in SETTINGS:
        e = server.Engine(attempts_dir=None, progress_path=ROOT / "outputs" / "_speed_progress.json", **kw)
        e.client_connected()
        e.start()
        t0, enc, seq = time.monotonic(), 0.0, -1
        samples = []
        while time.monotonic() - t0 < a.seconds:
            if e.preview_seq != seq:                               # the page would ask for the new picture
                t = time.perf_counter()
                j = e.jpeg
                enc += time.perf_counter() - t
                seq = e.preview_seq
            if time.monotonic() - t0 > 3:
                samples.append(e.info["proc_fps"])
            time.sleep(1 / max(e.stream_fps, 1))
        s = e.state_dict()
        e.stop()
        n = max(len(samples), 1)
        print(f"{name:48s} processing {sum(samples) / n:5.1f} fps | camera {s['camera_fps']:5.1f} fps | {s['camera']} | brightness {s['luma']} gain {s['gain']} | "
              f"jpeg {len(j or b'') / 1024:5.0f} KB | tuning {s['tune']}", flush=True)
        time.sleep(1.5)


if __name__ == "__main__":
    main()
