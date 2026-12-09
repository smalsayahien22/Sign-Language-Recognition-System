"""Median length (frames at 30 fps) of the dataset videos of every word -> src/game/word_lengths.json.

  python scripts/make_word_lengths.py

Used by the game to bring the cut sign to the typical duration of the requested word (game_config.json: "duration").
All persons, train + test videos of features_v2 (the number of frames of the extracted npz; KArSL videos are 30 fps).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

OUT = ROOT / "src" / "game" / "word_lengths.json"


def main():
    classes = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))["meta"]["classes"]
    fd, res, fps_seen = config.features_dir(), {}, set()
    for w in classes:
        files = sorted(fd.glob(f"*/*/{w}/*.npz"))
        n = []
        for f in files:
            with np.load(f) as z:
                n.append(len(z["pose"]))
                fps_seen.add(round(float(z["fps"]), 1) if "fps" in z.files else 30.0)
        res[w] = dict(median=int(round(float(np.median(n)))), p10=int(np.percentile(n, 10)), p90=int(np.percentile(n, 90)), videos=len(n))
    OUT.write_text(json.dumps(dict(fps=30, source="features_v2, all persons, train+test", words=res), ensure_ascii=False, indent=1), encoding="utf-8")
    med = [v["median"] for v in res.values()]
    print(f"{len(res)} words, {sum(v['videos'] for v in res.values())} videos, fps seen {sorted(fps_seen)}; median frames: min {min(med)}, median {int(np.median(med))}, max {max(med)}; distinct {len(set(med))}")


if __name__ == "__main__":
    main()
