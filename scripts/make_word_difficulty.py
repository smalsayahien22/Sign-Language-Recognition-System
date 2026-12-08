"""src/game/word_difficulty.json: per-word test accuracy of the three leave-one-signer-out runs of the cnn_transformer WITHOUT flip.

  python scripts/make_word_difficulty.py

accuracy of a word in a fold = correct / test videos of the word (diagonal of confusion_matrix.npy of
outputs/runs/holdout_0X_cnn_transformer_noflip_s0). The game orders the words of a world from easy to hard by the mean over the folds
and marks a word as a challenge when it is below the threshold of game_config.json in at least one fold.
Fold 03 has only 8 test videos for most words, so its accuracy moves in steps of 12.5%.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
classes = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))["meta"]["classes"]
out = {"source": "cnn_transformer, no flip, split v2_time_block, folds holdout_01/02/03 (test = held-out person)", "folds": ["01", "02", "03"], "words": {}}
acc, n = [], []
for f in ("01", "02", "03"):
    cm = np.load(ROOT / "outputs" / "runs" / f"holdout_{f}_cnn_transformer_noflip_s0" / "confusion_matrix.npy")
    n.append(cm.sum(1))
    acc.append(np.diag(cm) / np.maximum(cm.sum(1), 1))
for i, c in enumerate(classes):
    out["words"][c] = {"acc": [round(float(a[i]), 4) for a in acc], "n": [int(x[i]) for x in n],
                       "mean_acc": round(float(np.mean([a[i] for a in acc])), 4)}
(ROOT / "src" / "game" / "word_difficulty.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(len(out["words"]), "words ->", ROOT / "src" / "game" / "word_difficulty.json")
