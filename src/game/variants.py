"""The two optional helpers of the game's recognition (both listed in game_config.json, measured in docs/evidence/game_attempts_analysis.md):

 (a) orientation: the cut sign is classified as played AND mirrored left-right; the orientation that gives the REQUESTED word the higher
     probability is used (a player who signs with the other hand than the dataset signers). Side words (the meaning depends on the side) are never mirrored.
 (b) duration: the cut sign is time-warped to the median length (frames at 30 fps) of the dataset videos of the REQUESTED word (word_lengths.json,
     scripts/make_word_lengths.py), because a player's sign is usually much longer than the dataset's.

The functions work on preprocessed samples (prepare_data.preprocess_arrays) so the same code is used by the game and by the measurement script.
"""
import json
from pathlib import Path

import numpy as np
import torch

import prepare_data as pp

HERE = Path(__file__).resolve().parent
DEFAULT_LENGTHS = HERE / "word_lengths.json"


def expand_words(spec):
    """['0259', '0273-0288'] -> {'0259', '0273', ..., '0288'}"""
    out = set()
    for x in spec or []:
        x = str(x)
        if "-" in x:
            a, b = x.split("-")
            out.update(f"{i:04d}" for i in range(int(a), int(b) + 1))
        else:
            out.add(x)
    return out


def load_lengths(path=None):
    d = json.loads(Path(path or DEFAULT_LENGTHS).read_text(encoding="utf-8"))
    return {w: int(v["median"]) for w, v in d["words"].items()}


@torch.no_grad()
def probs_of(model, samples, batch=256):
    """Softmax probabilities (N, C) of preprocessed samples (fix_length to 64 like the training)."""
    out = []
    for i in range(0, len(samples), batch):
        o = [pp.fix_length(s) for s in samples[i:i + batch]]
        dev = next(model.parameters()).device
        x = torch.from_numpy(np.stack([a["x"] for a in o])).to(dev)
        fm = torch.from_numpy(np.stack([a["frame_mask"] for a in o])).to(dev)
        out.append(torch.softmax(model(x, fm).float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


class Variants:
    """Settings: orientation auto on/off, duration normalisation on/off (the config dicts of game_config.json)."""

    def __init__(self, orientation=None, duration=None, lengths=None):
        o, d = orientation or {}, duration or {}
        self.auto_orientation = bool(o.get("auto", False))
        self.strict = bool(o.get("strict", True))        # the mirrored orientation is taken only if the requested word is its top-1
        self.side = expand_words(o.get("side_words"))
        self.normalize = bool(d.get("normalize", False))
        self.lengths = lengths if lengths is not None else (load_lengths(d.get("file")) if self.normalize else {})

    def target_len(self, word):
        return self.lengths.get(word) if self.normalize else None

    def orientations(self, word):
        """Orientations tried for the requested word."""
        return ("asis", "mirror") if self.auto_orientation and word not in self.side else ("asis",)

    def pick(self, P, k):
        """Index of the orientation to use for the requested class index k. P: (n orientations, C) as played first.
        Loose: the orientation with the higher probability of the word. Strict (default): the mirrored one only if it has the higher probability
        AND the word is its top-1; otherwise the result as played."""
        if len(P) < 2 or P[1, k] <= P[0, k]:
            return 0
        return 1 if (not self.strict or int(np.argmax(P[1])) == k) else 0

    def pick_free(self, P, classes):
        """The orientation for a sign when NO word is requested (the free translation): P (2, C) = the probabilities as played and mirrored. The clearer one wins: the mirrored
        one only if its best word has a higher probability than the best word as played (a tie stays as played), and never when the best word of either is a side word
        (left / right, light / heavy, here / there ...: their meaning depends on the side, mirroring would change it). Off when orientation.auto is off. Returns 0 or 1."""
        if len(P) < 2 or not self.auto_orientation:
            return 0
        a, m = int(np.argmax(P[0])), int(np.argmax(P[1]))
        if classes[a] in self.side or classes[m] in self.side:
            return 0
        return 1 if P[1, m] > P[0, a] else 0

    def classify(self, model, s, word):
        """s: preprocessed sample of the cut sign. Returns (probabilities (C,), info dict) for the requested word."""
        n, T = self.target_len(word), len(s["pose"])
        w = pp.warp_sample(s, n) if n else s
        orients = self.orientations(word)
        samples = [w if o == "asis" else pp.mirror_sample(w) for o in orients]
        P = probs_of(model, samples)
        return P, orients, dict(segment_frames=T, warped_to=n)
