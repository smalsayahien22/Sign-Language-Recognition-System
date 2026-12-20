"""Game logic of "إشارتي" (Ishartee): worlds, word order, evaluation, round state and saved progress. No UI, no camera, no model.

All limits (hearts, seconds, star thresholds, points, unlock rule, worlds) are in game_config.json next to this file.
The order of the words of a world comes from word_difficulty.json (scripts/make_word_difficulty.py): the mean test accuracy of the
cnn_transformer without flip over the 3 leave-one-signer-out folds. A word whose MEAN accuracy over the folds is below the challenge
threshold is a "challenge" word and goes to the end of its world.
"""
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_CONFIG = HERE / "game_config.json"
DEFAULT_DIFFICULTY = HERE / "word_difficulty.json"
DEFAULT_NAMES = ROOT / "models" / "class_names.json"
DEFAULT_PROGRESS = ROOT / "game_data" / "progress.json"


# ----------------------------------------------------------------------------- config
@dataclass(frozen=True)
class GameConfig:
    hearts: int = 3
    attempt_seconds: float = 5.0
    countdown_seconds: float = 3.0
    three_stars_min_prob: float = 0.5
    one_star_top_k: int = 3
    points: dict = field(default_factory=lambda: {1: 10, 2: 20, 3: 30})
    challenge_multiplier: int = 2
    challenge_mean_acc_threshold: float = 0.65
    unlock_completion_fraction: float = 0.7
    position: dict = field(default_factory=dict)    # limits of the position box (see readiness.py)
    calibration: dict = field(default_factory=dict)  # camera calibration (calibration.py): dataset_view, hold_seconds, auto_prompt
    camera: dict = field(default_factory=dict)       # preview quality and automatic camera tuning (camera_quality.py)
    orientation: dict = field(default_factory=dict)  # automatic orientation (variants.py): auto, side_words
    duration: dict = field(default_factory=dict)     # duration normalisation (variants.py): normalize
    worlds: tuple = ()          # tuple of dicts: id, name_ar, name_en, ranges [[first, last], ...]
    sentences: dict = field(default_factory=dict)    # the "sentences" world (sentences.py): the list of sentences and their limits


def load_config(path=None):
    d = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    return GameConfig(
        hearts=int(d["hearts"]), attempt_seconds=float(d["attempt_seconds"]), countdown_seconds=float(d.get("countdown_seconds", 0)),
        three_stars_min_prob=float(d["stars"]["three_stars_min_prob"]), one_star_top_k=int(d["stars"]["one_star_top_k"]),
        points={int(k): int(v) for k, v in d["points"].items()}, challenge_multiplier=int(d["challenge_multiplier"]),
        challenge_mean_acc_threshold=float(d["challenge_mean_acc_threshold"]),
        unlock_completion_fraction=float(d["unlock_completion_fraction"]), position=dict(d.get("position", {})), camera=dict(d.get("camera", {})), calibration=dict(d.get("calibration", {})), orientation=dict(d.get("orientation", {})),
        duration=dict(d.get("duration", {})), sentences=dict(d.get("sentences", {})), worlds=tuple(d["worlds"]))


# ----------------------------------------------------------------------------- words and worlds
@dataclass(frozen=True)
class Word:
    id: str                 # class id "0160" ... "0310"
    ar: str
    en: str
    mean_acc: float         # mean test accuracy over the folds (0-1)
    fold_acc: tuple         # accuracy in each fold
    challenge: bool         # mean accuracy below the threshold


@dataclass(frozen=True)
class World:
    id: str
    name_ar: str
    name_en: str
    words: tuple            # Words ordered from easy to hard, challenge words last

    def word_ids(self):
        return [w.id for w in self.words]


def _ids_in(ranges):
    out = []
    for a, b in ranges:
        out += [f"{i:04d}" for i in range(int(a), int(b) + 1)]
    return out


def build_worlds(cfg, names=None, difficulty=None):
    """names: {id: [arabic, english]}; difficulty: parsed word_difficulty.json. Returns a list of World in the config order."""
    names = names if names is not None else json.loads(DEFAULT_NAMES.read_text(encoding="utf-8"))
    difficulty = difficulty if difficulty is not None else json.loads(DEFAULT_DIFFICULTY.read_text(encoding="utf-8"))
    seen, worlds = set(), []
    for w in cfg.worlds:
        words = []
        for cid in _ids_in(w["ranges"]):
            if cid in seen:
                raise ValueError(f"word {cid} is in two worlds")
            seen.add(cid)
            d = difficulty["words"][cid]
            words.append(Word(cid, names[cid][0], names[cid][1], float(d["mean_acc"]), tuple(d["acc"]),
                              float(d["mean_acc"]) < cfg.challenge_mean_acc_threshold))
        # easy -> hard by mean accuracy (ties: id); challenge words after all the others, also easy -> hard among themselves
        words.sort(key=lambda x: (x.challenge, -x.mean_acc, x.id))
        worlds.append(World(w["id"], w["name_ar"], w["name_en"], tuple(words)))
    return worlds


# ----------------------------------------------------------------------------- evaluation
@dataclass(frozen=True)
class Result:
    success: bool
    stars: int                  # 0-3 (0 = failed)
    points: int
    target: str
    predicted: str              # the top-1 word of the model
    target_prob: float
    target_rank: int            # 1 = first guess; 0 = the word is not in the probabilities
    nearest_wrong: str          # the most probable word that is NOT the target ("" if there is none)
    nearest_wrong_prob: float
    challenge: bool


def _ranked(probs):
    items = list(probs.items()) if isinstance(probs, dict) else [(c, p) for c, p in probs]
    return sorted(((str(c), float(p)) for c, p in items), key=lambda x: (-x[1], x[0]))


def evaluate(probs, target, cfg, is_challenge=False):
    """probs: {word_id: probability} or [(word_id, probability), ...] (the top words are enough); target: the requested word id.
    3 stars: the target is the first guess and its probability >= cfg.three_stars_min_prob; 2 stars: the target is the first guess;
    1 star: the target is among the top cfg.one_star_top_k; otherwise the attempt fails (0 stars, 0 points).
    Points = cfg.points[stars] (x cfg.challenge_multiplier for a challenge word)."""
    ranked = _ranked(probs)
    ids = [c for c, _ in ranked]
    rank = ids.index(target) + 1 if target in ids else 0
    p_t = dict(ranked).get(target, 0.0)
    wrong = next(((c, p) for c, p in ranked if c != target), ("", 0.0))
    if rank == 1 and p_t >= cfg.three_stars_min_prob:
        stars = 3
    elif rank == 1:
        stars = 2
    elif 1 < rank <= cfg.one_star_top_k:
        stars = 1
    else:
        stars = 0
    points = cfg.points.get(stars, 0) * (cfg.challenge_multiplier if is_challenge and stars else 1) if stars else 0
    return Result(stars > 0, stars, points, target, ids[0] if ids else "", p_t, rank, wrong[0], wrong[1], is_challenge)


# ----------------------------------------------------------------------------- round
class Round:
    """One run through the words of a world. A failed attempt costs a heart and the same word is tried again; a passed word
    gives points and the next word. The round is 'won' when every word is passed and 'lost' when the hearts are gone."""

    def __init__(self, world, cfg, practice_word=None):
        self.world, self.cfg = world, cfg
        self.practice_word = practice_word          # free practice of ONE word: no hearts lost, no points, no stars, never ends
        self.hearts = cfg.hearts
        self.points = 0
        self.index = 0
        self.stars = {}                 # word id -> best stars of this round
        self.attempts = 0
        self.last = None                # last Result

    @property
    def practice(self):
        return self.practice_word is not None

    @property
    def status(self):
        if self.practice:
            return "playing"
        if self.index >= len(self.world.words):
            return "won"
        return "lost" if self.hearts <= 0 else "playing"

    @property
    def current_word(self):
        if self.practice:
            return self.practice_word
        return self.world.words[self.index] if self.status == "playing" else None

    @property
    def progress(self):
        """(words passed, number of words of the world)"""
        return (0, 1) if self.practice else (self.index, len(self.world.words))

    def submit(self, result):
        """Apply the result of an attempt for the current word."""
        if self.status != "playing":
            raise RuntimeError(f"round is {self.status}")
        w = self.current_word
        if result.target != w.id:
            raise ValueError(f"result is for {result.target}, the current word is {w.id}")
        self.attempts += 1
        self.last = result
        if self.practice:
            return self.status
        if result.success:
            self.points += result.points
            self.stars[w.id] = max(self.stars.get(w.id, 0), result.stars)
            self.index += 1
        else:
            self.hearts -= 1
        return self.status

    def to_dict(self):
        w = self.current_word
        done, total = self.progress
        return dict(world=self.world.id, practice=self.practice, status=self.status, hearts=self.hearts, max_hearts=self.cfg.hearts, points=self.points,
                    progress=[done, total], attempts=self.attempts, stars=dict(self.stars),
                    word=None if w is None else dict(id=w.id, ar=w.ar, en=w.en, challenge=w.challenge))


# ----------------------------------------------------------------------------- saved progress
class Progress:
    """Player progress in a local JSON file: total points, best stars per word, worlds and words passed."""

    def __init__(self, path=None, load=True):
        self.path = Path(path or DEFAULT_PROGRESS)
        self.data = dict(total_points=0, rounds_played=0, best_stars={}, completed_worlds=[])
        if load and self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass                              # a damaged file: start again (the old file is overwritten on the next save)

    def record_round(self, rnd):
        """Add a finished (or abandoned) round: points, best stars per word, world completed."""
        self.data["total_points"] += rnd.points
        self.data["rounds_played"] += 1
        for wid, s in rnd.stars.items():
            self.data["best_stars"][wid] = max(self.data["best_stars"].get(wid, 0), s)
        if rnd.status == "won" and rnd.world.id not in self.data["completed_worlds"]:
            self.data["completed_worlds"].append(rnd.world.id)

    def world_completion(self, world):
        """Fraction of the words of the world that were passed at least once (any number of stars)."""
        done = sum(1 for w in world.words if self.data["best_stars"].get(w.id, 0) > 0)
        return done / len(world.words)

    def unlocked(self, worlds, cfg):
        """Ids of the unlocked worlds: the first is open; every next one opens when the previous one reached
        cfg.unlock_completion_fraction."""
        out = []
        for i, w in enumerate(worlds):
            if i == 0 or self.world_completion(worlds[i - 1]) >= cfg.unlock_completion_fraction:
                out.append(w.id)
            else:
                break
        return out

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)              # atomic: a crash never leaves a half-written file
