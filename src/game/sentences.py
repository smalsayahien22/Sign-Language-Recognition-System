"""Sentences of "إشارتي": the "sentences" world, the free translation text and the numbers to measure them. No UI, no camera, no model.

 - the sentences (2-3 words of the 151, in the order they are signed) come from game_config.json ("sentences"); they are played like the words of a world:
   a Round whose "words" are the sentences (SentenceRound), hearts and unlocking as everywhere else
 - align(): how the signs found in a recording are matched to the words of the sentence (in order)
 - score_sentence(): the stars / points of a sentence from the result of each of its words (logic.evaluate, the star rule of the words)
 - wer(): word error rate (substitutions + deletions + insertions over the words of the reference)
 - FreeText: the text of the free translation mode (a word is added only above a confidence, undo, clear, alternatives)
"""
import math
import re
from dataclasses import dataclass

from game import logic

SENTENCES_ID = "sentences"
_PAREN = re.compile(r"\s*\(.*?\)")


def clean(ar):
    """'يقفل ( يغلق )' -> 'يقفل': the second name of a word in brackets is not part of the sentence text."""
    return " ".join(_PAREN.sub("", str(ar)).split())


# ----------------------------------------------------------------------------- the sentences world
@dataclass(frozen=True)
class SentenceItem:
    """A sentence. It has the fields of logic.Word that the rounds and the pages use (id, ar, en, mean_acc, fold_acc, challenge)."""
    id: str
    ar: str                 # the text: the words in the order of signing
    en: str
    mean_acc: float         # product of the mean accuracies of its words: how likely all of them are recognised
    fold_acc: tuple
    challenge: bool
    word_ids: tuple
    parts: tuple            # per word: dict(id, ar, en, challenge)


@dataclass(frozen=True)
class SentenceWorld:
    id: str
    name_ar: str
    name_en: str
    words: tuple            # SentenceItem, easy -> hard
    settings: dict

    kind = "sentences"

    def word_ids(self):
        return [s.id for s in self.words]

    def by_id(self, sid):
        return next((s for s in self.words if s.id == sid), None)


def build_world(cfg, words):
    """words: {word id: logic.Word} of the 11 worlds. The sentences are ordered from the most to the least likely to be recognised (like the words of a world)."""
    sc = dict(cfg.sentences)
    if not sc.get("list"):
        return None
    items = []
    for s in sc["list"]:
        ids = tuple(s["words"])
        if not 2 <= len(ids) <= 5:
            raise ValueError(f"sentence {s['id']}: 2 to 5 words are expected")
        missing = [i for i in ids if i not in words]
        if missing:
            raise ValueError(f"sentence {s['id']}: unknown words {missing}")
        parts = tuple(dict(id=i, ar=clean(words[i].ar), en=words[i].en, challenge=words[i].challenge) for i in ids)
        acc = math.prod(words[i].mean_acc for i in ids)
        items.append(SentenceItem(s["id"], " ".join(p["ar"] for p in parts), s.get("en") or " ".join(p["en"] for p in parts), acc, (), False, ids, parts))
    if len({i.id for i in items}) != len(items):
        raise ValueError("two sentences have the same id")
    items.sort(key=lambda x: (-x.mean_acc, x.id))
    return SentenceWorld(sc.get("id", SENTENCES_ID), sc.get("name_ar", "جمل"), sc.get("name_en", "Sentences"), tuple(items), sc)


class SentenceRound(logic.Round):
    """A run through the sentences (hearts, points, stars per sentence as in logic.Round), or the free practice / the recording of ONE sentence
    (practice_word): no hearts, no points; record=True also saves the keypoints with the right sentence for the measurement (scripts/sentence_eval.py)."""

    def __init__(self, world, cfg, practice_word=None, record=False):
        super().__init__(world, cfg, practice_word)
        self.record = bool(record)
        self.detail = None                          # how the last attempt was judged (words, signs found)

    def to_dict(self):
        d = super().to_dict()
        w = self.current_word
        d.update(kind="sentences", record=self.record, sentence=None if w is None else dict(id=w.id, text=w.ar, words=[dict(p) for p in w.parts]))
        return d


# ----------------------------------------------------------------------------- matching the signs found to the words of the sentence
def align(P):
    """P[i][j] = probability the model gives the expected word i for the sign j found in the recording. Returns pair[i] = j or None.
    As many signs as words: in order, one to one. Otherwise the best matching that keeps the order (every word and every sign is used at most once):
    the extra signs are left out, or the words without a sign stay unmatched. Maximises the sum of the probabilities of the matched pairs."""
    n = len(P)
    m = len(P[0]) if n else 0
    if n == 0 or m == 0:
        return [None] * n
    if n == m:
        return list(range(n))
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = max(best[i - 1][j - 1] + P[i - 1][j - 1], best[i - 1][j], best[i][j - 1])
    pair, i, j = [None] * n, n, m
    while i > 0 and j > 0:
        if best[i][j] == best[i - 1][j - 1] + P[i - 1][j - 1]:
            pair[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return pair


def failed_result(target, challenge=False):
    """The result of an expected word for which no sign was found."""
    return logic.Result(False, 0, 0, target, "", 0.0, 0, "", 0.0, challenge)


def score_sentence(sid, results, scfg):
    """results: one logic.Result per expected word, in order. Returns (logic.Result of the sentence, details).
    Passed = at least pass_fraction of the words are accepted (the star rule of the words). Stars = the mean stars of the words (1-3 when passed).
    Points = the points of the words + a bonus when EVERY word is accepted; a sentence that is not passed gives no points."""
    n = len(results)
    n_ok = sum(1 for r in results if r.success)
    need = max(1, math.ceil(n * float(scfg.get("pass_fraction", 0.5)) - 1e-9))
    passed, all_ok = n_ok >= need, n_ok == n
    word_points = sum(r.points for r in results)
    bonus = int(scfg.get("bonus_points", 0)) if all_ok else 0
    mean_stars = sum(r.stars for r in results) / n if n else 0.0
    stars = min(3, max(1, int(mean_stars + 0.5))) if passed else 0
    points = word_points + bonus if passed else 0
    p_mean = sum(r.target_prob for r in results) / n if n else 0.0
    res = logic.Result(passed, stars, points, sid, "", p_mean, 0, "", 0.0, False)
    return res, dict(n=n, n_ok=n_ok, need=need, passed=passed, all_ok=all_ok, stars=stars, points=points, word_points=word_points, bonus=bonus)


# ----------------------------------------------------------------------------- measurement
def edit_ops(ref, hyp):
    """Levenshtein alignment of two word lists. Returns (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    d = [[(0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = (0, i, 0)
    for j in range(1, m + 1):
        d[0][j] = (0, 0, j)
    cost = lambda t: sum(t)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                d[i][j] = d[i - 1][j - 1]
                continue
            s, dl, ins = d[i - 1][j - 1], d[i - 1][j], d[i][j - 1]
            cands = [(s[0] + 1, s[1], s[2]), (dl[0], dl[1] + 1, dl[2]), (ins[0], ins[1], ins[2] + 1)]
            d[i][j] = min(cands, key=cost)
    return d[n][m]


def wer(ref, hyp):
    """Word error rate = (S + D + I) / N. Returns (wer, S, D, I). N = len(ref); it can be above 1 when there are many insertions."""
    s, dl, ins = edit_ops(list(ref), list(hyp))
    return ((s + dl + ins) / len(ref) if ref else float(len(hyp) > 0)), s, dl, ins


# ----------------------------------------------------------------------------- free translation text
class FreeText:
    """The text of the free translation: a sign is added only when its confidence is at least min_conf; otherwise the best three guesses wait as
    `pending` so that the player can pick one. Every word keeps its alternatives (to correct it)."""

    def __init__(self, min_conf=0.5, alts=3):
        self.min_conf, self.alts = float(min_conf), int(alts)
        self.words = []                     # dict(id, prob, alts=[(id, prob)], manual)
        self.pending = None                 # dict(prob, alts) of the last sign that was not sure enough
        self.signs = 0                      # how many signs were found (added or not)

    def push(self, top, orientation="asis"):
        """top: [(word id, probability)] best first; orientation: which orientation of the sign gave it ('asis' | 'mirror'). Returns 'added' | 'unsure' | 'none'."""
        self.signs += 1
        if not top:
            self.pending = None
            return "none"
        alts = [(str(c), float(p)) for c, p in top[:self.alts]]
        if alts[0][1] >= self.min_conf:
            self.words.append(dict(id=alts[0][0], prob=alts[0][1], alts=alts, manual=False, orientation=orientation))
            self.pending = None
            return "added"
        self.pending = dict(prob=alts[0][1], alts=alts, orientation=orientation)
        return "unsure"

    def add(self, word_id):
        """Add one of the alternatives of the last unsure sign."""
        if self.pending is None or word_id not in [c for c, _ in self.pending["alts"]]:
            raise ValueError("not one of the guesses of the last sign")
        p = dict(self.pending["alts"])[word_id]
        self.words.append(dict(id=word_id, prob=p, alts=list(self.pending["alts"]), manual=True, orientation=self.pending.get("orientation", "asis")))
        self.pending = None

    def replace(self, index, word_id):
        """Replace a word by one of its alternatives."""
        if not 0 <= index < len(self.words):
            raise ValueError("no such word")
        w = self.words[index]
        if word_id not in [c for c, _ in w["alts"]]:
            raise ValueError("not one of the guesses of that word")
        w.update(id=word_id, prob=dict(w["alts"])[word_id], manual=True)

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self.words:
            self.words.pop()

    def clear(self):
        self.words, self.pending = [], None

    def ids(self):
        return [w["id"] for w in self.words]

    def text(self, names):
        """names: {id: (arabic, english)} -> the sentence in Arabic (the text that is spoken)."""
        return " ".join(clean(names.get(w["id"], (w["id"], w["id"]))[0]) for w in self.words)

    def to_dict(self, names):
        nm = lambda c: dict(id=c, ar=clean(names.get(c, (c, c))[0]), en=names.get(c, (c, c))[1])
        item = lambda c, p: dict(nm(c), prob=round(p, 3))
        return dict(words=[dict(item(w["id"], w["prob"]), manual=w["manual"], orientation=w.get("orientation", "asis"), alts=[item(c, p) for c, p in w["alts"]]) for w in self.words],
                    pending=None if self.pending is None else dict(prob=round(self.pending["prob"], 3), alts=[item(c, p) for c, p in self.pending["alts"]]),
                    text=self.text(names), signs=self.signs, min_conf=self.min_conf)
