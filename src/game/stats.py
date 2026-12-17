"""Numbers of the progress page and the CSV export, from the attempt history of one player (profiles.py) and the worlds. Pure functions.

A history row: {"t": "2026-01-02 10:11:12", "mode": "play" | "practice", "world", "word", "success", "stars", "points", "target_prob",
"target_rank", "predicted", "valid": bool, "saved_as"}. Only valid attempts of the real game ("play") count in the table, the accuracy and
the hardest words; the free practice is counted separately, and an attempt that was not evaluated (a hand left the picture) counts nowhere.
"""
import csv
import io

HARDEST_MIN_ATTEMPTS = 2      # a word tried once is not "hard", it is just new
DAYS_SHOWN = 14


def _counted(r):
    return r.get("mode", "play") == "play" and r.get("valid", True)


def compute(rows, worlds, best_stars=None, total_points=0):
    """rows: history rows (oldest first); worlds: logic.World list; best_stars: {word id: stars} of the saved progress."""
    best_stars = dict(best_stars or {})
    word = {w.id: (w, wd) for wd in worlds for w in wd.words}
    per = {}
    for r in rows:
        e = per.setdefault(r["word"], dict(attempts=0, correct=0, practice=0, best=0, last_t=None, last_ok=None))
        if r.get("mode") == "practice":
            e["practice"] += 1
            continue
        if not _counted(r):
            continue
        e["attempts"] += 1
        e["correct"] += 1 if r.get("success") else 0
        e["best"] = max(e["best"], int(r.get("stars") or 0))
        e["last_t"], e["last_ok"] = r.get("t"), bool(r.get("success"))
    for wid, s in best_stars.items():                       # progress saved before the history existed still counts
        if s > 0:
            e = per.setdefault(wid, dict(attempts=0, correct=0, practice=0, best=0, last_t=None, last_ok=None))
            e["best"] = max(e["best"], int(s))
    table = []
    for wid, e in per.items():
        if wid not in word:
            continue
        w, wd = word[wid]
        table.append(dict(id=wid, ar=w.ar, en=w.en, world=wd.id, world_ar=wd.name_ar, attempts=e["attempts"], correct=e["correct"],
                          wrong=e["attempts"] - e["correct"], best_stars=e["best"], last_t=e["last_t"], last_ok=e["last_ok"], practice=e["practice"]))
    table.sort(key=lambda x: (x["last_t"] or "", x["id"]), reverse=True)
    hard = [dict(id=x["id"], ar=x["ar"], attempts=x["attempts"], wrong=x["wrong"], fail_rate=round(x["wrong"] / x["attempts"], 3))
            for x in table if x["attempts"] >= HARDEST_MIN_ATTEMPTS and x["wrong"] > 0]
    hard.sort(key=lambda x: (-x["fail_rate"], -x["attempts"], x["id"]))
    played = [r for r in rows if _counted(r)]
    correct = sum(1 for r in played if r.get("success"))
    days = {}
    for r in played:
        d = days.setdefault(str(r.get("t", ""))[:10], [0, 0])
        d[0] += 1
        d[1] += 1 if r.get("success") else 0
    daily = [dict(day=k, attempts=v[0], correct=v[1], accuracy=round(v[1] / v[0], 3)) for k, v in sorted(days.items()) if k][-DAYS_SHOWN:]
    learned = sum(1 for x in table if x["best_stars"] > 0)
    n_words = sum(len(wd.words) for wd in worlds)
    summary = dict(total_points=int(total_points), stars=sum(x["best_stars"] for x in table), max_stars=3 * n_words, words_learned=learned,
                   words_total=n_words, attempts=len(played), correct=correct, wrong=len(played) - correct,
                   accuracy=round(correct / len(played), 3) if played else None,
                   practice_attempts=sum(1 for r in rows if r.get("mode") == "practice"), days=len(days))
    return dict(summary=summary, words=table, hardest=hard[:5], daily=daily)


CSV_COLUMNS = ["participant_id", "age_group", "reason", "sign_level", "dominant_hand", "time", "mode", "world", "word_id", "word_ar", "word_en",
               "valid", "correct", "stars", "points", "target_prob", "target_rank", "predicted_id", "recording"]


def csv_text(profile, rows, worlds):
    """The attempts of one player as CSV text, for the user tests. The NAME is not in it (participant_id instead). UTF-8 with a BOM so that
    Excel shows the Arabic words right."""
    word = {w.id: w for wd in worlds for w in wd.words}
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow(CSV_COLUMNS)
    for r in rows:
        w = word.get(r["word"])
        wr.writerow([profile["id"], profile["age_group"], profile["reason"], profile["sign_level"], profile["dominant_hand"], r.get("t", ""),
                     r.get("mode", "play"), r.get("world", ""), r["word"], w.ar if w else "", w.en if w else "",
                     int(bool(r.get("valid", True))), int(bool(r.get("success"))), r.get("stars", 0), r.get("points", 0),
                     r.get("target_prob", ""), r.get("target_rank", ""), r.get("predicted", ""), r.get("saved_as") or ""])
    return "﻿" + out.getvalue()
