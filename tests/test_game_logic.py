"""Tests of the game logic (src/game/logic.py): worlds, word order, evaluation, round state, saved progress."""
import dataclasses
import json

import pytest

from game import logic

CFG = logic.load_config()


@pytest.fixture(scope="module")
def worlds():
    return logic.build_worlds(CFG)


# ---------------------------------------------------------------- worlds
def test_eleven_worlds_cover_the_151_words_exactly_once(worlds):
    # why: every word of the model belongs to exactly one world; the worlds follow the MEANING of the words and have similar sizes
    assert [w.id for w in worlds] == ["greetings", "relatives", "people_events", "daily_verbs", "work_verbs", "places", "home", "appearance", "feelings", "character", "values"]
    assert [len(w.words) for w in worlds] == [10, 17, 15, 14, 11, 16, 12, 11, 13, 14, 18]
    assert all(10 <= len(w.words) <= 18 for w in worlds)                 # similar sizes (the biggest is less than twice the smallest)
    ids = [x for w in worlds for x in w.word_ids()]
    assert len(ids) == len(set(ids)) == 151 and sorted(ids) == [f"{i:04d}" for i in range(160, 311)]
    where = {x: w.id for w in worlds for x in w.word_ids()}
    # a few words by meaning: greetings and neighbours / friends, a daily verb, a work verb, love and hate with the feelings, thinking and helping with the values
    expect = {"0289": "greetings", "0290": "greetings", "0293": "greetings", "0292": "greetings", "0298": "greetings", "0195": "relatives", "0213": "relatives", "0206": "people_events",
              "0202": "people_events", "0160": "daily_verbs", "0189": "daily_verbs", "0169": "work_verbs", "0187": "work_verbs", "0273": "places", "0288": "places", "0299": "home",
              "0224": "appearance", "0259": "appearance", "0238": "feelings", "0174": "feelings", "0175": "feelings", "0240": "character", "0272": "character", "0181": "values",
              "0182": "values", "0267": "values"}
    assert {k: where[k] for k in expect} == expect


def test_words_are_ordered_easy_to_hard_and_challenges_come_last(worlds):
    # why: the player meets the easy words first; words that the model gets wrong (<50% in a fold) are 'challenge' words at the end
    diff = json.loads(logic.DEFAULT_DIFFICULTY.read_text(encoding="utf-8"))["words"]
    for w in worlds:
        flags = [x.challenge for x in w.words]
        assert flags == sorted(flags)                                  # all False, then all True
        for grp in (False, True):
            accs = [x.mean_acc for x in w.words if x.challenge == grp]
            assert accs == sorted(accs, reverse=True)
        for x in w.words:
            assert x.challenge == (x.mean_acc < 0.65)
            assert x.mean_acc == pytest.approx(sum(diff[x.id]["acc"]) / 3, abs=1e-3)
    assert any(x.challenge for w in worlds for x in w.words) and any(not x.challenge for w in worlds for x in w.words)


def test_the_challenge_threshold_comes_from_the_config():
    # why: no limit is hard-coded; changing the config changes which words are challenges
    strict = dataclasses.replace(CFG, challenge_mean_acc_threshold=1.01)    # every word below 101% on average
    assert all(x.challenge for w in logic.build_worlds(strict) for x in w.words)
    lax = dataclasses.replace(CFG, challenge_mean_acc_threshold=0.0)
    assert not any(x.challenge for w in logic.build_worlds(lax) for x in w.words)


def test_a_word_in_two_worlds_is_refused():
    bad = dataclasses.replace(CFG, worlds=({"id": "a", "name_ar": "", "name_en": "", "ranges": [["0160", "0162"]]},
                                           {"id": "b", "name_ar": "", "name_en": "", "ranges": [["0162", "0163"]]}))
    with pytest.raises(ValueError):
        logic.build_worlds(bad)


# ---------------------------------------------------------------- evaluation
def probs(top, rest=0.0):
    return dict(top, **{"0999": rest}) if rest else dict(top)


@pytest.mark.parametrize("p, stars, success", [
    ({"0160": 0.90, "0161": 0.05, "0162": 0.05}, 3, True),             # first and >= 50%
    ({"0160": 0.50, "0161": 0.30, "0162": 0.20}, 3, True),             # exactly 50% still counts
    ({"0160": 0.49, "0161": 0.31, "0162": 0.20}, 2, True),             # first but below 50%
    ({"0161": 0.60, "0160": 0.30, "0162": 0.10}, 1, True),             # second
    ({"0161": 0.60, "0162": 0.25, "0160": 0.15}, 1, True),             # third
    ({"0161": 0.40, "0162": 0.30, "0163": 0.20, "0160": 0.10}, 0, False),   # fourth: fail
    ({"0161": 0.9, "0162": 0.1}, 0, False),                            # not among the probabilities
])
def test_stars_by_rank_and_probability(p, stars, success):
    # why: the rules of the game: 3 stars first >= 50%, 2 stars first, 1 star top 3, else fail
    r = logic.evaluate(p, "0160", CFG)
    assert (r.stars, r.success) == (stars, success)
    assert r.points == CFG.points.get(stars, 0)


def test_nearest_wrong_word_and_fields():
    # why: after a mistake the game shows the word that the model saw instead
    r = logic.evaluate({"0161": 0.6, "0160": 0.3, "0162": 0.1}, "0160", CFG)
    assert (r.predicted, r.nearest_wrong, r.target_rank, r.target_prob) == ("0161", "0161", 2, 0.3)
    r = logic.evaluate({"0160": 0.8, "0161": 0.15, "0162": 0.05}, "0160", CFG)       # success: the best WRONG word is the runner-up
    assert (r.predicted, r.nearest_wrong, r.nearest_wrong_prob) == ("0160", "0161", 0.15)
    r = logic.evaluate({"0160": 1.0}, "0160", CFG)
    assert r.nearest_wrong == "" and r.stars == 3


def test_evaluate_accepts_a_list_of_pairs_and_ignores_the_order():
    r = logic.evaluate([("0161", 0.1), ("0160", 0.9)], "0160", CFG)
    assert r.stars == 3 and r.predicted == "0160"


def test_challenge_words_give_more_points_only_when_passed():
    # why: the multiplier rewards the hard words; a failed attempt never gives points
    ok = logic.evaluate({"0160": 0.9}, "0160", CFG, is_challenge=True)
    assert ok.points == CFG.points[3] * CFG.challenge_multiplier and ok.challenge
    bad = logic.evaluate({"0161": 0.4, "0162": 0.3, "0163": 0.2, "0164": 0.1, "0160": 0.0}, "0160", CFG, is_challenge=True)
    assert bad.points == 0 and not bad.success


def test_every_limit_comes_from_the_config():
    # why: stars thresholds, top-k and points are not hard-coded
    cfg = dataclasses.replace(CFG, three_stars_min_prob=0.8, one_star_top_k=2, points={1: 1, 2: 2, 3: 3}, challenge_multiplier=5)
    assert logic.evaluate({"0160": 0.7, "0161": 0.3}, "0160", cfg).stars == 2
    assert logic.evaluate({"0160": 0.9, "0161": 0.1}, "0160", cfg).points == 3
    assert logic.evaluate({"0161": 0.5, "0162": 0.3, "0160": 0.2}, "0160", cfg).stars == 0      # third place no longer counts
    assert logic.evaluate({"0160": 0.9}, "0160", cfg, is_challenge=True).points == 15


def test_config_file_has_the_agreed_values():
    assert (CFG.hearts, CFG.attempt_seconds, CFG.countdown_seconds) == (7, 5.0, 3.0)
    assert CFG.challenge_mean_acc_threshold == 0.65
    assert (CFG.three_stars_min_prob, CFG.one_star_top_k) == (0.5, 3)
    assert len(CFG.worlds) == 11


# ---------------------------------------------------------------- round
def play(rnd, ok):
    w = rnd.current_word
    p = {w.id: 0.9, "0999": 0.1} if ok else {"0991": 0.4, "0992": 0.3, "0993": 0.2, "0994": 0.1, w.id: 0.0}   # target 5th = fail
    return rnd.submit(logic.evaluate(p, w.id, rnd.cfg, w.challenge))


def test_round_hearts_points_and_progress(worlds):
    # why: a failure costs a heart and repeats the word; a success scores and moves on
    n = len(worlds[0].words)                               # greetings
    rnd = logic.Round(worlds[0], CFG)
    assert (rnd.hearts, rnd.points, rnd.progress, rnd.status) == (7, 0, (0, n), "playing")
    first = rnd.current_word
    assert play(rnd, False) == "playing" and rnd.hearts == 6 and rnd.current_word == first and rnd.progress == (0, n)
    play(rnd, True)
    assert rnd.index == 1 and rnd.points > 0 and rnd.stars[first.id] == 3 and rnd.progress == (1, n)
    assert rnd.current_word != first


def test_round_lost_when_the_hearts_are_gone(worlds):
    rnd = logic.Round(worlds[1], CFG)
    for _ in range(CFG.hearts):
        status = play(rnd, False)
    assert status == "lost" and rnd.hearts == 0 and rnd.current_word is None
    with pytest.raises(RuntimeError):
        rnd.submit(logic.evaluate({"0192": 1.0}, "0192", CFG))


def test_round_won_after_all_words(worlds):
    rnd = logic.Round(worlds[0], CFG)
    n = len(worlds[0].words)
    for _ in range(n):
        status = play(rnd, True)
    assert status == "won" and rnd.progress == (n, n) and rnd.hearts == 7 and rnd.current_word is None
    expected = sum(CFG.points[3] * (CFG.challenge_multiplier if w.challenge else 1) for w in worlds[0].words)
    assert rnd.points == expected


def test_round_refuses_the_result_of_another_word(worlds):
    rnd = logic.Round(worlds[0], CFG)
    other = next(w.id for w in worlds[0].words if w != rnd.current_word)
    with pytest.raises(ValueError):
        rnd.submit(logic.evaluate({other: 1.0}, other, CFG))


def test_round_to_dict_is_json_ready(worlds):
    rnd = logic.Round(worlds[0], CFG)
    play(rnd, True)
    d = json.loads(json.dumps(rnd.to_dict()))
    assert d["hearts"] == 7 and d["max_hearts"] == 7 and d["progress"] == [1, len(worlds[0].words)] and d["status"] == "playing"
    assert d["word"]["id"] == rnd.current_word.id and set(d["word"]) == {"id", "ar", "en", "challenge"}


# ---------------------------------------------------------------- saved progress
def test_progress_is_saved_and_loaded(worlds, tmp_path):
    # why: the player keeps points and stars between sessions
    f = tmp_path / "p" / "progress.json"
    pr = logic.Progress(f)
    assert pr.data["total_points"] == 0 and not f.exists()
    rnd = logic.Round(worlds[0], CFG)
    play(rnd, True); play(rnd, True)
    pr.record_round(rnd)
    pr.save()
    again = logic.Progress(f)
    assert again.data["total_points"] == rnd.points and again.data["rounds_played"] == 1
    assert again.data["best_stars"] == rnd.stars and again.data["completed_worlds"] == []
    assert [p.name for p in f.parent.iterdir()] == ["progress.json"]               # no temp file left


def test_progress_keeps_the_best_stars_and_marks_completed_worlds(worlds, tmp_path):
    pr = logic.Progress(tmp_path / "p.json")
    r1 = logic.Round(worlds[0], CFG)
    r1.stars = {"0289": 1}
    pr.record_round(r1)
    r2 = logic.Round(worlds[0], CFG)
    for _ in range(len(worlds[0].words)):
        play(r2, True)
    pr.record_round(r2)
    assert pr.data["best_stars"]["0289"] == 3 and pr.data["completed_worlds"] == ["greetings"] and pr.data["rounds_played"] == 2


def test_worlds_unlock_when_the_previous_one_is_mostly_done(worlds, tmp_path):
    # why: the levels open one after the other (fraction from the config)
    pr = logic.Progress(tmp_path / "p.json")
    assert pr.unlocked(worlds, CFG) == ["greetings"]
    ids = worlds[0].word_ids()
    pr.data["best_stars"] = {i: 1 for i in ids[:6]}                                 # 6 of 10 = 60% < 70%
    assert pr.unlocked(worlds, CFG) == ["greetings"]
    pr.data["best_stars"] = {i: 1 for i in ids[:7]}                                 # 70% >= 70%
    assert pr.unlocked(worlds, CFG) == ["greetings", "relatives"]
    assert pr.world_completion(worlds[0]) == 0.7


def test_a_damaged_progress_file_does_not_crash(tmp_path):
    f = tmp_path / "p.json"
    f.write_text("{not json", encoding="utf-8")
    pr = logic.Progress(f)
    assert pr.data["total_points"] == 0
    pr.save()
    assert json.loads(f.read_text(encoding="utf-8"))["total_points"] == 0
