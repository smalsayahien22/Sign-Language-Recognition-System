"""Sentences of the game: the sentences world, matching the signs to the words, scoring, WER, the free translation text, the engine flow (synthetic frames,
the model is replaced by a stub) and the numbers of the progress page / CSV (no camera, no model)."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from game import logic, sentences as sent, stats

CFG = logic.load_config()
NAMES = json.loads((logic.DEFAULT_NAMES).read_text(encoding="utf-8"))
WORLDS = logic.build_worlds(CFG)
WORDS = {w.id: w for wd in WORLDS for w in wd.words}
SW = sent.build_world(CFG, WORDS)


# ----------------------------------------------------------------------------- the sentences
def test_there_are_15_sentences_of_two_or_three_known_words():
    # why: the agreed list: 2-3 words of the 151 each, every sign accepted by the model at least 80% of the time (mean of the 3 folds), no word twice in a row
    assert len(SW.words) == 15 and len({s.id for s in SW.words}) == 15
    for s in SW.words:
        assert 2 <= len(s.word_ids) <= 3 and all(w in NAMES for w in s.word_ids)
        assert all(WORDS[w].mean_acc >= 0.8 for w in s.word_ids), s.ar
        assert all(a != b for a, b in zip(s.word_ids, s.word_ids[1:]))
        assert s.ar == " ".join(sent.clean(NAMES[w][0]) for w in s.word_ids) and "(" not in s.ar


def test_sentences_are_ordered_from_the_most_to_the_least_likely_to_be_recognised():
    accs = [s.mean_acc for s in SW.words]
    assert accs == sorted(accs, reverse=True)
    assert SW.words[0].mean_acc == pytest.approx(np.prod([WORDS[w].mean_acc for w in SW.words[0].word_ids]))


def test_the_second_name_of_a_word_in_brackets_is_not_in_the_text():
    assert sent.clean("يقفل ( يغلق )") == "يقفل" and sent.clean("شماعة ( مشجب)") == "شماعة" and sent.clean("أب") == "أب"
    s9 = next(s for s in SW.words if "0170" in s.word_ids)
    assert "يقفل" in s9.ar and "يغلق" not in s9.ar


def test_a_sentence_with_an_unknown_word_or_a_wrong_length_is_refused():
    import dataclasses
    bad = dataclasses.replace(CFG, sentences=dict(CFG.sentences, list=[dict(id="x", words=["0290", "9999"])]))
    with pytest.raises(ValueError, match="unknown"):
        sent.build_world(bad, WORDS)
    bad = dataclasses.replace(CFG, sentences=dict(CFG.sentences, list=[dict(id="x", words=["0290"])]))
    with pytest.raises(ValueError, match="2 to 5"):
        sent.build_world(bad, WORDS)


def test_the_sentences_round_is_a_normal_round_of_sentences():
    # why: hearts, points, progress and best stars work exactly as in the other worlds
    r = sent.SentenceRound(SW, CFG)
    s = r.current_word
    d = r.to_dict()
    assert d["kind"] == "sentences" and d["record"] is False and d["sentence"]["text"] == s.ar and [w["id"] for w in d["sentence"]["words"]] == list(s.word_ids)
    res, _ = sent.score_sentence(s.id, [logic.evaluate([(w, 0.9)], w, CFG) for w in s.word_ids], CFG.sentences)
    assert r.submit(res) == "playing" and r.index == 1 and r.points == res.points and r.stars[s.id] == 3
    fail, _ = sent.score_sentence(r.current_word.id, [sent.failed_result(w) for w in r.current_word.word_ids], CFG.sentences)
    r.submit(fail)
    assert r.hearts == CFG.hearts - 1 and r.index == 1


# ----------------------------------------------------------------------------- matching the signs to the words
def test_align_as_many_signs_as_words_is_in_order_one_to_one():
    assert sent.align([[0.1, 0.9], [0.9, 0.1]]) == [0, 1]                      # even when the probabilities say otherwise: the order wins


def test_align_more_signs_than_words_leaves_the_best_fitting_signs():
    # why: a stray movement between the words is one extra sign; the words keep their order
    P = [[0.9, 0.1, 0.0],       # word 0
         [0.0, 0.2, 0.8]]       # word 1
    assert sent.align(P) == [0, 2]
    P = [[0.0, 0.9, 0.0, 0.0], [0.0, 0.0, 0.0, 0.7], [0.0, 0.0, 0.0, 0.0]]
    assert sent.align(P)[:2] == [1, 3]


def test_align_fewer_signs_than_words_leaves_words_without_a_sign_and_keeps_the_order():
    P = [[0.9, 0.0], [0.1, 0.0], [0.0, 0.8]]                                    # 3 words, 2 signs: sign 0 is word 0, sign 1 is word 2
    assert sent.align(P) == [0, None, 1]
    assert sent.align([[0.5], [0.5]]) .count(None) == 1
    assert sent.align([[0.5], [0.5]]) in ([0, None], [None, 0])
    assert sent.align([[], []]) == [None, None] and sent.align([]) == []


# ----------------------------------------------------------------------------- scoring
def results(*stars):
    out = []
    for i, st in enumerate(stars):
        w = f"01{60 + i}"
        p = {3: [(w, 0.9)], 2: [(w, 0.4)], 1: [("0999", 0.5), (w, 0.3)], 0: [("0999", 0.5), ("0998", 0.4), ("0997", 0.3), (w, 0.0)]}[st]
        out.append(logic.evaluate(p, w, CFG))
    return out


def test_a_sentence_is_passed_when_at_least_half_of_its_words_are_accepted():
    sc = CFG.sentences
    assert sent.score_sentence("s", results(3, 3), sc)[1]["passed"]
    assert sent.score_sentence("s", results(3, 0), sc)[1]["passed"]            # 1 of 2: ceil(2 * 0.5) = 1
    assert not sent.score_sentence("s", results(0, 0), sc)[1]["passed"]
    assert sent.score_sentence("s", results(3, 3, 0), sc)[1]["passed"] and sent.score_sentence("s", results(3, 0, 0), sc)[1]["need"] == 2
    assert not sent.score_sentence("s", results(3, 0, 0), sc)[1]["passed"]


def test_points_are_the_points_of_the_words_plus_a_bonus_only_when_every_word_is_right():
    sc = CFG.sentences
    res, d = sent.score_sentence("s", results(3, 2, 1), sc)
    assert d["all_ok"] and d["bonus"] == sc["bonus_points"] and d["word_points"] == 30 + 20 + 10 and res.points == 60 + sc["bonus_points"]
    res, d = sent.score_sentence("s", results(3, 3, 0), sc)
    assert not d["all_ok"] and d["bonus"] == 0 and res.points == 60 and res.stars == 2       # mean (3+3+0)/3 = 2
    res, d = sent.score_sentence("s", results(0, 0, 3), sc)
    assert not res.success and res.points == 0 and res.stars == 0                            # not passed: nothing is given


def test_stars_of_a_passed_sentence_are_the_mean_stars_of_its_words_between_one_and_three():
    sc = CFG.sentences
    assert sent.score_sentence("s", results(3, 3), sc)[0].stars == 3
    assert sent.score_sentence("s", results(1, 1, 0), sc)[0].stars == 1                     # mean 0.67 -> 1 (passed: never 0)
    assert sent.score_sentence("s", results(2, 3), sc)[0].stars == 3                        # mean 2.5 rounds up


# ----------------------------------------------------------------------------- WER
def test_wer_counts_substitutions_deletions_and_insertions():
    assert sent.wer(["a", "b", "c"], ["a", "b", "c"]) == (0.0, 0, 0, 0)
    w, s, d, i = sent.wer(["a", "b", "c"], ["a", "x", "c"])
    assert (s, d, i) == (1, 0, 0) and w == pytest.approx(1 / 3)
    w, s, d, i = sent.wer(["a", "b", "c"], ["a", "c"])
    assert (s, d, i) == (0, 1, 0) and w == pytest.approx(1 / 3)
    w, s, d, i = sent.wer(["a", "b"], ["a", "x", "b", "y"])
    assert (s, d, i) == (0, 0, 2) and w == 1.0
    assert sent.wer(["a", "b"], ["x", "y", "z"])[0] == pytest.approx(1.5)                   # above 100% is possible
    assert sent.wer([], []) == (0.0, 0, 0, 0) and sent.wer([], ["a"])[0] == 1.0


# ----------------------------------------------------------------------------- free translation text
def test_free_text_adds_a_word_only_above_the_confidence_and_keeps_the_guesses():
    ft = sent.FreeText(0.5)
    assert ft.push([("0290", 0.9), ("0291", 0.05), ("0292", 0.02)]) == "added" and ft.ids() == ["0290"]
    assert ft.push([("0294", 0.49), ("0295", 0.3), ("0292", 0.1)]) == "unsure" and ft.ids() == ["0290"] and ft.pending["alts"][0][0] == "0294"
    ft.add("0295")                                                                          # the player taps one of the guesses
    assert ft.ids() == ["0290", "0295"] and ft.pending is None and ft.words[1]["manual"]
    with pytest.raises(ValueError):
        ft.add("0295")                                                                      # nothing is waiting
    ft.replace(0, "0291")
    assert ft.ids() == ["0291", "0295"]
    with pytest.raises(ValueError):
        ft.replace(0, "0160")                                                               # not one of the guesses of that word
    assert ft.text(NAMES) == f"{sent.clean(NAMES['0291'][0])} {sent.clean(NAMES['0295'][0])}"
    ft.undo()
    assert ft.ids() == ["0291"]
    ft.push([("0160", 0.2)])
    ft.undo()                                                                               # the first undo drops the waiting guesses, not a word
    assert ft.ids() == ["0291"] and ft.pending is None
    ft.clear()
    assert ft.ids() == [] and ft.signs == 3
    assert sent.FreeText(0.5).push([]) == "none"
    d = sent.FreeText(0.5)
    d.push([("0290", 0.7), ("0291", 0.2), ("0292", 0.1)])
    out = d.to_dict(NAMES)
    assert out["text"] == NAMES["0290"][0] and out["words"][0]["alts"][1]["id"] == "0291" and json.dumps(out)


# ----------------------------------------------------------------------------- the engine with synthetic frames
def engine(tmp_path, mode="continuous", profiles=None, fix=None):
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    import dataclasses
    from game import readiness, server
    sc = dict(CFG.sentences, mode=mode)
    if fix is not None:
        sc["continuous_fix"] = dict(CFG.sentences["continuous_fix"], enabled=True, **fix)
    cfg = dataclasses.replace(CFG, sentences=sc)
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.phase, e.notice, e.video, e.time_left = cfg, threading.RLock(), "idle", None, None, 0.0
    e.worlds = logic.build_worlds(cfg)
    e.sentence_world = sent.build_world(cfg, {w.id: w for wd in e.worlds for w in wd.words})
    e.progress, e.names, e.classes = logic.Progress(tmp_path / "p.json", load=False), {k: list(v) for k, v in NAMES.items()}, sorted(NAMES)
    e.wh, e.attempts_dir, e.record_dir, e.info = (1000, 1000), tmp_path / "attempts", tmp_path / "records", dict(camera_fps=30.0)
    e.ready, e._attempt, e.last_result, e.result_seq, e.round, e._recorded = readiness.Readiness(True, "ok", "ok"), None, None, 0, None, False
    e.free, e.free_text = None, sent.FreeText(0.5)
    from game import variants as gv
    e.variants = gv.Variants(cfg.orientation, cfg.duration)
    e.model = None                                                       # tests that need a model replace it (or the function that runs it)
    e.profiles, e.profile = profiles, None
    e.calib_active = False
    e.log_path = tmp_path / "logs" / "sentence_log.txt"
    e.info.update(camera_name="UGREEN Camera", camera="1280x720")
    return e


def frame(t, high, move, hand_out=False):
    P = np.zeros((7, 4), np.float32)
    P[:, 3] = 0.95
    P[1], P[2] = (0.4, 0.3, 0, 0.95), (0.6, 0.3, 0, 0.95)
    wy = 0.35 if high else 0.9                                        # raised (drop 0.25 shoulder widths) / resting (3.0)
    P[5], P[6] = (0.4, wy, 0, 0.95), (0.6 + (0.02 * (t % 2) if move else 0.0), wy, 0, 0.95)
    return dict(pose=P, hands=np.zeros((2, 21, 3), np.float32), score=np.zeros(2, np.float32), found=np.zeros(2, bool), label=np.full(2, -1), pose_found=True,
                t=t / 30.0, sh_ok=True, hand_out=hand_out)


def stream(plan):
    """plan: [(frames, raised?), ...] -> list of frames; a raised part moves."""
    out = []
    for n, high in plan:
        out += [frame(len(out) + i, high, high) for i in range(n)]
    return out


LENS = (24, 36, 48)            # the 3 signs get different lengths: the stubbed model knows which sign it sees by its length


def stub_model(e, ids):
    """_probs: the sign of length ~LENS[k] is the word ids[k] with 90% (unless the test changes the plan)."""
    plan = {}

    def probs(raw, word):
        n = len(raw["pose"])
        k = int(np.argmin([abs(n - (L + 6)) for L in LENS]))
        p = np.full(len(e.classes), 0.001)
        p[e.classes.index(plan.get(k, ids[min(k, len(ids) - 1)]))] = 0.9
        return p / p.sum(), dict(orientation="asis")
    e._probs = probs
    return plan


def play(e, sentence_id, signs=LENS, rest=14, mode="continuous", finish_early=True):
    """Select the world, start an attempt, feed a recording of the sentence (a sign per entry of `signs`, hands down between them)."""
    e.select_world("sentences")
    while e.round.current_word.id != sentence_id:                       # the sentences are ordered by difficulty: pass the ones before
        e.round.index += 1
    e.start_attempt()
    att = e._attempt
    t = 0
    for _ in range(100):                                                # the countdown (3 s at 30 fps)
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    assert att["stage"] == "recording" and e.phase == "recording"
    plan = [(rest, False)] + [x for n in signs for x in ((n, True), (rest, False))]
    for f in stream(plan):
        f["t"] = t / 30.0
        t += 1
        if e._attempt is None:
            break
        e._advance_attempt(att, f["t"], f)
        if mode == "continuous" and finish_early and att["n_found"] >= len(signs) and not att["seg"].recording and "last_probe" not in att:
            att["last_probe"] = e._sentence_live()
            e.finish_attempt()
    return att


def test_the_segmentation_keeps_every_sign_and_a_word_still_uses_the_longest(tmp_path):
    # why: the normal worlds must not change (the longest sign), the sentences need all the signs
    e = engine(tmp_path)
    frames = stream([(10, False), (24, True), (14, False), (48, True), (14, False)])
    allsegs = e._segments_all(frames, 0.7)
    assert len(allsegs) == 2 and allsegs[0][0] < allsegs[1][0] and len(allsegs[0][1]) < len(allsegs[1][1])
    seg, found, i0, i1 = e._cut(frames, 0.7)
    assert found and seg[0] is allsegs[1][1][0] and len(seg) == len(allsegs[1][1]) and (i0, i1) == (allsegs[1][0], allsegs[1][0] + len(seg))
    assert e._cut(stream([(30, False)]), 0.7)[1:] == (False, 0, 30)


def test_a_sentence_is_recorded_until_finish_and_every_word_is_judged_in_its_place(tmp_path):
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    stub_model(e, list(s.word_ids))
    att = play(e, s.id)
    live = att["last_probe"]
    assert live["found"] == 3 and live["n"] == 3 and live["mode"] == "continuous"
    assert e.phase == "result" and e.result_seq == 1
    r = e.last_result
    d = r["sentence"]
    assert r["success"] and r["stars"] == 3 and r["target"]["id"] == s.id and r["target"]["ar"] == s.ar and d["n_segments"] == 3 and d["all_ok"]
    assert [w["ok"] for w in d["words"]] == [True, True, True] and [w["id"] for w in d["words"]] == list(s.word_ids)
    assert all(w["predicted"]["id"] == w["id"] and w["stars"] == 3 for w in d["words"])
    assert r["points"] == 3 * 30 + CFG.sentences["bonus_points"] and e.round.points == r["points"] and e.round.index == 1
    assert r["round"]["kind"] == "sentences" and r["diagnostics"]["signs_found"] == 3 and e.round.hearts == CFG.hearts


def test_a_wrong_word_is_marked_with_what_the_model_understood(tmp_path):
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    plan = stub_model(e, list(s.word_ids))
    plan[1] = "0160"                                                    # the second sign is understood as another word
    play(e, s.id)
    d = e.last_result["sentence"]
    assert [w["ok"] for w in d["words"]] == [True, False, True] and d["words"][1]["predicted"]["id"] == "0160" and not d["all_ok"] and d["bonus"] == 0
    assert e.last_result["success"] and e.last_result["points"] == 60                     # 2 of 3 words: passed, no bonus


def test_when_the_signs_are_fewer_or_more_than_the_words_they_are_matched_in_order(tmp_path):
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    plan = stub_model(e, list(s.word_ids))
    play(e, s.id, signs=(LENS[0], LENS[2]))                             # only 2 signs for 3 words: the middle word has none
    d = e.last_result["sentence"]
    assert d["n_segments"] == 2 and [w["found"] for w in d["words"]] == [True, False, True] or d["n_segments"] == 2
    assert sum(1 for w in d["words"] if not w["found"]) == 1 and sum(1 for w in d["words"] if w["ok"]) == 2
    e2 = engine(tmp_path / "b")
    stub_model(e2, list(s.word_ids))
    play(e2, s.id, signs=(LENS[0], LENS[1], LENS[2], 30))               # one extra sign at the end: the three words keep their signs
    d = e2.last_result["sentence"]
    assert d["n_segments"] == 4 and [w["ok"] for w in d["words"]] == [True, True, True]


def test_the_recording_ends_at_the_maximum_even_without_finish(tmp_path):
    e = engine(tmp_path)
    s = e.sentence_world.words[0]
    stub_model(e, list(s.word_ids) + ["0160"])
    e.select_world("sentences")
    e.start_attempt()
    att, t = e._attempt, 0
    for _ in range(3 * 30 + 1):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
    assert e.phase == "recording" and e.time_left == pytest.approx(15, abs=0.2) and e.state_dict.__func__ is not None
    for k in range(15 * 30 + 3):
        if e._attempt is None:
            break
        e._advance_attempt(att, t / 30.0, frame(t, k % 120 < 40, k % 120 < 40))
        t += 1
    assert e.phase == "result" and e.last_result["diagnostics"]["frames_recorded"] >= 15 * 30


def test_finish_is_refused_when_no_sentence_is_being_recorded(tmp_path):
    e = engine(tmp_path)
    with pytest.raises(RuntimeError):
        e.finish_attempt()
    e.select_world(e.worlds[0].id)
    e.start_attempt()
    with pytest.raises(RuntimeError):
        e.finish_attempt()                                              # an attempt of a word has no "finish"


def test_plan_b_gives_every_word_a_window_of_its_own(tmp_path):
    # why: if the continuous cutting does not work, config "mode": "word_by_word" records one window per word and judges each by the usual cut of a word
    e = engine(tmp_path, mode="word_by_word")
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 2)

    def understood(raw, word):                                          # each window is understood as the word that was asked
        p = np.full(len(e.classes), 0.001)
        p[e.classes.index(word)] = 0.9
        return p / p.sum(), dict(orientation="asis")
    e._probs = understood
    e.select_world("sentences")
    e.round.index = e.sentence_world.words.index(s)
    assert e._attempt_seconds() == 5.0
    e.start_attempt()
    att, t = e._attempt, 0
    for _ in range(100):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    seen_gap = False
    for k in range(60 * 30):
        if e._attempt is None:
            break
        live = e._sentence_live()
        seen_gap = seen_gap or bool(live and live["gap"])
        f = frame(t, 20 < (k % 150) < 70, 20 < (k % 150) < 70)
        e._advance_attempt(att, t / 30.0, f)
        t += 1
    assert seen_gap and e.phase == "result"
    d = e.last_result["sentence"]
    assert d["mode"] == "word_by_word" and d["n_segments"] == 2 and len(d["words"]) == 2 and all(w["found"] for w in d["words"])


def test_a_hand_outside_the_picture_makes_the_sentence_attempt_invalid(tmp_path):
    e = engine(tmp_path)
    s = e.sentence_world.words[0]
    stub_model(e, list(s.word_ids) + ["0160"])
    e.select_world("sentences")
    e.start_attempt()
    att, t = e._attempt, 0
    for _ in range(100):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    for f in stream([(10, False), (30, True), (12, False), (30, True), (12, False)]):
        f["hand_out"] = f["pose"][6, 1] < 0.5
        f["t"] = t / 30.0
        t += 1
        e._advance_attempt(att, f["t"], f)
    e.finish_attempt()
    e._advance_attempt(att, t / 30.0, frame(t, False, False))
    t += 100
    e._advance_attempt(att, t / 30.0, frame(t, False, False))
    r = e.last_result
    assert r["invalid"] and e.round.hearts == CFG.hearts and e.round.points == 0 and e.round.attempts == 0


def test_a_recording_for_the_measurement_saves_the_keypoints_and_the_right_sentence_and_costs_nothing(tmp_path):
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    stub_model(e, list(s.word_ids))
    e.start_record(s.id)
    assert e.round.practice and e.round.record and e.round.to_dict()["record"] and e.round.current_word.id == s.id
    e.select_world("sentences")
    e.start_record(s.id)
    att, t = e._attempt, 0
    e.start_attempt()
    att = e._attempt
    for _ in range(100):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    for f in stream([(14, False)] + [x for n in LENS for x in ((n, True), (14, False))]):
        f["t"] = t / 30.0
        t += 1
        e._advance_attempt(att, f["t"], f)
    e.finish_attempt()
    e._advance_attempt(att, (t + 60) / 30.0, frame(t + 60, False, False))
    r = e.last_result
    files = list((tmp_path / "records").glob("*.npz"))
    assert len(files) == 1 and files[0].name.endswith(f"_{s.id}_rec.npz") and not (tmp_path / "attempts").exists()
    z = np.load(files[0])
    assert json.loads(str(z["expected"])) == list(s.word_ids) and str(z["expected_text"]) == s.ar and str(z["mode"]) == "record" and str(z["sentence_mode"]) == "continuous"
    assert z["signs"].shape == (3, 2) and "pose" in z.files and "hands" in z.files and not any("image" in k or "video" in k for k in z.files)
    assert r["practice"] and r["points"] == 0 and e.round.hearts == CFG.hearts and e.round.points == 0
    e.restart()                                                         # "again" stays on the same sentence, still recording
    assert e.round.record and e.round.current_word.id == s.id
    with pytest.raises(ValueError):
        e.start_record("s99")


def test_every_sentence_attempt_goes_into_the_history_with_its_words(tmp_path):
    from game import profiles as prof
    store = prof.ProfileStore(tmp_path / "profiles.json")
    p = store.create(dict(name="سجود", age_group="18-30", reason="learn", sign_level="beginner", dominant_hand="right"))
    e = engine(tmp_path, profiles=store)
    e.profile = store.active()
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    plan = stub_model(e, list(s.word_ids))
    plan[2] = "0160"
    play(e, s.id)
    rows = store.read_history(p["id"])
    assert len(rows) == 1
    r = rows[0]
    assert r["kind"] == "sentence" and r["world"] == "sentences" and r["word"] == s.id and r["mode"] == "play" and r["success"] is True
    assert (r["words_total"], r["words_correct"], r["segments"], r["all_ok"]) == (3, 2, 3, False) and [x["ok"] for x in r["per_word"]] == [True, True, False]
    st = stats.compute(rows, e.worlds, {s.id: 3}, 60, sentences=e.sentence_world)
    assert st["summary"]["attempts"] == 1 and st["summary"]["correct"] == 1 and st["sentences"]["words_total"] == 3 and st["sentences"]["words_correct"] == 2
    assert st["sentences"]["passed"] == 1 and st["sentences"]["all_ok"] == 0 and st["summary"]["sentences_total"] == 15 and st["summary"]["max_stars"] == 3 * (151 + 15)
    row = next(x for x in st["words"] if x["id"] == s.id)
    assert row["kind"] == "sentence" and row["ar"] == s.ar and row["world"] == "sentences" and row["best_stars"] == 3
    csv_text = stats.csv_text(dict(id=p["id"], age_group="18-30", reason="learn", sign_level="beginner", dominant_hand="right"), rows, e.worlds, sentences=e.sentence_world)
    head, line = csv_text.lstrip("﻿").splitlines()
    cells = dict(zip(head.split(","), line.split(",")))
    assert cells["kind"] == "sentence" and cells["words_correct"] == "2" and cells["words_total"] == "3" and cells["signs_found"] == "3" and cells["word_ar"] == s.ar
    assert cells["per_word"].split("|")[2].endswith(":0") and cells["per_word"].count(":1") == 2


def test_the_sentences_world_is_the_last_world_of_the_payload_and_always_open(tmp_path):
    e = engine(tmp_path)
    out = e.worlds_payload()
    assert [w["number"] for w in out] == list(range(1, 13)) and out[-1]["id"] == "sentences" and out[-1]["kind"] == "sentences" and out[-1]["unlocked"]
    assert len(out[-1]["words"]) == 15 and all(len(x["parts"]) in (2, 3) for x in out[-1]["words"]) and out[-1]["mode"] == "continuous"
    assert not out[-2].get("kind") and json.dumps(out)
    e.select_world("sentences")                                         # opens although no other world is done
    assert isinstance(e.round, sent.SentenceRound) and e.state_dict.__func__ is not None


def test_progress_saves_the_stars_of_the_sentences(tmp_path):
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    stub_model(e, list(s.word_ids))
    play(e, s.id)
    e._close_round()
    assert e.progress.data["best_stars"][s.id] == 3 and e.progress.data["total_points"] == e.last_result["points"]
    assert e.worlds_payload()[-1]["words"][e.sentence_world.words.index(s)]["best_stars"] == 3


# ----------------------------------------------------------------------------- free translation (the engine)
def free_engine(tmp_path):
    e = engine(tmp_path)
    e.round = None
    return e


def run_free(e, plan):
    t = [0]

    def feed(n, high):
        for _ in range(n):
            f = frame(t[0], high, high)
            e._advance_free(t[0] / 30.0, f)
            t[0] += 1
    return feed


def test_free_translation_needs_a_green_position_box_and_no_round(tmp_path):
    from game import readiness
    e = free_engine(tmp_path)
    e.ready = readiness.Readiness(False, "too_far", readiness.MESSAGES["too_far"])
    with pytest.raises(ValueError, match="قرّب شوي"):
        e.free_start()
    e.ready = readiness.Readiness(True, "ok", "ok")
    e.round = logic.Round(e.worlds[0], e.cfg)
    with pytest.raises(RuntimeError):
        e.free_start()
    e.round = None
    e.free_start()
    assert e.free["stage"] == "countdown" and e._busy()
    with pytest.raises(RuntimeError):
        e.free_start()
    with pytest.raises(RuntimeError):
        e.select_world(e.worlds[0].id)                                  # nothing else while it runs
    e.free_stop()
    assert e.free is None and not e._busy()


def test_free_translation_adds_signs_above_the_confidence_and_keeps_guesses_below(tmp_path):
    e = free_engine(tmp_path)
    seq = iter([[("0290", 0.8), ("0291", 0.1), ("0292", 0.05)], [("0195", 0.95), ("0196", 0.02), ("0197", 0.01)], [("0294", 0.4), ("0295", 0.3), ("0292", 0.1)]])
    e._free_sign = lambda seg: e.free_text.push(next(seq))
    e.free_start()
    feed = run_free(e, None)
    feed(3 * 30 + 5, False)                                              # countdown: hands relaxed
    assert e.free["stage"] == "running" and e.state_dict.__func__ is not None
    for _ in range(3):
        feed(30, True)
        feed(14, False)
    d = e._free_dict()
    assert d["active"] and [w["id"] for w in d["words"]] == ["0290", "0195"] and d["pending"]["alts"][0]["id"] == "0294"
    e.handle(dict(cmd="free_add", word="0295"))
    assert e.free_text.ids() == ["0290", "0195", "0295"] and e.free_text.pending is None
    e.handle(dict(cmd="free_replace", index=0, word="0291"))
    assert e.free_text.ids()[0] == "0291"
    e.handle(dict(cmd="free_undo"))
    e.handle(dict(cmd="free_clear"))
    assert e.free_text.ids() == []
    assert e.handle(dict(cmd="free_add", word="0160"))["type"] == "error"
    e.handle(dict(cmd="free_stop"))
    assert e.free is None and e._free_dict()["active"] is False and not e._free_dict()["recording"]


def test_free_translation_is_cancelled_when_the_position_is_lost_during_the_countdown(tmp_path):
    from game import readiness
    e = free_engine(tmp_path)
    e.free_start()
    e._advance_free(0.0, frame(0, False, False))
    e.ready = readiness.Readiness(False, "move_left", readiness.MESSAGES["move_left"])
    e._advance_free(0.1, frame(3, False, False))
    e._advance_free(1.0, frame(30, False, False))
    assert e.free is None and "انلغى" in e.notice


def test_a_sign_found_in_the_free_mode_is_classified_as_played(tmp_path):
    # why: the free mode uses the same preparation and model as the game, as played (the hand of the player is handled by the frame flip), top 3 into the text
    import torch
    e = free_engine(tmp_path)

    class Tiny(torch.nn.Module):
        def forward(self, x, fm):
            out = torch.zeros(len(x), len(e.classes))
            out[:, e.classes.index("0290")] = 8.0
            out[:, e.classes.index("0291")] = 4.0
            return out

        def parameters(self, recurse=True):
            return iter([torch.zeros(1)])
    e.model = Tiny()
    rng = np.random.default_rng(0)
    seg = []
    for i in range(25):
        f = frame(i, True, True)
        f["hands"] = (np.array([[0.4], [0.6]])[:, :, None] + rng.normal(0, 0.01, (2, 21, 3))).astype(np.float32)
        f["found"], f["score"], f["label"] = np.ones(2, bool), np.full(2, 0.9, np.float32), np.array([0, 1])
        seg.append(f)
    e._free_sign(seg)
    assert e.free_text.signs == 1 and e.free_text.words and e.free_text.words[0]["id"] == "0290" and e.free_text.words[0]["alts"][1][0] == "0291"
    assert e.free_text.words[0]["orientation"] == "asis"                                   # a tie between the two orientations stays as played


def free_sign_with(e, monkeypatch, p_asis, p_mirror):
    """Runs the free translation on one sign whose probabilities as played / mirrored are given (the model is replaced)."""
    from game import server
    monkeypatch.setattr(server.variants, "probs_of", lambda model, samples: np.stack([p_asis, p_mirror])[:len(samples)])
    rng = np.random.default_rng(0)
    seg = []
    for i in range(25):
        f = frame(i, True, True)
        f["hands"] = (np.array([[0.4], [0.6]])[:, :, None] + rng.normal(0, 0.01, (2, 21, 3))).astype(np.float32)
        f["found"], f["score"], f["label"] = np.ones(2, bool), np.full(2, 0.9, np.float32), np.array([0, 1])
        seg.append(f)
    e._free_sign(seg)


def onehot(e, top, p, rest=None):
    v = np.full(len(e.classes), 0.001 if rest is None else rest)
    v[e.classes.index(top)] = p
    return v / v.sum()


def test_free_translation_classifies_as_played_and_mirrored_and_takes_the_clearer_one(tmp_path, monkeypatch):
    # why: a player whose hand is the other one than the dataset signers' needs the mirrored sign (the levels pick by the requested word; here no word is requested)
    e = free_engine(tmp_path)
    free_sign_with(e, monkeypatch, onehot(e, "0289", 0.8), onehot(e, "0290", 0.95))        # welcome as played, greeting mirrored and clearer
    w = e.free_text.words[-1]
    assert w["id"] == "0290" and w["orientation"] == "mirror" and w["alts"][0][0] == "0290"
    free_sign_with(e, monkeypatch, onehot(e, "0292", 0.9), onehot(e, "0293", 0.6))         # as played is clearer
    assert e.free_text.words[-1]["id"] == "0292" and e.free_text.words[-1]["orientation"] == "asis"
    free_sign_with(e, monkeypatch, onehot(e, "0292", 0.7), onehot(e, "0293", 0.7))         # a tie stays as played
    assert e.free_text.words[-1]["id"] == "0292"
    free_sign_with(e, monkeypatch, onehot(e, "0292", 0.4, rest=0.004), onehot(e, "0293", 0.45, rest=0.0036))        # mirrored is clearer but under 50%: not written, its guesses wait
    assert e.free_text.pending["alts"][0][0] == "0293" and e.free_text.pending["orientation"] == "mirror" and e.free_text.ids() == ["0290", "0292", "0292"]


def test_side_words_are_never_taken_from_the_mirrored_sign_in_the_free_translation(tmp_path, monkeypatch):
    # why: left / right ... change meaning when mirrored (the levels never mirror them either)
    e = free_engine(tmp_path)
    free_sign_with(e, monkeypatch, onehot(e, "0287", 0.6), onehot(e, "0290", 0.95))        # left as played: kept although mirrored looks clearer
    assert e.free_text.words[-1]["id"] == "0287" and e.free_text.words[-1]["orientation"] == "asis"
    free_sign_with(e, monkeypatch, onehot(e, "0290", 0.6), onehot(e, "0288", 0.95))        # the mirrored best word is "right": not used
    assert e.free_text.words[-1]["id"] == "0290"


def test_the_free_translation_does_not_mirror_when_the_orientation_setting_is_off(tmp_path, monkeypatch):
    import dataclasses
    from game import variants as gv
    e = free_engine(tmp_path)
    e.variants = gv.Variants(dict(auto=False), e.cfg.duration)
    calls = []
    from game import server
    monkeypatch.setattr(server.variants, "probs_of", lambda model, samples: (calls.append(len(samples)), np.stack([onehot(e, "0289", 0.8)] * len(samples)))[1])
    seg = []
    rng = np.random.default_rng(0)
    for i in range(25):
        f = frame(i, True, True)
        f["hands"] = (np.array([[0.4], [0.6]])[:, :, None] + rng.normal(0, 0.01, (2, 21, 3))).astype(np.float32)
        f["found"], f["score"], f["label"] = np.ones(2, bool), np.full(2, 0.9, np.float32), np.array([0, 1])
        seg.append(f)
    e._free_sign(seg)
    assert calls == [1] and e.free_text.words[-1]["orientation"] == "asis"


def test_pick_free_rules():
    from game import variants as gv
    v = gv.Variants(dict(auto=True, side_words=["0287-0288"]), {})
    cls = ["0160", "0161", "0287", "0288"]
    P = lambda a, b: np.array([a, b], float)
    assert v.pick_free(P([.1, .8, 0, 0], [.9, .05, 0, 0]), cls) == 1                 # mirrored is clearer
    assert v.pick_free(P([.9, .05, 0, 0], [.1, .8, 0, 0]), cls) == 0                 # as played is clearer
    assert v.pick_free(P([.5, .5, 0, 0], [.5, .5, 0, 0]), cls) == 0                  # a tie: as played
    assert v.pick_free(P([0, 0, .6, 0], [.9, 0, 0, 0]), cls) == 0                    # as played says a side word
    assert v.pick_free(P([.6, 0, 0, 0], [0, 0, 0, .9]), cls) == 0                    # mirrored says a side word
    assert v.pick_free(P([.1, .8, 0, 0], [.9, .05, 0, 0])[:1], cls) == 0             # only one orientation computed
    assert gv.Variants(dict(auto=False), {}).pick_free(P([.1, .8, 0, 0], [.9, .05, 0, 0]), cls) == 0


# ----------------------------------------------------------------------------- the measurement script, the audio of the words, the page
def test_a_recording_for_the_measurement_can_be_replayed_by_the_evaluation_script(tmp_path, monkeypatch):
    # why: sentence_eval.py replays the saved keypoints through the same code as the game; the file must carry everything it needs
    # sentence_eval imports live_demo (OpenCV, MediaPipe): the CI installs only requirements-gp2.txt
    for mod in ("cv2", "mediapipe", "httpx", "fastapi", "torch"):
        pytest.importorskip(mod)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import sentence_eval as se
    e = engine(tmp_path)
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    stub_model(e, list(s.word_ids))
    e.start_record(s.id)
    e.start_attempt()
    att, t = e._attempt, 0
    for _ in range(100):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    for f in stream([(14, False)] + [x for n in LENS for x in ((n, True), (14, False))]):
        f["t"] = t / 30.0
        t += 1
        e._advance_attempt(att, f["t"], f)
    e.finish_attempt()
    e._advance_attempt(att, (t + 60) / 30.0, frame(t + 60, False, False))
    live = e.last_result["sentence"]
    recs = se.load_recordings(tmp_path / "records")
    assert len(recs) == 1 and recs[0]["ids"] == list(s.word_ids) and recs[0]["wh"] == (1000, 1000) and recs[0]["level"] == pytest.approx(0.7, abs=0.35)
    monkeypatch.setattr(se, "free_top", lambda e_, raw: (list(s.word_ids)[min(2, len(raw["pose"]) // 25)], 0.9))
    res = se.judge(e, se.frames_of(recs[0]["d"]), recs[0]["ids"], recs[0]["level"], recs[0]["wh"])
    assert res["m"] == live["n_segments"] == 3 and res["count_ok"] and res["accepted"] == [True, True, True] and res["all_ok"] and res["passed"]
    assert (tmp_path / "records").exists() and not (tmp_path / "records" / "x").exists()


def test_the_wilson_interval_and_the_simulated_recording_helpers():
    # sentence_eval imports live_demo (OpenCV, MediaPipe): the CI installs only requirements-gp2.txt
    for mod in ("cv2", "mediapipe", "httpx", "fastapi", "torch"):
        pytest.importorskip(mod)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import sentence_eval as se
    p, lo, hi = se.wilson(50, 100)
    assert p == 0.5 and 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert se.wilson(0, 0)[0] != se.wilson(0, 0)[0]                     # nan: no data
    assert se.rate(9, 10).startswith("90.0% (9/10;") and se.rate(0, 0) == "-"
    d = dict(pose=np.tile(np.array([[0.5, 0.2, 0, .9], [0.4, 0.4, 0, .9], [0.6, 0.4, 0, .9], [0.35, 0.55, 0, .9], [0.65, 0.55, 0, .9], [0.4, 0.5, 0, .9], [0.6, 0.5, 0, .9]], np.float32), (4, 1, 1)),
             frame_wh=np.array([1920, 1080]))
    rest = se.rest_frames(d, 5, 0)
    assert len(rest) == 5 and rest[0]["pose"][5, 1] > 0.75 and not rest[0]["found"].any() and rest[1]["t"] == pytest.approx(1 / 30)


def test_every_word_has_a_recorded_voice_file_for_devices_without_an_arabic_voice():
    # why: "انطق" plays these files when the browser has no Arabic voice (scripts/make_word_audio.py); 151 PCM files, short, not empty
    import wave
    from pathlib import Path
    d = Path(__file__).resolve().parent.parent / "src" / "game" / "web" / "words_audio"
    assert sorted(f.stem for f in d.glob("*.wav")) == sorted(NAMES)
    for f in list(d.glob("*.wav"))[::15]:
        with wave.open(str(f)) as w:
            secs = w.getnframes() / w.getframerate()
        assert w.getnchannels() == 1 and 0.2 < secs < 4.0, (f.name, secs)
    assert sum(f.stat().st_size for f in d.glob("*.wav")) < 8e6


def test_the_audio_files_are_served_with_the_page():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from fastapi.testclient import TestClient
    from game import server

    class Stub:
        def start(self):
            pass

        def stop(self):
            pass
    with TestClient(server.create_app(Stub())) as c:
        r = c.get("/static/words_audio/0290.wav")
        assert r.status_code == 200 and r.content[:4] == b"RIFF"


def test_every_element_the_page_code_asks_for_exists_in_the_page():
    # why: a renamed or forgotten id breaks a screen silently (the code asks for an element that is not there)
    import re
    from pathlib import Path
    web = Path(__file__).resolve().parent.parent / "src" / "game" / "web"
    html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([\w-]+)"', html))
    used = set(re.findall(r'\$\("([\w-]+)"\)', js)) | set(re.findall(r"\$\('([\w-]+)'\)", js))
    assert not sorted(used - ids), sorted(used - ids)
    assert not re.findall(r'id="([\w-]+)"', html) == [] and len(re.findall(r'id="screen-free"', html)) == 1


def test_the_recordings_of_sentences_are_not_tracked_by_git():
    # why: they hold the keypoints of the players (no pictures), like game_attempts/
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    lines = {ln.strip() for ln in (root / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert "sentence_recordings/" in lines and "game_attempts/" in lines


# ----------------------------------------------------------------------------- word by word is the default, the setting, the record of every attempt, the prepared fix
def start_sentence_attempt(e, sid=None, mode="word_by_word"):
    e.select_world("sentences")
    if sid:
        while e.round.current_word.id != sid:
            e.round.index += 1
    e.start_attempt()
    return e._attempt


def countdown(e, att, t0=0):
    t = t0
    for _ in range(200):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
        t += 1
        if att["stage"] == "recording":
            break
    return t


def test_word_by_word_is_the_default_and_continuous_is_a_choice_that_is_remembered(tmp_path):
    # why: the continuous cutting did not work on the camera of the player (hands never go low): a window per word is the default, the old way stays as a setting
    from game import settings as gset
    assert CFG.sentences["mode"] == "word_by_word" and CFG.sentences["word_gap_seconds"] == 2.0
    e = engine(tmp_path, mode="word_by_word")
    e.cfg = CFG                                                          # the real config
    e.select_world("sentences")
    assert e._sentence_mode() == "word_by_word" and e._attempt_seconds() == 5.0
    e.settings = gset.SettingsStore(tmp_path / "settings.json")
    e.set_sentence_mode("continuous")
    assert e._sentence_mode() == "continuous" and e.worlds_payload()[-1]["mode"] == "continuous"
    assert gset.SettingsStore(tmp_path / "settings.json").sentence_mode == "continuous"        # remembered
    with pytest.raises(ValueError):
        e.set_sentence_mode("fast")
    assert e._attempt_seconds() == 15.0
    e.handle(dict(cmd="set_sentence_mode", mode="word_by_word"))
    assert e._sentence_mode() == "word_by_word" and e._attempt_seconds() == 5.0
    e.phase = "recording"
    assert e.handle(dict(cmd="set_sentence_mode", mode="continuous"))["type"] == "error" and e._sentence_mode() == "word_by_word"     # not during an attempt
    (tmp_path / "bad.json").write_text('{"sentence_mode": "x"}', encoding="utf-8")
    assert gset.SettingsStore(tmp_path / "bad.json").sentence_mode is None                       # a wrong value in the file is ignored


def test_between_two_words_the_page_gets_the_time_left_of_the_pause(tmp_path):
    e = engine(tmp_path, mode="word_by_word")
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 2)
    e.round = None
    e.select_world("sentences")
    e.round.index = e.sentence_world.words.index(s)

    def understood(raw, word):
        p = np.full(len(e.classes), 0.001)
        p[e.classes.index(word)] = 0.9
        return p / p.sum(), dict(orientation="asis")
    e._probs = understood
    e.start_attempt()
    att = e._attempt
    t = countdown(e, att)
    gaps, first = [], None
    for k in range(40 * 30):
        if e._attempt is None:
            break
        live = e._sentence_live()
        if live and live["gap"]:
            first = first or live
            gaps.append(live["gap_left"])
        e._advance_attempt(att, t / 30.0, frame(t, 20 < (k % 150) < 70, 20 < (k % 150) < 70))
        t += 1
    assert first and first["current"] == 2 and first["found"] == 1 and not first["can_finish"] and not first["recording"]
    assert max(gaps) == pytest.approx(2.0, abs=0.1) and min(gaps) < 0.2 and gaps == sorted(gaps, reverse=True)


def read_log(e):
    return e.log_path.read_text(encoding="utf-8") if e.log_path.exists() else ""


def test_a_cancelled_sentence_attempt_is_saved_with_its_reason_and_costs_nothing(tmp_path):
    from game import readiness
    e = engine(tmp_path, mode="word_by_word")
    att = start_sentence_attempt(e)
    for t in range(5):
        e._advance_attempt(att, t / 30.0, frame(t, False, False))
    e.ready = readiness.Readiness(False, "too_far", readiness.MESSAGES["too_far"])
    e._advance_attempt(att, 1.0, frame(30, False, False))
    e._advance_attempt(att, 2.0, frame(60, False, False))               # the position is lost for more than 0.7 s
    assert e.phase == "idle" and e._attempt is None and e.round.hearts == CFG.hearts and "قرّب شوي" in e.notice
    files = list((tmp_path / "attempts").glob("*_cancelled.npz"))
    assert len(files) == 1
    z = np.load(files[0])
    assert str(z["status"]) == "cancelled" and "قرّب شوي" in str(z["reason"]) and json.loads(str(z["expected"])) == list(e.round.current_word.word_ids) and "pose" in z.files
    assert "UGREEN Camera" in str(z["camera"]) and str(z["mode"]) == "play"
    log = read_log(e)
    assert "CANCELLED" in log and "قرّب شوي" in log and "UGREEN Camera 1280x720" in log and e.round.current_word.id in log and files[0].name in log


def test_leaving_during_a_sentence_attempt_is_saved_too(tmp_path):
    e = engine(tmp_path, mode="word_by_word")
    att = start_sentence_attempt(e)
    countdown(e, att)
    e.abandon()
    files = list((tmp_path / "attempts").glob("*_abandoned.npz"))
    assert len(files) == 1 and "ABANDONED" in read_log(e) and e.round is None and e._attempt is None


def test_an_error_while_judging_is_saved_logged_with_the_traceback_and_shown_without_losing_a_heart(tmp_path):
    from game import profiles as prof
    store = prof.ProfileStore(tmp_path / "profiles.json")
    p = store.create(dict(name="سجود", age_group="18-30", reason="learn", sign_level="beginner", dominant_hand="right"))
    e = engine(tmp_path, mode="continuous", profiles=store)
    e.profile = store.active()
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)

    def boom(raw, word):
        raise ValueError("the model exploded")
    e._probs = boom
    att = start_sentence_attempt(e, s.id)
    t = countdown(e, att)
    for f in stream([(14, False)] + [x for n in LENS for x in ((n, True), (14, False))]):
        f["t"] = t / 30.0
        t += 1
        e._advance_attempt(att, f["t"], f)
    e.finish_attempt()
    e._advance_attempt(att, (t + 60) / 30.0, frame(t + 60, False, False))
    r = e.last_result
    assert e.phase == "result" and e._attempt is None and r["invalid"] and "ValueError: the model exploded" in r["error"] and "ما انخسر قلب" in r["message"]
    assert e.round.hearts == CFG.hearts and e.round.points == 0 and e.round.attempts == 0 and r["saved_as"].endswith("_error.npz")
    z = np.load(tmp_path / "attempts" / r["saved_as"])
    assert "the model exploded" in str(z["reason"]) and "Traceback" in str(z["traceback"]) and "pose" in z.files and str(z["status"]) == "error"
    log = read_log(e)
    assert "ERROR" in log and "ValueError: the model exploded" in log and "Traceback" in log and "in boom" in log
    rows = store.read_history(p["id"])
    assert len(rows) == 1 and rows[0]["status"] == "error" and rows[0]["valid"] is False and "exploded" in rows[0]["reason"] and rows[0]["kind"] == "sentence"
    st = stats.compute(rows, e.worlds, {}, 0, sentences=e.sentence_world)
    assert st["summary"]["attempts"] == 0                              # an attempt without a judgement counts nowhere
    text = stats.csv_text(dict(id=p["id"], age_group="x", reason="x", sign_level="x", dominant_hand="x"), rows, e.worlds, sentences=e.sentence_world)
    head, line = text.lstrip("﻿").splitlines()[:2]
    assert head.split(",")[-2:] == ["status", "reason"] and "error" in line


def test_a_normal_sentence_attempt_leaves_a_line_in_the_log(tmp_path):
    e = engine(tmp_path, mode="continuous")
    s = next(x for x in e.sentence_world.words if len(x.word_ids) == 3)
    stub_model(e, list(s.word_ids))
    play(e, s.id)
    log = read_log(e)
    assert " OK " in log and s.id in log and "words 3/3" in log and "signs_found=3" in log and "UGREEN Camera 1280x720" in log and "mode=continuous" in log


def test_a_sentence_recording_that_is_invalid_or_cancelled_in_the_recording_mode_goes_to_the_recordings_folder(tmp_path):
    from game import readiness
    e = engine(tmp_path, mode="word_by_word")
    e.select_world("sentences")
    e.start_record(e.sentence_world.words[0].id)
    e.start_attempt()
    att = e._attempt
    e._advance_attempt(att, 0.0, frame(0, False, False))
    e.ready = readiness.Readiness(False, "too_far", readiness.MESSAGES["too_far"])
    e._advance_attempt(att, 0.1, frame(3, False, False))
    e._advance_attempt(att, 1.0, frame(30, False, False))
    assert list((tmp_path / "records").glob("*_cancelled.npz")) and not (tmp_path / "attempts").exists()


def hanging_hands(plan, fps=22.5):
    """Frames of a player whose RELAXED hands hang only 0.62 shoulder widths below the shoulder line (the old fixed level of 0.7 sees them as raised) and move a little."""
    out = []
    for n, kind in plan:
        for _ in range(n):
            i = len(out)
            P = np.zeros((7, 4), np.float32)
            P[:, 3] = 0.95
            P[1], P[2] = (0.4, 0.3, 0, 0.95), (0.6, 0.3, 0, 0.95)
            wy = 0.35 if kind == "sign" else 0.3 + 0.62 * 0.2
            wx = 0.02 * (i % 2) if kind == "sign" else 0.004 * (i % 2)
            P[5], P[6] = (0.4, wy, 0, 0.95), (0.6 + wx, wy, 0, 0.95)
            out.append(dict(pose=P, hands=np.zeros((2, 21, 3), np.float32), score=np.zeros(2, np.float32), found=np.zeros(2, bool), label=np.full(2, -1), pose_found=True,
                            t=i / fps, sh_ok=True, hand_out=False))
    return out


def run_hanging(e, s):
    def understood(raw, word):
        p = np.full(len(e.classes), 0.001)
        p[e.classes.index(word)] = 0.9
        return p / p.sum(), dict(orientation="asis")
    e._probs = understood
    att = start_sentence_attempt(e, s.id)
    t = 0
    for f in hanging_hands([(80, "rest")]):                            # the countdown: 3.5 s with the hands relaxed
        e._advance_attempt(att, f["t"], f)
        t += 1
        if att["stage"] == "recording":
            break
    t0 = t
    plan = [(20, "rest")] + [x for _ in range(3) for x in ((40, "sign"), (30, "rest"))]
    for f in hanging_hands(plan):
        f = dict(f, t=(t0 + int(round(f["t"] * 22.5))) / 22.5)
        e._advance_attempt(att, f["t"], f)
        t += 1
    e.finish_attempt()
    e._advance_attempt(att, (t0 + len(plan) * 3 + 40) / 22.5, frame(0, False, False) | dict(t=(t0 + len(plan) * 3 + 40) / 22.5))
    return att


def test_the_prepared_fix_separates_words_for_hands_that_never_go_below_the_old_level_but_is_off_by_default(tmp_path):
    # why: the player's relaxed hands hang at ~0.65 shoulder widths: with the fixed level 0.7 they are "raised", the signs are never ended and the words are joined;
    # the fix takes the level from the player's own relaxed hands (and the times in seconds of the real frame rate)
    s = next(x for x in engine(tmp_path / "x").sentence_world.words if len(x.word_ids) == 3)
    base_e = engine(tmp_path / "a", mode="continuous")
    att = run_hanging(base_e, s)
    assert att["params"] is None and att["level"] == pytest.approx(0.7)                  # off: the old behaviour, the calibration is refused (0.62 - 0.4 < 0.4) and 0.7 is used
    assert base_e.last_result["diagnostics"]["signs_found"] < 3 and base_e.last_result["diagnostics"]["segmentation"] == "standard"
    fixed = engine(tmp_path / "b", mode="continuous", fix={})
    att = run_hanging(fixed, s)
    p = att["params"]
    assert att["level"] == pytest.approx(0.7 * 0.62, abs=0.03) and p.end_frames == 7 and p.still_frames == 21 and p.max_frames == 180 and p.move_thr == 0.015 and p.min_frames == 7
    d = fixed.last_result["diagnostics"]
    assert d["signs_found"] == 3 and d["segmentation"] == "personal" and [w["found"] for w in fixed.last_result["sentence"]["words"]] == [True, True, True]


def test_the_fix_is_only_for_the_continuous_mode(tmp_path):
    e = engine(tmp_path, mode="word_by_word", fix={})
    att = start_sentence_attempt(e)
    countdown(e, att)
    assert att["params"] is None                                       # word by word keeps the cutting of a word


def test_personal_level_and_times_in_seconds():
    import sign_logic as sl
    assert sl.personal_raise_level([[1.0, 1.2]] * 30) == pytest.approx(0.7)                     # a dataset-like relaxed hand gives the old level
    assert sl.personal_raise_level([[0.69, 0.9]] * 30) == pytest.approx(0.483, abs=0.001)
    assert sl.personal_raise_level([[0.1, 0.2]] * 30) == 0.3 and sl.personal_raise_level([[3.0, 3.0]] * 30) == 0.9      # kept between the limits
    assert sl.personal_raise_level([[0.69, 0.9]] * 5) == 0.7 and sl.personal_raise_level([[np.nan, np.nan]] * 30) == 0.7      # too little to decide: the default
    a, b = sl.params_in_seconds(30.0), sl.params_in_seconds(22.5)
    assert (a.end_frames, a.still_frames, a.max_frames, a.pre_roll, a.start_frames) == (9, 27, 240, 5, 3) and (b.end_frames, b.still_frames, b.max_frames) == (7, 21, 180)
    assert sl.params_in_seconds(22.5).move_thr == 0.015 and sl.params_in_seconds(1.0).max_frames >= 30


def test_the_auto_speak_setting_goes_through_the_state_and_the_command(tmp_path):
    # why: the page reads state["auto_speak"]; the command stores it in the settings of the player (off by default, only true / false)
    from game import settings as gset
    e = engine(tmp_path)
    e.settings = gset.SettingsStore(tmp_path / "settings.json")
    assert e._auto_speak() is False
    assert e.handle(dict(cmd="set_auto_speak", on=True)) is None and e._auto_speak() is True and gset.SettingsStore(tmp_path / "settings.json").auto_speak is True
    assert e.handle(dict(cmd="set_auto_speak", on="yes"))["type"] == "error" and e._auto_speak() is True
    e.handle(dict(cmd="set_auto_speak", on=False))
    assert e._auto_speak() is False
    e.settings = None                                                    # no settings file (tests, single run): kept in the engine only
    e.handle(dict(cmd="set_auto_speak", on=True))
    assert e._auto_speak() is True


# ----------------------------------------------------------------------------- cutting the idle parts off a sign, the free translation is recorded, its threshold is 40%
def frame_y(t, wy, move=True):
    f = frame(t, True, move)
    f["pose"][5, 1] = f["pose"][6, 1] = wy                          # the wrists: drop = (wy - 0.3) / 0.2 shoulder widths below the shoulder line
    return f


def test_core_by_height_cuts_the_hands_rising_and_the_wait_with_the_hands_up():
    from sign_logic import core_by_height
    h = [0.55] * 6 + [0.25] * 30 + [0.6] * 8                         # the hands rise (0.55), sign (0.25), come down slowly (0.6)
    assert core_by_height(h) == (6, 36)
    assert core_by_height([0.25] * 30) is None                        # nothing to cut: the sign is kept as it is
    assert core_by_height([0.25] * 10) is None                        # too short to cut (twice min_frames)
    assert core_by_height([float("nan")] * 30) is None               # no hand heights: kept
    h2 = [0.25] * 3 + [0.9] * 20 + [0.25] * 3                         # a sign with a long low middle would be cut below min_frames in a bad way: the kept part must stay >= 8 frames
    a = core_by_height(h2, offset=0.15, min_frames=8)
    assert a is None or a[1] - a[0] >= 8
    assert core_by_height(h, offset=0.5) is None                      # a wide offset keeps everything


def test_a_sign_of_a_word_window_or_the_free_translation_loses_its_idle_parts_and_the_setting_switches_it_off(tmp_path):
    import dataclasses
    e = engine(tmp_path)
    seg = [frame_y(i, 0.40) for i in range(6)] + [frame_y(6 + i, 0.35) for i in range(30)] + [frame_y(36 + i, 0.42) for i in range(8)]
    cut = e._trim_sign(seg)
    assert len(cut) == 30 and cut[0] is seg[6] and cut[-1] is seg[35]
    assert CFG.sentences["trim"]["enabled"] is True
    e.cfg = dataclasses.replace(e.cfg, sentences=dict(e.cfg.sentences, trim=dict(e.cfg.sentences["trim"], enabled=False)))
    assert e._trim_sign(seg) is seg                                   # switched off: the sign as it is
    assert len(engine(tmp_path)._trim_sign(seg[:6])) == 6             # too short: untouched


def test_a_word_window_of_a_sentence_is_judged_on_the_trimmed_sign(tmp_path):
    import dataclasses
    segs = {}
    for enabled in (True, False):
        e = engine(tmp_path, mode="word_by_word")
        e.cfg = dataclasses.replace(e.cfg, sentences=dict(e.cfg.sentences, trim=dict(e.cfg.sentences["trim"], enabled=enabled)))
        s = next(x for x in e.sentence_world.words if len(x.word_ids) == 2)
        lengths = []

        def understood(raw, word, lengths=lengths):
            lengths.append(len(raw["pose"]))
            p = np.full(len(e.classes), 0.001)
            p[e.classes.index(word)] = 0.9
            return p / p.sum(), dict(orientation="asis")
        e._probs = understood
        e.select_world("sentences")
        e.round.index = e.sentence_world.words.index(s)
        e.start_attempt()
        att, t = e._attempt, 0
        for _ in range(100):
            e._advance_attempt(att, t / 30.0, frame(t, False, False))
            t += 1
            if att["stage"] == "recording":
                break
        for k in range(60 * 30):
            if e._attempt is None:
                break
            m = k % 150
            if 20 <= m < 26 or 64 <= m < 70:
                f = frame_y(t, 0.40)                                  # hands rising / coming down: raised, but not signing
            elif 26 <= m < 64:
                f = frame_y(t, 0.35)
            else:
                f = frame(t, False, False)
            e._advance_attempt(att, t / 30.0, f)
            t += 1
        assert e.phase == "result" and len(lengths) == 2
        segs[enabled] = lengths
        z = np.load(tmp_path / "attempts" / e.last_result["saved_as"])                  # the file keeps both: the trimmed signs and the whole ones (the measurement replays both)
        assert z["signs"].shape == (2, 2) and z["signs_untrimmed"].shape == (2, 2)
        assert all(u[0] <= t[0] and t[1] <= u[1] for t, u in zip(z["signs"], z["signs_untrimmed"]))
        assert (enabled is False) == bool((z["signs"] == z["signs_untrimmed"]).all())
    assert all(a < b for a, b in zip(segs[True], segs[False])) and all(26 <= a <= 40 for a in segs[True])


def test_the_free_translation_threshold_is_40_percent_and_the_page_says_so():
    assert CFG.sentences["free_min_conf"] == 0.4
    html = (Path(__file__).resolve().parents[1] / "src" / "game" / "web" / "index.html").read_text(encoding="utf-8")
    assert "يتأكد 40%" in html and "يتأكد 50%" not in html


def test_a_free_translation_session_is_saved_with_every_sign_and_what_was_written(tmp_path, monkeypatch):
    e = free_engine(tmp_path)
    from game import server
    e.free_text = sent.FreeText(e.cfg.sentences["free_min_conf"])      # 0.4 from the config
    answers = iter([("0290", 0.8), ("0195", 0.3, 0.01), ("0294", 0.9)])      # (word, probability, the rest): the middle sign normalises to 17%
    monkeypatch.setattr(server.variants, "probs_of", lambda model, samples: np.stack([onehot(e, *next(answers))] * len(samples)))
    e.free_start()
    feed = run_free(e, None)
    feed(3 * 30 + 5, False)
    for _ in range(3):
        for k in range(30):                                          # a raised sign with the hands (the preprocessing needs hands)
            f = frame_y(1000 + k, 0.35)
            f["hands"] = (np.array([[0.4], [0.6]])[:, :, None] + np.random.default_rng(k).normal(0, 0.01, (2, 21, 3))).astype(np.float32)
            f["found"], f["score"], f["label"] = np.ones(2, bool), np.full(2, 0.9, np.float32), np.array([0, 1])
            e._advance_free(100.0 + k / 30.0 + _ * 3, f)
        feed(14, False)
    e.handle(dict(cmd="free_stop"))
    files = sorted((tmp_path / "attempts" / "free_translation").glob("*_free_ok.npz"))
    assert len(files) == 1 and e.free is None
    z = np.load(files[0])
    assert str(z["mode"]) == "free" and "pose" in z.files and z["pose"].ndim == 3 and "frames" not in z.files and "image" not in z.files    # keypoints only, no pictures
    res = json.loads(str(z["sign_results"]))
    assert [r["outcome"] for r in res] == ["added", "unsure", "added"]                      # 0.8 and 0.9 are >= 0.4; 0.3 is not
    assert res[0]["top3"][0]["id"] == "0290" and res[1]["top3"][0]["prob"] < 0.4
    assert json.loads(str(z["text_ids"])) == ["0290", "0294"] and float(z["min_conf"]) == pytest.approx(0.4)
    assert z["signs"].shape == (3, 2) and z["signs_untrimmed"].shape == (3, 2) and (z["signs"][:, 1] <= len(z["pose"])).all()
    assert "FREE-OK" in read_log(e) and files[0].name in read_log(e)


def test_a_free_translation_that_is_left_is_saved_as_abandoned_and_one_without_frames_saves_nothing(tmp_path):
    e = free_engine(tmp_path)
    e.free_start()
    e.free_stop()                                                      # stopped during the countdown: nothing was recorded
    assert not (tmp_path / "attempts" / "free_translation").exists()
    e.free_start()
    run_free(e, None)(3 * 30 + 20, False)
    e.clients = 1
    e.client_disconnected()                                            # the page was closed
    assert e.free is None
    files = list((tmp_path / "attempts" / "free_translation").glob("*_free_abandoned.npz"))
    assert len(files) == 1 and "FREE-ABANDONED" in read_log(e)


def test_a_session_that_cannot_be_saved_does_not_break_the_game_and_leaves_a_line_in_the_log(tmp_path):
    e = free_engine(tmp_path)
    e.attempts_dir = tmp_path / "a_file"
    (tmp_path / "a_file").write_text("not a folder")                  # mkdir fails
    e.free_start()
    run_free(e, None)(3 * 30 + 20, False)
    e.free_stop()
    assert e.free is None and "FREE-ERROR" in read_log(e)


def test_the_evaluation_reads_the_saved_free_sessions_and_scores_them_only_with_a_reference(tmp_path):
    import sys
    pytest.importorskip("cv2")                                           # sentence_eval imports live_demo (OpenCV, MediaPipe): not in the CI
    pytest.importorskip("mediapipe")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import sentence_eval as se
    d = tmp_path / "free_translation"
    d.mkdir()
    res = [dict(span=[0, 20], whole=[0, 25], outcome="added", orientation="asis", top3=[dict(id="0290", prob=0.9)]),
           dict(span=[30, 40], whole=[28, 42], outcome="unsure", orientation="mirror", top3=[dict(id="0195", prob=0.2)]),
           dict(span=[50, 80], whole=[50, 80], outcome="added", orientation="asis", top3=[dict(id="0294", prob=0.8)])]
    np.savez_compressed(d / "20261231_100000_free_ok.npz", timestamps=np.arange(100) / 30.0, sign_results=np.array(json.dumps(res)), text_ids=np.array(json.dumps(["0290", "0195", "0294"])))
    rows = se.free_sessions(d, {})
    assert len(rows) == 1 and rows[0]["signs"] == 3 and rows[0]["added"] == 2 and rows[0]["unsure"] == 1 and rows[0]["auto"] == ["0290", "0294"] and rows[0]["mirror"] == 1
    text = "\n".join(se.free_report(rows))
    assert "cannot be computed yet" in text and "3 signs found" in text
    rows = se.free_sessions(d, {"20261231_100000": ["0290", "0195", "0294"]})
    text = "\n".join(se.free_report(rows))
    assert "cannot be computed" not in text and "0/1" in text                                                              # the game on its own wrote 2 of 3 words: not exact
    assert "33.3%" in text                                                                                                   # WER: one deletion of three words
