"""The optional arrangement of the sentence by a local language model (ordering.py): the check of the answer, the client with a FAKE Ollama,
the engine (never asks while the player records, never changes the evaluation). No network: conftest.py blocks it."""
import os
import threading
import time

import pytest

from game import ordering as od
from game import settings as gset

A, V, B = "أب", "يفتح", "باب"


class FakeOllama:
    """Replaces the http function of the Orderer: records every request, answers like /api/generate and /api/tags."""
    def __init__(self, answer="يفتح الأب الباب", models=("qwen3:1.7b",), delay=0.0, fail=None):
        self.answer, self.models, self.delay, self.fail, self.calls = answer, list(models), delay, fail, []
        self.lock = threading.Lock()

    def __call__(self, method, url, payload, timeout):
        with self.lock:
            self.calls.append((method, url, payload, timeout))
        if self.fail:
            raise self.fail
        if url.endswith("/api/tags"):
            return dict(models=[dict(name=m, model=m) for m in self.models])
        time.sleep(self.delay)
        return dict(response=self.answer(payload) if callable(self.answer) else self.answer, done=True)

    def generates(self):
        return [c for c in self.calls if c[1].endswith("/api/generate")]


def wait_for(cond, seconds=3.0):
    t = time.monotonic()
    while time.monotonic() - t < seconds:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ----------------------------------------------------------------------------- the check of the answer
@pytest.mark.parametrize("words,answer", [
    ([A, V, B], "يفتح الأب الباب"),                                        # the four sentences of the first try with the model
    (["رضيع", "ينام"], "ينام الرضيع"),
    (["صديق", "يقفل", "شباك"], "يقفل الصديق الشباك"),
    (["رجل", "يدخل", "غرفة"], "يدخل الرجل الغرفة"),
    (["أم", "يدخل", "غرفة"], "تدخل الأم الغرفة"),                           # the verb turned feminine ي -> ت
    (["رجل", "يدخل", "بيت"], "يدخل الرجل إلى البيت"),                        # a word of the small list
    (["رجل", "يدخل", "بيت"], "يدخل الرجل في البيت."),                        # a full stop at the end is dropped
    (["رجل", "يذهب", "بيت"], "يذهب الرجل للبيت"),                           # ل + ال joined
    (["رجل", "يسكن", "بيت"], "يسكن الرجل بالبيت"),   # ب joined
    (["أب", "يبني", "بيت"], "يبني الأب بيتاً"),                             # the tanween
    (["جار", "كريم"], "الجار كريم"),
    (["أم", "يشرب"], "تشرب الأم"),                                         # a woman: ت; the object after the subject
    (["جدة", "يحب", "طفل"], "تحب الجدة الطفل"),
    (["أب", "يساعد", "ابن"], "يساعد الأب الابن"),
    (["طفل", "ينام", "سرير"], "ينام الطفل على السرير"),
    (["ابن الأخت", "يأكل"], "يأكل ابن الأخت"),                              # "ابن الأخت" is a man although it contains a woman
    (["السلام عليكم", "جار"], "السلام عليكم الجار"),                        # a sign of two words
    ([A, V, B], "<think>أفكر</think>يفتح الأب الباب"),                      # a thinking block is dropped, not trusted
    ([A, V, B], "يَفْتَحُ الأَبُ البَابَ"),   # the vowel marks do not matter
])
def test_a_correct_arrangement_passes_the_check(words, answer):
    text, why = od.validate(words, answer)
    assert text is not None and why == ""


@pytest.mark.parametrize("words,answer,reason", [
    (["أم", "يشرب"], "يشرب الأم", "gender"),                                  # the errors of the first evaluation
    (["جدة", "يحب", "طفل"], "يحب الجدة الطفل", "gender"),
    (["طفل", "ينام", "سرير"], "تنام الطفل على السرير", "gender"),             # a man / a child with a feminine verb
    (["رجل", "يشرب"], "تشرب الرجل", "gender"),
    (["أب", "يساعد", "ابن"], "يساعد الابن الأب", "order"),                    # the object before the subject
    (["جار", "كريم"], "كريم الجار", "order"),
    ([A, V, B], "يفتح الباب الأب", "order"),
    ([A, V, B], "يفتح الأب الباب الكبير", "new words"),                      # an added adjective
    ([A, V, B], "يفتح الأب الباب والنافذة", "new words"),                    # an added noun
    ([A, V, B], "يفتح الأب", "is not in the sentence"),                    # a sign is missing
    ([A, V, B], "يفتح أخي الباب", "is not in the sentence"),               # a sign was replaced
    ([A, V, B], "يفتح الأب الباب\nيفتح الأب الباب", "more than one line"),
    ([A, V, B], "Father opens the door", "Arabic"),
    ([A, V, B], "يفتح الأب الباب 2", "Arabic"),
    ([A, V, B], "", "empty"),
    ([A, V, B], None, "empty"),
    (["السلام عليكم", "جار"], "السلام عليكم يا جار", "new words"),
    (["أب", "يأكل"], "يأكل أبي", "is not in the sentence"),                # a pronoun is not a form of the sign
])
def test_an_invented_or_broken_answer_fails_the_check(words, answer, reason):
    text, why = od.validate(words, answer)
    assert text is None and reason in why


# ----------------------------------------------------------------------------- the client
def test_the_request_has_the_prompt_think_false_temperature_0_keep_alive_and_a_time_limit():
    f = FakeOllama()
    o = od.Orderer(http=f, timeout=8.0, keep_alive="30m")
    r = o.order([A, V, B])
    assert r.status == "ok" and r.text == "يفتح الأب الباب" and r.reason == ""
    (m, url, p, timeout), = f.generates()
    assert m == "POST" and url == "http://localhost:11434/api/generate" and timeout == 8.0
    assert p["model"] == "qwen3:1.7b" and p["think"] is False and p["stream"] is False and p["keep_alive"] == "30m" and p["options"]["temperature"] == 0
    assert p["prompt"].startswith("حوّل كلمات لغة الإشارة إلى جملة عربية فصحى صحيحة") and p["prompt"].endswith("الكلمات: أب + يفتح + باب ->")
    assert "ولد + يأكل -> يأكل الولد" in p["prompt"] and "أم + تدخل + غرفة -> تدخل الأم الغرفة" in p["prompt"]


def test_an_answer_that_repeats_the_question_is_checked_after_the_last_arrow():
    # why: qwen3:1.7b often answers "أب + يأكل -> يأكل الأب"; the sentence after the arrow is what is checked (the check itself is not relaxed)
    r = od.Orderer(http=FakeOllama(answer="أب + يأكل -> يأكل الأب")).order(["أب", "يأكل"])
    assert r.status == "ok" and r.text == "يأكل الأب"
    assert od.Orderer(http=FakeOllama(answer="أب + يأكل -> يأكل الأب الكبير")).order(["أب", "يأكل"]).status == "fallback"


@pytest.mark.parametrize("answer,why", [("يفتح الأب الباب الكبير", "new words"), ("", "empty"), ("شيء غريب\nسطر ثاني", "more than one line")])
def test_a_failed_check_gives_back_the_signs_without_an_error(answer, why):
    r = od.Orderer(http=FakeOllama(answer=answer)).order([A, V, B])
    assert r.status == "fallback" and r.text == "" and r.words == [A, V, B] and why in r.reason


@pytest.mark.parametrize("exc", [TimeoutError("slow"), ConnectionRefusedError("Ollama is not running"), OSError("x"), ValueError("bad json")])
def test_ollama_not_running_or_too_slow_gives_back_the_signs_and_never_raises(exc):
    r = od.Orderer(http=FakeOllama(fail=exc)).order([A, V, B])
    assert r.status == "fallback" and r.reason.startswith("no answer") and r.text == ""


def test_one_sign_needs_no_model_and_nothing_to_arrange_gives_nothing():
    f = FakeOllama()
    o = od.Orderer(http=f)
    assert o.order(["جار"]).status == "single" and o.order(["جار"]).text == "جار" and o.order([]).status == "fallback" and not f.calls


def test_available_means_ollama_answers_and_has_the_model():
    assert od.Orderer(http=FakeOllama()).check_available() is True
    assert od.Orderer(http=FakeOllama(models=("llama3:8b",))).check_available() is False             # running, but without the model
    assert od.Orderer(http=FakeOllama(fail=ConnectionRefusedError())).check_available() is False     # not running
    o = od.Orderer()                                                                                     # the real client: the tests cannot reach a network
    assert o.check_available() is False and o.order([A, V, B]).status == "fallback"


def test_the_request_runs_in_the_background_and_is_asked_once():
    f = FakeOllama(delay=0.15)
    o = od.Orderer(http=f)
    t0 = time.monotonic()
    o.request([A, V, B]); o.request([A, V, B])
    assert time.monotonic() - t0 < 0.1 and o.peek([A, V, B]) is None and o.pending([A, V, B])      # the caller is not blocked
    assert wait_for(lambda: o.peek([A, V, B]) is not None)
    assert o.peek([A, V, B]).text == "يفتح الأب الباب" and len(f.generates()) == 1
    o.request([A, V, B])
    assert len(f.generates()) == 1                                                                       # the answer is remembered


def test_an_answer_ollama_was_not_there_is_asked_again_after_a_while():
    f = FakeOllama(fail=ConnectionRefusedError())
    o = od.Orderer(http=f, retry_after=0.05)
    o.request([A, V, B])
    assert wait_for(lambda: o.peek([A, V, B]) is not None) and o.peek([A, V, B]).status == "fallback"
    f.fail = None
    time.sleep(0.08)
    assert o.peek([A, V, B]) is None                                                                     # too old: not trusted
    o.request([A, V, B])
    assert wait_for(lambda: o.peek([A, V, B]) is not None and o.peek([A, V, B]).status == "ok")


def test_the_warmup_loads_the_model_in_the_background_only_when_it_is_there():
    f = FakeOllama()
    o = od.Orderer(http=f)
    o.warmup()
    assert wait_for(lambda: o.warmed) and f.generates()[0][2]["keep_alive"] == "30m"
    g = FakeOllama(fail=ConnectionRefusedError())
    p = od.Orderer(http=g)
    p.warmup()
    time.sleep(0.1)
    assert not p.warmed and not g.generates()


@pytest.mark.skipif(os.environ.get("OLLAMA_LIVE") != "1", reason="set OLLAMA_LIVE=1 on a computer with Ollama and qwen3:1.7b (never in the CI)")
def test_live_ollama(monkeypatch):
    # the real model, by hand: OLLAMA_LIVE=1 pytest tests/test_game_ordering.py -k live (the conftest network block is lifted for this one test)
    import urllib.request
    monkeypatch.setattr(od, "_urlopen", urllib.request.urlopen)
    o = od.Orderer()
    if not o.check_available():
        pytest.skip("Ollama or the model is not there")
    assert o.order([A, V, B]).status in ("ok", "fallback")


# ----------------------------------------------------------------------------- the setting and the engine
def test_the_ai_order_setting_is_off_by_default_and_saved(tmp_path):
    f = tmp_path / "s.json"
    s = gset.SettingsStore(f)
    assert s.ai_order is False
    s.set_ai_order(True)
    assert gset.SettingsStore(f).ai_order is True
    with pytest.raises(ValueError):
        s.set_ai_order("yes")


def _engine(tmp_path, fake, enabled=True):
    from test_game_sentences import engine
    e = engine(tmp_path)
    e.settings = gset.SettingsStore(tmp_path / "settings.json")
    e.orderer = od.Orderer(http=fake)
    if enabled:
        e.set_ai_order(True)
    return e


def test_the_free_translation_arranges_the_sentence_only_when_it_is_stopped(tmp_path):
    fake = FakeOllama(answer=lambda p: "يفتح الأب الباب")
    e = _engine(tmp_path, fake)
    fake.calls.clear()
    e.free_text.words = [dict(id=i, prob=0.9, alts=[(i, 0.9)], manual=False) for i in ("0195", "0169", "0302")]
    e.free = dict(stage="running", time_left=0.0)                                                   # the free translation listens: nothing is asked
    d = e._free_dict()
    assert d["active"] and d["ordered"]["status"] == "pending" and not fake.generates()
    e.free = None                                                                    # stopped: it is asked, in the background
    d = e._free_dict()
    assert d["ordered"]["status"] == "pending" and d["ordered"]["signs"] == "أب + يفتح + باب"
    assert wait_for(lambda: e._free_dict()["ordered"]["status"] == "ok")
    o = e._free_dict()["ordered"]
    assert o["text"] == "يفتح الأب الباب" and len(fake.generates()) == 1
    e.free_text.undo()                                                               # another list of words = another question
    assert e._free_dict()["ordered"]["signs"] == "أب + يفتح"


def test_with_the_setting_off_or_ollama_missing_the_page_gets_no_error_and_no_request(tmp_path):
    fake = FakeOllama()
    e = _engine(tmp_path, fake, enabled=False)
    e.free_text.words = [dict(id=i, prob=0.9, alts=[(i, 0.9)], manual=False) for i in ("0195", "0169")]
    assert e._free_dict()["ordered"] is None and not fake.generates()                # off: not asked
    e.set_ai_order(True)
    e.orderer.available = False                                                      # Ollama missing
    fake.calls.clear()
    assert e._free_dict()["ordered"]["status"] == "unavailable" and not fake.generates()
    assert e._ai_state()["available"] is False and e._ai_state()["enabled"] is True


def test_the_arranged_sentence_of_a_sentence_attempt_comes_from_the_file_and_never_asks_the_model(tmp_path):
    # why: the 15 sentences are known: instant, always right, even with the AI setting off; and the evaluation of the signs is not touched
    fake = FakeOllama(answer="شيء آخر")
    e = _engine(tmp_path, fake, enabled=False)
    e.fixed_sentences = {"s06": "يحب الرجل الأسرة"}
    fake.calls.clear()
    item = next(x for x in e.sentence_world.words if x.id == "s06")
    detail = dict(n=3, n_ok=3)
    rd = dict(success=True, stars=3, points=120, sentence=detail, target=dict(id="s06", ar=item.ar, en=item.en))
    e.last_result = rd
    for phase in ("countdown", "recording", "evaluating", "idle"):                    # while the player works: nothing
        e.phase = phase
        assert e._sentence_ordered() is None
    e.phase = "result"
    v = e._sentence_ordered()
    assert v == dict(id="s06", status="ok", signs="رجل + يحب + أسرة", text="يحب الرجل الأسرة", source="file")
    e.set_ai_order(True)
    time.sleep(0.05)
    assert e._sentence_ordered() == v and not [c for c in fake.generates() if "الكلمات:" in c[2]["prompt"]]      # the model is never asked for a sentence of the world (the warm-up is not a question)
    assert e.last_result is rd and rd["success"] and rd["stars"] == 3 and rd["points"] == 120 and rd["sentence"] is detail      # the evaluation is untouched
    e.fixed_sentences = {}
    assert e._sentence_ordered() is None                                              # a sentence that is not in the file: the signs only
    e.fixed_sentences = {"s06": "x"}
    e.last_result = dict(rd, invalid=True)
    assert e._sentence_ordered() is None                                              # an error result has nothing to arrange


def test_the_command_switches_the_feature_and_the_state_tells_the_page(tmp_path):
    fake = FakeOllama()
    e = _engine(tmp_path, fake, enabled=False)
    assert e._ai_state()["enabled"] is False
    assert e.handle(dict(cmd="set_ai_order", on=True)) is None and e._ai_state()["enabled"] is True and gset.SettingsStore(tmp_path / "settings.json").ai_order is True
    assert e.handle(dict(cmd="set_ai_order", on="yes"))["type"] == "error"
    e.handle(dict(cmd="set_ai_order", on=False))
    assert e._ai_state()["enabled"] is False
    assert wait_for(lambda: any(c[1].endswith("/api/generate") or c[1].endswith("/api/tags") for c in fake.calls))      # switching on loaded the model / checked Ollama


# ----------------------------------------------------------------------------- the prompt examples, the fixed sentences
def _examples():
    import re
    return [tuple(w.strip() for w in m.group(1).split("+")) for m in re.finditer(r"مثال: (.+?) ->", od.PROMPT)]


def test_the_prompt_has_the_examples_for_the_errors_and_none_of_them_is_an_evaluation_sentence():
    # why: the 35 sentences of scripts/qwen_eval.py must stay unseen by the model, or the measurement would not be fair
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import json
    import qwen_eval as qe
    names = {k: v[0] for k, v in json.loads((Path(qe.ROOT) / "models" / "class_names.json").read_text(encoding="utf-8")).items()} if (Path(qe.ROOT) / "models" / "class_names.json").exists() else None
    ex = _examples()
    assert len(ex) == 8
    cfg = json.loads((Path(qe.ROOT) / "src" / "game" / "game_config.json").read_text(encoding="utf-8"))
    if names is None:                                                           # (the class names are not in a clean checkout: compare by the Arabic text of the evaluation sets in the script)
        pytest.skip("models/class_names.json is not there")
    from game import sentences as sent
    ar = lambda i: od.norm(sent.clean(names[i]))
    evaluation = [tuple(ar(i) for i in s["words"]) for s in cfg["sentences"]["list"]] + [tuple(ar(i) for i in ids) for ids, _ in qe.COMBOS]
    for e in ex:
        assert tuple(od.norm(w) for w in e) not in evaluation, e
    # and every example is itself a sentence that passes the check of the program (the model is shown only what the program accepts)
    answers = dict((tuple(w.strip() for w in m.group(1).split("+")), m.group(2).strip()) for m in __import__("re").finditer(r"مثال: (.+?) -> (.+)", od.PROMPT))
    for signs, answer in list(answers.items())[2:]:                          # (the first two are the examples of the original prompt: تدخل is not a sign of the game)
        assert od.validate(list(signs), answer, strict=False)[0] is not None, (signs, answer)


def test_the_prompt_examples_cover_a_woman_the_object_a_preposition_and_the_verb_form():
    p = od.PROMPT
    for need in ("خالة + يمشي -> تمشي الخالة", "جد + يحب + حفيد -> يحب الجد الحفيد", "ضيف + ينام + سرير -> ينام الضيف على السرير", "طفل + يستحم -> يستحم الطفل", "شابة + يبني + بيت -> تبني الشابة البيت", "عم + يفتح + شباك -> يفتح العم الشباك"):
        assert need in p
    assert p.endswith("الكلمات: {words} ->") and p.count("مثال:") >= 8


def test_the_fifteen_sentences_are_arranged_in_a_file_and_every_sign_is_in_its_sentence():
    # why: the sentences world reads its arranged sentences from src/game/ordering_fixed.json (reviewed by a person), without asking the model
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    fixed = od.load_fixed(root / "src" / "game" / "ordering_fixed.json")
    raw = json.loads((root / "src" / "game" / "ordering_fixed.json").read_text(encoding="utf-8"))["sentences"]
    cfg = json.loads((root / "src" / "game" / "game_config.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in cfg["sentences"]["list"]]
    assert list(fixed) == ids and len(ids) == 15
    for i in ids:
        signs = [w.strip() for w in raw[i]["signs"].split("+")]
        text, why = od.validate(signs, fixed[i], strict=False)              # strict=False: a person may add words (يا ...) that the model may not
        assert text is not None, (i, fixed[i], why)
    assert od.load_fixed(root / "no_such_file.json") == {} and od.load_fixed(root / "README.md") == {}


# ----------------------------------------------------------------------------- the nouns have ال, the automatic gender fix
NOUNS = {od.norm(w) for w in ("جار", "صديق", "أب", "باب", "شباك", "بيت", "غرفة", "أم", "ابن", "رجل", "طفل", "سرير", "رضيع", "أسرة")}


@pytest.mark.parametrize("words,answer", [
    ([A, V, B], "يفتح الأب الباب"), (["رجل", "يدخل", "بيت"], "يدخل الرجل إلى البيت"), (["أب", "يبني", "بيت"], "يبني الأب للبيت"),   # ال, ل + ال
    (["جار", "كريم"], "الجار كريم"),                                          # an adjective is not a noun: no ال
    (["السلام عليكم", "جار"], "السلام عليكم الجار"),                          # a greeting is kept as it is; the noun has ال
    (["رجل", "يدخل", "بيت"], "ويدخل الرجل في البيت"),
])
def test_the_nouns_have_al(words, answer):
    assert od.validate(words, answer, definite=NOUNS)[0] is not None


@pytest.mark.parametrize("words,answer", [
    ([A, V, B], "يفتح الأب باب"), (["رجل", "يدخل", "بيت"], "يدخل رجل البيت"), (["أب", "يبني", "بيت"], "يبني الأب بيتاً"),    # a noun without ال (also with the tanween)
    (["أب", "يبني", "بيت"], "يبني الأب لبيت"),                                # ل + بيت is not ل + ال + بيت
    (["أب", "يأكل"], "أب يأكل"),
])
def test_a_noun_without_al_fails(words, answer):
    text, why = od.validate(words, answer, definite=NOUNS)
    assert text is None and "definite" in why


def test_al_is_not_asked_when_the_set_is_not_given_or_for_the_sentences_written_by_a_person():
    assert od.validate([A, V, B], "يفتح الأب باب")[0] is not None                     # no set: not checked (the strictness is the choice of the caller)
    assert od.validate(["السلام عليكم", "جار"], "السلام عليكم يا جار", strict=False)[0] is not None


def test_which_signs_must_have_al(tmp_path):
    from test_game_sentences import engine
    e = engine(tmp_path)
    d = od.definite_signs(e.worlds)
    for w in ("جار", "صديق", "أب", "رجل", "باب", "غرفة", "رضيع"):                 # the nouns of greetings / relatives / people / home
        assert od.norm(w) in d, w
    for w in ("السلام عليكم", "تفضل", "أهلا وسهلا", "شكرا", "يفتح", "كريم", "يمين", "ابن الأخ", "غرفة نوم", "حزين"):    # greetings, verbs, adjectives, places, phrases of two words
        assert od.norm(w) not in d, w


@pytest.mark.parametrize("words,answer,fixed", [
    (["أم", "يشرب"], "يشرب الأم", "تشرب الأم"), (["شابة", "يسقي"], "يسقي الشابة", "تسقي الشابة"), (["جدة", "يحب", "طفل"], "يحب الجدة الطفل", "تحب الجدة الطفل"),
    (["أم", "يشرب"], "ويشرب الأم", "وتشرب الأم"), (["أم", "يشرب"], "يَشْرَبُ الأمُّ", "تشرب الأم"),
])
def test_only_the_first_letter_of_the_verb_changes(words, answer, fixed):
    assert od.fix_gender(words, answer) == fixed.replace("الأمُّ", "الأم")


def test_nothing_to_fix_when_the_verb_is_already_right_or_it_is_a_man():
    assert od.fix_gender(["أم", "يشرب"], "تشرب الأم") is None and od.fix_gender(["رجل", "يشرب"], "تشرب الرجل") is None


@pytest.mark.parametrize("answer,status,text,fixed", [
    ("يشرب الأم", "ok", "تشرب الأم", True),                                    # a woman, the verb for a man: corrected, then every check again
    ("تشرب الأم", "ok", "تشرب الأم", False),                                    # already right: not touched
    ("يشرب الأم الكبيرة", "fallback", "", False),                               # a new word: the fix does not hide it
    ("يشرب أم", "fallback", "", False),                                        # corrected, but the noun has no ال: back to the signs
])
def test_the_gender_of_the_verb_is_corrected_and_checked_again(answer, status, text, fixed):
    o = od.Orderer(http=FakeOllama(answer=answer))
    o.definite = {od.norm("أم")}
    r = o.order(["أم", "يشرب"])
    assert (r.status, r.text, r.fixed) == (status, text, fixed)


def test_a_man_with_a_feminine_verb_is_not_corrected():
    o = od.Orderer(http=FakeOllama(answer="تشرب الرجل"))
    o.definite = {od.norm("رجل")}
    r = o.order(["رجل", "يشرب"])
    assert r.status == "fallback" and "gender" in r.reason and not r.fixed


def test_the_engine_gives_the_orderer_the_nouns_that_need_al(tmp_path):
    # why: the check of ال is only as good as the set the engine hands over
    from test_game_sentences import engine
    e = engine(tmp_path)
    e.orderer = od.Orderer(http=FakeOllama())
    e.orderer.definite = od.definite_signs(e.worlds)
    assert od.norm("باب") in e.orderer.definite and e.orderer.order(["أب", "يفتح", "باب"]).status == "ok"


def test_the_shown_sentence_has_no_vowel_marks():
    # why: يُنام (passive) is another verb than ينام; the check compares without the marks, so the sentence is shown without them too
    assert od.validate([A, V, B], "يَفْتَحُ الأَبُ البَابَ")[0] == "يفتح الأب الباب"
    assert od.Orderer(http=FakeOllama(answer="يُنَامُ الطِّفْلُ")).order(["طفل", "ينام"]).text == "ينام الطفل"
