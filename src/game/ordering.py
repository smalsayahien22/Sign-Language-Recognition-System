"""Optional: "ترتيب الجملة بالذكاء الاصطناعي": the signs found (ولد + يأكل) become an Arabic sentence (يأكل الولد) with a small local language model.

The model runs on the player's own computer in Ollama (http://localhost:11434, qwen3:1.7b); nothing goes to the internet and the game works the same
without it. It is only used to DISPLAY and SPEAK the sentence: the evaluation of the signs never depends on it.

    Orderer.order(words)      blocking, for scripts: Result (never raises)
    Orderer.request(words)    in the background (the page is never blocked); Orderer.peek(words) reads the answer when it is there
    Orderer.refresh_available() / warmup()   in the background: is Ollama there with the model / load the model so the first answer is fast

The answer of the model is CHECKED by the program (validate): one Arabic line, every sign is in it (with "ال", a joined preposition, or the verb turned
feminine ي -> ت), and the only other words allowed are في على إلى من أن و. If the check fails, Ollama is not running or it is too slow, the result is
"fallback": the signs are shown as they are, without any error for the player.
"""
import re
import threading
import time
import urllib.request
from collections import OrderedDict, namedtuple
from urllib.error import URLError

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:1.7b"
EXTRAS = ("في", "على", "إلى", "من", "أن", "و")                         # the only words the model may add
PREFIXES = ("و", "ف", "ب", "ل", "ك")                                    # joined: and / so / with / for / like
PROMPT = ("حوّل كلمات لغة الإشارة إلى جملة عربية فصحى صحيحة. أضف (ال) التعريف وحروف الجر فقط عند الحاجة، ولا تضف أي اسم أو فعل جديد. اكتب الجملة فقط.\n"
          "مثال: ولد + يأكل -> يأكل الولد\n"
          "مثال: أم + تدخل + غرفة -> تدخل الأم الغرفة\n"
          "مثال: خالة + يمشي -> تمشي الخالة\n"                                       # a woman: the verb is feminine (ت)
          "مثال: طفل + يستحم -> يستحم الطفل\n"                                       # the verb stays as it is (not the past tense)
          "مثال: جد + يحب + حفيد -> يحب الجد الحفيد\n"                               # the first noun is the one who acts, the second is the object
          "مثال: ضيف + ينام + سرير -> ينام الضيف على السرير\n"                       # a preposition when the sentence needs it
          "مثال: شابة + يبني + بيت -> تبني الشابة البيت\n"                           # a woman, with an object: verb first, ال on both nouns
          "مثال: عم + يفتح + شباك -> يفتح العم الشباك\n"                             # a man, with an object
          "الكلمات: {words} ->")
# (none of these examples is a sentence of the evaluation: tests/test_game_ordering.py checks it)
FEMININE = ("أم", "أخت", "بنت", "جدة", "خالة", "عمة", "شابة", "ابنة")              # a woman as the subject: the verb starts with ت, else with ي

# status of a result: "ok" (the model's sentence, checked) | "fallback" (the signs as they are) | "single" (one sign: nothing to arrange)
Result = namedtuple("Result", "words text status reason ms raw fixed", defaults=(False,))      # fixed: the gender of the verb was corrected by the program
_TASHKEEL = re.compile("[\u064B-\u0652\u0640\u0670]")
_ARABIC_LINE = re.compile(r"^[\u0621-\u063A\u0641-\u064A\u0671\u064B-\u0652\u0640 ]+$")


def _urlopen(req, timeout):                                              # the only place that touches the network (the tests replace it)
    return urllib.request.urlopen(req, timeout=timeout)


def _http(method, url, payload, timeout):
    import json
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with _urlopen(req, timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ----------------------------------------------------------------------------- the check of the answer
def norm(w):
    """Spelling variants that must not matter: tashkeel, tatweel, the hamza on alef, alef maqsura."""
    w = _TASHKEEL.sub("", w)
    return w.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ٱ", "ا").replace("ى", "ي")


def is_verb(sign):
    """A sign that is a verb: it starts with ي (the verbs of the game are all given in the 'he' form). يمين and يسار are directions."""
    t = norm(sign)
    return t.startswith("ي") and len(t) > 2 and t not in ("يمين", "يسار")


def is_feminine(sign):
    return norm(sign) in {norm(w) for w in FEMININE}


def _forms(sign):
    """{form: kind} of all the forms a sign (one word, normalised) may take in the sentence: itself, with ال, with a joined preposition, the verb as feminine.
    kind: 'm' / 'f' for a verb (he / she form), 'n' for anything else. The second value is True when the form has ال."""
    base = {sign: "m" if is_verb(sign) else "n"}
    if is_verb(sign):
        base["ت" + sign[1:]] = "f"                                       # يدخل -> تدخل (the subject is feminine)
    out = {}
    for b, kind in base.items():
        out[b] = (kind, False)
        out["ال" + b] = (kind, True)
        out[b + "ا"] = (kind, False)                                     # the accusative tanween: بيتاً
        for p in PREFIXES:
            out[p + b] = (kind, False)
            out[p + "ال" + b] = (kind, True)
        out["لل" + b] = (kind, True)                                     # ل + ال: للبيت (the alef of ال is dropped)
    return out


def _tokens(text):
    return [t for t in norm(text).split(" ") if t]


def validate(words, answer, strict=True, definite=None):
    """(sentence, reason). sentence is the answer cleaned up if it passes, else None and the reason in English.
    words: the Arabic words of the signs, in the order they were found. A sign may have several words (السلام عليكم).
    Checks: one Arabic line; every sign is in it; only the small list of extra words (strict); the first noun of the signs comes before the second one
    (the one who acts before the object); a woman as the first noun (أم أخت بنت جدة خالة عمة شابة ابنة) = the verb starts with ت, a man = with ي.
    definite: the set of signs (normalised, see definite_signs) that are nouns and must have ال (a greeting or a fixed expression is not in it).
    strict=False (the sentences written by a person, ordering_fixed.json) does not limit the extra words."""
    if not isinstance(answer, str) or not answer.strip():
        return None, "empty answer"
    a = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
    if "\n" in a or "\r" in a:
        return None, "more than one line"
    a = a.strip(" .،!؟?:؛\"'«»")
    if not a or not _ARABIC_LINE.match(a):
        return None, "not a single line of Arabic letters"
    toks = _tokens(a)
    signs = [_tokens(w) for w in words]
    if not all(signs):
        return None, "empty sign"
    used = [False] * len(toks)
    where, kinds, defs = [], [], []                                     # for every sign: the position of its first token in the sentence, the kind of that token, does it have ال
    for sg in signs:                                                    # every sign must be in the sentence (its words one after the other)
        found = False
        for i in range(len(toks) - len(sg) + 1):
            if any(used[i:i + len(sg)]):
                continue
            fs = [_forms(t) for t in sg]
            if all(toks[i + k] in fs[k] for k in range(len(sg))):
                for k in range(len(sg)):
                    used[i + k] = True
                where.append(i)
                kinds.append(fs[0][toks[i]][0])
                defs.append(fs[0][toks[i]][1])
                found = True
                break
        if not found:
            return None, f"the sign '{' '.join(sg)}' is not in the sentence"
    extra = [t for t, u in zip(toks, used) if not u]
    bad = [t for t in extra if t not in {norm(e) for e in EXTRAS}]
    if strict and bad:
        return None, "new words: " + " ".join(bad)
    if strict and len(extra) > 2 * len(words) + 2:
        return None, "too many added words"
    nouns = [i for i, w in enumerate(words) if not is_verb(w)]
    for a_, b_ in zip(nouns, nouns[1:]):                                # the first noun before the second (the subject before the object)
        if where[a_] > where[b_]:
            return None, f"order: '{words[a_]}' must come before '{words[b_]}'"
    if nouns and any(is_verb(w) for w in words):                        # the verb agrees with the first noun: a woman = ت, a man = ي
        want = "f" if is_feminine(words[nouns[0]]) else "m"
        for i, w in enumerate(words):
            if is_verb(w) and kinds[i] != want:
                return None, f"gender: the verb '{w}' must start with {'ت' if want == 'f' else 'ي'} (the subject is '{words[nouns[0]]}')"
    for i, w in enumerate(words):                                       # the nouns have ال (not the greetings and the fixed expressions)
        if definite and len(signs[i]) == 1 and norm(w) in definite and not defs[i]:
            return None, f"definite: the noun '{w}' must have ال"
    return _TASHKEEL.sub("", a).replace("ّ", ""), ""                       # shown without the vowel marks (يُنام is another verb: the check compares without them)


def fix_gender(words, answer):
    """The answer with the first letter of a masculine verb changed from ي to ت (only that letter), or None when there is nothing like that to change.
    Used when the subject is a woman and the model wrote the verb for a man; the result is checked again by validate."""
    a = _TASHKEEL.sub("", re.sub(r"<think>.*?</think>", "", answer, flags=re.S)).strip(" .،!؟?:؛\"'«»\r\n")
    toks = a.split(" ")
    changed = False
    for w in words:
        if not is_verb(w):
            continue
        masc = {f for f, (k, _) in _forms(norm(w)).items() if k == "m"}
        for n, t in enumerate(toks):
            if norm(t) in masc:
                pos = len(t) - len(norm(w))                              # the verb is at the end of the token (a joined و / ف before it stays)
                if pos >= 0 and t[pos] == "ي":
                    toks[n] = t[:pos] + "ت" + t[pos + 1:]
                    changed = True
                    break
    return " ".join(toks) if changed else None


NOUN_WORLDS = ("greetings", "relatives", "people_events", "home")        # the worlds whose words are nouns (the others are verbs, adjectives, places, feelings ...)
NOT_NOUNS = ("0290", "0291", "0289", "0293")                             # the greetings in the world of greetings: السلام عليكم، تفضل، أهلا وسهلاً، شكراً


def definite_signs(worlds):
    """The signs that must have ال in a sentence: the nouns of the worlds NOUN_WORLDS (not the greetings, not a noun of two words like ابن الأخت, which is a phrase already).
    worlds: [world with .id and .words (each with .id and .ar)]."""
    out = set()
    for wd in worlds:
        if wd.id in NOUN_WORLDS:
            for w in wd.words:
                ar = " ".join(re.sub(r"\(.*?\)", "", w.ar).split())
                if w.id not in NOT_NOUNS and len(ar.split(" ")) == 1:
                    out.add(norm(ar))
    return out


def load_fixed(path):
    """The sentences of the sentences world that a person arranged once and reviewed (src/game/ordering_fixed.json): {sentence id: Arabic sentence}."""
    import json
    try:
        d = json.loads(open(path, encoding="utf-8").read())
        return {k: v["text"] for k, v in d.get("sentences", {}).items() if isinstance(v, dict) and str(v.get("text", "")).strip()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


# ----------------------------------------------------------------------------- the client
class Orderer:
    def __init__(self, url=DEFAULT_URL, model=DEFAULT_MODEL, timeout=8.0, keep_alive="30m", http=None, cache_size=256, available_ttl=20.0, retry_after=20.0):
        self.url, self.model, self.timeout, self.keep_alive, self.retry_after = url.rstrip("/"), model, float(timeout), keep_alive, float(retry_after)
        self.http = http or _http
        self.cache, self.cache_size, self.inflight, self.when = OrderedDict(), cache_size, set(), {}
        self.available, self._checked, self.available_ttl, self._checking = None, 0.0, float(available_ttl), False
        self.warmed = False
        self.definite = None                                              # set of the signs that must have ال (definite_signs); None = not checked
        self.lock = threading.Lock()

    # ---- is Ollama there with the model
    def check_available(self):
        """Blocking (about a second at most): True when Ollama answers and has the model."""
        try:
            d = self.http("GET", self.url + "/api/tags", None, min(2.0, self.timeout))
            names = {m.get("name") for m in d.get("models", [])} | {m.get("model") for m in d.get("models", [])}
            ok = self.model in names or any(isinstance(n, str) and n.split(":")[0] == self.model.split(":")[0] and ":" not in self.model for n in names)
        except Exception:                                               # noqa: BLE001  (no Ollama, no network, a broken answer: the same, "not available")
            ok = False
        with self.lock:
            self.available, self._checked = ok, time.monotonic()
        return ok

    def refresh_available(self, force=False):
        """In the background, at most every available_ttl seconds."""
        with self.lock:
            if self._checking or (not force and self.available is not None and time.monotonic() - self._checked < self.available_ttl):
                return
            self._checking = True

        def run():
            try:
                self.check_available()
            finally:
                with self.lock:
                    self._checking = False
        threading.Thread(target=run, daemon=True).start()

    def warmup(self):
        """Loads the model (a tiny request that stays loaded for keep_alive) so the first sentence of the player is fast. In the background."""
        def run():
            if self.check_available():
                try:
                    self._generate("كلمة ->", num_predict=1)
                    self.warmed = True
                except Exception:                                       # noqa: BLE001
                    pass
        threading.Thread(target=run, daemon=True).start()

    # ---- the request
    def _generate(self, prompt, num_predict=None):
        opts = dict(temperature=0)
        if num_predict:
            opts["num_predict"] = num_predict
        d = self.http("POST", self.url + "/api/generate", dict(model=self.model, prompt=prompt, stream=False, think=False, options=opts, keep_alive=self.keep_alive), self.timeout)
        return d.get("response", "")

    def order(self, words):
        """Blocking. Never raises: any failure is a "fallback" result (the signs as they are)."""
        words = [str(w) for w in words if str(w).strip()]
        t0 = time.monotonic()
        ms = lambda: round(1000 * (time.monotonic() - t0))
        if not words:
            return Result([], "", "fallback", "no words", 0, "")
        if len(words) == 1:
            return Result(words, words[0], "single", "one sign", 0, "")
        raw = ""
        try:
            raw = self._generate(PROMPT.format(words=" + ".join(words)))
        except Exception as e:                                          # noqa: BLE001
            return Result(words, "", "fallback", f"no answer: {type(e).__name__}", ms(), raw)
        cand = raw.split("->")[-1]                                        # the model sometimes repeats the question: "أب + يأكل -> يأكل الأب" (the part after the last arrow is checked)
        text, why = validate(words, cand, definite=self.definite)
        if text is None and why.startswith("gender") and "must start with ت" in why:
            fixed = fix_gender(words, cand)                               # a woman and a verb for a man: only the first letter changes, then EVERY check runs again
            if fixed is not None:
                text, why2 = validate(words, fixed, definite=self.definite)
                if text is not None:
                    return Result(words, text, "ok", "", ms(), raw, True)
                why = why2
        if text is None:
            return Result(words, "", "fallback", why, ms(), raw)
        return Result(words, text, "ok", "", ms(), raw)

    def request(self, words):
        """In the background: the answer is in the cache when it is ready (peek). The same words are not asked twice."""
        key = tuple(words)
        with self.lock:
            if self._fresh(key) is not None or key in self.inflight:
                return
            self.inflight.add(key)

        def run():
            r = self.order(list(key))
            with self.lock:
                self.inflight.discard(key)
                self.cache[key] = r
                self.when[key] = time.monotonic()
                while len(self.cache) > self.cache_size:
                    self.when.pop(self.cache.popitem(last=False)[0], None)
        threading.Thread(target=run, daemon=True).start()

    def _fresh(self, key):
        """The cached answer, except "Ollama was not there" after a while: that one is asked again (it may have been started since)."""
        r = self.cache.get(key)
        if r is not None and r.status == "fallback" and r.reason.startswith("no answer") and time.monotonic() - self.when.get(key, 0) > self.retry_after:
            return None
        return r

    def peek(self, words):
        with self.lock:
            return self._fresh(tuple(words))

    def pending(self, words):
        with self.lock:
            return tuple(words) in self.inflight

    def forget(self):
        with self.lock:
            self.cache.clear()
            self.when.clear()
