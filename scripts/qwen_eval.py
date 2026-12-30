"""Tries the optional arrangement of the sentence (src/game/ordering.py, Ollama + qwen3:1.7b) on the 15 sentences of the game and on 20 other combinations
of our words, and writes docs/evidence/qwen_sentences.md.

  python scripts/qwen_eval.py                      # needs Ollama running with the model (ollama pull qwen3:1.7b); never run by the tests or the CI
  python scripts/qwen_eval.py --timeout 8 --model qwen3:1.7b --out docs/evidence/qwen_sentences.md

For every combination: the answer, did the check of the program pass (one Arabic line, every sign in it, only في على إلى من أن و added), did it fall back to the
signs, the time, and the reference sentence written by the same rule (verb first, ال, a preposition only when needed). An answer that differs from the reference
is marked REVIEW: it can still be a correct sentence (the order of the words is a choice); the person decides. The measured times are of THIS computer.
"""
import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from game import logic, ordering as od  # noqa: E402
from game import sentences as sent  # noqa: E402

# reference sentences, written by the rule of the prompt: the verb first, "ال" on the nouns, a preposition only when it is needed (a verb for a woman is feminine)
SENTENCES = {
    "s01": "السلام عليكم الجار", "s02": "السلام عليكم الصديق", "s03": "تفضل الصديق", "s04": "يفتح الأب الباب", "s05": "يدخل الرجل الغرفة",
    "s06": "يحب الرجل الأسرة", "s07": "يبني الأب البيت", "s08": "ينام الرضيع", "s09": "يقفل الصديق الشباك", "s10": "الجار كريم",
    "s11": "يستحم الرضيع", "s12": "يدخل الأب البيت", "s13": "يأكل الأب", "s14": "يفتح الرجل الشباك", "s15": "يدخل الجار البيت",
}
COMBOS = [                                                               # (word ids, reference): 20 more combinations of the 151 words, not in the game
    (("0196", "0161"), "تشرب الأم"), (("0223", "0160"), "يأكل الطفل"), (("0197", "0191", "0304"), "تدخل الأخت الغرفة"), (("0193", "0174", "0223"), "تحب الجدة الطفل"),
    (("0203", "0172", "0303"), "يكسر الشاب الشباك"), (("0196", "0169", "0302"), "تفتح الأم الباب"), (("0194", "0163"), "يستيقظ الجد"), (("0199", "0173"), "تمشي البنت"),
    (("0195", "0182", "0216"), "يساعد الأب الابن"), (("0295", "0191", "0299"), "يدخل الضيف البيت"), (("0202", "0178"), "يزرع الرجل"), (("0294", "0164", "0196"), "يسمع الصديق الأم"),
    (("0198", "0167"), "يصعد الأخ"), (("0204", "0179"), "تسقي الشابة"), (("0292", "0171", "0304"), "يبني الجار الغرفة"), (("0196", "0174", "0200"), "تحب الأم الرضيع"),
    (("0223", "0162", "0306"), "ينام الطفل على السرير"), (("0202", "0161"), "يشرب الرجل"), (("0195", "0175", "0250"), "يكره الأب الكذاب"), (("0197", "0185", "0298"), "تختار الأخت الهدية"),
]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))] if xs else float("nan")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=od.DEFAULT_URL)
    ap.add_argument("--model", default=od.DEFAULT_MODEL)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "qwen_sentences.md"))
    ap.add_argument("--before", default=str(ROOT / "docs" / "evidence" / "qwen_sentences_before.json"), help="the results of the first version (prompt with 2 examples, check of the signs only)")
    ap.add_argument("--judged", default=str(ROOT / "docs" / "evidence" / "qwen_judgement.json"), help='{"extra 01": "wrong" | "ok", ...}: what a person decided about the answers that differ from the reference')
    a = ap.parse_args()
    names = {k: v[0] for k, v in json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8")).items()}
    ar = lambda i: sent.clean(names[i])
    cfg = json.loads((ROOT / "src" / "game" / "game_config.json").read_text(encoding="utf-8"))
    rows = [("game " + s["id"], [ar(i) for i in s["words"]], SENTENCES[s["id"]]) for s in cfg["sentences"]["list"]]
    rows += [(f"extra {k + 1:02d}", [ar(i) for i in ids], ref) for k, (ids, ref) in enumerate(COMBOS)]
    o = od.Orderer(url=a.url, model=a.model, timeout=a.timeout)
    o.definite = od.definite_signs(logic.build_worlds(logic.load_config(), {k: list(v) for k, v in json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8")).items()}))
    if not o.check_available():
        sys.exit(f"Ollama is not running at {a.url} or the model {a.model} is not there (ollama pull {a.model}): nothing measured")
    t = od.Orderer(url=a.url, model=a.model, timeout=60.0).order(["أب", "يفتح", "باب"])           # the first request loads the model: reported, not counted
    cold_ms = t.ms
    res = []
    for name, words, ref in rows:
        r = o.order(words)
        same = od.norm(r.text) == od.norm(ref) if r.status == "ok" else None
        res.append(dict(name=name, words=words, ref=ref, r=r, same=same))
        print(f"{name:10s} {' + '.join(words):32s} {r.status:8s} {r.ms:5d} ms  {r.text or r.reason}")
    ok = [x for x in res if x["r"].status == "ok"]
    fb = [x for x in res if x["r"].status == "fallback"]
    timed = [x["r"].ms for x in res if not x["r"].reason.startswith("no answer")]              # the requests that got an answer (also a refused one)
    same = [x for x in ok if x["same"]]
    diff = [x for x in ok if not x["same"]]
    inv = [x for x in fb if not x["r"].reason.startswith("no answer")]
    judged = json.loads(Path(a.judged).read_text(encoding="utf-8")) if Path(a.judged).exists() else {}
    wrong = [x for x in diff if judged.get("v3", {}).get(x["name"], "wrong") == "wrong"]             # not judged = counted as wrong (the careful side)
    cur_rows = [dict(name=x["name"], signs=" + ".join(x["words"]), answer=x["r"].text or x["r"].reason, check="passed" if x["r"].status == "ok" else "failed", seconds=x["r"].ms / 1000,
                     reference=x["ref"], mark="REVIEW" if x["r"].status == "ok" and not x["same"] else "", fixed=bool(x["r"].fixed)) for x in res]

    def stats(rows, tag):
        okr = [r for r in rows if r["check"] == "passed"]
        dif = [r for r in okr if r["mark"] == "REVIEW"]
        return dict(ok=len(okr), same=len(okr) - len(dif), diff=len(dif), wrong=sum(judged.get(tag, {}).get(r["name"], "wrong") == "wrong" for r in dif), fallback=len(rows) - len(okr),
                    fixed=sum(bool(r.get("fixed")) for r in rows), median=statistics.median(r["seconds"] for r in rows))
    versions = []
    for label, path, tag in (("v1: first prompt", a.before, "v1"), ("v2: 8 examples + order and gender checks", str(Path(a.before).with_name("qwen_sentences_v2.json")), "v2")):
        if Path(path).exists():
            versions.append((label, stats(json.loads(Path(path).read_text(encoding="utf-8"))["rows"], tag), json.loads(Path(path).read_text(encoding="utf-8"))["rows"]))
    versions.append(("v3: + ال check and automatic gender fix (now)", stats(cur_rows, "v3"), cur_rows))
    cmp_lines = []
    if len(versions) > 1:
        col = lambda f: " | ".join(f(st) for _, st, _ in versions)
        v1rows = versions[0][2]
        caught = [r for r in v1rows if r["check"] == "passed" and r["mark"] == "REVIEW" and od.validate([w.strip() for w in r["signs"].split("+")], r["answer"], definite=o.definite)[0] is None]
        cmp_lines = [
            "## Before and after (the same 35 combinations)\n",
            "> **Important: the examples of the prompt were chosen on these same 35 combinations** (several versions of the examples were tried on them and the best one was kept; "
            "the examples themselves are never one of the 35). So the numbers of v2 and v3 are a little optimistic: on new sentences expect a bit less.\n",
            "- **v1**: a prompt with 2 examples; the check looked only for the signs and for added words.",
            "- **v2**: 8 examples; two more checks: the first noun comes before the second (the one who acts before the object), and the verb starts with ت for a woman "
            "(أم أخت بنت جدة خالة عمة شابة ابنة) and with ي for a man. A failed check = the signs as they are.",
            "- **v3** (the final one): one more check, the nouns have ال (not the greetings, not an expression of two words like ابن الأخت, not adjectives / verbs / places); "
            "and when the subject is a woman and the verb starts with ي, the program changes only that first letter to ت and runs ALL the checks again.\n",
            "| | " + " | ".join(lbl for lbl, _, _ in versions) + " |", "|---|" + "---|" * len(versions),
            "| answers shown to the player (passed all checks) | " + col(lambda t: f"{t['ok']} / 35") + " |",
            "| equal to the reference | " + col(lambda t: str(t["same"])) + " |",
            "| shown but different from the reference | " + col(lambda t: str(t["diff"])) + " |",
            "| of these, wrong Arabic (a person's decision: `qwen_judgement.json`) | " + col(lambda t: f"**{t['wrong']}**") + " |",
            "| went back to the signs | " + col(lambda t: str(t["fallback"])) + " |",
            "| answers corrected by the program (ي→ت) | " + col(lambda t: "-" if t is versions[0][1] or t is versions[1][1] else str(t["fixed"])) + " |",
            "| time per request, median | " + col(lambda t: f"{t['median']:.2f} s") + " |",
            "",
            f"The checks of v3 alone, applied to the answers of v1, would have stopped {len(caught)} of the {versions[0][1]['diff']} answers of v1 that differ from the reference.\n"]
    out = [f"# Arranging the signs into a sentence with a small language model (optional)\n",
           f"Written by `scripts/qwen_eval.py` on {platform.node() or 'this computer'} ({platform.system()} {platform.release()}); model `{a.model}` in Ollama, `think: false`, "
           f"`temperature: 0`, time limit {a.timeout:g} s, `keep_alive` 30 min. The model is only used to **show and speak** the sentence: the evaluation of the signs never uses it.\n",
           "## Summary\n",
           f"| | |\n|---|---|\n| combinations | {len(res)} (15 sentences of the game + 20 other combinations of the 151 words) |\n"
           f"| answer passed the check of the program (shown to the player) | **{len(ok)} / {len(res)}** ({100 * len(ok) / len(res):.0f}%) |\n"
           f"| fell back to the signs as they are | {len(fb)} ({len(inv)} failed the check, {len(fb) - len(inv)} no answer / too slow) |\n"
           f"| passed the check and equal to the reference | {len(same)} / {len(ok)} |\n"
           f"| passed the check but different from the reference (to review by a person) | **{len(diff)}** |\n"
           f"| time per request, median / p90 (answers received) | **{statistics.median(timed) / 1000:.2f} s / {pct(timed, .9) / 1000:.2f} s** |\n"
           f"| first request of the run, before the 35 (if the model is not loaded yet Ollama has to read it from the disk: 8.5 s on the very first try on this computer, more than the time limit, which is why the game warms the model up when it starts) | {cold_ms / 1000:.1f} s |\n",
           "The time is the time of the whole request on this computer; with the model already loaded (the game loads it when it starts, and keeps it 30 minutes). "
           "A request is made only after a result or when the free translation is stopped, never while the player records, and it never blocks the page.\n",
           *cmp_lines,
           "## Rule of the check (ordering.validate)\n",
           "One line of Arabic letters; the first noun comes before the second; a woman as the first noun = the verb starts with ت, a man = ي; every sign is in the sentence (itself, with ال, with a joined preposition و ف ب ل ك, the verb turned feminine ي→ت, a tanween alef); the nouns have ال; "
           "any other word must be one of: في على إلى من أن و. Anything else (a new noun, verb, adjective, pronoun, a second line, Latin letters) = the signs are shown as they are, without any error.\n",
           "## Every combination\n",
           "| # | signs | answer | check | time | reference (same rule) | |\n|---|---|---|---|---|---|---|"]
    for x in res:
        r = x["r"]
        ans = r.text if r.status == "ok" else f"*(signs as they are)* {r.reason}"
        mark = "" if x["same"] else ("REVIEW" if r.status == "ok" else "")
        out.append(f"| {x['name']} | {' + '.join(x['words'])} | {ans} | {'passed' if r.status == 'ok' else 'failed'} | {r.ms / 1000:.2f} s | {x['ref']} | {mark} |")
    fx = json.loads((ROOT / "src" / "game" / "ordering_fixed.json").read_text(encoding="utf-8")).get("sentences", {})
    out += ["", "## The sentences world\n", "The 15 sentences are known, so they are arranged once in `src/game/ordering_fixed.json` (reviewed by a person) and the game reads them from there: "
            "no model is asked, instant, always right. The language model is used by the free translation only.\n", "| # | signs | arranged sentence |\n|---|---|---|"]
    out += [f"| {k} | {v['signs']} | {v['text']} |" for k, v in fx.items()]
    out += ["", "## To review by a person\n"]
    if diff:
        out += ["These answers passed the check (no new word) but differ from the reference. The order of the words can be a valid choice; mark each one:\n",
                "| # | signs | model | reference |\n|---|---|---|---|"] + [f"| {x['name']} | {' + '.join(x['words'])} | {x['r'].text} | {x['ref']} |" for x in diff]
    else:
        out.append("None: every answer that passed the check equals its reference.")
    if inv:
        out += ["", "Answers that failed the check (the player would see the signs only):\n", "| # | signs | raw answer | why |\n|---|---|---|---|"] + [
            f"| {x['name']} | {' + '.join(x['words'])} | {x['r'].raw.strip().replace(chr(10), ' / ')} | {x['r'].reason} |" for x in inv]
    out += ["", "## Limits\n", "- One run, `temperature: 0` (the same answer each time on the same model and the same computer); 35 combinations are a small sample.",
            "- The references are written by one person with the rule above; a different word order can be correct Arabic.",
            "- The check guarantees that no word is invented; it does not guarantee that the sentence means what the signer meant."]
    Path(a.out).with_suffix(".json").write_text(json.dumps(dict(model=a.model, rows=cur_rows), ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"\nok {len(ok)}/{len(res)} | fallback {len(fb)} | same as reference {len(same)} | review {len(diff)} | median {statistics.median(timed):.0f} ms p90 {pct(timed, .9):.0f} ms -> {a.out}")


if __name__ == "__main__":
    main()
