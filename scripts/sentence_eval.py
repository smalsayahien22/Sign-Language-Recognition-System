"""Measures the sentences: segmentation, words, whole sentences and WER. Writes docs/evidence/sentence_eval.md.

  python scripts/sentence_eval.py                        # recordings of sentence_recordings/ (made in the game: sentences world, "recording mode") + a simulation
  python scripts/sentence_eval.py --recordings DIR       # other folder of recordings
  python scripts/sentence_eval.py --no-simulation        # only the recordings
  python scripts/sentence_eval.py --reps 6 --gaps 4 8 12 24 --checkpoint outputs/runs/holdout_03_cnn_transformer_noflip_s0/best.pt

Two sources of sentences:
 1. REAL recordings (sentence_recordings/*.npz: the keypoints of the whole recording and the right sentence, no pictures). They are replayed through the SAME code as the game
    (Engine._segments_all, Engine._probs, sentences.align, logic.evaluate, sentences.score_sentence): the numbers are what the game would have said.
 2. A SIMULATION from the dataset (always available): the videos of person 03 (unseen by the holdout_03 model) of the words of each sentence, one after the other with
    "hands down" frames between them (the gap is varied). It is easier than a camera (clean signs, perfect resting frames, no extra movements, the same person and
    frame rate as the dataset) so it is an upper bound for the segmentation; the real numbers come from the recordings.

What is measured (per sentence):
 - segmentation: signs found = words of the sentence? (and, in the simulation, does every word have a sign that covers it, IoU >= 0.5?)
 - game rule: each word judged in its place by the star rule (accepted = within the top 3), sentence "passed" (>= half of the words) and "all accepted"
 - free translation: the top-1 of every sign, a word is written only when its probability >= 50%; exact sentence and WER = (S + D + I) / N
 - ORACLE (simulation): the signs are the true clips: what remains is the recognition error of the words only
Rates come with a 95% Wilson interval. The model is never trained here.
"""
import argparse
import glob
import json
import random
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import live_demo as ld  # noqa: E402
import prepare_data as pp  # noqa: E402
import sign_logic as sl  # noqa: E402
from game import logic, sentences as sent, variants  # noqa: E402
FINAL_CKPT = ROOT / "outputs" / "runs" / "final_all_persons_cnn_transformer_noflip_n23" / "best.pt"

DEFAULT_CKPT = ROOT / "outputs" / "runs" / "holdout_03_cnn_transformer_noflip_s0" / "best.pt"
FPS = 30.0
REST_DROP = 1.1                       # resting hands: about 1.1 shoulder widths below the shoulder line (the dataset signers: ~1.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def rate(k, n):
    p, lo, hi = wilson(k, n)
    return f"{100 * p:.1f}% ({k}/{n}; {100 * lo:.0f}-{100 * hi:.0f}%)" if n else "-"


# ----------------------------------------------------------------------------- the engine pieces without a camera
def make_engine(ckpt):
    from game import server
    e = server.Engine.__new__(server.Engine)
    e.cfg = logic.load_config()
    e.names = json.loads(logic.DEFAULT_NAMES.read_text(encoding="utf-8"))
    e.model, e.classes = ld.load_model(ckpt)
    e.variants = variants.Variants(e.cfg.orientation, e.cfg.duration)
    e.lock, e.wh, e.info = threading.RLock(), (1920, 1080), dict(camera_fps=30.0)
    worlds = logic.build_worlds(e.cfg, {k: list(v) for k, v in e.names.items()})
    e.sentence_world = sent.build_world(e.cfg, {w.id: w for wd in worlds for w in wd.words})
    return e


def frames_of(d, t0=0):
    """The frame dicts of the engine from the arrays of a recording (features_v2 / game attempt format)."""
    T = len(d["pose"])
    ts = d["timestamps"] if "timestamps" in d else (t0 + np.arange(T)) / FPS
    return [dict(pose=d["pose"][i], hands=d["hands"][i], score=d["hand_score"][i], found=d["hand_found"][i], label=d["hand_label"][i],
                 pose_found=bool(d["pose_found"][i]), t=float(ts[i]), sh_ok=True, hand_out=False) for i in range(T)]


def rest_frames(d, n, t0):
    """Hands relaxed: the shoulders of the clip, the wrists REST_DROP shoulder widths below the shoulder line, no hand found."""
    P = d["pose"][0].copy()
    W, H = (int(x) for x in d["frame_wh"])
    width = float(np.linalg.norm((P[2, :2] - P[1, :2]) * [W, H]))
    y = min(0.98, float((P[1, 1] + P[2, 1]) / 2) + REST_DROP * width / H)
    P[5, 1], P[6, 1], P[5, 3], P[6, 3] = y, y, 0.95, 0.95
    P[1, 3] = P[2, 3] = 0.95
    return [dict(pose=P.copy(), hands=np.zeros((2, 21, 3), np.float32), score=np.zeros(2, np.float32), found=np.zeros(2, bool), label=np.full(2, -1), pose_found=True,
                 t=(t0 + i) / FPS, sh_ok=True, hand_out=False) for i in range(n)]


# ----------------------------------------------------------------------------- one recording through the game code
def free_top(e, raw):
    s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"], timestamps=raw.get("timestamps"))
    if s is None:
        return None
    P = variants.probs_of(e.model, [s, pp.mirror_sample(s)] if e.variants.auto_orientation else [s])      # as played and mirrored, the clearer one (like Engine._free_sign)
    p = P[e.variants.pick_free(P, e.classes)]
    i = int(np.argmax(p))
    return e.classes[i], float(p[i])


def judge(e, frames, ids, level, wh, spans=None, min_conf=None):
    """What the game does with a recording of the sentence `ids`. spans = [(start, end)] of the true signs (simulation) for the boundary check."""
    e.wh = wh
    min_conf = float(e.cfg.sentences.get("free_min_conf", 0.5)) if min_conf is None else min_conf
    segs = e._segments_all(frames, level)
    n, m = len(ids), len(segs)
    raws = [sl.stack_frames(sg, wh, FPS) if len(sg) >= 2 else None for _, sg in segs]
    full = {(i, j): e._probs(raw, ids[i])[0] for i in range(n) for j, raw in enumerate(raws) if raw is not None}
    P = [[float(full[i, j][e.classes.index(ids[i])]) if (i, j) in full and full[i, j] is not None else 0.0 for j in range(m)] for i in range(n)]
    pairs = sent.align(P)
    results = []
    for i, wid in enumerate(ids):
        j = pairs[i]
        if j is None or (i, j) not in full or full[i, j] is None:
            results.append(sent.failed_result(wid))
        else:
            p = full[i, j]
            results.append(logic.evaluate([(e.classes[int(k)], float(p[k])) for k in np.argsort(-p)[:10]], wid, e.cfg))
    sres, det = sent.score_sentence("x", results, e.cfg.sentences)
    # free translation: the top-1 of every sign, written when the probability is >= min_conf
    tops = [free_top(e, r) if r is not None else None for r in raws]
    hyp = [t[0] for t in tops if t is not None and t[1] >= min_conf]
    hyp_all = [t[0] for t in tops if t is not None]
    hyp50 = [t[0] for t in tops if t is not None and t[1] >= 0.5]                       # the old threshold, for the before / after table
    out = dict(n=n, m=m, count_ok=m == n, top1=[bool(r.target_rank == 1) for r in results], accepted=[bool(r.success) for r in results], passed=det["passed"], all_ok=det["all_ok"],
               stars=sres.stars, hyp=hyp, hyp_all=hyp_all, exact=hyp == list(ids), exact_all=hyp_all == list(ids),
               wer=sent.wer(ids, hyp), wer_all=sent.wer(ids, hyp_all), exact50=hyp50 == list(ids), wer50=sent.wer(ids, hyp50))
    if spans is not None:                                              # does every true sign have a sign found that covers it?
        iou = lambda a, b: max(0, min(a[1], b[1]) - max(a[0], b[0])) / max(1, max(a[1], b[1]) - min(a[0], b[0]))
        found = [(i0, i0 + len(sg)) for i0, sg in segs]
        out["covered"] = [any(iou(s, f) >= 0.5 for f in found) for s in spans]
        out["stray"] = sum(1 for f in found if all(iou(s, f) < 0.1 for s in spans))
    return out


def oracle(e, d_clips, ids, wh):
    """The signs are the true clips (no segmentation): what is left is the recognition of the words."""
    e.wh = wh
    ok_top1, accepted = [], []
    for wid, d in zip(ids, d_clips):
        raw = sl.stack_frames(frames_of(d), wh, FPS)
        p = e._probs(raw, wid)[0]
        if p is None:
            ok_top1.append(False)
            accepted.append(False)
            continue
        r = logic.evaluate([(e.classes[int(k)], float(p[k])) for k in np.argsort(-p)[:10]], wid, e.cfg)
        ok_top1.append(r.target_rank == 1)
        accepted.append(r.success)
    return dict(top1=ok_top1, accepted=accepted, exact=all(ok_top1), all_ok=all(accepted))


# ----------------------------------------------------------------------------- the two sources
def load_recordings(folder):
    out = []
    for f in sorted(Path(folder).glob("*.npz")) if Path(folder).exists() else []:
        z = np.load(f, allow_pickle=False)
        if "expected" not in z.files:
            continue
        d = {k: z[k] for k in z.files}
        out.append(dict(file=f.name, ids=json.loads(str(z["expected"])), d=d, level=float(z["raise_level"]) if "raise_level" in z.files else 0.7,
                        wh=tuple(int(x) for x in z["frame_wh"]), person=(json.loads(str(z["profile"])) or {}).get("id") if "profile" in z.files else None))
    return out


def person03_videos():
    from build_splits import feat_path
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    rels = [r for r in sp["official_dedup"]["train"] + sp["official_dedup"]["test"] if r.startswith("03/")]
    by = {}
    for r in rels:
        by.setdefault(r.split("/")[2], []).append(r)
    return by, feat_path


def simulate(e, gap, reps, seed):
    by, feat_path = person03_videos()
    rng = random.Random(seed)
    rows = []
    for item in e.sentence_world.words:
        for _ in range(reps):
            clips = [np.load(feat_path(rng.choice(by[w]))) for w in item.word_ids]
            clips = [{k: c[k] for k in c.files} for c in clips]
            wh = tuple(int(x) for x in clips[0]["frame_wh"])
            frames, spans, t = [], [], 0
            e.wh = wh
            level = e._calibrated_level(rest_frames(clips[0], 45, 0))      # the countdown of a recording (hands relaxed) gives the level of the raised hand
            frames += rest_frames(clips[0], 20, t)
            t = len(frames)
            for c in clips:
                fs = frames_of(c, t)
                spans.append((t, t + len(fs)))
                frames += fs
                t = len(frames)
                frames += rest_frames(c, gap, t)
                t = len(frames)
            r = judge(e, frames, list(item.word_ids), level, wh, spans)
            r.update(sentence=item.id, ids=list(item.word_ids), oracle=oracle(e, clips, list(item.word_ids), wh))
            rows.append(r)
    return rows



# ----------------------------------------------------------------------------- the player's own attempts (game_attempts/), before / after cutting the idle parts
def replay_attempts(e, folder, trim, min_conf, files):
    """The sentence attempts that the game saved (game_attempts/*_s??_*.npz) replayed with the SAME cut windows (`signs_untrimmed`; older files only have `signs`, which
    were not trimmed): every word judged in its place by the star rule, and the free translation (the clearer orientation, the top-1 written when >= min_conf).
    trim=True cuts the idle parts of every sign (Engine._trim_sign) first."""
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        ids = json.loads(str(d["expected"]))
        spans = [tuple(int(v) for v in x) for x in (d["signs_untrimmed"] if "signs_untrimmed" in d else d["signs"])]
        if len(spans) != len(ids):
            continue
        wh = tuple(int(x) for x in d["frame_wh"])
        e.wh = wh
        fr = frames_of(d)
        results, tops, durs = [], [], []
        for wid, (a, b) in zip(ids, spans):
            seg = fr[a:b]
            if trim:
                seg = e._trim_sign(seg)
            durs.append(seg[-1]["t"] - seg[0]["t"])
            raw = sl.stack_frames(seg, wh, FPS)
            p = e._probs(raw, wid)[0]
            results.append(sent.failed_result(wid) if p is None else logic.evaluate([(e.classes[int(k)], float(p[k])) for k in np.argsort(-p)[:10]], wid, e.cfg))
            tops.append(free_top(e, raw))
        sres, det = sent.score_sentence("x", results, e.cfg.sentences)
        hyp = [t[0] for t in tops if t is not None and t[1] >= min_conf]
        rows.append(dict(file=Path(f).name, ids=ids, n=len(ids), top1=[r.target_rank == 1 for r in results], accepted=[r.success for r in results], passed=det["passed"],
                         all_ok=det["all_ok"], exact=hyp == ids, wer=sent.wer(ids, hyp), dur=float(np.mean(durs))))
    return rows


def summarise_replay(rows):
    words = sum(r["n"] for r in rows)
    ops = np.array([r["wer"][1:] for r in rows]).sum(0).sum()
    return dict(sentences=len(rows), words=words, top1=rate(sum(sum(r["top1"]) for r in rows), words), accepted=rate(sum(sum(r["accepted"]) for r in rows), words),
                all_ok=rate(sum(r["all_ok"] for r in rows), len(rows)), exact=rate(sum(r["exact"] for r in rows), len(rows)), wer=f"{100 * ops / words:.1f}%",
                dur=f"{np.mean([r['dur'] for r in rows]):.1f} s")


def trim_harm_check(e, per_word=8, seed=2026):
    """Does the trim hurt CLEAN dataset signs? The clips of person 03 (unseen by holdout_03) of the words of the sentences, with and without the trim."""
    by, feat_path = person03_videos()
    rng = random.Random(seed)
    words = sorted({w for it in e.sentence_world.words for w in it.word_ids})
    out = {False: [0, 0, 0], True: [0, 0, 0]}
    cut_clips = total = 0
    lens = {False: [], True: []}
    for w in words:
        for rel in rng.sample(by[w], min(per_word, len(by[w]))):
            z = np.load(feat_path(rel))
            d = {k: z[k] for k in z.files}
            wh = tuple(int(x) for x in d["frame_wh"])
            e.wh = wh
            fr = frames_of(d)
            total += 1
            for trim in (False, True):
                seg = e._trim_sign(fr) if trim else fr
                if trim and len(seg) < len(fr):
                    cut_clips += 1
                lens[trim].append(len(seg))
                p = e._probs(sl.stack_frames(seg, wh, FPS), w)[0]
                r = logic.evaluate([(e.classes[int(k)], float(p[k])) for k in np.argsort(-p)[:10]], w, e.cfg)
                out[trim][0] += r.target_rank == 1
                out[trim][1] += r.success
                out[trim][2] += 1
    return dict(clips=total, cut=cut_clips, no_trim=out[False], trim=out[True], len_no=float(np.mean(lens[False])), len_trim=float(np.mean(lens[True])))



# ----------------------------------------------------------------------------- the free translation sessions the game saved (continuous cutting, a real camera)
def free_sessions(folder, refs):
    """game_attempts/free_translation/*.npz: the signs the continuous cutting found, their guesses and what the game wrote on its own (outcome 'added' = top-1 >= the threshold).
    refs: {session file name (or its start time, e.g. 20261231_153728): [word ids of the sentence the player meant]} from docs/evidence/free_references.json: the file cannot know it.
    Without a reference only the numbers that need none are given."""
    out = []
    for f in sorted(Path(folder).glob("*_free_*.npz")):
        z = np.load(f, allow_pickle=False)
        res = json.loads(str(z["sign_results"]))
        ts = z["timestamps"]
        spans = [r["span"] for r in res if r.get("span")]
        auto = [r["top3"][0]["id"] for r in res if r["outcome"] == "added" and r["top3"]]       # what the model wrote by itself (before the player's undo / add / replace)
        conf = [r["top3"][0]["prob"] for r in res if r["top3"]]
        ref = refs.get(f.name) or refs.get(f.name.split("_free_")[0])
        out.append(dict(file=f.name, signs=len(res), added=sum(r["outcome"] == "added" for r in res), unsure=sum(r["outcome"] == "unsure" for r in res), conf=conf,
                        durs=[float(ts[b - 1] - ts[a]) for a, b in spans if b > a], auto=auto, final=json.loads(str(z["text_ids"])), ref=ref,
                        seconds=float(ts[-1] - ts[0]), mirror=sum(r["orientation"] == "mirror" for r in res)))
    return out


def free_report(rows):
    """Markdown lines of the free sessions: the numbers that need no reference, and (for the sessions that have one) word accuracy, exact sentences and WER."""
    allc = [c for r in rows for c in r["conf"]]
    alld = [d for r in rows for d in r["durs"]]
    md = [f"{len(rows)} sessions, {sum(r['signs'] for r in rows)} signs found by the continuous cutting in {sum(r['seconds'] for r in rows):.0f} s of recording; "
          f"{sum(r['added'] for r in rows)} written by the game (top-1 >= the threshold), {sum(r['unsure'] for r in rows)} left as unsure; "
          f"mean top-1 confidence {np.mean(allc):.2f}; length of a sign (after the trim) mean {np.mean(alld):.1f} s, median {np.median(alld):.1f} s, "
          f"{sum(d < 0.8 for d in alld)} of them shorter than 0.8 s (the first versions measured 3.4 s per sign in the sentence windows, the dataset 1.1-1.5 s); "
          f"{sum(r['mirror'] for r in rows)} signs were read mirrored.", "",
          "| session | seconds | signs | written | unsure | the game wrote on its own | the text at the end (after the player's edits) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['file'].split('_free_')[0]} | {r['seconds']:.0f} | {r['signs']} | {r['added']} | {r['unsure']} | {' '.join(r['auto']) or '-'} | {' '.join(r['final']) or '-'} |")
    withref = [r for r in rows if r["ref"]]
    md.append("")
    if not withref:
        md += ["**Word accuracy, exact sentences and WER cannot be computed yet: the file of a session does not know which sentence the player meant.** Write them into "
               "`docs/evidence/free_references.json` as `{\"<time of the session, e.g. 20261231_153728>\": [\"<word id>\", ...]}` (the word ids of the sentence, in order; a session that was "
               "only a false start can be left out) and run this script again."]
    else:
        words = sum(len(r["ref"]) for r in withref)
        ops = np.array([sent.wer(r["ref"], r["auto"])[1:] for r in withref]).sum(0)
        opsf = np.array([sent.wer(r["ref"], r["final"])[1:] for r in withref]).sum(0)
        md += [f"With a reference: {len(withref)} sessions, {words} words.", "",
               "| | the game on its own | with the player's edits |", "|---|---|---|",
               f"| exact sentence | {rate(sum(r['auto'] == r['ref'] for r in withref), len(withref))} | {rate(sum(r['final'] == r['ref'] for r in withref), len(withref))} |",
               f"| WER | {100 * ops.sum() / words:.1f}% (S {ops[0]}, D {ops[1]}, I {ops[2]}) | {100 * opsf.sum() / words:.1f}% (S {opsf[0]}, D {opsf[1]}, I {opsf[2]}) |",
               f"| signs found = words | {rate(sum(r['signs'] == len(r['ref']) for r in withref), len(withref))} | |",
               f"| words right (N - substitutions - deletions, aligned) | {rate(words - ops[0] - ops[1], words)} | {rate(words - opsf[0] - opsf[1], words)} |"]
        few = [r for r in withref if len(r["auto"]) <= len(r["ref"])]           # sessions without extra signs (no preparing / false movements before the sentence)
        if few and len(few) < len(withref):
            o2 = np.array([sent.wer(r["ref"], r["auto"])[1:] for r in few]).sum(0)
            w2 = sum(len(r["ref"]) for r in few)
            md += ["", f"Without the sessions that found MORE signs than the sentence has words (the player was preparing / moving the hands before): {len(few)} sessions, {w2} words, "
                   f"the game on its own: exact {rate(sum(r['auto'] == r['ref'] for r in few), len(few))}, WER {100 * o2.sum() / w2:.1f}% (S {o2[0]}, D {o2[1]}, I {o2[2]})."]
        md += ["", "For comparison (section 1b, the same player, the signs are the windows of the word-by-word sentences, not a continuous recording): exact sentences 6/12 -> 7/12 and WER 23.5% -> 14.7% before / after "
               "the trim and the 40% threshold. The free translation here is the continuous cutting of a real camera, one session per sentence, so the two are not the same measurement: "
               "the sessions are few (the references are what the player said was meant)."]
    return md


# ----------------------------------------------------------------------------- the report
def summarise(rows, boundary=True):
    N = len(rows)
    words = sum(r["n"] for r in rows)
    wsum = lambda key: sum(sum(r[key]) for r in rows)
    ops = np.array([r["wer"][1:] for r in rows]).sum(0)
    ops_all = np.array([r["wer_all"][1:] for r in rows]).sum(0)
    s = dict(
        N=N, words=words,
        count=rate(sum(r["count_ok"] for r in rows), N),
        fewer=sum(r["m"] < r["n"] for r in rows), more=sum(r["m"] > r["n"] for r in rows),
        top1=rate(wsum("top1"), words), accepted=rate(wsum("accepted"), words),
        passed=rate(sum(r["passed"] for r in rows), N), all_ok=rate(sum(r["all_ok"] for r in rows), N),
        exact=rate(sum(r["exact"] for r in rows), N), exact_all=rate(sum(r["exact_all"] for r in rows), N),
        wer=f"{100 * ops.sum() / words:.1f}% (S {ops[0]}, D {ops[1]}, I {ops[2]})", wer_all=f"{100 * ops_all.sum() / words:.1f}% (S {ops_all[0]}, D {ops_all[1]}, I {ops_all[2]})")
    ops50 = np.array([r["wer50"][1:] for r in rows]).sum(0)
    s.update(exact50=rate(sum(r["exact50"] for r in rows), N), wer50=f"{100 * ops50.sum() / words:.1f}% (S {ops50[0]}, D {ops50[1]}, I {ops50[2]})")
    if boundary and "covered" in rows[0]:
        s["covered"] = rate(sum(sum(r["covered"]) for r in rows), words)
        s["stray"] = sum(r["stray"] for r in rows)
    if "oracle" in rows[0]:
        s["o_top1"] = rate(sum(sum(r["oracle"]["top1"]) for r in rows), words)
        s["o_acc"] = rate(sum(sum(r["oracle"]["accepted"]) for r in rows), words)
        s["o_exact"] = rate(sum(r["oracle"]["exact"] for r in rows), N)
        s["o_all"] = rate(sum(r["oracle"]["all_ok"] for r in rows), N)
        # what independent words would give: the product of the isolated top-1 per sentence
        iso = {}
        for r in rows:
            for w, ok in zip(r["ids"], r["oracle"]["top1"]):
                iso.setdefault(w, []).append(ok)
        s["pred_exact"] = f"{100 * np.mean([np.prod([np.mean(iso[w]) for w in r['ids']]) for r in rows]):.1f}%"
    return s


def md_table(summary_by_col, rows_spec):
    cols = list(summary_by_col)
    out = ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for label, key in rows_spec:
        out.append(f"| {label} | " + " | ".join(str(summary_by_col[c].get(key, "-")) for c in cols) + " |")
    return "\n".join(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", default=str(ROOT / "sentence_recordings"))
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    ap.add_argument("--no-simulation", action="store_true")
    ap.add_argument("--attempts", default=str(ROOT / "game_attempts"), help="the sentence attempts the game saved (replayed before / after the trim)")
    ap.add_argument("--attempts-checkpoint", default=str(FINAL_CKPT), help="the model of the game (the final one: the player of the attempts is unseen by it as well)")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--reps", type=int, default=6, help="simulated recordings per sentence and gap")
    ap.add_argument("--gaps", type=int, nargs="+", default=[4, 8, 12, 24], help="frames of 'hands down' between the signs of the simulation (30 per second)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "sentence_eval.md"))
    a = ap.parse_args()
    e = make_engine(a.checkpoint)
    ck = Path(a.checkpoint)
    md = ["# Sentences: segmentation, words, whole sentences and WER", "",
          f"Made by `scripts/sentence_eval.py` (the code of the game replayed without a camera). Model: `{ck.parent.name}/{ck.name}`"
          " (holdout_03: trained on persons 01 and 02, so person 03 is unseen). No training happens here.", "",
          "Definitions: **signs found = words**: the automatic cutting found exactly as many signs as the sentence has words. **Word accepted**: the star rule of the game "
          f"(the word is within the top {e.cfg.one_star_top_k} of its sign; the signs are matched to the words in order, `sentences.align`). **Sentence passed**: at least "
          f"half of the words accepted. **All accepted**: every word accepted. **Free translation**: the top-1 of every sign, written only when its probability is >= the threshold of the game (`free_min_conf`, 40%; it was 50%); "
          "**exact** = the written sentence is the right one; **WER** = (substitutions + deletions + insertions) / words of the reference. Intervals: 95% Wilson.", ""]
    rec = load_recordings(a.recordings)
    md += ["## 1. Real recordings (sentence_recordings/)", ""]
    if not rec:
        md += [f"No recording yet in `{Path(a.recordings).relative_to(ROOT) if Path(a.recordings).is_relative_to(ROOT) else a.recordings}`. Record sentences in the game "
               "(map of the sentences world -> \"وضع التسجيل للقياس\" -> tap a sentence), then run this script again: the table below is filled by the real numbers. "
               "**Until then the numbers of this file come from the simulation of section 2 only.**", ""]
    else:
        rows = []
        for r in rec:
            ids = r["ids"]
            level = r["level"]
            frames = frames_of(r["d"])
            res = judge(e, frames, ids, level, r["wh"])
            res.update(file=r["file"], ids=ids, person=r["person"])
            rows.append(res)
        s = summarise(rows, boundary=False)
        md += [f"{len(rows)} recordings, {s['words']} words, persons: {sorted({str(r['person']) for r in rows})}.", "",
               md_table({"real": s}, [("signs found = words", "count"), ("word: top-1 in its place", "top1"), ("word accepted (game rule)", "accepted"), ("sentence passed", "passed"),
                                      ("sentence: all words accepted", "all_ok"), ("free translation: exact sentence", "exact"), ("free translation: WER (>= threshold)", "wer"),
                                      ("free translation: WER (no threshold)", "wer_all")]), "",
               f"Recordings with fewer signs than words: {s['fewer']}, with more: {s['more']}.", ""]
    if not a.no_replay:
        files = sorted(f for f in glob.glob(str(Path(a.attempts) / "*_s??_*.npz")))
        md += ["## 1b. The sentence attempts of the player (game_attempts/): before / after the trim and the 40% threshold", ""]
        if not files:
            md += ["No sentence attempt in the folder.", ""]
        else:
            er = make_engine(a.attempts_checkpoint)
            cols = {}
            for label, trim, conf in [("before (no trim, 50%)", False, 0.5), ("trim only (50%)", True, 0.5), ("threshold only (no trim, 40%)", False, 0.4), ("after (trim + 40%)", True, 0.4)]:
                cols[label] = summarise_replay(replay_attempts(er, a.attempts, trim, conf, files))
                print("replay", label, cols[label]["top1"], cols[label]["exact"], flush=True)
            c0 = next(iter(cols.values()))
            md += [f"{c0['sentences']} attempts, {c0['words']} words, one player, the final model (`{Path(a.attempts_checkpoint).parent.name}`); the signs are the windows the game cut (`signs_untrimmed` of the file; "
                   "older files have only `signs`, which were not trimmed). The numbers are small: one word is 3% of the table.", "",
                   md_table(cols, [("word: top-1 in its place", "top1"), ("word accepted (game rule, top 3)", "accepted"), ("sentence: all words accepted", "all_ok"),
                                   ("free translation: exact sentence", "exact"), ("free translation: WER", "wer"), ("mean length of a sign", "dur")]), "",
                   "The free translation is replayed on the signs of the sentence windows (not on a continuous recording): it is optimistic. Free translation sessions are saved from now on "
                   "(`game_attempts/free_translation/`), so a real number can be measured from them.", ""]
            h = trim_harm_check(make_engine(a.checkpoint))
            md += ["### Does the trim hurt clean dataset signs?", "",
                   f"{h['clips']} clips of person 03 (unseen by holdout_03), the words of the 15 sentences, with and without the trim: top-1 {h['no_trim'][0]}/{h['no_trim'][2]} -> {h['trim'][0]}/{h['trim'][2]}, "
                   f"accepted {h['no_trim'][1]}/{h['no_trim'][2]} -> {h['trim'][1]}/{h['trim'][2]}; the trim cut {h['cut']} clips; mean length {h['len_no']:.0f} -> {h['len_trim']:.0f} frames.", ""]
    fdir = Path(a.attempts) / "free_translation"
    if not a.no_replay and fdir.exists() and list(fdir.glob("*_free_*.npz")):
        refp = ROOT / "docs" / "evidence" / "free_references.json"
        refs = json.loads(refp.read_text(encoding="utf-8")) if refp.exists() else {}
        md += ["## 1c. Free translation sessions of the player (game_attempts/free_translation/): the real continuous cutting", ""] + free_report(free_sessions(fdir, refs)) + [""]
    sim_cols = {}
    if not a.no_simulation:
        for g in a.gaps:
            rows = simulate(e, g, a.reps, a.seed)
            sim_cols[f"gap {g} frames ({g / FPS:.2f} s)"] = summarise(rows)
            print(f"simulation gap {g}: {len(rows)} sentences", flush=True)
        md += ["## 2. Simulation from the dataset (person 03, unseen by the model)", "",
               f"{a.reps} simulated recordings of each of the {len(e.sentence_world.words)} sentences per gap: the clips of person 03 of its words one after the other, 20 frames of hands down before the first "
               "and `gap` frames between the signs and after the last. **This is easier than a camera**: the clips are clean, the resting frames perfect and the pause exactly as long as asked. "
               "The gap is the time the player keeps the hands down between two words (the game cuts a sign after 6 frames = 0.2 s with both hands low).", "",
               md_table(sim_cols, [("sentences", "N"), ("words", "words"), ("signs found = words", "count"), ("every word covered by a sign (IoU >= 0.5)", "covered"), ("stray signs (no word)", "stray"),
                                   ("word: top-1 in its place", "top1"), ("word accepted (game rule)", "accepted"), ("sentence passed", "passed"), ("sentence: all words accepted", "all_ok"),
                                   ("free: exact sentence (threshold 40%)", "exact"), ("free: WER (threshold 40%)", "wer"), ("free: exact sentence (old threshold 50%)", "exact50"), ("free: WER (old threshold 50%)", "wer50"), ("free: exact sentence (no threshold)", "exact_all"), ("free: WER (no threshold)", "wer_all")]), "",
               "### Oracle: the signs are the true clips (no cutting)", "",
               md_table({"oracle": next(iter(sim_cols.values()))}, [("word: top-1", "o_top1"), ("word accepted (game rule)", "o_acc"), ("sentence: all words top-1 (free translation, no threshold)", "o_exact"),
                                                                    ("sentence: all words accepted", "o_all"), ("product of the isolated top-1 of the words of a sentence (prediction)", "pred_exact")]), ""]
    if sim_cols:
        cols = list(sim_cols.items())
        pct = lambda v: v.split(" ")[0]
        md += ["## Findings of this run (simulation)", "",
               "- Signs found = words: " + "; ".join(f"{k.split(' (')[0]}: {pct(v['count'])}" for k, v in cols) + ". A pause of 4 frames (0.13 s) is shorter than the 6 frames the cutting needs to end a sign, so the words are joined.",
               "- From a pause of 8 frames (0.27 s) the numbers do not change any more: the cutting needs only a short pause when the hands really go down.",
               f"- The cutting costs recognition: with the true signs (oracle) the top-1 of the words is {pct(cols[-1][1]['o_top1'])}, with the signs found it is {pct(cols[-1][1]['top1'])} (the word accepted by the game rule: "
               f"{pct(cols[-1][1]['accepted'])}, because within the top 3 is forgiving). The signs found cover the true sign (IoU >= 0.5) for {pct(cols[-1][1]['covered'])} of the words: the cut is sometimes shorter than the sign.",
               f"- Free translation (written when >= 40% sure): exact sentence {pct(cols[-1][1]['exact'])}, WER {cols[-1][1]['wer'].split(' (')[0]}; most errors are deletions (a sign under the threshold is not written).", ""]
    if sim_cols:
        md += ["## What changed since the first version of this file", "",
               "- **The trim** (cutting the hands rising / the wait with the hands up / the hands going down off every sign of a word window and of the free translation) and **the free translation threshold 50% -> 40%**: "
               "measured on the player's own attempts in section 1b (the table there has all four combinations). The simulation of this section is a continuous recording: the trim does not touch it, only the threshold does (rows \"threshold 40%\" and \"old threshold 50%\").",
               "- **The free translation of the simulation now picks the clearer of the two orientations (as played / mirrored), like the game does** (Engine._free_sign), where the first version of this file used the sign as played. "
               "On clean dataset clips no mirroring is needed, so a mirrored guess that is only more confident costs accuracy here (free exact sentence 62.2% and WER 20.6% in the first version at the same gaps, 8 frames and more). "
               "These numbers are therefore not comparable with the first version; the player's attempts (section 1b) are the ones that matter, and there the clearer orientation helps (6/12 against 5/12 exact sentences).", ""]
    md += ["## Reading", "",
           "- The words of the 15 sentences are the ones the model knows best (84-100% in the three folds), so their accuracy is higher than the 76% top-1 of all 151 words on a new person.",
           "- The simulation separates two errors: the cutting (rows \"signs found\", \"covered\", \"stray\") and the recognition (the oracle). The gap between the oracle and a gap column is the cost of the automatic cutting.",
           "- A pause shorter than the 6 frames the cutting needs to end a sign joins two words into one sign (fewer signs than words); the table shows how this changes with the pause.",
           "- Not covered by the simulation: a live camera (3.5x longer signs than the dataset, see `game_attempts_analysis.md`), extra movements between the words, the position of the hands at rest, other people, "
           "the hand side of the player. The real recordings are the numbers to quote."]
    Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
