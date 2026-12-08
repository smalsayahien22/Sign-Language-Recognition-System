"""Validation of the automatic sign segmentation of live_demo.py on videos that were NOT used to set its thresholds.

  python scripts/validate_demo.py [--n 20] [--seed 2026] [--out docs/evidence/demo_validation.md]

Videos: person 03 (all 2,457 videos, unseen by the holdout_03 model), distinct words, one video each, excluding every video that
was looked at while the thresholds were set (see USED below). For each video the demo code (live_demo.run, default thresholds)
is run in --mode auto and --mode whole.
Detection: exactly one segment = correct; none = missed; two or more = split.
Recognition (auto): correct only when exactly one segment was found and its top-1 is the true word.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import live_demo  # noqa: E402

HOLDOUT_CKPT = ROOT / "outputs/runs/holdout_03_cnn_transformer_noflip_s0/best.pt"
FINAL_CKPT = ROOT / "outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt"
TUNING_VIDEO = "03/train/0198/03_03_0198_(18_12_17_15_56_42)_c.mp4"      # the "brother" video on which the thresholds were fixed


def demo_check_picks(rels, seed):
    """The 5 videos of the earlier manual demo checks (same selection code as that check)."""
    rng = random.Random(seed)
    words = sorted({r.split("/")[2] for r in rels})
    out = []
    for w in rng.sample(words, 5):
        out.append(rng.choice([r for r in rels if r.split("/")[2] == w]))
    return out


def used_videos(sp):
    h3, off = sp["folds"]["holdout_03"]["test"], sp["official_dedup"]
    used = {TUNING_VIDEO}
    used |= set(h3[::40][:60])                       # finger-motion speed statistics
    used |= set(off["test"][::12][:200])             # hand height statistics (resting vs signing hand)
    used |= set(off["train"][::90][:150])            # sweep of raise level / motion / still frames
    for seed in (7, 11):                             # first manual checks of the demo (holdout_03 model)
        used |= set(demo_check_picks(h3, seed))
    used |= set(demo_check_picks(off["test"], 5))    # check of the final model
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "demo_validation.md"))
    a = ap.parse_args()
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    pool_all = [r for r in sp["folds"]["holdout_03"]["test"] if r.startswith("03/")]
    used = used_videos(sp)
    pool = [r for r in pool_all if r not in used]
    rng = random.Random(a.seed)
    words = sorted({r.split("/")[2] for r in pool})
    pick = []
    for w in rng.sample(words, a.n):
        pick.append(rng.choice([r for r in pool if r.split("/")[2] == w]))
    assert not set(pick) & used and len({r.split("/")[2] for r in pick}) == a.n

    rows = []
    for rel in pick:
        vid = config.karsl_dir() / rel
        cap = cv2.VideoCapture(str(vid))
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        truth = rel.split("/")[2]
        row = dict(rel=rel, truth=truth, frames=nfr)
        for tag, ck in (("holdout", HOLDOUT_CKPT), ("final", FINAL_CKPT)):
            for mode in ("auto", "whole"):
                res = live_demo.run(live_demo.parse_args(["--checkpoint", str(ck), "--video", str(vid), "--mode", mode,
                                                          "--no-display", "--min-conf", "0.0"]))
                row[f"{tag}_{mode}"] = res
        rows.append(row)

    def det(r):
        n = len(r["holdout_auto"])
        return "correct" if n == 1 else ("missed" if n == 0 else f"split ({n})")

    n_ok = sum(det(r) == "correct" for r in rows)
    n_miss = sum(det(r) == "missed" for r in rows)
    n_split = len(rows) - n_ok - n_miss
    cov = sorted(sum(s["frames"] for s in r["holdout_auto"]) / r["frames"] for r in rows if r["holdout_auto"])

    def auto_right(r, tag):
        s = r[f"{tag}_auto"]
        return len(s) == 1 and s[0]["top3"][0][0] == r["truth"]

    def whole_right(r, tag):
        s = r[f"{tag}_whole"]
        return bool(s) and s[0]["top3"][0][0] == r["truth"]

    cnt = lambda f, tag: sum(f(r, tag) for r in rows)
    both_ok = sum(auto_right(r, "holdout") and whole_right(r, "holdout") for r in rows)
    L = ["# Demo validation: automatic segmentation on 20 new videos of person 03", "",
         "Made by `scripts/validate_demo.py` (the demo code `live_demo.run` with its default thresholds, `--min-conf 0` so every segment is classified).", "",
         "## Honest note about the thresholds",
         "- The auto-segmentation thresholds (finger-aware motion signal, `raise_level` 0.7, `move_thr` 0.01, `still_frames` 20) were **fixed after a failure "
         "on one video, the sign \"brother\" (0198, `" + TUNING_VIDEO + "`)**, where only the fingers move; they were then calibrated on statistics of "
         "stored KArSL features (a few hundred videos of all persons).",
         "- The 20 videos below are **separate from that video and from every video used for the calibration or for the earlier manual checks** "
         "(the code asserts this; the exclusion rules are the `USED` selection in the script). One video per word, 20 different words, person 03.",
         "- Recognition numbers use the **holdout_03 model** (trained on persons 01 and 02 only, so person 03 is unseen). The final model has seen every "
         "video of person 03 in training, so its numbers are only a sanity check of the pipeline.",
         "- KArSL clips contain only the sign (no resting phase before or after), so this is an easier segmentation task than a live camera; "
         "it was not tested with a live camera.", "",
         "## Result", "",
         "| | count (of %d) |" % len(rows), "|---|---|",
         f"| signs detected correctly (exactly one segment) | **{n_ok}** |",
         f"| missed (no segment) | {n_miss} |", f"| split into two or more segments | {n_split} |",
         f"| words recognised correctly, **auto** mode (one segment and top-1 = true word), holdout_03 model | **{cnt(auto_right, 'holdout')}** |",
         f"| words recognised correctly, **whole** video, holdout_03 model | **{cnt(whole_right, 'holdout')}** |",
         f"| both correct | {both_ok} |",
         f"| (sanity) final model: auto / whole | {cnt(auto_right, 'final')} / {cnt(whole_right, 'final')} (person 03 was in its training data) |", "",
         f"Segment coverage (frames of the segment / frames of the video) over the {len(cov)} videos with a segment: "
         f"min {cov[0]:.2f}, median {cov[len(cov) // 2]:.2f}, max {cov[-1]:.2f}. Whole video = 1.00 by definition.", "",
         "## Per video (holdout_03 model)", "",
         "| # | word | video | frames | segmentation | segment frames | auto top-1 | whole top-1 |", "|---|---|---|---|---|---|---|---|"]
    top = lambda s: (f"{names[s[0]['top3'][0][0]][1]} {s[0]['top3'][0][1] * 100:.0f}%" if s else "-")
    for i, r in enumerate(rows, 1):
        w = names[r["truth"]]
        mark = lambda ok: "OK" if ok else "wrong"
        L.append(f"| {i} | {r['truth']} {w[1]} | `{Path(r['rel']).name}` | {r['frames']} | {det(r)} | "
                 f"{', '.join(str(s['frames']) for s in r['holdout_auto']) or '-'} | {top(r['holdout_auto'])} ({mark(auto_right(r, 'holdout'))}) | "
                 f"{top(r['holdout_whole'])} ({mark(whole_right(r, 'holdout'))}) |")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[L.index('## Result'):L.index('## Per video (holdout_03 model)')]))


if __name__ == "__main__":
    main()
