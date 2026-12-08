"""Compare live recordings (live_demo.py --record DIR --label 0160) with the dataset videos of the SAME word.

  python scripts/compare_live_vs_dataset.py --recordings DIR [--word 0160] [--checkpoint best.pt] [--out report.md]

Per recording and for the dataset (all persons, train+test videos of the word; median [p10-p90]):
frames, fps, duration, frames after resampling to 30 fps, detection rate of each hand (after the nearest-wrist assignment, before the wrist
filter), which hand moves more (longer pose-wrist path), shoulder width in pixels and relative to the frame width, and the range / path of
the moving wrist in shoulder widths. A recording is flagged where it is outside the dataset's p10-p90 range. With --checkpoint the top-3
of every recording is shown without and with the resampling to 30 fps.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import prepare_data as pp  # noqa: E402


def metrics(d, live):
    """d: dict-like with the format-2 arrays. live: use the timestamps (resample) for the preprocessing."""
    pose, wh = d["pose"], np.array(d["frame_wh"], float)
    T = len(pose)
    ts = np.asarray(d["timestamps"], float) if (live and "timestamps" in d) else None
    fps = float(d["fps"]) if "fps" in d else 30.0
    if ts is not None and ts[-1] > ts[0]:
        fps = (T - 1) / (ts[-1] - ts[0])
    ok = (pose[:, pp.L_SH, 3] > pp.SHOULDER_VIS_MIN) & (pose[:, pp.R_SH, 3] > pp.SHOULDER_VIS_MIN) & np.asarray(d["pose_found"], bool)
    sh_px = np.linalg.norm((pose[:, pp.L_SH, :2] - pose[:, pp.R_SH, :2]) * wh, axis=1)
    sh_px = float(np.median(sh_px[ok])) if ok.any() else float("nan")
    s = pp.preprocess_arrays(pose, d["hands"], d["hand_found"], d["frame_wh"], d["pose_found"],
                             d["hand_label"] if "hand_label" in d else None, timestamps=ts)
    if s is None:
        return None
    wr = s["pose"][:, [pp.L_WR, pp.R_WR]]                              # (T30, 2 hands, xy) in shoulder widths
    step = np.abs(np.diff(wr, axis=0)).sum(axis=2)                      # (T30-1, 2)
    path = step.sum(0)
    mv = int(np.argmax(path))
    T30 = len(s["pose"])
    return dict(frames=T, fps=fps, duration=(ts[-1] - ts[0]) if ts is not None else (T - 1) / fps, frames_30=T30,
                found_L=float(s["found_assigned"][:, 0].mean() * 100), found_R=float(s["found_assigned"][:, 1].mean() * 100),
                moving="L" if mv == 0 else "R", shoulder_px=sh_px, shoulder_rel=sh_px / wh[0] * 100,
                range_x=float(np.ptp(wr[:, mv, 0])), range_y=float(np.ptp(wr[:, mv, 1])),
                path=float(path[mv]), path_per_s=float(path[mv] / max(T30 / 30.0, 1e-6)))


COLS = [("frames", "frames (raw)", "{:.0f}"), ("fps", "fps", "{:.1f}"), ("duration", "duration s", "{:.2f}"),
        ("frames_30", "frames at 30 fps", "{:.0f}"), ("found_L", "left hand found %", "{:.0f}"),
        ("found_R", "right hand found %", "{:.0f}"), ("shoulder_px", "shoulder width px", "{:.0f}"),
        ("shoulder_rel", "shoulder width % of frame", "{:.1f}"), ("range_x", "wrist range x (sw)", "{:.2f}"),
        ("range_y", "wrist range y (sw)", "{:.2f}"), ("path", "wrist path (sw)", "{:.2f}"),
        ("path_per_s", "wrist path per s (sw/s)", "{:.2f}")]


def load_recording(f, whole=False):
    """One .npz of live_demo --record or of the game (game_attempts/): arrays, word, and only the CUT SIGN (the 'segment' stored by the game)
    unless whole=True."""
    z = dict(np.load(f))
    word = str(z.get("label", "")) or str(z.get("target", "")) or None
    if not whole and "segment" in z:
        i0, i1 = [int(v) for v in z["segment"]]
        for k in ("pose", "hands", "hand_found", "hand_label", "hand_score", "pose_found", "timestamps"):
            if k in z:
                z[k] = z[k][i0:i1]
    return z, word


def dataset_stats(word, cache={}):
    if word not in cache:
        ds = [m for m in (metrics(np.load(f), False) for f in sorted(config.features_dir().glob(f"*/*/{word}/*.npz"))) if m]
        cache[word] = (ds, {k: np.nanpercentile([m[k] for m in ds], [10, 50, 90]) for k, _, _ in COLS},
                       np.mean([m["moving"] == "L" for m in ds]) * 100)
    return cache[word]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", required=True, help="folder with .npz files (live_demo --record DIR, or game_attempts/)")
    ap.add_argument("--word", default=None, help="class id (default: the label / target stored in each recording)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--whole", action="store_true", help="use the whole recording, not only the cut sign (game attempts)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(Path(a.recordings).glob("*.npz"))
    if not files:
        sys.exit(f"no .npz in {a.recordings}")
    recs = []
    for f in files:
        z, w = load_recording(f, a.whole)
        recs.append((f, z, a.word or w))
    if any(w is None for _, _, w in recs):
        sys.exit("a recording has no word: give --word 0160 or record with --label")
    allnames = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
    L = [f"# Live recordings vs dataset ({len(recs)} recordings, {len({w for _, _, w in recs})} word(s))", "",
         "Dataset cells: median [p10 - p90] over all unique videos of the same word (all persons). `frames at 30 fps` = frames after the "
         "resampling by the timestamps (live) / unchanged (dataset). Recordings of the game: only the cut sign is compared (`--whole` = everything).", ""]
    summary, per_word, model_rows = [], {}, []
    if a.checkpoint:
        import live_demo as ld
        model, classes = ld.load_model(a.checkpoint)
    for word in sorted({w for _, _, w in recs}):
        names = allnames.get(word, ["", word])
        ds, q, ds_mv = dataset_stats(word)
        L += [f"## Word {word} {names[0]} ({names[1]}): {sum(1 for _, _, w in recs if w == word)} recording(s) vs {len(ds)} dataset videos", "",
              "| | " + " | ".join(c[1] for c in COLS) + " | moving hand |", "|---|" + "---|" * (len(COLS) + 1),
              "| **dataset** | " + " | ".join(f"{c[2].format(q[c[0]][1])} [{c[2].format(q[c[0]][0])} - {c[2].format(q[c[0]][2])}]" for c in COLS)
              + f" | left in {ds_mv:.0f}% of videos |"]
        for f, r, w in recs:
            if w != word:
                continue
            m = metrics(r, True)
            if m is None:
                L.append(f"| {f.name} | no shoulders detected |")
                continue
            L.append(f"| {f.name} | " + " | ".join(c[2].format(m[c[0]]) for c in COLS) + f" | {'left' if m['moving'] == 'L' else 'right'} |")
            summary.append((word, f.name, m, q, ds_mv))
            if a.checkpoint:
                nm = {k: v[1] for k, v in allnames.items()}
                top = lambda x: ld.predict(model, classes, r, 3, resample=x)
                pt = lambda x: next((p for c, p in ld.predict(model, classes, r, len(classes), resample=x) or [] if c == word), 0)
                fmt = lambda t: ", ".join(f"{nm[c]} {p * 100:.0f}%" for c, p in t) if t else "-"
                model_rows.append(f"| `{f.name}` | {fmt(top(False))} | {fmt(top(True))} | {pt(False) * 100:.1f}% / {pt(True) * 100:.1f}% |")
        L.append("")
    # what differs most, over all recordings (each against the dataset of its own word)
    L += ["## What differs most between the recordings and the dataset (all recordings, each against its own word)", "",
          "| measure | recordings outside the dataset p10-p90 | of those: below / above | median recording / median dataset |", "|---|---|---|---|"]
    for k, lab, _ in COLS:
        if k == "frames":
            continue
        vals = [(m[k], q[k]) for _, _, m, q, _ in summary]
        below = sum(v < qq[0] for v, qq in vals)
        above = sum(v > qq[2] for v, qq in vals)
        ratio = np.median([v / qq[1] if qq[1] else np.nan for v, qq in vals])
        L.append(f"| {lab} | {below + above} of {len(vals)} | {below} / {above} | {ratio:.2f} |")
    wrong = sum((m["moving"] == "L") != (mv >= 50) for _, _, m, _, mv in summary)
    L += ["", f"Moving hand: the hand that moves in the dataset (majority) is also the one that moves in {len(summary) - wrong} of {len(summary)} recordings "
          f"({wrong} differ)."]
    if model_rows:
        L += ["", f"## Model output ({Path(a.checkpoint).parent.name})", "", "| recording | without resampling | with resampling to 30 fps | probability of the true word (without / with) |",
              "|---|---|---|---|"] + model_rows
    text = chr(10).join(L) + chr(10)
    out = Path(a.out) if a.out else ROOT / "outputs" / "live_vs_dataset" / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print("report:", out)


if __name__ == "__main__":
    main()
