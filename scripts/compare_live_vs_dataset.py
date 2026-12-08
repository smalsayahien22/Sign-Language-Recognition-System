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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", required=True)
    ap.add_argument("--word", default=None, help="class id (default: the label stored in the recordings)")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(Path(a.recordings).glob("*.npz"))
    if not files:
        sys.exit(f"no .npz in {a.recordings}")
    recs = [dict(np.load(f)) for f in files]
    word = a.word or next((str(r["label"]) for r in recs if str(r.get("label", ""))), None)
    if not word:
        sys.exit("no word: give --word 0160 or record with --label")
    names = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8")).get(word, ["", word])
    ds_files = sorted((config.features_dir()).glob(f"*/*/{word}/*.npz"))
    ds = [m for m in (metrics(np.load(f), False) for f in ds_files) if m]
    ds_mv = np.mean([m["moving"] == "L" for m in ds]) * 100
    q = {k: np.nanpercentile([m[k] for m in ds], [10, 50, 90]) for k, _, _ in COLS}
    live = [(f.name, metrics(r, True)) for f, r in zip(files, recs)]
    L = [f"# Live recordings vs dataset: word {word} {names[0]} ({names[1]})", "",
         f"{len(recs)} live recordings (`{a.recordings}`) vs {len(ds)} dataset videos of the same word (all persons). "
         "Dataset cells: median [p10 - p90]. `frames at 30 fps` = frames after resampling by the timestamps (live) / unchanged (dataset).", "",
         "| | " + " | ".join(c[1] for c in COLS) + " | moving hand |", "|---|" + "---|" * (len(COLS) + 1),
         "| **dataset** | " + " | ".join(f"{c[2].format(q[c[0]][1])} [{c[2].format(q[c[0]][0])} - {c[2].format(q[c[0]][2])}]" for c in COLS)
         + f" | left in {ds_mv:.0f}% of videos |"]
    flags = []
    for name, m in live:
        if m is None:
            L.append(f"| {name} | no shoulders detected |")
            continue
        L.append(f"| {name} | " + " | ".join(c[2].format(m[c[0]]) for c in COLS) + f" | {'left' if m['moving'] == 'L' else 'right'} |")
        for k, lab, _ in COLS:
            lo, hi = q[k][0], q[k][2]
            if k != "frames" and not (lo <= m[k] <= hi):
                flags.append(f"- `{name}`: **{lab}** = {m[k]:.2f} is outside the dataset range [{lo:.2f} - {hi:.2f}]")
        if m["fps"] < 25:
            flags.append(f"- `{name}`: the camera delivered only **{m['fps']:.1f} fps** (dataset 30): the time axis needs the resampling to 30 fps "
                         f"({m['frames']} raw frames -> {m['frames_30']} frames at 30 fps)")
        if (m["moving"] == "L") != (ds_mv >= 50):
            flags.append(f"- `{name}`: the **{'left' if m['moving'] == 'L' else 'right'}** hand moves more; in the dataset it is the "
                         f"{'left' if ds_mv >= 50 else 'right'} hand in {max(ds_mv, 100 - ds_mv):.0f}% of the videos")
    L += ["", "## Where the recordings differ from the dataset", ""] + (flags or ["- nothing outside the dataset's p10-p90 range"])
    if a.checkpoint:
        import live_demo as ld
        model, classes = ld.load_model(a.checkpoint)
        nm = json.loads((ROOT / "models" / "class_names.json").read_text(encoding="utf-8"))
        L += ["", f"## Model output ({Path(a.checkpoint).parent.name})", "", "| recording | without resampling | with resampling to 30 fps | probability of the true word (without / with) |",
              "|---|---|---|---|"]
        fmt = lambda r: ", ".join(f"{nm[c][1]} {p * 100:.0f}%" for c, p in r) if r else "-"
        for (name, m), r in zip(live, recs):
            r0, r1 = ld.predict(model, classes, r, 3, resample=False), ld.predict(model, classes, r, 3, resample=True)
            pt = lambda x: next((p for c, p in ld.predict(model, classes, r, len(classes), resample=x) if c == word), 0) if r0 else 0
            L.append(f"| `{name}` | {fmt(r0)} | {fmt(r1)} | {pt(False) * 100:.1f}% / {pt(True) * 100:.1f}% |")
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else ROOT / "outputs" / "live_vs_dataset" / f"report_{word}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)
    print("report:", out)


if __name__ == "__main__":
    main()
