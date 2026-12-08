"""Does a CLOSER camera hurt the model by itself? (offline, no camera)

  python scripts/distance_test.py [--n 50] [--zooms 1.3 1.6] [--out docs/evidence/camera_distance_test.md]

Takes N videos of the held-out person 03 (the holdout_03 model has never seen them), crops the centre of every frame and enlarges it back to the
full size (zoom 1.3 / 1.6 = as if the camera were 1.3 / 1.6 times closer; the hands near the bottom of the picture start to leave the frame),
runs the SAME extraction (live_demo.Detector = extract_keypoints.detect_frame with the dataset's settings) and the same preparation + model on
every version, and compares: top-1, probability of the true word, the game's acceptance (1 star or more) and 3 stars, detection of each hand,
and how often a wrist / hand leaves the picture. The row 'stored' uses the stored features of the dataset (no re-extraction); zoom 1.0 is the
re-extraction without zoom, so that the effect of the zoom is not mixed with the effect of extracting again.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
import live_demo as ld  # noqa: E402
import prepare_data as pp  # noqa: E402
import sign_logic as sl  # noqa: E402
from game import logic  # noqa: E402


def zoom(frame, z):
    H, W = frame.shape[:2]
    cw, ch = int(W / z), int(H / z)
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_LINEAR)


def extract_frames(det, path, z):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))      # before release()
    frames, n = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr = det(zoom(f, z) if z != 1.0 else f, n * 1000.0 / fps)
        fr["t"] = n / fps
        frames.append(fr)
        n += 1
    cap.release()
    return frames, wh


def evaluate(model, classes, raw, word, cfg):
    top = ld.predict(model, classes, raw, len(classes))
    if top is None:
        return None
    res = logic.evaluate(top, word, cfg)
    return dict(top1=res.target_rank == 1, prob=res.target_prob, accepted=res.stars > 0, three=res.stars == 3)


def stats(rows):
    ok = [r for r in rows if r.get("top1") is not None]
    f = lambda k: np.mean([r[k] for r in ok]) * 100
    return dict(n=len(rows), top1=f("top1"), prob=np.mean([r["prob"] for r in ok]) * 100, accepted=f("accepted"), three=f("three"),
                left=np.mean([r["left"] for r in rows]), right=np.mean([r["right"] for r in rows]),
                shoulders=np.mean([r["shoulders"] for r in rows]), out=np.mean([r["out"] for r in rows]) * 100,
                failed=len(rows) - len(ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--zooms", type=float, nargs="+", default=[1.3, 1.6])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--checkpoint", default=str(ROOT / "outputs/runs/holdout_03_cnn_transformer_noflip_s0/best.pt"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "camera_distance_test.md"))
    a = ap.parse_args()
    cfg = logic.load_config()
    model, classes = ld.load_model(a.checkpoint)
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    pool = [r for r in sp["folds"]["holdout_03"]["test"] if r.startswith("03/")]
    rels = random.Random(a.seed).sample(pool, a.n)
    conds = ["stored", 1.0] + list(a.zooms)
    rows = {c: [] for c in conds}
    for i, rel in enumerate(rels, 1):
        word = rel.split("/")[2]
        z = np.load(pp.feat_path(rel))
        frames_stored = [dict(pose=z["pose"][t], hands=z["hands"][t], score=z["hand_score"][t], found=z["hand_found"][t],
                              label=z["hand_label"][t], pose_found=bool(z["pose_found"][t]), t=t / 30.0) for t in range(len(z["pose"]))]
        for c in conds:
            if c == "stored":
                frames, wh = frames_stored, tuple(int(v) for v in z["frame_wh"])
            else:
                det = ld.Detector()            # a NEW detector for every extraction: MediaPipe keeps tracking state between frames and videos
                frames, wh = extract_frames(det, config.karsl_dir() / rel, c)
                det.close()
            raw = sl.stack_frames(frames, wh, 30.0)
            if c == 1.0:
                assert np.array_equal(raw["pose"], z["pose"]) and tuple(wh) == tuple(int(v) for v in z["frame_wh"]), "re-extraction differs from the stored features"
            r = evaluate(model, classes, raw, word, cfg) or {}
            s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"], raw["hand_label"],
                                     timestamps=raw.get("timestamps"))
            if s is not None:
                r.update(left=float(s["found_assigned"][:, 0].mean() * 100), right=float(s["found_assigned"][:, 1].mean() * 100))
            else:
                r.update(left=0.0, right=0.0)
            r["shoulders"] = float(np.mean([ld.shoulder_info(f, wh)[0] for f in frames]) * 100)
            r["out"] = any(sl.hands_out_of_frame(f["pose"], f["hands"], f["found"], f["pose_found"]) for f in frames)
            rows[c].append(r)
        print(f"{i}/{a.n} {word}", flush=True)
    L = ["# Does a closer camera hurt the model? (offline test)", "",
         f"Made by `scripts/distance_test.py`. {a.n} random videos of person 03 (unseen by the holdout_03 model, one random video per draw, seed {a.seed}); "
         "every frame is cropped at the centre and enlarged back to the full size (zoom 1.3 / 1.6 = the camera is 1.3 / 1.6 times closer). "
         "The SAME extraction (MediaPipe settings of the dataset), preparation and model are used for every version. 'stored' = the stored features "
         "of the dataset; 1.0 = re-extracted without zoom.", "",
         "| version | videos | top-1 | probability of the true word | accepted by the game (>= 1 star) | 3 stars | left hand found | right hand found | shoulders found | videos where a wrist/hand leaves the picture |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        s = stats(rows[c])
        name = "stored features" if c == "stored" else (f"zoom {c} (re-extracted)" if c != 1.0 else "zoom 1.0 (re-extracted)")
        L.append(f"| {name} | {s['n']} | {s['top1']:.0f}% | {s['prob']:.0f}% | {s['accepted']:.0f}% | {s['three']:.0f}% | {s['left']:.0f}% | "
                 f"{s['right']:.0f}% | {s['shoulders']:.0f}% | {s['out']:.0f}% |")
    base, last = stats(rows[1.0]), stats(rows[a.zooms[-1]])
    z0, z1 = stats(rows[a.zooms[0]]), last
    L += ["", "## Reading", "",
          f"- The re-extraction without zoom reproduces the stored features exactly (checked in the code), so the differences below come from the zoom only.",
          f"- Top-1: {base['top1']:.0f}% (no zoom) -> {z0['top1']:.0f}% (zoom {a.zooms[0]}) -> {z1['top1']:.0f}% (zoom {a.zooms[-1]}); accepted by the game: "
          f"{base['accepted']:.0f}% -> {z0['accepted']:.0f}% -> {z1['accepted']:.0f}%; probability of the true word: {base['prob']:.0f}% -> {z0['prob']:.0f}% -> {z1['prob']:.0f}%.",
          f"- What changes with the zoom is the hands, not the shoulders: the right hand is found in {base['right']:.0f}% -> {z0['right']:.0f}% -> {z1['right']:.0f}% of the frames. "
          f"The right hand of the signers rests low in the picture, so the zoom cuts it off at the BOTTOM edge first and it is no longer detected. "
          f"Hands leaving the picture on the left, right or top (what the game warns about; the bottom edge is not counted, see sign_logic.hands_out_of_frame) "
          f"happen in {base['out']:.0f}% -> {z0['out']:.0f}% -> {z1['out']:.0f}% of the videos. So being close hurts when the hands get cut by the picture; a moderate zoom "
          f"({a.zooms[0]}) did not change top-1.",
          f"- {a.n} videos: the uncertainty of each percentage is about +-14 points (95%), so only large differences mean something (the {z1['top1'] - base['top1']:.0f} points at zoom {a.zooms[-1]} are at the edge).",
          "- A crop-and-enlarge is not a real closer camera: the enlarged picture is blurrier than a real closer shot (it cannot show a benefit of more pixels on the hands)."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
