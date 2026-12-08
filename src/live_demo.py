"""Live Arabic sign recognition demo (camera or video file) with the trained keypoint model.

  python src/live_demo.py --checkpoint <best.pt> [--names models/class_names.json]            # camera, auto segmentation
  python src/live_demo.py --checkpoint <best.pt> --mode manual                                  # SPACE = start / end of a sign
  python src/live_demo.py --checkpoint <best.pt> --dominant-hand right                          # user signs with the right hand
  python src/live_demo.py --checkpoint <best.pt> --video some.mp4 --mode whole --no-display     # test on a video file

Nothing here re-implements the pipeline: the MediaPipe detection is extract_keypoints.detect_frame with run_extraction.CFG (the
same settings and models as the extraction of the dataset; checked bit-identical on stored features) and the preparation is prepare_data.preprocess_arrays + fix_length (hand
assignment, shoulder normalisation, wrist filter 0.7, length 64).

Direction: the frame that goes into MediaPipe / the model is NOT mirrored, like the dataset. Only the picture on the
screen is mirrored (comfortable like a mirror). The signers of the dataset move mostly their LEFT hand, so
--dominant-hand right (default left) flips the frame horizontally BEFORE MediaPipe for a user who signs with the right hand.

Keys: SPACE start/end of a sign (manual mode) | m switch auto/manual | r calibrate the 'raised' level (hands relaxed) | u undo last word | c clear sentence | q or ESC quit
Segmentation (auto): a sign starts when a hand is raised above --raise-level AND moves, and ends when both hands are low
or the motion stops (all thresholds are options, see --help).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_keypoints as ek  # noqa: E402
import models as M  # noqa: E402
import prepare_data as pp  # noqa: E402
import run_extraction as rx  # noqa: E402  (CFG = the detector confidence settings used for the whole dataset)
import sign_logic as sl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]      # indices inside our 7 saved pose points


# ----------------------------------------------------------------------------- model
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = M.build_model(cfg["model"], cfg["n_classes"], **cfg["model_kwargs"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["classes"]


def load_names(path):
    """{class_id: (arabic, english)}; empty dict when the file is missing (ids are shown instead)."""
    p = Path(path) if path else ROOT / "models" / "class_names.json"
    if not p.exists():
        return {}
    return {k: tuple(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}


@torch.no_grad()
def predict(model, classes, raw, topk=3):
    """raw: arrays of stack_frames(). Returns [(class_id, probability)] or None when the shoulders were never seen."""
    s = pp.preprocess_arrays(raw["pose"], raw["hands"], raw["hand_found"], raw["frame_wh"], raw["pose_found"],
                             raw["hand_label"])
    if s is None:
        return None
    o = pp.fix_length(s)
    x = torch.from_numpy(o["x"])[None]
    fm = torch.from_numpy(o["frame_mask"])[None]
    p = torch.softmax(model(x, fm).float(), dim=1)[0]
    v, i = p.topk(min(topk, len(classes)))
    return [(classes[int(k)], float(q)) for q, k in zip(v, i)]


# ----------------------------------------------------------------------------- detection
class Detector:
    """MediaPipe pose + hands with the extraction settings; timestamps are forced to be strictly increasing."""

    def __init__(self):
        self.hand, self.pose = ek.make_landmarkers(rx.CFG)
        self._last = -1

    def __call__(self, bgr, ts_ms):
        self._last = ts_ms = max(int(ts_ms), self._last + 1)
        p, hh, sc, fd, lb, pf = ek.detect_frame(self.hand, self.pose, bgr, ts_ms)
        return dict(pose=p, hands=hh, score=sc, found=fd, label=lb, pose_found=pf)

    def close(self):
        self.hand.close()
        self.pose.close()


# ----------------------------------------------------------------------------- drawing
_FONT = None


def _font(size):
    from PIL import ImageFont
    for f in ("segoeui.ttf", "tahoma.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def put_text(img, text, xy, size=26, color=(255, 255, 255), arabic=True):
    """Text with Arabic shaping (OpenCV cannot draw Arabic). img BGR, modified in place."""
    from PIL import Image, ImageDraw
    if arabic:
        try:
            import arabic_reshaper
            from bidi.algorithm import get_display
            text = get_display(arabic_reshaper.reshape(str(text)))
        except ImportError:
            pass
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = _font(size)
    x, y = xy
    d.text((x + 1, y + 1), text, font=f, fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=(color[2], color[1], color[0]))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_skeleton(img, fr, flipped_input):
    """Draw the detected points on the RAW frame (the detection may have been made on a flipped copy)."""
    h, w = img.shape[:2]
    fx = (lambda x: 1 - x) if flipped_input else (lambda x: x)
    pt = lambda x, y: (int(fx(x) * w), int(y * h))
    if fr["pose_found"]:
        P = fr["pose"]
        for a, b in POSE_EDGES:
            cv2.line(img, pt(*P[a, :2]), pt(*P[b, :2]), (200, 200, 0), 2)
        for k in range(len(P)):
            cv2.circle(img, pt(*P[k, :2]), 4, (255, 255, 0), -1)
    for k in range(2):
        if fr["found"][k]:
            H = fr["hands"][k]
            col = (0, 200, 255) if k == 0 else (80, 255, 80)
            for a, b in HAND_EDGES:
                cv2.line(img, pt(*H[a, :2]), pt(*H[b, :2]), col, 2)
            for j in range(21):
                cv2.circle(img, pt(*H[j, :2]), 3, (255, 255, 255), -1)


def render(raw, fr, flipped_input, status, top3, sentence_text, names, lang, sentence_words):
    img = raw.copy()
    draw_skeleton(img, fr, flipped_input)
    img = cv2.flip(img, 1)                      # mirror view only for the screen
    h, w = img.shape[:2]
    scale = 960 / w
    img = cv2.resize(img, (960, int(h * scale)))
    h, w = img.shape[:2]
    ar = lang == "ar"
    shade = img.copy()
    cv2.rectangle(shade, (0, 0), (w, 44), (0, 0, 0), -1)
    cv2.rectangle(shade, (w - 330, 44), (w, 44 + 40 * (len(top3) + 1)), (0, 0, 0), -1)
    cv2.rectangle(shade, (0, h - 70), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(shade, 0.55, img, 0.45, 0)
    put_text(img, status, (10, 8), 24, (255, 255, 255), arabic=False)
    put_text(img, "Top 3", (w - 320, 48), 22, (180, 180, 180), arabic=False)
    for i, (cid, p) in enumerate(top3):
        nm = names.get(cid, (cid, cid))[0 if ar else 1]
        put_text(img, f"{p * 100:4.0f}%  {nm}", (w - 320, 48 + 40 * (i + 1)), 26, (255, 255, 255), arabic=ar)
    put_text(img, sentence_text if sentence_words else "...", (12, h - 62), 40, (120, 255, 120), arabic=ar)
    return img


# ----------------------------------------------------------------------------- main loop
def run(args):
    model, classes = load_model(args.checkpoint)
    names = load_names(args.names)
    det = Detector()
    sentence = sl.Sentence(args.min_conf)
    params = sl.AutoParams(args.raise_level, args.move_thr, args.start_frames, args.end_frames, args.still_frames,
                           args.min_frames, args.max_frames, args.pre_roll)
    auto, manual = sl.AutoSegmenter(params), sl.ManualSegmenter(args.min_frames)
    mode = args.mode if args.mode in ("auto", "manual") else "whole"
    flipped = args.dominant_hand == "right"
    src = args.video if args.video else args.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open {'video ' + str(args.video) if args.video else 'camera ' + str(args.camera)}")
    fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if args.video else 30.0
    wh = (int(cap.get(3)), int(cap.get(4)))
    show = not args.no_display
    top3, last_msg, prev_sig, n, t0 = [], "", None, 0, time.monotonic()
    calib = sl.RestCalibrator()
    if args.calibrate and not args.video:
        calib.start()
    whole, results = [], []

    def classify(seg, why):
        nonlocal top3, last_msg
        raw = sl.stack_frames(seg, wh, fps)
        res = predict(model, classes, raw, 3)
        if res is None:
            last_msg = "no shoulders detected"
            return
        top3 = res
        cid, p = res[0]
        added = sentence.add(cid, p)
        nm = names.get(cid, (cid, cid))
        last_msg = f"{nm[1]} ({p * 100:.0f}%)" + ("" if added else " - below threshold, not added")
        print(f"[{why}] {len(seg)} frames -> " + " | ".join(f"{c} {names.get(c, (c, c))[1]} {q * 100:.0f}%" for c, q in res),
              "| added" if added else "| NOT added", flush=True)
        results.append(dict(frames=len(seg), top3=[(c, q) for c, q in res], added=added))

    while True:
        ok, raw = cap.read()
        if not ok:
            break
        ts = (n * 1000.0 / fps) if args.video else (time.monotonic() - t0) * 1000
        n += 1
        fr = det(cv2.flip(raw, 1) if flipped else raw, ts)
        if mode == "whole":
            whole.append(fr)
            seg = None
        else:
            drop, prev_sig, speed = sl.motion_signal(fr["pose"], fr["hands"], fr["found"], wh, prev_sig)
            new_level = calib.push(drop)
            if new_level is not None:
                params.raise_level = new_level
                last_msg = f"calibrated: raise level {new_level:.2f} shoulder widths"
                print(last_msg, flush=True)
            seg = None if calib.running else (auto if mode == "auto" else manual).push(fr, drop, speed)
        if seg:
            classify(seg, mode)
        if show:
            rec = (auto if mode == "auto" else manual).recording if mode != "whole" else True
            status = (f"CALIBRATING: keep both hands relaxed ({len(calib.vals)}/{calib.n})" if calib.running
                      else f"mode: {mode}   {'REC' if rec else 'ready'}   {last_msg}")
            cv2.imshow("Sujood - live sign recognition", render(
                raw, fr, flipped, status, top3, sentence.text(names, args.lang), names, args.lang, sentence.words))
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord(" ") and mode == "manual":
                seg = manual.toggle()
                if seg:
                    classify(seg, "manual")
            elif k == ord("m") and mode in ("auto", "manual"):
                mode = "manual" if mode == "auto" else "auto"
                auto.reset(); manual.recording = False
            elif k == ord("r") and mode in ("auto", "manual"):
                calib.start(); auto.reset()
            elif k == ord("u"):
                sentence.undo()
            elif k == ord("c"):
                sentence.clear()
    cap.release()
    if mode == "whole":
        if len(whole) >= 2:
            classify(whole, "whole video")
    else:
        seg = (auto if mode == "auto" else manual).flush()
        if seg:
            classify(seg, mode + " (end of video)")
    det.close()
    if show:
        cv2.destroyAllWindows()
    print("sentence:", sentence.text(names, "en"), "|", sentence.text(names, "ar"))
    return results


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", required=True, help="best.pt of a training run")
    a.add_argument("--names", default=None, help="class_names.json (default: models/class_names.json)")
    a.add_argument("--camera", type=int, default=0)
    a.add_argument("--video", default=None, help="video file instead of the camera")
    a.add_argument("--mode", choices=["auto", "manual", "whole"], default="auto",
                   help="auto / manual segmentation; whole = the whole video is one sign (video files only)")
    a.add_argument("--dominant-hand", choices=["left", "right"], default="left",
                   help="hand that signs (the dataset signers use mostly the left); right = flip the frame before MediaPipe")
    a.add_argument("--lang", choices=["ar", "en"], default="ar", help="language of the words on the screen")
    a.add_argument("--min-conf", type=float, default=0.5, help="a word joins the sentence only above this confidence")
    a.add_argument("--no-display", action="store_true", help="no window (video files / tests)")
    a.add_argument("--calibrate", action="store_true", help="auto mode: start with a 1.5 s calibration of the 'raised' level (hands relaxed); r repeats it")
    d = sl.AutoParams()
    a.add_argument("--raise-level", type=float, default=d.raise_level, help="auto: hand raised when its wrist is < this many shoulder widths below the shoulder line")
    a.add_argument("--move-thr", type=float, default=d.move_thr, help="auto: shoulder widths per frame below which a hand is still")
    a.add_argument("--start-frames", type=int, default=d.start_frames)
    a.add_argument("--end-frames", type=int, default=d.end_frames, help="auto: frames with both hands low that end a sign")
    a.add_argument("--still-frames", type=int, default=d.still_frames, help="auto: frames without motion that end a sign")
    a.add_argument("--min-frames", type=int, default=d.min_frames)
    a.add_argument("--max-frames", type=int, default=d.max_frames)
    a.add_argument("--pre-roll", type=int, default=d.pre_roll)
    args = a.parse_args(argv)
    if args.mode == "whole" and not args.video:
        a.error("--mode whole needs --video")
    return args


if __name__ == "__main__":
    run(parse_args())
