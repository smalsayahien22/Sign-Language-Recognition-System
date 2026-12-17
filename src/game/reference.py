"""Reference sign shown next to the camera: (a) a KArSL video with the FACE BLURRED automatically, or (b) a moving keypoint skeleton.

(a) The most representative video of the word (src/game/reference_clips.json, made by scripts/make_reference_clips.py) is read from the KArSL
folder of config.local.json at display time: no video is copied into the repository or the Docker image. The face is found with the
MediaPipe face detector (models/blaze_face_short_range.tflite) on a crop around the head that follows the face from frame to frame
and is blurred; if no face is found in the clip the video is NOT shown (the skeleton is used instead), so a face is never shown.
(b) The skeleton is drawn from the features file of the same clip (no face, no video needed); it is also the automatic fallback when
the video folder does not exist. Without the extracted features too (a teammate's computer), the skeleton comes from the small per-word file
game_data/reference_skeletons/<word>.npz of the team pack (scripts/make_team_pack.py: only the keypoint numbers of the reference clip, no picture).
Both are mirrored (like the camera picture the player sees) and returned as a list of JPEG frames that the page plays, loops and slows down.
"""
import json
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config  # noqa: E402
import live_demo as ld  # noqa: E402
import prepare_data as pp  # noqa: E402

CLIPS = HERE / "reference_clips.json"
PACK_DIR = HERE.parent.parent / "game_data" / "reference_skeletons"
FACE_MODEL = HERE.parent.parent / "models" / "blaze_face_short_range.tflite"
WIDTH = 960                 # width of the shown picture (the source clips are 1920x1080, about 5 Mbit/s: they are NOT the weak point, the old 360 px / JPEG 78 was)
JPEG_QUALITY = 90
ZOOM_W, ZOOM_H = 400, 300   # the hands inset
# colours (BGR) of the skeleton: dark background, the signer's RIGHT hand yellow, the LEFT hand cyan, the body light
BG, BODY, HEAD, RIGHT_HAND, LEFT_HAND = (45, 22, 22), (215, 190, 170), (170, 150, 135), (60, 201, 255), (208, 242, 124)


class FaceNotFound(RuntimeError):
    pass


class FaceBlur:
    """Face boxes per frame (detector on crops that follow the face) and the blur."""

    def __init__(self):
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(FACE_MODEL)), running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=0.3))

    def _detect(self, bgr, x0, y0, x1, y1):
        import mediapipe as mp
        crop = np.ascontiguousarray(bgr[y0:y1, x0:x1])
        r = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        if not r.detections:
            return None
        d = max(r.detections, key=lambda d: d.categories[0].score).bounding_box
        return (x0 + d.origin_x, y0 + d.origin_y, d.width, d.height)

    def _first(self, f):
        H, W = f.shape[:2]
        size = int(min(H, W * 0.42))
        for y0 in (0, int(H * 0.12)):
            for fx in (0.30, 0.15, 0.45, 0.0, 0.58):
                x0 = int(W * fx)
                box = self._detect(f, x0, y0, min(x0 + size, W), min(y0 + size, H))
                if box:
                    return box
        return None

    def boxes(self, frames):
        """One (x, y, w, h) per frame; the face is searched on a crop around the previous box. Raises FaceNotFound."""
        out, prev = [], None
        for f in frames:
            H, W = f.shape[:2]
            box = None
            if prev is not None:
                cx, cy, s = prev[0] + prev[2] / 2, prev[1] + prev[3] / 2, max(prev[2] * 3.0, 300)
                x0, y0, x1, y1 = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0)), int(min(cx + s / 2, W)), int(min(cy + s / 2, H))
                box = self._detect(f, x0, y0, x1, y1)
            if box is None and prev is None:
                box = self._first(f)
            prev = box or prev
            out.append(prev)
        first = next((b for b in out if b), None)
        if first is None:
            raise FaceNotFound("no face found in the clip")
        return [b or first for b in out]               # frames before the first detection take the first box

    @staticmethod
    def blur(frame, box, grow=1.9):
        H, W = frame.shape[:2]
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        rw, rh = int(w * grow / 2), int(h * grow / 2)
        x0, x1, y0, y1 = max(int(cx - rw), 0), min(int(cx + rw), W), max(int(cy - rh), 0), min(int(cy + rh), H)
        roi = frame[y0:y1, x0:x1]
        k = max(int(min(roi.shape[:2]) * 0.6) // 2 * 2 + 1, 3)
        small = cv2.resize(roi, (max(roi.shape[1] // 14, 2), max(roi.shape[0] // 14, 2)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR), (k, k), 0)
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(mask, (roi.shape[1] // 2, roi.shape[0] // 2), (roi.shape[1] // 2, roi.shape[0] // 2), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)[:, :, None] / 255.0
        frame[y0:y1, x0:x1] = (blurred * mask + roi * (1 - mask)).astype(np.uint8)
        return frame


def _jpeg(img, quality=JPEG_QUALITY):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def _dominant(centers):
    """index of the hand (0 / 1) that travels more over the clip; centers (T, 2, 2) with NaN where a hand is missing"""
    path = [np.nansum(np.abs(np.diff(centers[:, k, :], axis=0))) for k in (0, 1)]
    return int(np.argmax(path))


def hand_centers(s, smooth=0.35):
    """Per frame (centre x, centre y, half-height of the crop) of the hands inset, in shoulder widths, smoothed so the view glides.
    Both hands when they fit in one crop (half-height <= 0.95), else the hand that moves more over the clip (the fingers of ONE hand are what the
    player must copy; two hands far apart cannot be magnified together). No detected hand: the pose wrists, half-height 0.8."""
    T = len(s["pose"])
    ctr = np.full((T, 2, 2), np.nan, np.float32)
    for t in range(T):
        for k in range(2):
            if s["hand_mask"][t, k]:
                P = s["hands"][t, k, :, :2]
                ctr[t, k] = (P.min(0) + P.max(0)) / 2
    dom = _dominant(ctr) if np.isfinite(ctr).any() else 0
    out, prev = np.zeros((T, 3), np.float32), None
    for t in range(T):
        pts = [s["hands"][t, k, :, :2] for k in range(2) if s["hand_mask"][t, k]]
        if not pts:
            P = s["pose"][t, [5, 6], :2]
            c, half = (P.min(0) + P.max(0)) / 2, 0.8
        else:
            def box(P):
                lo, hi = P.min(0), P.max(0)
                return (lo + hi) / 2, max((hi[0] - lo[0]) * 0.75, hi[1] - lo[1]) * 1.35 / 2
            c, half = box(np.concatenate(pts))
            if half > 0.95 and len(pts) == 2:                                  # far apart: follow the hand that moves more
                c, half = box(s["hands"][t, dom, :, :2])
            half = float(np.clip(half, 0.35, 0.95))
        cur = np.array([c[0], c[1], half], np.float32)
        prev = cur if prev is None else (1 - smooth) * prev + smooth * cur
        out[t] = prev
    return out


def _render_skeleton(s, t, width, height, origin, scale, mirror, right_slot, thick=1.0, body=True):
    """One frame of the skeleton (dark background, wide lines, all the finger bones, the two hands in two colours)."""
    img = np.full((height, width, 3), BG, np.uint8)
    sx = -1.0 if mirror else 1.0
    pt = lambda xy: tuple(int(v) for v in (origin + np.array([sx * xy[0], xy[1]]) * scale))
    P = s["pose"][t]
    if body:
        for a, b in ld.POSE_EDGES:
            cv2.line(img, pt(P[a]), pt(P[b]), BODY, max(int(round(7 * thick)), 2), cv2.LINE_AA)
        for k in (1, 2, 3, 4, 5, 6):
            cv2.circle(img, pt(P[k]), max(int(round(8 * thick)), 3), BODY, -1, cv2.LINE_AA)
        cv2.ellipse(img, pt(P[0]), (int(0.21 * scale), int(0.28 * scale)), 0, 0, 360, HEAD, max(int(round(3 * thick)), 2), cv2.LINE_AA)    # head outline
    else:
        for a, b in ((3, 5), (4, 6)):                             # the forearms
            cv2.line(img, pt(P[a]), pt(P[b]), BODY, max(int(round(7 * thick)), 2), cv2.LINE_AA)
    for k in range(2):
        if s["hand_mask"][t, k]:
            H = s["hands"][t, k]
            col = RIGHT_HAND if k == right_slot else LEFT_HAND
            for a, b in ld.HAND_EDGES:
                cv2.line(img, pt(H[a]), pt(H[b]), col, max(int(round(5 * thick)), 2), cv2.LINE_AA)
            for j in range(21):
                tip = j in (4, 8, 12, 16, 20)
                cv2.circle(img, pt(H[j]), max(int(round((7 if tip else 5) * thick)), 2), (255, 255, 255) if tip else col, -1, cv2.LINE_AA)
    return img


def draw_skeleton_frames(s, width=WIDTH, height=540, scale=200.0, mirror=True, right_slot=0, zoom=False):
    """Frames of a moving skeleton from preprocess_sample() output (coordinates in shoulder widths), mirrored (or not: mirror=False).
    right_slot: the pose slot of the signer's RIGHT hand (yellow; the other hand is cyan): 0 for a mirrored dataset (calibration.dataset_view).
    zoom=True: the frames of the hands inset instead: the view follows the hands, magnified."""
    out = []
    if not zoom:
        origin = np.array([width / 2, height * 0.36])
        for t in range(len(s["pose"])):
            out.append(_jpeg(_render_skeleton(s, t, width, height, origin, scale, mirror, right_slot)))
        return out
    cen = hand_centers(s)
    sx = -1.0 if mirror else 1.0
    for t in range(len(s["pose"])):
        c, half = cen[t, :2], float(cen[t, 2])
        z = (ZOOM_H / 2) / half                                  # the box half-size maps to half the inset height
        origin = np.array([ZOOM_W / 2, ZOOM_H / 2]) - np.array([sx * c[0], c[1]]) * z
        out.append(_jpeg(_render_skeleton(s, t, ZOOM_W, ZOOM_H, origin, z, mirror, right_slot, thick=0.8, body=False)))
    return out


class ReferenceStore:
    def __init__(self, clips=CLIPS, width=WIDTH, pack_dir=PACK_DIR, dataset_view="mirrored"):
        self.pack_dir = Path(pack_dir)
        self.right_slot = 0 if dataset_view == "mirrored" else 1          # the pose slot of the signer's RIGHT hand (calibration.dataset_view)
        self.clips = json.loads(Path(clips).read_text(encoding="utf-8")) if Path(clips).exists() else {}
        self.width, self.cache, self.lock, self._blur = width, {}, threading.Lock(), None

    def video_path(self, word):
        rel = self.clips.get(word)
        p = config.karsl_dir() / rel if rel else None
        return p if p is not None and p.exists() else None

    def features_path(self, word):
        rel = self.clips.get(word)
        p = pp.feat_path(rel) if rel else None
        return p if p is not None and p.exists() else None

    def pack_path(self, word):
        p = self.pack_dir / f"{word}.npz"
        return p if p.exists() else None

    def _sample(self, word):
        """Preprocessed keypoints of the reference clip: from the features file, else from the team-pack file; None if neither exists."""
        fp = self.features_path(word)
        if fp is not None:
            return pp.preprocess_sample(fp)
        pk = self.pack_path(word)
        if pk is None:
            return None
        with np.load(pk) as z:
            return dict(pose=z["pose"].astype(np.float32), hands=z["hands"].astype(np.float32), hand_mask=z["hand_mask"].astype(bool))

    def info(self, word):
        return dict(word=word, clip=self.clips.get(word), video_available=self.video_path(word) is not None,
                    skeleton_available=self.features_path(word) is not None or self.pack_path(word) is not None)

    def _video_hand_boxes(self, word, n, W, H):
        """Per video frame the crop box (x0, y0, x1, y1) around the hands, 4:3, smoothed, from the features file of the same clip (image coordinates).
        None when the features file is not there (a teammate's computer: there the video is not there either)."""
        fp = self.features_path(word)
        if fp is None:
            return None
        with np.load(fp) as z:
            hands, found, pose = z["hands"], np.asarray(z["hand_found"], bool), z["pose"]
        T = len(hands)
        dom_path = [0.0, 0.0]
        prevc = [None, None]
        for t in range(T):
            for k in range(2):
                if found[t, k]:
                    c = hands[t, k, :, :2].mean(0) * (W, H)
                    if prevc[k] is not None:
                        dom_path[k] += float(np.abs(c - prevc[k]).sum())
                    prevc[k] = c
        dom = int(np.argmax(dom_path))
        out, prev = [], None

        def box(P):
            lo, hi = P.min(0), P.max(0)
            return (lo + hi) / 2, max((hi[0] - lo[0]) * (ZOOM_H / ZOOM_W), hi[1] - lo[1])

        for i in range(n):
            t = int(round(i * (T - 1) / max(n - 1, 1)))
            hs = [hands[t, k, :, :2] * (W, H) for k in range(2) if found[t, k]]
            if hs:
                c, size = box(np.concatenate(hs))
                ch = size * 1.5
                if ch > 0.50 * H and len(hs) == 2:                      # far apart: follow the hand that moves more, magnified more
                    c, size = box(hands[t, dom, :, :2] * (W, H)) if found[t, dom] else box(hs[0])
                    ch = size * 2.6
                cur = np.array([c[0], c[1], float(np.clip(ch, 0.22 * H, 0.50 * H))])
            else:
                wr = pose[t, [5, 6], :2][pose[t, [5, 6], 3] >= 0.3] * (W, H)
                cur = prev if len(wr) == 0 and prev is not None else (
                    np.array([W / 2, H * 0.55, 0.40 * H]) if len(wr) == 0 else np.array([wr.mean(0)[0], wr.mean(0)[1], 0.40 * H]))
            prev = cur if prev is None else 0.65 * prev + 0.35 * cur
            cx, cy, ch = prev
            cw = ch * ZOOM_W / ZOOM_H
            x0 = float(np.clip(cx - cw / 2, 0, max(W - cw, 0)))
            y0 = float(np.clip(cy - ch / 2, 0, max(H - ch, 0)))
            out.append((int(x0), int(y0), int(min(x0 + cw, W)), int(min(y0 + ch, H))))
        return out

    def _video_frames(self, word, mirror=True):
        cap = cv2.VideoCapture(str(self.video_path(word)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if len(frames) < 2:
            raise FaceNotFound("empty video")
        if self._blur is None:
            self._blur = FaceBlur()
        boxes = self._blur.boxes(frames)
        h, w = frames[0].shape[:2]
        zoom_boxes = self._video_hand_boxes(word, len(frames), w, h)
        out, zoom = [], []
        for i, (f, b) in enumerate(zip(frames, boxes)):
            f = FaceBlur.blur(f, b)                                   # the face is blurred BEFORE anything is cut out of the frame
            if zoom_boxes is not None:
                x0, y0, x1, y1 = zoom_boxes[i]
                z = cv2.resize(f[y0:y1, x0:x1], (ZOOM_W, ZOOM_H), interpolation=cv2.INTER_AREA)
                zoom.append(_jpeg(cv2.flip(z, 1) if mirror else z))
            if mirror:
                f = cv2.flip(f, 1)                                    # mirror, like the camera picture
            out.append(_jpeg(cv2.resize(f, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)))
        return out, fps, zoom

    def get(self, word, mode="video", mirror=True):
        """dict(mode, fps, frames [JPEG bytes], fallback, reason). mode 'video' falls back to the skeleton (never to an unblurred face)."""
        key = (word, mode, bool(mirror))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            reason = None
            if mode == "video":
                if self.video_path(word) is None:
                    reason = "video folder not found (config.local.json karsl_dir) or no clip for this word"
                else:
                    try:
                        frames, fps, zoom = self._video_frames(word, mirror)
                        res = dict(mode="video", fps=fps, frames=frames, zoom_frames=zoom, fallback=False, reason=None)
                        self.cache[key] = res
                        return res
                    except FaceNotFound as e:
                        reason = f"face not found, video not shown ({e})"
            s = self._sample(word)
            if s is None and self.features_path(word) is None and self.pack_path(word) is None:
                res = dict(mode="none", fps=30.0, frames=[], zoom_frames=[], fallback=True, reason=reason or "no reference for this word")
            else:
                res = dict(mode="skeleton", fps=30.0, fallback=(mode == "video"), reason=reason,
                           frames=draw_skeleton_frames(s, mirror=mirror, right_slot=self.right_slot) if s else [],
                           zoom_frames=draw_skeleton_frames(s, mirror=mirror, right_slot=self.right_slot, zoom=True) if s else [])
            self.cache[key] = res
            return res
