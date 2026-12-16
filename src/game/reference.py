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
WIDTH = 360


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


def _jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return buf.tobytes()


def draw_skeleton_frames(s, width=WIDTH, height=270, scale=62.0, mirror=True):
    """Frames of a moving skeleton from preprocess_sample() output (coordinates in shoulder widths), mirrored (or not: mirror=False)."""
    out = []
    origin = np.array([width / 2, height * 0.42])
    for t in range(len(s["pose"])):
        img = np.full((height, width, 3), 32, np.uint8)
        sx = -1.0 if mirror else 1.0
        pt = lambda xy: tuple((origin + np.array([sx * xy[0], xy[1]]) * scale).astype(int))       # mirrored x
        P = s["pose"][t]
        for a, b in ld.POSE_EDGES:
            cv2.line(img, pt(P[a]), pt(P[b]), (200, 200, 0), 3)
        cv2.ellipse(img, pt(P[0]), (int(0.21 * scale), int(0.28 * scale)), 0, 0, 360, (150, 150, 150), 2)     # head outline
        for k in range(2):
            if s["hand_mask"][t, k]:
                H = s["hands"][t, k]
                col = (0, 200, 255) if k == 0 else (80, 255, 80)
                for a, b in ld.HAND_EDGES:
                    cv2.line(img, pt(H[a]), pt(H[b]), col, 2)
                for j in range(21):
                    cv2.circle(img, pt(H[j]), 2, (255, 255, 255), -1)
        out.append(_jpeg(img))
    return out


class ReferenceStore:
    def __init__(self, clips=CLIPS, width=WIDTH, pack_dir=PACK_DIR):
        self.pack_dir = Path(pack_dir)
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
        out = []
        for f, b in zip(frames, boxes):
            f = FaceBlur.blur(f, b)
            if mirror:
                f = cv2.flip(f, 1)                                    # mirror, like the camera picture
            h, w = f.shape[:2]
            out.append(_jpeg(cv2.resize(f, (self.width, int(h * self.width / w)), interpolation=cv2.INTER_AREA)))
        return out, fps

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
                        frames, fps = self._video_frames(word, mirror)
                        res = dict(mode="video", fps=fps, frames=frames, fallback=False, reason=None)
                        self.cache[key] = res
                        return res
                    except FaceNotFound as e:
                        reason = f"face not found, video not shown ({e})"
            s = self._sample(word)
            if s is None and self.features_path(word) is None and self.pack_path(word) is None:
                res = dict(mode="none", fps=30.0, frames=[], fallback=True, reason=reason or "no reference for this word")
            else:
                res = dict(mode="skeleton", fps=30.0, frames=draw_skeleton_frames(s, mirror=mirror) if s else [], fallback=(mode == "video"), reason=reason)
            self.cache[key] = res
            return res
