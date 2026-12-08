"""Extract raw MediaPipe landmarks (hands + selected pose points) from one video.

Output .npz (all raw, un-normalized, MediaPipe normalized image coords):
  pose        (T, 7, 4)     x, y, z, visibility  for pose ids POSE_IDS
  FORMAT 2: every detected hand is kept (up to 2), in MediaPipe detection order. Slots are NOT Left/Right:
  hands       (T, 2, 21, 3) x, y, z of the k-th detected hand (zeros if absent)
  hand_label  (T, 2)        int8: MediaPipe handedness 0=Left, 1=Right, -1 = no hand in this slot
  hand_score  (T, 2)        handedness confidence (0 if no hand)
  hand_found  (T, 2)        bool (slot holds a detected hand)
  Assigning slots to left/right is done later (prepare_data.py) by nearest pose wrist.
  pose_found  (T,)          bool
  frame_wh    (2,)          width, height of the source frame
  fps         scalar
  settings    JSON string with the detector settings used
Missing detections are filled with 0.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent.parent
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"
POSE_MODEL = ROOT / "models" / "pose_landmarker_full.task"
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
SLOT = {"Left": 0, "Right": 1}


# HandLandmarker confidence settings. None = MediaPipe defaults (0.5 each).
HAND_CFG_DEFAULT = dict(det=None, pres=None, trk=None)


def make_landmarkers(hand_cfg=None):
    cfg = {**HAND_CFG_DEFAULT, **(hand_cfg or {})}
    kw = {}
    if cfg["det"] is not None: kw["min_hand_detection_confidence"] = cfg["det"]
    if cfg["pres"] is not None: kw["min_hand_presence_confidence"] = cfg["pres"]
    if cfg["trk"] is not None: kw["min_tracking_confidence"] = cfg["trk"]
    RM = vision.RunningMode.VIDEO
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=RM, num_hands=2, **kw))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=RM, num_poses=1))
    return hand, pose


def detect_frame(hand_lm, pose_lm, bgr, ts_ms):
    """Detect pose + hands in ONE BGR frame (VIDEO running mode, ts_ms must increase). Returns the per-frame arrays that
    extract() stacks: pose (7,4), hands (2,21,3), score (2,), found (2,), label (2,), pose_found (bool).
    Also used by live_demo.py, so the live pipeline has exactly the extraction of the dataset."""
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    pr = pose_lm.detect_for_video(img, ts_ms)
    hr = hand_lm.detect_for_video(img, ts_ms)

    p = np.zeros((len(POSE_IDS), 4), np.float32)
    if pr.pose_landmarks:
        lms = pr.pose_landmarks[0]
        p = np.array([[lms[k].x, lms[k].y, lms[k].z, lms[k].visibility]
                      for k in POSE_IDS], np.float32)

    hh = np.zeros((2, 21, 3), np.float32)
    sc = np.zeros(2, np.float32)
    fd = np.zeros(2, bool)
    lb = np.full(2, -1, np.int8)
    for k, (lms, cls) in enumerate(zip(hr.hand_landmarks[:2], hr.handedness[:2])):  # detection order
        hh[k] = [[l.x, l.y, l.z] for l in lms]
        sc[k] = cls[0].score
        lb[k] = SLOT[cls[0].category_name]
        fd[k] = True
    return p, hh, sc, fd, lb, bool(pr.pose_landmarks)


def extract(video_path, size=None, hand_cfg=None):
    """size=(w, h) resizes each frame before detection; landmarks stay normalized (0-1)."""
    hand_lm, pose_lm = make_landmarkers(hand_cfg)
    src = Path(video_path)
    if src.is_dir():  # folder of jpg frames (fps unknown -> assume 30)
        files = sorted(src.glob("*.jpg"))
        if not files:
            raise ValueError(f"no jpg frames in {src}")
        it = iter(files)
        read = lambda: (lambda f: (True, cv2.imread(str(f))) if f else (False, None))(next(it, None))
        first = cv2.imread(str(files[0]))
        h, w = first.shape[:2]
        fps = 30.0
        cap = None
    else:
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(3)), int(cap.get(4))
        read = cap.read
    pose, hands, hscore, hfound, pfound, hlabel = [], [], [], [], [], []
    i = 0
    while True:
        ok, bgr = read()
        if not ok:
            break
        if size is not None:
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        p, hh, sc, fd, lb, pf = detect_frame(hand_lm, pose_lm, bgr, int(i * 1000 / fps))
        pfound.append(pf)
        pose.append(p); hands.append(hh); hscore.append(sc); hfound.append(fd); hlabel.append(lb)
        i += 1
    if cap is not None:
        cap.release()
    hand_lm.close(); pose_lm.close()
    return dict(pose=np.stack(pose), hands=np.stack(hands), hand_score=np.stack(hscore),
                hand_found=np.stack(hfound), hand_label=np.stack(hlabel), pose_found=np.array(pfound),
                frame_wh=np.array([w, h]), fps=np.float32(fps),
                settings=np.array(json.dumps(dict(
                    hand={**HAND_CFG_DEFAULT, **(hand_cfg or {})}, num_hands=2, num_poses=1,
                    format=2, hand_slots="detection order (not Left/Right)", running_mode="VIDEO", source="frames_jpg" if src.is_dir() else "mp4", resize=list(size) if size else None,
                    pose_ids=POSE_IDS, hand_model=HAND_MODEL.name, pose_model=POSE_MODEL.name))))


if __name__ == "__main__":
    video = Path(sys.argv[1])
    out = Path(sys.argv[2])
    d = extract(video)
    np.savez_compressed(out, **d)
    T = len(d["pose"])
    print("video:", video.name)
    print("frames T:", T, "| frame_wh:", d["frame_wh"], "| fps:", float(d["fps"]))
    for k in ("pose", "hands", "hand_label", "hand_score", "hand_found", "pose_found"):
        print(f"{k:11s} shape {d[k].shape}")
    print(f"hands per frame: 0={np.mean(d['hand_found'].sum(1)==0)*100:.1f}% 1={np.mean(d['hand_found'].sum(1)==1)*100:.1f}% 2={np.mean(d['hand_found'].sum(1)==2)*100:.1f}%")
    print(f"Pose detected: {d['pose_found'].mean()*100:.1f}%")
