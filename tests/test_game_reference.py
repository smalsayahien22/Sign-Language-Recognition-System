"""Reference sign of the game (src/game/reference.py): skeleton frames, fallback, blur."""
import json

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")
pytest.importorskip("torch")

import cv2  # noqa: E402

import prepare_data as pp  # noqa: E402
from game import reference  # noqa: E402


def first_npz(synth):
    return sorted(synth["features"].rglob("*.npz"))[0]


def clips_for(synth, tmp_path):
    f = first_npz(synth)
    rel = f"{f.parent.parent.parent.name}/{f.parent.parent.name}/{f.parent.name}/{f.stem}.mp4"
    p = tmp_path / "clips.json"
    p.write_text(json.dumps({f.parent.name: rel}), encoding="utf-8")
    return p, f.parent.name


def test_skeleton_frames_are_decodable_jpegs_one_per_frame(synth, tmp_path, monkeypatch):
    # why: the page plays a list of JPEG frames; the skeleton needs no video and no face
    monkeypatch.setattr(pp, "FEATURES", synth["features"])
    clips, word = clips_for(synth, tmp_path)
    store = reference.ReferenceStore(clips)
    r = store.get(word, "skeleton")
    n = len(pp.preprocess_sample(first_npz(synth))["pose"])
    assert r["mode"] == "skeleton" and not r["fallback"] and len(r["frames"]) == n and r["fps"] == 30.0
    img = cv2.imdecode(np.frombuffer(r["frames"][0], np.uint8), 1)
    assert img.shape == (540, 960, 3) and img.std() > 0                  # something was drawn (960 px wide: sharper than the old 360)
    z = cv2.imdecode(np.frombuffer(r["zoom_frames"][0], np.uint8), 1)
    assert len(r["zoom_frames"]) == n and z.shape == (300, 400, 3)         # one hands-inset frame per frame


def test_video_mode_falls_back_to_the_skeleton_when_the_videos_are_missing(synth, tmp_path, monkeypatch):
    # why: without the KArSL folder (another machine, Docker) the game still shows a reference, never an error
    monkeypatch.setattr(pp, "FEATURES", synth["features"])
    clips, word = clips_for(synth, tmp_path)
    store = reference.ReferenceStore(clips)
    assert store.info(word)["video_available"] is False and store.info(word)["skeleton_available"] is True
    r = store.get(word, "video")
    assert r["mode"] == "skeleton" and r["fallback"] is True and "video folder" in r["reason"] and r["frames"]


def test_unknown_word_gives_no_reference():
    r = reference.ReferenceStore(reference.CLIPS).get("9999", "video")
    assert r["mode"] == "none" and r["frames"] == []


def test_blur_changes_only_the_face_region():
    # why: the face of a KArSL signer must be unrecognisable and the rest of the picture untouched
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)
    out = reference.FaceBlur.blur(frame.copy(), (250, 120, 80, 80))
    assert np.abs(out[100:200, 230:330].astype(int) - frame[100:200, 230:330]).mean() > 20     # face area is smoothed
    assert np.array_equal(out[:60], frame[:60]) and np.array_equal(out[:, :150], frame[:, :150])


def test_the_selected_reference_clips_cover_every_word_with_relative_paths():
    clips = json.loads(reference.CLIPS.read_text(encoding="utf-8"))
    assert len(clips) == 151 and sorted(clips) == [f"{i:04d}" for i in range(160, 311)]
    for word, rel in clips.items():
        person, split, w, name = rel.split("/")
        assert (person in ("01", "02", "03") and split in ("train", "test") and w == word and name.endswith(".mp4"))


def test_skeleton_from_the_team_pack_file_without_features_or_video(tmp_path, monkeypatch):
    # why: a teammate has neither the KArSL videos nor the extracted features; the reference skeleton must still work from the per-word pack file
    T = 20
    pack = tmp_path / "pack"
    pack.mkdir()
    rng = np.random.default_rng(0)
    np.savez_compressed(pack / "0160.npz", pose=rng.normal(size=(T, 7, 2)).astype(np.float16), hands=rng.normal(size=(T, 2, 21, 3)).astype(np.float16),
                        hand_mask=rng.random((T, 2)) > 0.3)
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps({"0160": "03/train/0160/none.mp4", "0161": "03/train/0161/none.mp4"}), encoding="utf-8")
    store = reference.ReferenceStore(clips=clips, pack_dir=pack)
    info = store.info("0160")
    assert not info["video_available"] and info["skeleton_available"] and not store.info("0161")["skeleton_available"]
    r = store.get("0160", "video")                                       # no video: the skeleton, flagged as a fallback
    assert r["mode"] == "skeleton" and r["fallback"] is True and len(r["frames"]) == T
    assert cv2.imdecode(np.frombuffer(r["frames"][0], np.uint8), cv2.IMREAD_COLOR) is not None
    assert store.get("0161", "skeleton")["mode"] == "none"               # no file for this word: nothing, no crash


# ----------------------------------------------------------------------------- the skeleton: dark background, wide lines, two hand colours, the hands inset
def moving_sample(T=12, right_only=False):
    """a preprocessed-like sample: pose (T,7,2) in shoulder widths, a hand that moves from the left to the right in slot 0 (and slot 1 if not right_only)"""
    rng = np.random.default_rng(1)
    pose = np.zeros((T, 7, 2), np.float32)
    pose[:, 0] = (0, -0.5); pose[:, 1] = (0.5, 0); pose[:, 2] = (-0.5, 0); pose[:, 3] = (0.7, 0.6); pose[:, 4] = (-0.7, 0.6)
    pose[:, 5] = (0.8, 1.2); pose[:, 6] = (-0.8, 1.2)
    hands = np.zeros((T, 2, 21, 3), np.float32)
    mask = np.zeros((T, 2), bool)
    base = rng.normal(0, 0.05, (21, 2))
    for t in range(T):
        hands[t, 0, :, :2] = base + (-0.8 + 1.6 * t / (T - 1), 0.9)          # slot 0 moves across
        mask[t, 0] = True
        if not right_only:
            hands[t, 1, :, :2] = base + (-0.8, 1.0)
            mask[t, 1] = True
    return dict(pose=pose, hands=hands, hand_mask=mask)


def hue_pixels(jpeg, bgr, tol=90):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1).astype(int)
    return int((np.abs(img - np.array(bgr)).sum(axis=2) < tol).sum())


def test_skeleton_has_a_dark_background_wide_lines_all_finger_bones_and_two_hand_colours():
    s = moving_sample(right_only=True)
    f = reference.draw_skeleton_frames(s, mirror=False)
    img = cv2.imdecode(np.frombuffer(f[0], np.uint8), 1)
    assert img.shape == (540, 960, 3) and img[0:5, 0:5].mean() < 70                    # dark background
    yellow, cyan = hue_pixels(f[0], reference.RIGHT_HAND), hue_pixels(f[0], reference.LEFT_HAND)
    assert yellow > 300 and cyan < 30                                                  # slot 0 = the signer's RIGHT hand (mirrored dataset): yellow only
    both = reference.draw_skeleton_frames(moving_sample(), mirror=False)
    assert hue_pixels(both[0], reference.RIGHT_HAND) > 300 and hue_pixels(both[0], reference.LEFT_HAND) > 300
    swapped = reference.draw_skeleton_frames(s, mirror=False, right_slot=1)            # dataset_view normal: slot 0 is the LEFT hand: cyan
    assert hue_pixels(swapped[0], reference.LEFT_HAND) > 300 and hue_pixels(swapped[0], reference.RIGHT_HAND) < 30
    # wide lines: a hand bone is drawn 5 px wide (it was 2 px): compare the covered area with a thin redraw
    assert (np.abs(img.astype(int) - np.array(reference.BG)).sum(axis=2) > 60).sum() > 4000
    assert len(f) == len(s["pose"])


def test_the_hands_inset_follows_the_hands_and_stays_inside_the_limits():
    s = moving_sample(right_only=True)
    c = reference.hand_centers(s)
    assert c.shape == (12, 3) and c[-1, 0] > c[0, 0] + 0.8                              # the centre moves with the hand, smoothly
    assert np.all(np.diff(c[:, 0]) > 0) and np.all((c[:, 2] >= 0.35 - 1e-3) & (c[:, 2] <= 0.95 + 1e-3))
    nohand = dict(s, hand_mask=np.zeros((12, 2), bool))
    cn = reference.hand_centers(nohand)                                                 # no hand points: the pose wrists
    assert np.all(np.abs(cn[:, 1] - 1.2) < 1e-3)
    z = reference.draw_skeleton_frames(s, zoom=True)
    img = cv2.imdecode(np.frombuffer(z[0], np.uint8), 1)
    assert len(z) == 12 and img.shape == (300, 400, 3) and hue_pixels(z[0], reference.RIGHT_HAND) > 300     # magnified: the hand fills the inset


def test_video_hand_boxes_are_4_3_inside_the_frame_and_follow_the_hand(tmp_path, monkeypatch):
    # why: the inset magnifies the hands of the VIDEO frames; the boxes come from the features file of the same clip
    T, W, H = 10, 1920, 1080
    feat = tmp_path / "f"
    d = feat / "01" / "train" / "0160"
    d.mkdir(parents=True)
    hands = np.zeros((T, 2, 21, 3), np.float32)
    found = np.zeros((T, 2), bool)
    for t in range(T):
        hands[t, 0, :, 0] = 0.2 + 0.6 * t / (T - 1)                                    # image fractions: the hand moves to the right
        hands[t, 0, :, 1] = 0.5
        hands[t, 0, 0] = (0.2 + 0.6 * t / (T - 1), 0.5, 0)
        hands[t, 0, 1:, :2] += np.random.default_rng(t).normal(0, 0.02, (20, 2))
        found[t, 0] = t != 4                                                           # one frame without a hand: the pose wrist is used
    pose = np.zeros((T, 7, 4), np.float32)
    pose[:, 5] = np.stack([0.2 + 0.6 * np.arange(T) / (T - 1), np.full(T, 0.5), np.zeros(T), np.ones(T)], 1)
    np.savez(d / "x.npz", hands=hands, hand_found=found, pose=pose)
    clips = tmp_path / "clips.json"
    clips.write_text(json.dumps({"0160": "01/train/0160/x.mp4"}), encoding="utf-8")
    monkeypatch.setattr(pp, "FEATURES", feat)
    store = reference.ReferenceStore(clips)
    boxes = store._video_hand_boxes("0160", 20, W, H)                                   # 20 video frames for 10 feature frames: resampled
    assert len(boxes) == 20
    for x0, y0, x1, y1 in boxes:
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        assert abs((x1 - x0) / (y1 - y0) - 4 / 3) < 0.03                                # 4:3 like the inset
        assert 0.21 * H <= (y1 - y0) <= 0.51 * H
    cx = [(b[0] + b[2]) / 2 for b in boxes]
    assert cx[-1] > cx[0] + 0.3 * W and np.all(np.diff(cx) >= -2)                       # follows the hand to the right
    assert store._video_hand_boxes("0161", 20, W, H) is None                            # no features file: no inset for the video
    assert reference.ReferenceStore(clips, dataset_view="normal").right_slot == 1 and store.right_slot == 0


def test_two_hands_far_apart_the_inset_follows_the_hand_that_moves_more():
    # why: the fingers of one hand are what the player copies; two hands far apart cannot be magnified together
    s = moving_sample()                                                                 # slot 0 moves across, slot 1 stays at x = -0.8
    s["hands"][:, 1, :, 0] -= 1.5                                                       # the still hand far to the left: the union is too wide
    c = reference.hand_centers(s)
    moving_x = s["hands"][:, 0, :, 0].mean(1)
    assert np.all(np.abs(c[3:, 0] - moving_x[3:]) < 0.55) and c[-1, 0] > 0                # it follows the moving hand, not the middle of the two
    assert np.all(c[:, 2] <= 0.95 + 1e-3)
    close = moving_sample()                                                             # hands close together (the second one follows): both in the crop
    close["hands"][:, 1] = close["hands"][:, 0] + np.array([0.25, 0.0, 0.0], np.float32)
    cc = reference.hand_centers(close)
    mid = close["hands"][-1, 0, :, 0].mean() + 0.125                                       # the middle of the two hands
    assert abs(cc[-1, 0] - mid) < 0.4 and cc[-1, 2] <= 0.95 + 1e-3
