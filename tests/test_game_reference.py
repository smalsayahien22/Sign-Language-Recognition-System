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
    assert img.shape == (270, 360, 3) and img.std() > 0                  # something was drawn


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
