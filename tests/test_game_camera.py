"""Camera quality helpers (src/game/camera_quality.py)."""
import numpy as np
import pytest

pytest.importorskip("cv2")
import cv2  # noqa: E402

from game import camera_quality as cq  # noqa: E402


def test_mean_luma_and_defaults():
    assert cq.mean_luma(np.full((72, 128, 3), 100, np.uint8)) == pytest.approx(100, abs=0.5)
    assert cq.mean_luma(np.zeros((72, 128, 3), np.uint8)) == 0
    assert cq.with_defaults({"preview_width": 640})["preview_width"] == 640 and cq.with_defaults()["jpeg_quality"] == 90


class FakeCap:
    """a camera that supports autofocus and confirms auto exposure only for 1.0, and has no white balance"""
    def __init__(self):
        self.v = {cv2.CAP_PROP_AUTOFOCUS: 0.0, cv2.CAP_PROP_AUTO_EXPOSURE: 0.0}

    def set(self, prop, val):
        if prop in self.v and (prop != cv2.CAP_PROP_AUTO_EXPOSURE or val == 1.0):
            self.v[prop] = val
            return True
        return False

    def get(self, prop):
        return self.v.get(prop, -1.0)


def test_tuner_reports_what_the_driver_accepts():
    t = cq.CameraTuner(FakeCap())
    st = t.apply()
    assert st["autofocus"] == "on" and st["auto_exposure"] == "on" and st["auto_white_balance"] == "unsupported" and st["software_brightness"] == "on"


def test_software_brightness_brightens_dark_frames_only_and_is_capped():
    t = cq.CameraTuner(FakeCap(), {"target_luma": 125, "max_gain": 2.0})
    dark = np.full((72, 128, 3), 50, np.uint8)
    for _ in range(80):
        out = t.correct(dark, 50.0)
    assert 1.9 <= t.gain <= 2.0 and cq.mean_luma(out) == pytest.approx(100, abs=2)      # 50 * 2.0 (cap), not 125
    bright = np.full((72, 128, 3), 140, np.uint8)
    for _ in range(80):
        out = t.correct(bright, 140.0)
    assert t.gain < 1.05 and out is bright                                              # nothing done on a bright picture
    off = cq.CameraTuner(FakeCap(), {"software_brightness": False})
    assert off.correct(dark, 50.0) is dark


def test_a_camera_that_another_program_holds_is_reported_as_not_opened(monkeypatch):
    # why: Windows lets a second program "open" the camera but gives no picture; the game and check_team_setup.py crashed with a TypeError instead of saying so
    import live_demo as ld

    class Busy:
        released = False

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def get(self, *a):
            return 0.0

        def read(self):
            return False, None

        def release(self):
            Busy.released = True
    monkeypatch.setattr(ld.cv2, "VideoCapture", lambda *a: Busy())
    assert ld.open_camera(0, (1280, 720), tries=1) == (None, None) and Busy.released
