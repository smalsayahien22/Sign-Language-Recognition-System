"""Which camera the game uses: names instead of indices, external before built in, the player's choice remembered by name, calibration per camera."""
import threading
from types import SimpleNamespace

import pytest

from game import cameras as cams
from game import logic, settings as gset
from game.cameras import CameraInfo, pick_camera

LAPTOP = CameraInfo(0, "USB2.0 HD UVC WebCam", True, 1400)
UGREEN = CameraInfo(1, "UGREEN Camera", False, 1400)
LOGI = CameraInfo(2, "Logitech C920", False, 1400)


def test_default_is_an_external_camera_not_the_laptop_one():
    assert pick_camera([LAPTOP, UGREEN]) == (UGREEN, "external", None)
    assert pick_camera([UGREEN, LAPTOP])[0] == UGREEN
    assert pick_camera([LAPTOP, UGREEN, LOGI])[0] == UGREEN                      # the first external one
    assert pick_camera([LAPTOP]) == (LAPTOP, "first", None)                       # only the built-in one: use it
    assert pick_camera([CameraInfo(0, "A", None), CameraInfo(1, "B", None)])[0].name == "A"   # nothing known: the first
    assert pick_camera([LAPTOP, UGREEN], prefer_external=False)[0] == LAPTOP
    assert pick_camera([]) == (None, "none", None)


def test_the_saved_choice_is_by_name_so_the_index_does_not_matter():
    # why: unplug and plug the camera again and it comes back with another index; the choice must follow the name
    before = [LAPTOP, UGREEN]
    after = [LAPTOP, CameraInfo(5, "UGREEN Camera", False, 1400)]
    assert pick_camera(before, saved="UGREEN Camera")[0].index == 1
    sel, reason, missing = pick_camera(after, saved="UGREEN Camera")
    assert sel.index == 5 and reason == "saved" and missing is None
    assert pick_camera([LAPTOP, UGREEN], saved="USB2.0 HD UVC WebCam")[0] == LAPTOP   # a saved built-in camera beats the external default


def test_a_saved_camera_that_is_not_plugged_in_falls_back_and_says_so():
    sel, reason, missing = pick_camera([LAPTOP], saved="UGREEN Camera")
    assert sel == LAPTOP and reason == "first" and missing == "UGREEN Camera"
    sel, reason, missing = pick_camera([LAPTOP, LOGI], saved="UGREEN Camera")
    assert sel == LOGI and reason == "external" and missing == "UGREEN Camera"


def test_the_command_line_wins_by_index_by_name_or_by_part_of_a_name():
    both = [LAPTOP, UGREEN]
    assert pick_camera(both, cli=0, saved="UGREEN Camera") == (LAPTOP, "cli", None)
    assert pick_camera(both, cli="1")[0] == UGREEN                                 # a number as text
    assert pick_camera(both, cli="ugreen")[0] == UGREEN                            # part of a name, any case
    assert pick_camera(both, cli="UGREEN Camera")[0] == UGREEN
    assert pick_camera(both, cli="uvc")[0] == LAPTOP
    assert pick_camera(both, cli=7)[0].index == 7                                   # an index that is not in the list is tried as given
    with pytest.raises(ValueError, match="UGREEN Camera"):
        pick_camera(both, cli="Logitech")                                           # unknown name: the error lists the names


def test_removal_policy_text_gives_built_in_or_external():
    text = ("USB\\VID_13D3&PID_56A2&MI_00\\6&C91C3A9&0&0000|1\n"
            "USB\\VID_0C45&PID_6369&MI_00\\6&5D58C34&0&0000|3\n"
            "USB\\VID_0000&PID_0001\\x|\n"                    # no policy: unknown
            "garbage line\n")
    pol = cams.parse_removal_policies(text)
    assert pol == {(0x13D3, 0x56A2): True, (0x0C45, 0x6369): False}


def test_enumeration_joins_names_and_policies():
    fake = [SimpleNamespace(index=1, name="UGREEN Camera", vid=0x0C45, pid=0x6369, backend=1400),
            SimpleNamespace(index=0, name="USB2.0 HD UVC WebCam", vid=0x13D3, pid=0x56A2, backend=1400),
            SimpleNamespace(index=2, name="Unknown cam", vid=1, pid=2, backend=1400)]
    out = cams.enumerate_cameras_info(lister=lambda: fake, policies={(0x13D3, 0x56A2): True, (0x0C45, 0x6369): False})
    assert [c.index for c in out] == [0, 1, 2]                                      # sorted by index
    assert [c.builtin for c in out] == [True, False, None] and out[0].name == "USB2.0 HD UVC WebCam" and out[1].backend == 1400
    assert pick_camera(out)[0].name == "UGREEN Camera"


def test_settings_remember_the_camera_name_and_the_calibration_is_per_camera_name(tmp_path):
    f = tmp_path / "settings.json"
    s = gset.SettingsStore(f)
    assert s.camera_name is None
    s.set_camera_name("UGREEN Camera")
    assert gset.SettingsStore(f).camera_name == "UGREEN Camera"
    s.set_camera_name(None)
    assert gset.SettingsStore(f).camera_name is None
    # the key follows the NAME: the same camera keeps its calibration whatever its index, another camera has none
    assert gset.camera_key("UGREEN Camera", (1280, 720)) == gset.camera_key("UGREEN Camera", (1280, 720))
    assert gset.camera_key("UGREEN Camera", (1280, 720)) != gset.camera_key("USB2.0 HD UVC WebCam", (1280, 720))


# ----------------------------------------------------------------------------- the engine (no camera, no model)
def engine(tmp_path, monkeypatch, found=(LAPTOP, UGREEN), camera_cli=None):
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from game import server
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.phase, e.notice, e.video = logic.load_config(), threading.RLock(), "idle", None, None
    e.settings = gset.SettingsStore(tmp_path / "settings.json")
    e.cli_flip, e.cal_flip, e.preview, e.flipped = False, False, "mirror", False
    e.calib, e.calib_active, e.calib_show_until, e.cam_key, e.cam_profile = None, False, 0.0, None, None
    e.calib_cfg = dict(dataset_view="mirrored", hold_seconds=2.0, auto_prompt=True)
    e.camera_cli, e.cameras, e.camera_sel, e.camera_reason, e.camera_missing, e._reopen = camera_cli, [], None, "", None, False
    e.info, e.wh = dict(camera_fps=0.0, camera="1280x720", camera_name=""), (1280, 720)
    monkeypatch.setattr(server.cams, "enumerate_cameras_info", lambda *a, **k: list(found))      # the cameras that are "plugged in"
    return e, server


def test_the_engine_chooses_the_external_camera_by_default_and_the_saved_one_by_name(tmp_path, monkeypatch):
    e, _ = engine(tmp_path, monkeypatch)
    sel = e.choose_camera()
    assert sel.name == "UGREEN Camera" and e.camera_reason == "external" and e.camera_missing is None
    e.settings.set_camera_name("USB2.0 HD UVC WebCam")
    assert e.choose_camera().name == "USB2.0 HD UVC WebCam" and e.camera_reason == "saved"
    e.settings.set_camera_name("Gone Camera")
    sel = e.choose_camera()
    assert sel.name == "UGREEN Camera" and e.camera_missing == "Gone Camera"      # falls back, but the saved name is kept
    assert e.settings.camera_name == "Gone Camera"
    e.camera_cli = "uvc"
    assert e.choose_camera().name == "USB2.0 HD UVC WebCam" and e.camera_reason == "cli"
    e.camera_cli = "Nope"
    with pytest.raises(ValueError, match="plugged in"):
        e.choose_camera()


def test_the_page_selects_a_camera_by_name_and_the_stream_is_reopened(tmp_path, monkeypatch):
    e, _ = engine(tmp_path, monkeypatch, camera_cli="UGREEN")
    assert e.handle({"cmd": "select_camera", "name": "USB2.0 HD UVC WebCam"}) is None
    assert e.settings.camera_name == "USB2.0 HD UVC WebCam" and e.camera_cli is None and e._reopen is True    # the page wins over --camera
    assert e.handle({"cmd": "select_camera", "name": "Not plugged"})["type"] == "error"
    e.phase = "recording"
    assert e.handle({"cmd": "select_camera", "name": "UGREEN Camera"})["type"] == "error"              # not during an attempt
    e.phase = "idle"
    assert e.handle({"cmd": "refresh_cameras"}) is None and [c.name for c in e.cameras] == ["USB2.0 HD UVC WebCam", "UGREEN Camera"]


def test_state_lists_the_cameras_with_the_active_one_marked_and_the_diagnostics_name_it(tmp_path, monkeypatch):
    e, _ = engine(tmp_path, monkeypatch)
    e.choose_camera()
    e.info["camera_name"] = "UGREEN Camera"
    lst = e._camera_list()
    assert [(c["name"], c["builtin"], c["active"]) for c in lst] == [("USB2.0 HD UVC WebCam", True, False), ("UGREEN Camera", False, True)]
    import numpy as np
    d = e._diagnostics([dict(t=i / 30, sh_ok=True) for i in range(5)], [dict(hand_out=False)], True, 0, 1, None)
    assert d["camera_name"] == "UGREEN Camera" and d["camera_size"] == "1280x720"


def test_switching_the_camera_asks_for_a_new_calibration_and_switching_back_restores_the_old_one(tmp_path, monkeypatch):
    # why: the calibration belongs to the camera: another camera asks again, the known one is not asked again
    e, _ = engine(tmp_path, monkeypatch)
    e.info["camera_name"] = "UGREEN Camera"
    e._open_camera_profile()                                                       # new camera: calibration prompt
    assert e.calib_active and e.cam_profile is None and e.cam_key == "UGREEN Camera|1280x720"
    e.settings.set_camera(e.cam_key, raw_mirrored=False, flip_input=True, skipped=False)
    e.calib_active = False
    e.info["camera_name"] = "USB2.0 HD UVC WebCam"
    e._open_camera_profile()                                                       # another camera: asked again, and no flip taken over from the first
    assert e.calib_active and e.cam_profile is None and e.cal_flip is False and e.flipped is False
    e.info["camera_name"] = "UGREEN Camera"
    e._open_camera_profile()                                                       # back to the known camera: no prompt, its flip is restored
    assert not e.calib_active and e.cam_profile["flip_input"] is True and e.cal_flip is True and e.flipped is True
    # the same camera with another index is the same camera (the key has no index)
    assert e.cam_key == gset.camera_key("UGREEN Camera", (1280, 720))
