"""The world number of the screens comes from the server (the order of game_config.json), and the page never prints the middle dot that the font draws as a zero."""
import threading
from pathlib import Path

import pytest

from game import logic

WEB = Path(__file__).resolve().parents[1] / "src" / "game" / "web"


def test_the_worlds_payload_numbers_the_worlds_in_the_order_of_the_config():
    # why: the result screen said "world ٠": the page had no number at all; now every world carries its number (1 = the first world of the config)
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from game import server
    cfg = logic.load_config()
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.worlds = cfg, threading.RLock(), logic.build_worlds(cfg)
    e.progress = logic.Progress(Path("does_not_exist.json"))
    payload = e.worlds_payload()
    assert [w["number"] for w in payload] == list(range(1, len(cfg.worlds) + 1))
    assert [w["id"] for w in payload] == [w["id"] for w in cfg.worlds] and all(w["name_ar"] for w in payload)
    assert payload[0]["unlocked"] is True


def test_no_middle_dot_in_the_page_texts():
    # why: Baloo Bhaijaan 2 draws U+00B7 like the Arabic-Indic zero, so "خلّصت العالم · أفعال" read "العالم ٠"; separators are an en dash
    for f in ("app.js", "index.html", "style.css"):
        text = (WEB / f).read_text(encoding="utf-8")
        assert "·" not in text, f"{f} has a middle dot"
