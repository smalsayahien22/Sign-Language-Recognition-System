"""Speaking in the whole game: one module (speech.js), the setting "speak the word when it appears", nothing spoken while recording."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from game import settings as gset

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "src" / "game" / "web"


@pytest.fixture(scope="module")
def js():
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    r = subprocess.run(["node", str(ROOT / "tests" / "speech_harness.js")], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr[-500:]
    return json.loads(r.stdout)


def test_the_arabic_voice_of_the_system_speaks_a_word_and_a_sentence(js):
    # why: the Windows Arabic voice is the first choice (an English voice is never used for Arabic text)
    state, spoken = js["word"]
    assert state == "voice" and spoken == [dict(text="رجل", lang="ar-SA", voice="Naayf", rate=0.9)]
    assert js["sentence"] == "رجل يحب أسرة"                              # without an ordered text: the words in their own order


def test_the_place_for_qwen_an_optional_ordered_text(js):
    # why: later a language model can put the signs in a proper order; speak_sentence only takes its text (nothing is installed or called now)
    assert js["ordered"] == "الرجل يحب أسرته" and js["blankOrdered"] == "رجل يحب أسرة"
    code = (WEB / "speech.js").read_text(encoding="utf-8")
    assert "fetch(" not in code and "XMLHttpRequest" not in code and "localhost" not in code and "11434" not in code


def test_without_an_arabic_voice_the_recordings_of_the_words_play_in_order(js):
    # why: the fallback for a device that has no Arabic voice; an ordered text cannot be played from recordings, so the words are
    assert js["files"][0] == "files" and js["files"][1] is None and js["spokenWithoutVoice"] == 0
    assert js["fileList"] == ["/w/0001.wav", "/w/0002.wav", "/w/0003.wav"] == js["fileListWithText"] and js["filesWithText"] == "files"
    assert js["afterStop"] <= 1 and js["noIds"] == ""                     # stop() ends the chain; nothing to play = nothing


def test_nothing_is_spoken_while_the_player_records_or_counts_down(js):
    # why: the speech must never distract the player during the countdown, the recording and the judging
    assert js["blocked"] == ["blocked", "blocked", "blocked", True, True, 0] and js["empty"] == ["", "", ""]


def test_the_page_speaks_only_through_speech_js():
    # why: one place for speaking: app.js has no voice code of its own
    app, html, speech = (WEB / "app.js").read_text(encoding="utf-8"), (WEB / "index.html").read_text(encoding="utf-8"), (WEB / "speech.js").read_text(encoding="utf-8")
    assert not re.search(r"speechSynthesis|SpeechSynthesisUtterance|new Audio\(`/static/words_audio", app)
    assert "speechSynthesis" in speech and html.index("/static/speech.js") < html.index("/static/app.js")
    for el in ("word-speak", "learn-speak", "as-on", "as-off"):
        assert f'id="{el}"' in html
    assert 'id="sent-speak"' not in html and "spk-mini" in app                # a word and its small speaker are in one row of the sentence
    assert "mini-speak" in app and "Speech.speakSentence" in app and "Speech.guard" in app


def test_auto_speak_is_off_by_default_and_is_remembered(tmp_path):
    # why: "speak the word when it appears" is a setting of the player, off until it is switched on
    f = tmp_path / "settings.json"
    s = gset.SettingsStore(f)
    assert s.auto_speak is False
    s.set_auto_speak(True)
    assert gset.SettingsStore(f).auto_speak is True
    with pytest.raises(ValueError):
        s.set_auto_speak("yes")
    f.write_text(json.dumps(dict(auto_speak="yes")), encoding="utf-8")
    assert gset.SettingsStore(f).auto_speak is False                     # a wrong value in the file = the default


def test_the_server_serves_speech_js():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("cv2")
    pytest.importorskip("mediapipe")
    pytest.importorskip("torch")
    from fastapi.testclient import TestClient
    from game import server
    from test_game_server import StubEngine
    with TestClient(server.create_app(StubEngine())) as client:
        r = client.get("/static/speech.js")
        assert r.status_code == 200 and "speakSentence" in r.text and "/static/speech.js" in client.get("/").text
