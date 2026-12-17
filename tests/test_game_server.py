"""WebSocket / HTTP plumbing of the game server with a stub engine (no camera, no model)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("cv2")
pytest.importorskip("mediapipe")
pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402

from game import server  # noqa: E402


class StubEngine:
    def __init__(self):
        self.jpeg, self.result_seq, self.last_result = b"\xff\xd8fake", 0, None
        self.commands, self.clients, self.started = [], 0, False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def client_connected(self):
        self.clients += 1

    def client_disconnected(self):
        self.clients -= 1

    def state_dict(self):
        return dict(phase="idle", time_left=0.0, round=None, total_points=0)

    def config_payload(self):
        return dict(silhouette=dict(cx=0.5), attempt_seconds=5)

    @property
    def reference(self):
        class R:
            def get(self, word, mode, mirror=True):
                return dict(mode="skeleton", fps=30.0, frames=[b"\xff\xd8x", b"\xff\xd8y"], zoom_frames=[b"\xff\xd8z", b"\xff\xd8w"], fallback=mode == "video", reason="r")

            def info(self, word):
                return dict(video_available=False, skeleton_available=True)
        return R()

    def worlds_payload(self):
        return [dict(id="greetings", name_ar="التحيات", words=[])]

    def handle(self, msg):
        self.commands.append(msg)
        return {"type": "error", "message": "bad"} if msg.get("cmd") == "boom" else None


def test_http_endpoints_and_websocket_protocol():
    # why: the page talks to the engine only through these messages
    eng = StubEngine()
    with TestClient(server.create_app(eng)) as client:
        assert "إشارتي" in client.get("/").text and "/static/app.js" in client.get("/").text
        assert client.get("/api/worlds").json()[0]["id"] == "greetings"
        assert client.get("/api/state").json()["phase"] == "idle"
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/config").json()["silhouette"]["cx"] == 0.5
        ref = client.get("/api/reference/0160?mode=video").json()
        assert ref["mode"] == "skeleton" and ref["fallback"] is True and len(ref["frames"]) == 2 and ref["skeleton_available"]
        # the page loads the reference as small pictures: /meta lists their URLs, each /frame is a JPEG of its own
        meta = client.get("/api/reference/0160/meta?mode=video").json()
        assert meta["mode"] == "skeleton" and meta["fallback"] is True and len(meta["frames"]) == 2 and len(meta["zoom_frames"]) == 2 and meta["fps"] == 30.0
        f1 = client.get(meta["frames"][1])
        z0 = client.get(meta["zoom_frames"][0])
        assert f1.status_code == 200 and f1.headers["content-type"] == "image/jpeg" and f1.content == b"\xff\xd8y" and z0.content == b"\xff\xd8z"
        assert "max-age" in f1.headers["cache-control"]
        assert client.get("/api/reference/0160/frame/5?mode=video&flip=1").status_code == 404                 # no such frame
        assert client.get("/api/reference/0160/frame/-1?mode=video&flip=1").status_code == 404
        with client.websocket_connect("/ws") as ws:
            tick = ws.receive_json()
            assert tick["type"] == "tick" and tick["state"]["phase"] == "idle" and tick["frame"]      # base64 JPEG
            ws.send_json({"cmd": "start_attempt", "word": "0289"})
            ws.send_json({"cmd": "boom"})
            for _ in range(40):                                  # ticks may come in between
                m = ws.receive_json()
                if m["type"] == "error":
                    break
            assert m == {"type": "error", "message": "bad"}
            eng.last_result, eng.result_seq = {"success": True}, 1
            for _ in range(40):
                m = ws.receive_json()
                if m["type"] == "result":
                    break
            assert m["result"] == {"success": True}
        assert eng.commands[0] == {"cmd": "start_attempt", "word": "0289"}
    assert eng.clients == 0 and eng.started is False


def test_start_attempt_needs_a_green_position_box_and_a_round():
    # why: the start button works only when the player is in the right place (the server enforces it, not only the page)
    import threading
    from game import logic, readiness
    cfg = logic.load_config()
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.round, e.phase, e.notice, e._attempt = cfg, threading.RLock(), None, "idle", None, None
    e.ready = readiness.Readiness(False, "too_far", readiness.MESSAGES["too_far"])
    with pytest.raises(RuntimeError):
        e.start_attempt()                                               # no round
    e.round = logic.Round(logic.build_worlds(cfg)[0], cfg)
    with pytest.raises(ValueError, match="قرّب شوي"):
        e.start_attempt()                                               # red frame
    assert e.phase == "idle" and e._attempt is None
    e.ready = readiness.Readiness(True, "ok", readiness.MESSAGES["ok"])
    e.start_attempt()
    assert e.phase == "countdown" and e.time_left == cfg.countdown_seconds and e._attempt["stage"] == "countdown"
    with pytest.raises(RuntimeError):
        e.start_attempt()                                               # already running


def test_the_countdown_is_cancelled_when_the_position_is_lost():
    import threading
    from game import logic, readiness
    cfg = logic.load_config()
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.round, e.phase, e.notice = cfg, threading.RLock(), logic.Round(logic.build_worlds(cfg)[0], cfg), "idle", None
    e.ready = readiness.Readiness(True, "ok", "ok")
    e._attempt = None
    e.start_attempt()
    att = e._attempt
    e._advance_attempt(att, 10.0, {})
    e._advance_attempt(att, 10.3, {})                                   # still green: counting down
    assert e.phase == "countdown"
    e.ready = readiness.Readiness(False, "move_left", readiness.MESSAGES["move_left"])
    e._advance_attempt(att, 10.5, {})                                   # red for 0 s: not yet
    assert e.phase == "countdown"
    e._advance_attempt(att, 11.3, {})                                   # red for 0.8 s >= cancel_after_seconds
    assert e.phase == "idle" and e._attempt is None and "تحرّك لليسار" in e.notice
    assert e.round.hearts == cfg.hearts                                 # a cancelled attempt does not cost a heart


def test_an_attempt_with_a_hand_outside_the_picture_is_not_evaluated():
    # why: when a hand leaves the picture the attempt is not judged: no heart is lost, no points, and the player is told
    import threading
    import numpy as np
    from game import logic, readiness
    cfg = logic.load_config()
    e = server.Engine.__new__(server.Engine)
    e.cfg, e.lock, e.phase, e.notice, e.wh, e.attempts_dir = cfg, threading.RLock(), "idle", None, (640, 480), None
    e.round = logic.Round(logic.build_worlds(cfg)[0], cfg)
    e.ready, e._attempt, e.last_result, e.result_seq, e.info = readiness.Readiness(True, "ok", "ok"), None, None, 0, dict(camera_fps=30.0)
    e.start_attempt()
    att = e._attempt

    def frame(t, out):
        return dict(pose=np.zeros((7, 4), np.float32), hands=np.zeros((2, 21, 3), np.float32), score=np.zeros(2), found=np.zeros(2, bool),
                    label=np.full(2, -1), pose_found=False, t=t, sh_ok=True, hand_out=out)
    att["frames"] = [frame(i / 30, i % 2 == 0) for i in range(60)]        # half of the frames: a hand is outside
    e._finish_attempt(att)
    r = e.last_result
    assert r["invalid"] and not r["success"] and r["points"] == 0 and "برا الصورة" in r["message"]
    assert e.round.hearts == cfg.hearts and e.round.points == 0 and e.round.attempts == 0     # nothing counted
    assert e.phase == "result" and e.result_seq == 1 and r["diagnostics"]["hands_out_pct"] == 50.0
