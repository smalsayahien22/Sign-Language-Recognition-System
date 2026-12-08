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
