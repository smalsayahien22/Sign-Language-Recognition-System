"""End-to-end self test of the game without a camera: a KArSL video plays as the 'camera' (looping, real time), a WebSocket client
plays the page: select a world, start an attempt for the current word, wait for the result; then an attempt for another word.

  python scripts/game_selftest.py [--checkpoint best.pt] [--port 8799]
"""
import argparse
import asyncio
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402
from game import logic, server  # noqa: E402


async def play(port, expect_word, camera=False):
    import websockets
    log, phases = [], []
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        async def until(pred, timeout):
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout))
                if m["type"] == "tick":
                    st = m["state"]
                    if not phases or phases[-1][0] != st["phase"]:
                        phases.append((st["phase"], round(st["time_left"], 1)))
                if pred(m):
                    return m
            raise TimeoutError("no matching message")
        out = {}
        m = await until(lambda m: m["type"] == "tick" and m["frame"], 60)
        out["frame_bytes"] = len(m["frame"])
        await ws.send(json.dumps({"cmd": "select_world", "world": "greetings"}))
        m = await until(lambda m: m["type"] == "tick" and m["state"]["round"], 10)
        out["word"] = m["state"]["round"]["word"]["id"]
        assert out["word"] == expect_word, (out["word"], expect_word)
        await ws.send(json.dumps({"cmd": "start_attempt", "word": out["word"]}))
        r = await until(lambda m: m["type"] == "result", 40)
        out["result1"] = r["result"]
        if camera:
            out.update(result2=r["result"], error="(camera run: second attempt skipped)", phases=phases)
            return out
        await asyncio.sleep(0.3)
        await ws.send(json.dumps({"cmd": "start_attempt"}))       # next word (or the same one after a failure)
        r = await until(lambda m: m["type"] == "result", 40)
        out["result2"] = r["result"]
        await ws.send(json.dumps({"cmd": "start_attempt", "word": "0160"}))   # not the current word: refused
        e = await until(lambda m: m["type"] == "error", 10)
        out["error"] = e["message"]
        out["phases"] = phases
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(server.DEFAULT_CHECKPOINT))
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--camera", action="store_true", help="use the real camera (one attempt, whatever is in front of it; no frames are saved)")
    a = ap.parse_args()
    cfg = logic.load_config()
    first = logic.build_worlds(cfg)[0].words[0].id
    video = None if a.camera else sorted((config.karsl_dir() / "02" / "test" / first).glob("*.mp4"))[0]
    tmp = Path(tempfile.mkdtemp())
    eng = server.Engine(a.checkpoint, cfg, video=str(video) if video else None, progress_path=tmp / "progress.json")
    import uvicorn
    srv = uvicorn.Server(uvicorn.Config(server.create_app(eng), host="127.0.0.1", port=a.port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    t0 = time.monotonic()
    out = asyncio.run(play(a.port, first, a.camera))
    print(f"video word {first}; whole cycle took {time.monotonic() - t0:.1f} s (ready {cfg.ready_seconds}s + recording {cfg.attempt_seconds}s per attempt)")
    print("preview JPEG (base64) bytes:", out["frame_bytes"], "| phases seen:", [p for p, _ in out["phases"]])
    for k in ("result1", "result2"):
        r = out[k]
        print(k, {x: r[x] for x in ("success", "stars", "points", "sign_found", "segment_frames")}, "| target", r["target"]["en"],
              "| top3", [(t["en"], t["prob"]) for t in r["top3"]], "| round", {x: r["round"][x] for x in ("hearts", "points", "progress")})
    print("refused command:", out["error"])
    srv.should_exit = True
    time.sleep(0.5)


if __name__ == "__main__":
    main()
