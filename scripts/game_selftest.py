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
    first_word = expect_word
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
        m = await until(lambda m: m["type"] == "tick" and m["state"]["ready"]["ok"], 30)       # the position box turns green
        out["ready"] = m["state"]["ready"]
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
        await ws.send(json.dumps({"cmd": "start_practice", "word": first_word}))        # free practice of the same word (the learning page)
        await until(lambda m: m["type"] == "tick" and m["state"]["round"] and m["state"]["round"]["practice"], 10)
        await asyncio.sleep(0.3)
        await ws.send(json.dumps({"cmd": "start_attempt"}))
        r = await until(lambda m: m["type"] == "result", 40)
        out["practice"] = r["result"]
        out["phases"] = phases
        return out


async def play_sentences(port):
    """The sentences and the free translation through the real engine (the looping video is the 'camera': it is a sign video, not a sentence, so what is checked is that
    the whole chain works - signs found, every word judged in its place, a recording saved with the right sentence, the free text - not the accuracy: see sentence_eval.py)."""
    import websockets
    out = {}
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:
        async def until(pred, timeout):
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout:
                m = json.loads(await asyncio.wait_for(ws.recv(), timeout))
                if pred(m):
                    return m
            raise TimeoutError("no matching message")
        ready = lambda m: m["type"] == "tick" and m["state"]["ready"]["ok"]
        await until(ready, 30)
        m = await until(lambda m: m["type"] == "tick", 10)
        out["default_mode"] = m["state"]["sentence_mode"]                           # word by word is the default
        await ws.send(json.dumps({"cmd": "set_sentence_mode", "mode": "continuous"}))     # the long flow below checks the continuous cutting (a setting)
        await until(lambda m: m["type"] == "tick" and m["state"]["sentence_mode"] == "continuous", 10)
        await ws.send(json.dumps({"cmd": "select_world", "world": "sentences"}))
        m = await until(lambda m: m["type"] == "tick" and m["state"]["round"], 10)
        r0 = m["state"]["round"]
        out["round"] = dict(kind=r0["kind"], sentence=r0["sentence"]["text"], words=len(r0["sentence"]["words"]))
        await ws.send(json.dumps({"cmd": "start_attempt"}))
        m = await until(lambda m: m["type"] == "tick" and m["state"]["phase"] == "recording" and m["state"]["sentence_live"], 20)
        out["live"] = m["state"]["sentence_live"]
        out["seconds"] = m["state"]["attempt_seconds"]
        await asyncio.sleep(4.0)                                                  # the sign video plays; then the player says "خلصت"
        await ws.send(json.dumps({"cmd": "finish_attempt"}))
        r = await until(lambda m: m["type"] == "result", 40)
        out["result"] = r["result"]
        await asyncio.sleep(0.3)
        await ws.send(json.dumps({"cmd": "start_record", "sentence": r0["sentence"]["id"]}))      # recording for the measurement: the sentence is given
        await until(lambda m: m["type"] == "tick" and m["state"]["round"] and m["state"]["round"].get("record"), 10)
        await asyncio.sleep(0.3)
        await ws.send(json.dumps({"cmd": "start_attempt"}))
        await until(lambda m: m["type"] == "tick" and m["state"]["phase"] == "recording", 20)
        await asyncio.sleep(3.0)
        await ws.send(json.dumps({"cmd": "finish_attempt"}))
        out["record"] = (await until(lambda m: m["type"] == "result", 40))["result"]
        await ws.send(json.dumps({"cmd": "abandon"}))
        await until(lambda m: m["type"] == "tick" and not m["state"]["round"], 10)
        await ws.send(json.dumps({"cmd": "set_sentence_mode", "mode": "word_by_word"}))          # word by word: the pause with "the next word", then leaving is saved with its reason
        await ws.send(json.dumps({"cmd": "select_world", "world": "sentences"}))
        await until(lambda m: m["type"] == "tick" and m["state"]["round"] and m["state"]["sentence_mode"] == "word_by_word", 10)
        await ws.send(json.dumps({"cmd": "start_attempt"}))
        m = await until(lambda m: m["type"] == "tick" and m["state"]["phase"] == "recording" and m["state"]["sentence_live"], 20)
        out["wbw_live"], out["wbw_seconds"] = m["state"]["sentence_live"], m["state"]["attempt_seconds"]
        await asyncio.sleep(2.0)
        await ws.send(json.dumps({"cmd": "finish_attempt"}))                                   # "خلصت الكلمة": the window of word 1 ends, the pause starts
        m = await until(lambda m: m["type"] == "tick" and m["state"]["sentence_live"] and m["state"]["sentence_live"]["gap"], 10)
        out["gap"] = m["state"]["sentence_live"]
        await ws.send(json.dumps({"cmd": "abandon"}))
        await until(lambda m: m["type"] == "tick" and not m["state"]["round"], 10)
        await ws.send(json.dumps({"cmd": "free_start"}))                              # free translation: 3 s countdown, then the signs are found continuously
        m = await until(lambda m: m["type"] == "tick" and m["state"]["free"] and m["state"]["free"]["stage"] == "running", 20)
        await asyncio.sleep(6.0)
        await ws.send(json.dumps({"cmd": "free_stop"}))
        m = await until(lambda m: m["type"] == "tick" and m["state"]["free"] and not m["state"]["free"]["active"], 10)
        out["free"] = {k: m["state"]["free"][k] for k in ("signs", "text")} | dict(words=len(m["state"]["free"]["words"]), pending=bool(m["state"]["free"]["pending"]))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")                  # the position message is Arabic (a Windows console is cp1252 by default)
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(server.DEFAULT_CHECKPOINT))
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--camera", action="store_true", help="use the real camera (one attempt, whatever is in front of it; no frames are saved)")
    a = ap.parse_args()
    cfg = logic.load_config()
    first = logic.build_worlds(cfg)[0].words[0].id
    video = None if a.camera else sorted((config.karsl_dir() / "02" / "test" / first).glob("*.mp4"))[0]
    tmp = Path(tempfile.mkdtemp())
    from game import profiles as prof
    eng = server.Engine(a.checkpoint, cfg, video=str(video) if video else None, attempts_dir=tmp / "game_attempts", recordings_dir=tmp / "sentence_recordings", log_path=tmp / "sentence_log.txt", settings_path=tmp / "settings.json",
                        profiles=prof.ProfileStore(tmp / "game_data" / "profiles.json"))
    import uvicorn
    srv = uvicorn.Server(uvicorn.Config(server.create_app(eng), host="127.0.0.1", port=a.port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    time.sleep(1.5)
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/api/profiles", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps(dict(name="selftest", age_group="18-30", reason="learn", sign_level="beginner", dominant_hand="right")).encode())
    pid = json.load(urllib.request.urlopen(req))["id"]                       # the page registers the player first
    t0 = time.monotonic()
    out = asyncio.run(play(a.port, first, a.camera))
    print(f"video word {first}; whole cycle took {time.monotonic() - t0:.1f} s (countdown {cfg.countdown_seconds}s + recording {cfg.attempt_seconds}s per attempt)")
    print("preview JPEG (base64) bytes:", out["frame_bytes"], "| phases seen:", [p for p, _ in out["phases"]])
    for k in ("result1", "result2"):
        r = out[k]
        print(k, {x: r[x] for x in ("success", "stars", "points", "sign_found", "segment_frames")}, "| target", r["target"]["en"],
              "| top3", [(t["en"], t["prob"]) for t in r["top3"]], "| round", {x: r["round"][x] for x in ("hearts", "points", "progress")})
    print("refused command:", out["error"])
    print("position box:", out["ready"])
    d = out["result1"]["diagnostics"]
    print("diagnostics:", d)
    saved = sorted((tmp / "game_attempts").glob("*.npz"))
    import numpy as np
    z = np.load(saved[0])
    print("saved attempts:", [f.name for f in saved], "| keys of the first:", sorted(z.files)[:12], "...",
          "| target", str(z["target"]), "| frames", len(z["pose"]), "| fps", float(z["fps"]))
    base = f"http://127.0.0.1:{a.port}"
    ref = json.load(urllib.request.urlopen(f"{base}/api/reference/{first}/meta?mode=video"))             # what the page uses: URLs of small JPEGs
    print("reference:", {k: ref[k] for k in ("mode", "fps", "fallback", "reason", "video_available", "skeleton_available")}, "| frames", len(ref["frames"]),
          "| hands inset frames", len(ref["zoom_frames"]))
    f0 = urllib.request.urlopen(base + ref["frames"][0]).read()
    z0 = urllib.request.urlopen(base + ref["zoom_frames"][0]).read() if ref["zoom_frames"] else b""
    print("first frame", len(f0) // 1024, "KB, inset frame", len(z0) // 1024, "KB (each a separate small response)")
    ref2 = json.load(urllib.request.urlopen(f"{base}/api/reference/{first}/meta?mode=skeleton"))
    print("reference skeleton:", ref2["mode"], len(ref2["frames"]), "frames")
    # profiles: every attempt is linked to the player, the practice does not touch the progress
    rows = eng.profiles.read_history(pid)
    print("history:", [(r["mode"], r["word"], r["success"], r["points"]) for r in rows])
    assert [r["mode"] for r in rows] == ["play", "play", "practice"], rows
    p = out["practice"]
    assert p["practice"] is True and p["points"] == 0 and p["round"]["practice"] and p["round"]["hearts"] == cfg.hearts, p["round"]
    tags = [json.loads(str(np.load(f)["profile"])) for f in saved]
    modes = [str(np.load(f)["mode"]) for f in saved]
    print("recordings carry the player:", tags[0], modes)
    assert all(t["id"] == pid and "name" not in t for t in tags) and modes == ["play", "play", "practice"], (tags, modes)
    prog = json.loads(eng.profiles.progress_path(pid).read_text(encoding="utf-8"))
    print("progress of the player:", prog)
    assert prog["total_points"] == out["result2"]["round"]["points"] and prog["rounds_played"] == 1
    st = json.load(urllib.request.urlopen(f"{base}/api/profiles/{pid}/stats"))
    csv_text = urllib.request.urlopen(f"{base}/api/profiles/{pid}/export.csv").read().decode("utf-8-sig")
    print("stats summary:", st["summary"], "| csv lines", len(csv_text.splitlines()))
    assert st["summary"]["attempts"] == 2 and st["summary"]["practice_attempts"] == 1 and len(csv_text.splitlines()) == 4 and "selftest" not in csv_text
    print("PROFILE SELFTEST: OK")
    if not a.camera:
        so = asyncio.run(play_sentences(a.port))
        res, rec = so["result"], so["record"]
        d = res["sentence"]
        print("sentence:", so["round"], "| live while recording:", so["live"], "| window", so["seconds"], "s")
        print("sentence result:", {x: res[x] for x in ("success", "stars", "points")}, "| words", [(w["ar"], w["ok"], w["found"], (w["predicted"] or {}).get("ar")) for w in d["words"]],
              "| signs found", d["n_segments"], "| passed", d["passed"], "all ok", d["all_ok"])
        print("word by word:", {"default": so["default_mode"], "live": so["wbw_live"], "window": so["wbw_seconds"], "pause": so["gap"]})
        left = sorted((tmp / "game_attempts").glob("*_abandoned.npz"))
        log = (tmp / "sentence_log.txt").read_text(encoding="utf-8") if (tmp / "sentence_log.txt").exists() else ""
        print("abandoned attempt saved:", [f.name for f in left], "| log:", log.strip().splitlines()[-2:])
        assert so["default_mode"] == "word_by_word" and so["wbw_live"]["mode"] == "word_by_word" and so["wbw_seconds"] == cfg.sentences["word_window_seconds"]
        assert so["gap"]["gap"] and so["gap"]["current"] == 2 and 0 < so["gap"]["gap_left"] <= cfg.sentences["word_gap_seconds"] and len(left) == 1 and "ABANDONED" in log and "UGREEN" not in "x"
        files = sorted((tmp / "sentence_recordings").glob("*.npz"))
        z = np.load(files[0]) if files else None
        print("recording for the measurement:", [f.name for f in files], "| expected", None if z is None else str(z["expected"]), "| signs", None if z is None else z["signs"].tolist(),
              "| practice", rec["practice"], "points", rec["points"])
        print("free translation:", so["free"])
        assert so["round"]["kind"] == "sentences" and so["live"]["n"] == so["round"]["words"] and so["live"]["mode"] == "continuous" and so["seconds"] == cfg.sentences["max_record_seconds"]
        assert len(d["words"]) == so["round"]["words"] and all("ar" in w and "ok" in w for w in d["words"]) and res["round"]["kind"] == "sentences"
        assert len(files) == 1 and files[0].name.endswith("_rec.npz") and json.loads(str(z["expected"])) == [w["id"] for w in d["words"]] and rec["practice"] and rec["points"] == 0 and rec["round"]["hearts"] == cfg.hearts
        assert not any(f.name.endswith("_rec.npz") for f in (tmp / "game_attempts").glob("*.npz"))
        assert so["free"]["signs"] >= 0
        print("SENTENCE SELFTEST: OK")
    srv.should_exit = True
    time.sleep(0.5)


if __name__ == "__main__":
    main()
