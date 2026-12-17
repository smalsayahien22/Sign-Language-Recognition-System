"""Desktop window of "إشارتي": starts the game server and opens it in a pywebview window (or in the browser with --browser).

  python src/game/app.py [--browser] [--video clip.mp4] [--camera 0] [--dominant-hand left|right] [--checkpoint best.pt] [--port 8765]
"""
import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from game import server  # noqa: E402


def main():
    ap = server.add_engine_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--browser", action="store_true", help="open the game in the default browser instead of a desktop window")
    args = ap.parse_args()
    import uvicorn
    cfg = uvicorn.Config(server.create_app(server.make_engine(args)), host="127.0.0.1", port=args.port, log_level="warning")
    srv = uvicorn.Server(cfg)
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):                                   # wait until the server answers
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", args.port)) == 0:
                break
        time.sleep(0.1)
    url = f"http://127.0.0.1:{args.port}/"
    if not args.browser:
        try:
            import webview
            webview.create_window("إشارتي", url, width=1280, height=860, min_size=(900, 640))
            webview.start()                                # returns when the window is closed
            srv.should_exit = True
            return
        except Exception as e:                             # pywebview / its Windows backend missing: use the browser
            print(f"desktop window not available ({type(e).__name__}: {e}); opening the browser", flush=True)
    webbrowser.open(url)
    print(f"إشارتي is running at {url}  (Ctrl+C to stop)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.should_exit = True


if __name__ == "__main__":
    main()
