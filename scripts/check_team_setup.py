"""Checks that this computer is ready to run the game (docs/TEAM_SETUP.md). Prints OK / PROBLEM per item.

  python scripts/check_team_setup.py [--no-camera]
"""
import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")
problems = []


def report(name, ok, detail=""):
    print(("OK       " if ok else "PROBLEM  ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        problems.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-camera", action="store_true")
    a = ap.parse_args()
    v = sys.version_info
    report("Python version", v[:2] in ((3, 10), (3, 11), (3, 12)), f"{v.major}.{v.minor}.{v.micro}; tested: 3.11")
    for mod, pip in (("numpy", "numpy"), ("cv2", "opencv-python"), ("mediapipe", "mediapipe"), ("torch", "torch"), ("PIL", "pillow"),
                     ("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("websockets", "websockets"), ("webview", "pywebview"),
                     ("cv2_enumerate_cameras", "cv2-enumerate-cameras")):
        try:
            m = importlib.import_module(mod)
            report(f"package {pip}", True, getattr(m, "__version__", ""))
        except Exception as e:
            report(f"package {pip}", False, f"{type(e).__name__}: install with  pip install -r requirements-game.txt")
    for rel, what in (("models/pose_landmarker_full.task", "MediaPipe pose model (in git)"), ("models/hand_landmarker.task", "MediaPipe hand model (in git)"),
                      ("models/class_names.json", "word names (in git)"), ("src/game/game_config.json", "game settings (in git)"),
                      ("outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt", "the final model (from the team zip)")):
        report(what, (ROOT / rel).exists(), rel)
    n = len(list((ROOT / "game_data" / "reference_skeletons").glob("*.npz"))) if (ROOT / "game_data" / "reference_skeletons").exists() else 0
    report("reference skeletons (from the team zip)", n == 151, f"{n} of 151 files in game_data/reference_skeletons/")
    try:
        import torch
        from game import variants  # noqa: F401
        import live_demo as ld
        model, classes = ld.load_model(ROOT / "outputs/runs/final_all_persons_cnn_transformer_noflip_n23/best.pt")
        report("the model loads", len(classes) == 151, f"{len(classes)} words")
    except Exception as e:
        report("the model loads", False, f"{type(e).__name__}: {e}")
    if not a.no_camera:
        try:
            import live_demo as ld
            from game import cameras as cams
            found = cams.enumerate_cameras_info()
            print("cameras found: " + (", ".join(f"[{c.index}] {c.name}" + (" (built in)" if c.builtin else " (external)" if c.builtin is False else "") for c in found) or "none listed"))
            sel, reason, _ = cams.pick_camera(found) if found else (cams.CameraInfo(0, "camera 0"), "first", None)
            cap, info = ld.open_camera(sel.index, (1280, 720), tries=2, backend=sel.backend)
            if cap is not None and cap.isOpened() and info.get("actual"):
                good = cap.read()[0]
                cap.release()
                report(f"the game would use: {sel.name} ({reason})", good, f"{info['actual'][0]}x{info['actual'][1]}")
            else:
                if cap is not None:
                    cap.release()                                        # busy camera: the object exists but is not opened
                report(f"camera {sel.name} opens", False, "close other programs that use the camera (Zoom, Teams...), or choose another with  run_game.bat --camera <name>")
        except Exception as e:
            report("camera", False, f"{type(e).__name__}: {e}")
    print("\nEverything is ready: run run_game.bat" if not problems else f"\n{len(problems)} problem(s): see TEAM_SETUP.md section 'Problems'")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
