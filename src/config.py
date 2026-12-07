"""Machine-specific data paths (the dataset and the extracted features are NOT inside the repo).

Resolution order for each path:  command line (--karsl-dir / --features-dir)  >  environment variable
(KSL_KARSL_DIR / KSL_FEATURES_DIR)  >  config.local.json in the repo root (not in git; see config.example.json)
>  default inside the repo (KArSLn/ , features_v2/).  Relative paths are relative to the repo root.
KSL_CONFIG=<file> points to a different config file.
Command-line values are exported through the environment so that multiprocessing workers see them too.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT = {"karsl_dir": "KArSLn", "features_dir": "features_v2"}
_ENV = {"karsl_dir": "KSL_KARSL_DIR", "features_dir": "KSL_FEATURES_DIR"}


def _file_values():
    f = Path(os.environ.get("KSL_CONFIG") or ROOT / "config.local.json")
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def _get(key):
    v = os.environ.get(_ENV[key]) or _file_values().get(key) or _DEFAULT[key]
    p = Path(v).expanduser()
    return p if p.is_absolute() else ROOT / p


def karsl_dir():
    """Folder with the original KArSL videos (01|02|03/train|test/<sign>/...) and KARSL-150_Labels.xlsx."""
    return _get("karsl_dir")


def features_dir():
    """Folder with the extracted .npz keypoint files (mirrors the KArSL folder structure)."""
    return _get("features_dir")


def add_path_args(parser):
    parser.add_argument("--karsl-dir", default=None, help="original KArSL folder (default: config.local.json)")
    parser.add_argument("--features-dir", default=None, help="extracted .npz folder (default: config.local.json)")


def apply_args(args):
    """Export command-line overrides (also visible to spawned worker processes)."""
    if getattr(args, "karsl_dir", None):
        os.environ[_ENV["karsl_dir"]] = str(Path(args.karsl_dir).resolve())
    if getattr(args, "features_dir", None):
        os.environ[_ENV["features_dir"]] = str(Path(args.features_dir).resolve())


if __name__ == "__main__":
    print("karsl_dir   :", karsl_dir())
    print("features_dir:", features_dir())
