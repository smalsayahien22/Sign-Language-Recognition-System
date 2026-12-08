"""models/class_names.json: {class_id: [arabic, english]} from KARSL-150_Labels.xlsx (used by live_demo.py).

  python scripts/export_class_names.py [--out models/class_names.json]
"""
import argparse
import json
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config  # noqa: E402

ap = argparse.ArgumentParser()
config.add_path_args(ap)
ap.add_argument("--out", default=str(ROOT / "models" / "class_names.json"))
a = ap.parse_args()
config.apply_args(a)
ws = openpyxl.load_workbook(config.karsl_dir() / "KARSL-150_Labels.xlsx").active
names = {f"{int(r[0]):04d}": [r[1], r[2]] for r in ws.iter_rows(values_only=True) if isinstance(r[0], (int, float))}
Path(a.out).write_text(json.dumps(names, ensure_ascii=False, indent=0), encoding="utf-8")
print(len(names), "words ->", a.out)
