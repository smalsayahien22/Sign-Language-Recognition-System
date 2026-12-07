import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from evaluate import compute_metrics, per_person_accuracy, main as evaluate_main

ROOT = Path(__file__).resolve().parent.parent


def test_compute_metrics_known_values():
    # why: the metric code is the single source for train.py and evaluate.py; check it against hand-computed numbers
    logits = torch.tensor([[5., 0, 0, 0, 0, 0], [0, 5., 0, 0, 0, 0], [0, 0, 5., 0, 0, 0], [0, 0, 0, 5., 0, 0]])
    y = torch.tensor([0, 1, 3, 2])                     # 2 correct; true classes 3 and 2 are within top-5 (not top-1)
    m = compute_metrics(logits, y, n_classes=6)
    assert m["top1"] == 0.5 and m["top5"] == 1.0
    assert 0 < m["macro_f1"] < 1 and m["loss"] > 0


def test_top5_counts_second_choice():
    # why: top-5 must accept a label that is in the 5 best scores even when it is not the best
    logits = torch.tensor([[3., 2., 0, 0, 0, 0, 0, 0]]); y = torch.tensor([1])
    m = compute_metrics(logits, y, 8)
    assert m["top1"] == 0.0 and m["top5"] == 1.0


def test_per_person_accuracy():
    # why: the project reports leave-one-signer-out results, so accuracy must be split by the person folder
    rels = ["01/test/0160/a.mp4", "01/test/0160/b.mp4", "02/test/0160/c.mp4"]
    r = per_person_accuracy(rels, np.array([0, 0, 0]), np.array([0, 1, 0]))
    assert r["01"] == dict(videos=2, top1=0.5) and r["02"] == dict(videos=1, top1=1.0)


def test_evaluate_cli_outputs_json(synth, capsys):
    # why: evaluate.py is the entry point of the Docker evaluation image; it must emit the full JSON on stdout
    res = evaluate_main(["--ckpt", str(synth["ckpt"]), "--features", str(synth["features"]),
                         "--splits", str(synth["splits"]), "--split", "test", "--device", "cpu"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["n_videos"] == res["n_videos"] == 24      # person 03: 4 classes x (4 train + 2 test)
    for k in ("top1", "top5", "macro_f1"):
        assert 0.0 <= printed[k] <= 1.0
    assert printed["loss"] > 0
    assert set(printed["per_person"]) == {"03"}


def test_evaluate_runs_as_script_from_other_cwd(synth, tmp_path):
    # why: in Docker/CI it is called as `python src/evaluate.py` from an arbitrary folder; imports must still resolve
    out = tmp_path / "res.json"
    r = subprocess.run([sys.executable, str(ROOT / "src" / "evaluate.py"), "--ckpt", str(synth["ckpt"]),
                        "--features", str(synth["features"]), "--splits", str(synth["splits"]),
                        "--split", "val", "--device", "cpu", "--out", str(out)],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    assert json.loads(out.read_text())["split"] == "val"


def test_missing_split_is_a_clear_error(synth):
    # why: official_dedup has no 'val' part; the user must get a readable message, not a KeyError traceback
    try:
        evaluate_main(["--ckpt", str(synth["ckpt"]), "--features", str(synth["features"]),
                       "--splits", str(synth["splits"]), "--fold", "official_dedup", "--split", "val", "--device", "cpu"])
    except SystemExit as e:
        assert "no 'val' part" in str(e)
    else:
        raise AssertionError("expected SystemExit")
