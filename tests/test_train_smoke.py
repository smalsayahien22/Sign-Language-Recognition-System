import json

import pytest

pytest.importorskip("mlflow")
import evaluate  # noqa: E402
import train  # noqa: E402


def test_train_uses_shared_metric_functions():
    # why: the requirement is ONE implementation of the metrics; train.py must import them from evaluate.py
    assert train.evaluate_loader is evaluate.evaluate_loader
    assert train.per_person_accuracy is evaluate.per_person_accuracy


def test_train_smoke_then_evaluate(synth, tmp_path, capsys):
    # why: end-to-end check of the whole pipeline (data -> train -> checkpoint -> MLflow -> evaluate) on generated data
    argv = ["--fold", "holdout_03", "--limit", "60", "--epochs", "2", "--batch-size", "8", "--no-amp",
            "--d-model", "32", "--layers", "1", "--features", str(synth["features"]),
            "--runs-dir", str(tmp_path / "runs"), "--mlflow-dir", str(tmp_path / "ml"), "--name", "t"]
    train.main(argv)
    run = tmp_path / "runs" / "t"
    for f in ("best.pt", "config.json", "log.csv", "test_metrics.json", "per_person_test.json", "mlflow_run_id.txt"):
        assert (run / f).exists(), f
    m = json.loads((run / "test_metrics.json").read_text())
    assert {"test_top1", "test_top5", "test_macro_f1"} <= set(m)
    # the checkpoint written by train.py must be loadable by evaluate.py
    res = evaluate.main(["--ckpt", str(run / "best.pt"), "--features", str(synth["features"]),
                         "--splits", str(synth["splits"]), "--split", "test", "--device", "cpu"])
    assert res["n_videos"] > 0
    # smoke runs go to their own MLflow experiment
    import mlflow
    mlflow.set_tracking_uri("sqlite:///" + (tmp_path / "ml" / "mlflow.db").as_posix())
    assert mlflow.get_experiment_by_name("sujood-smoke") is not None
