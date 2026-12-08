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


def test_final_fit_merges_val_and_tags_stage(synth, tmp_path):
    # why: --final-fit must train on train+val for exactly N epochs without early stopping, and the MLflow
    # tag stage must separate final runs from model-selection runs
    import mlflow
    base = ["--fold", "holdout_03", "--limit", "60", "--batch-size", "8", "--no-amp", "--d-model", "32", "--layers", "1",
            "--features", str(synth["features"]), "--runs-dir", str(tmp_path / "runs"),
            "--mlflow-dir", str(tmp_path / "ml"), "--patience", "1"]
    train.main(base + ["--epochs", "2", "--name", "sel"])
    train.main(base + ["--epochs", "9", "--final-fit", "3", "--name", "fin"])   # --final-fit overrides --epochs
    rows = (tmp_path / "runs" / "fin" / "log.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3
    cfg = json.loads((tmp_path / "runs" / "fin" / "config.json").read_text())
    assert cfg["sizes"]["train"] == 42 + 9 and "val" not in cfg["sizes"]      # 70% + 15% of 60
    assert json.loads((tmp_path / "runs" / "fin" / "test_metrics.json").read_text())["best_epoch"] == 3
    mlflow.set_tracking_uri("sqlite:///" + (tmp_path / "ml" / "mlflow.db").as_posix())
    runs = mlflow.search_runs(experiment_names=["sujood-smoke"], output_format="list")
    stage = {r.info.run_name: r.data.tags["stage"] for r in runs}
    assert stage == {"sel": "selection", "fin": "final"}
    assert {r.data.tags["split_version"] for r in runs} == {"smoke"}      # --limit runs are not on a real split


def test_tag_smoke_without_limit_goes_to_smoke_experiment(synth, tmp_path):
    # why: benchmark runs on the real splits (no --limit) must never land in the real experiment
    import mlflow
    train.main(["--fold", "holdout_03", "--splits", str(synth["splits"]), "--tag-smoke", "--epochs", "1",
                "--batch-size", "8", "--no-amp", "--d-model", "32", "--layers", "1", "--features", str(synth["features"]),
                "--runs-dir", str(tmp_path / "runs"), "--mlflow-dir", str(tmp_path / "ml"), "--name", "bench"])
    mlflow.set_tracking_uri("sqlite:///" + (tmp_path / "ml" / "mlflow.db").as_posix())
    assert mlflow.get_experiment_by_name("sujood-ksl") is None
    runs = mlflow.search_runs(experiment_names=["sujood-smoke"], output_format="list")
    assert [r.data.tags["smoke_test"] for r in runs] == ["True"]


def test_split_version_tag_comes_from_splits_meta(synth, tmp_path):
    # why: runs on different split versions (v1_day_based / v2_time_block) must be told apart in MLflow
    import mlflow
    sp = json.loads(synth["splits"].read_text())
    sp["meta"]["split_version"] = "v2_time_block"
    alt = tmp_path / "splits_v2.json"
    alt.write_text(json.dumps(sp))
    train.main(["--fold", "holdout_03", "--splits", str(alt), "--tag-smoke", "--epochs", "1", "--batch-size", "8", "--no-amp",
                "--d-model", "32", "--layers", "1", "--features", str(synth["features"]),
                "--runs-dir", str(tmp_path / "runs"), "--mlflow-dir", str(tmp_path / "ml"), "--name", "v2"])
    mlflow.set_tracking_uri("sqlite:///" + (tmp_path / "ml" / "mlflow.db").as_posix())
    runs = mlflow.search_runs(experiment_names=["sujood-smoke"], output_format="list")
    assert [r.data.tags["split_version"] for r in runs] == ["v2_time_block"]


def test_flip_is_off_by_default_and_can_be_enabled():
    # why: flip turns left/right signs into each other (flip_vs_noflip.md), so it must be an explicit opt-in
    assert train.parse_args(["--fold", "holdout_01"]).flip is False
    assert train.parse_args(["--fold", "holdout_01", "--flip"]).flip is True
    assert train.parse_args(["--fold", "holdout_01", "--no-flip"]).flip is False


def test_all_data_final_fit_trains_on_everything_and_has_no_test(synth, tmp_path):
    # why: the application model uses every video of every person; it must not report a test number (nothing is held out)
    # and must be tagged so that it can never be mistaken for a measured result
    import mlflow
    base = ["--fold", "holdout_03", "--limit", "60", "--batch-size", "8", "--no-amp", "--d-model", "32", "--layers", "1",
            "--features", str(synth["features"]), "--runs-dir", str(tmp_path / "runs"), "--mlflow-dir", str(tmp_path / "ml")]
    train.main(base + ["--final-fit", "2", "--all-data", "--name", "all"])
    cfg = json.loads((tmp_path / "runs" / "all" / "config.json").read_text())
    assert cfg["sizes"] == {"train": 60}
    assert (tmp_path / "runs" / "all" / "best.pt").exists() and not (tmp_path / "runs" / "all" / "test_metrics.json").exists()
    mlflow.set_tracking_uri("sqlite:///" + (tmp_path / "ml" / "mlflow.db").as_posix())
    r = mlflow.search_runs(experiment_names=["sujood-smoke"], output_format="list")[0]
    assert r.data.tags["stage"] == "final" and r.data.tags["all_persons"] == "true" and "test_top1" not in r.data.metrics
    with pytest.raises(SystemExit):
        train.main(base + ["--all-data", "--name", "bad"])        # no --final-fit: refused
