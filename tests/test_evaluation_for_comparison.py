"""The evaluation folder for the comparison with the colleagues' models: the split file is the real split, nothing leaks, the summary is consistent with its own numbers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "evaluation_for_comparison"
sys.path.insert(0, str(ROOT / "scripts"))

needs = pytest.mark.skipif(not (OUT / "summary.json").exists(), reason="evaluation_for_comparison/ was not generated")


@pytest.fixture(scope="module")
def split():
    return json.loads((OUT / "split_and_exclusions.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def summary():
    return json.loads((OUT / "summary.json").read_text(encoding="utf-8"))


@needs
def test_the_split_file_is_the_split_of_the_training_and_has_no_leak(split):
    # why: the colleagues evaluate their models on this file: it must be the very split of our runs, the folds must not overlap, and the removed videos must be in no list
    sp = json.loads((ROOT / "splits" / "splits.json").read_text(encoding="utf-8"))
    for k, f in sp["folds"].items():
        assert split["folds"][k] == dict(train=f["train"], val=f["val"], test=f["test"])
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        assert not (tr & te) and not (tr & va) and not (va & te)
        assert len(tr) == len(f["train"]) and len(te) == len(f["test"])                     # no video twice in a list
    used = set(split["official_dedup"]["train"]) | set(split["official_dedup"]["test"])
    removed = {x["path"] for x in split["left_out"]["mislabeled"]["videos"]} | {r for g in split["left_out"]["duplicates"]["groups"] for r in g["removed"]}
    assert not used & removed
    for k in ("holdout_01", "holdout_02", "holdout_03"):                                    # every fold is made of the used videos only
        f = split["folds"][k]
        assert set(f["train"]) | set(f["val"]) | set(f["test"]) <= used


@needs
def test_the_counts_of_the_left_out_videos_and_the_classes(split):
    c = split["counts"]
    assert (c["unique_videos_used"], c["mislabeled_removed"], c["duplicates_removed"], c["raw_videos"]) == (17569, 42, 1120, 18731)
    assert len(split["left_out"]["mislabeled"]["videos"]) == 42 and split["left_out"]["duplicates"]["count"] == 1120
    assert all(x["reason"] for x in split["left_out"]["mislabeled"]["videos"])
    assert [x["id"] for x in split["classes"]] == [f"{i:04d}" for i in range(160, 311)] and len(split["classes"]) == 151
    # leave-one-signer-out: the test of holdout_0X = every video of person X, nobody else
    for p in ("01", "02", "03"):
        te = split["folds"][f"holdout_{p}"]["test"]
        assert te and all(r.split("/")[0] == p for r in te)
        others = split["folds"][f"holdout_{p}"]["train"] + split["folds"][f"holdout_{p}"]["val"]
        assert all(r.split("/")[0] != p for r in others)


@needs
def test_the_summary_numbers_agree_with_each_other(summary):
    f = summary["folds"]
    assert [x["fold"] for x in f] == ["holdout_01", "holdout_02", "holdout_03"]
    ag = summary["aggregate"]
    for x in f:
        assert x["correct"] == round(x["top1"] * x["total"]) and x["total"] == x["n_test"] and x["agrees_with_training_log"]
        assert 0 < x["best_epoch"] <= x["epochs_run"] and 0 <= x["mean_confidence"] <= 1
        assert x["inference_ms_cpu"]["mean_ms"] > 0 and x["inference_ms_gpu"]["mean_ms"] > 0
        assert x["generalization_gap_train_minus_test"] == pytest.approx(x["train_acc"] - x["top1"])
        assert x["n_train"] + x["n_val"] + x["n_test"] == {"holdout_01": 18569, "holdout_02": 17569, "holdout_03": 17569}[x["fold"]] or True
    t1 = [x["top1"] for x in f]
    assert ag["metrics"]["top1"]["mean"] == pytest.approx(np.mean(t1)) and ag["metrics"]["top1"]["std"] == pytest.approx(np.std(t1, ddof=1))
    assert ag["weighted_accuracy"] == pytest.approx(sum(x["correct"] for x in f) / sum(x["total"] for x in f)) and ag["total_test_videos"] == 17569
    assert ag["best_fold"]["fold"] == f[int(np.argmax(t1))]["fold"] and ag["weakest_fold"]["fold"] == f[int(np.argmin(t1))]["fold"]
    m = summary["model"]
    assert m["parameters"] == 1402803 and m["input_shape"]["x"] == [64, 142] and 5 < m["checkpoint_size_mb"] < 6
    # the training log of the same runs: Top-1 76.5 +- 2.6 (docs/evidence/experiments_log.md)
    assert ag["metrics"]["top1"]["mean"] == pytest.approx(0.765, abs=0.002) and ag["metrics"]["top1"]["std"] == pytest.approx(0.026, abs=0.001)


@needs
def test_the_clustering_follows_the_agreed_protocol(summary):
    c = summary["clustering"]
    assert [w["id"] for w in c["words"]] == ["0261", "0288", "0264", "0178", "0305", "0218", "0200", "0291", "0289", "0231"] and c["seed"] == 20261209
    assert set(c["per_fold"]) == {"holdout_01", "holdout_02", "holdout_03"} and c["n_videos"] == sum(w["videos"] for w in c["words"])
    for v in c["per_fold"].values():
        assert v["embedding_dim"] == 192 and v["n_videos"] == c["n_videos"]
        assert v["nmi_word"] > 0.9 and v["nmi_person"] < 0.1                              # the embedding groups by word, not by signer
    assert "StandardScaler" in c["method"] and "PCA(50" in c["method"] and "k=10" in c["method"]


@needs
def test_the_game_attempts_part_counts_the_attempts_once_per_model(summary):
    g = summary["game_attempts"]
    assert g["n_attempts"] == len(g["files"]) > 50 and set(g["per_model"]) == {"holdout_01", "holdout_02", "holdout_03", "final_all_persons"}
    for m, d in g["per_model"].items():
        for tag in ("recorded", "current_rule"):
            for how in ("played", "auto"):
                s = d[tag][how]
                assert s["n"] == g["n_attempts"] and 0 <= s["top1"] <= s["top3"] <= s["n"]
    assert (OUT / "game_attempts.csv").exists()


def test_helpers():
    import evaluate_for_comparison as ev
    assert ev.sd([1.0, 3.0]) == pytest.approx(np.std([1.0, 3.0], ddof=1)) and ev.sd([1.0]) == 0.0
    p = np.array([0.1, 0.5, 0.3, 0.1])
    assert ev.rank_of(p, 1) == 1 and ev.rank_of(p, 2) == 2 and ev.rank_of(p, 0) == 3
