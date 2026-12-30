import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# tests must not depend on this machine's config.local.json / real dataset: point the paths at nothing
os.environ["KSL_CONFIG"] = str(ROOT / "tests" / "_no_such_config.json")
os.environ["KSL_KARSL_DIR"] = str(ROOT / "tests" / "_no_such_karsl_dir")
os.environ["KSL_FEATURES_DIR"] = str(ROOT / "tests" / "_no_such_features_dir")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import make_dataset, make_random_checkpoint  # noqa: E402


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """Generated dataset (4 classes x 3 persons) + random checkpoint, shared by all tests of the session."""
    d = tmp_path_factory.mktemp("synth")
    info = make_dataset(d)
    info["ckpt"] = make_random_checkpoint(d / "ckpt.pt", info["classes"])
    return info


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test (and no CI run) talks to a network or to an Ollama on the machine: the only function that opens a connection is replaced.
    A test that needs the answer of the language model uses a fake (tests/test_game_ordering.py)."""
    from game import ordering

    def blocked(req, timeout=None):
        raise RuntimeError("no network in the tests")
    monkeypatch.setattr(ordering, "_urlopen", blocked)
