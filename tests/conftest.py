import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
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
