"""The page checks (scripts/ui_check.py) as part of the test suite: headless Microsoft Edge, mocked server, real words of game_config.json."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EDGES = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]


@pytest.mark.skipif(not any(Path(e).exists() for e in EDGES), reason="Microsoft Edge is not installed")
def test_page_checks_pass():
    # why: score and counts of the result screen, the words of every learning tab, the progress table marks, the age text, the layout while recording,
    # the dock of the sound / settings buttons and the Arabic counting rules are all checked in a real browser
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "ui_check.py")], capture_output=True, text=True, encoding="utf-8", timeout=300)
    failed = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")]
    assert r.returncode == 0 and not failed, (failed, r.stderr[-500:])
