import subprocess
import sys
from pathlib import Path


def test_h16_freeze_and_runner_help_are_read_only():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h16.py", "tools/run_c1_h16.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()