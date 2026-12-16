import subprocess
import sys
from pathlib import Path


def test_h8_resume_tools_import_without_running_training_or_evaluation():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h8_resume.py", "tools/run_c1_h8_resume.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()