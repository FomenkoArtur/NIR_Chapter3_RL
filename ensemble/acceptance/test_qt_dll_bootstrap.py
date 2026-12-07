import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Windows Qt DLL search paths are platform-specific")
@pytest.mark.parametrize("imports", (
    "import torch; import gui; from PySide6 import QtCore, QtWidgets",
    "import gui; from PySide6 import QtCore, QtWidgets; import torch",
))
def test_gui_bootstrap_supports_both_torch_and_qt_import_orders(imports):
    result = subprocess.run(
        [sys.executable, "-c", imports],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr