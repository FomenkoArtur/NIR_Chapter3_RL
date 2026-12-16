"""Изолированный протокол второго поколения для эксперимента в ``ideal``."""

from pathlib import Path
import sys


_IDEAL_DIR = str(Path(__file__).resolve().parents[1] / "ideal")
if _IDEAL_DIR not in sys.path:
    sys.path.insert(0, _IDEAL_DIR)