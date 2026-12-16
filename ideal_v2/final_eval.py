"""Одноразовый доступ к запечатанному v2_test для Части 6."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np


def acquire_final_test_lock(lock_path: Path) -> None:
    """Атомарно резервирует единственный финальный запуск."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        descriptor = os.open(lock_path, flags)
    except FileExistsError as exc:
        raise RuntimeError(
            f"финальная оценка уже запускалась; lock существует: {lock_path}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as lock_file:
        json.dump({"created_utc": datetime.now(timezone.utc).isoformat()}, lock_file)
        lock_file.write("\n")


def load_v2_test_once(data_dir: Path, results_dir: Path) -> dict[str, np.ndarray]:
    """Сначала создаёт lock, затем единожды читает и проверяет sealed split."""
    acquire_final_test_lock(results_dir / "v2_test.lock")
    test_path = data_dir / "v2_test.npz"
    seal_path = data_dir / "v2_test.sha256"
    expected = seal_path.read_text(encoding="ascii").split()[0]
    payload = test_path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError("SHA-256 v2_test не совпадает с зарегистрированной суммой")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def main() -> None:
    raise SystemExit(
        "v2_test закрыт до Части 6; в Части 1 запускать этот модуль нельзя")


if __name__ == "__main__":
    main()