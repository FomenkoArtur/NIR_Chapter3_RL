"""Lock и контролируемая загрузка запечатанного v2_test."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import numpy as np


def acquire_final_test_lock(lock_path: Path, *, identity: dict | None = None,
                            resume: bool = False) -> str:
    """Атомарно резервирует запуск; resume допустим только с теми же хэшами."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if lock_path.exists():
        if not resume:
            raise RuntimeError(
                f"финальная оценка уже запускалась; lock существует: {lock_path}")
        try:
            saved = json.loads(lock_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("существующий lock нечитаем; возобновление запрещено") from exc
        if saved.get("state") != "in_progress":
            raise RuntimeError("завершённый lock запрещает повторный запуск")
        if identity is None or saved.get("identity") != identity:
            raise RuntimeError("hashes запуска отличаются; возобновление запрещено")
        return "resumed"
    if resume:
        raise RuntimeError("--resume указан, но lock отсутствует")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        descriptor = os.open(lock_path, flags)
    except FileExistsError as exc:
        raise RuntimeError(
            f"финальная оценка уже запускалась; lock существует: {lock_path}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as lock_file:
        json.dump({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "state": "in_progress",
            "identity": identity,
        }, lock_file, ensure_ascii=False)
        lock_file.write("\n")
    return "created"


def mark_final_test_lock(lock_path: Path, identity: dict, state: str) -> None:
    if state not in ("in_progress", "completed"):
        raise ValueError(f"invalid final lock state: {state}")
    saved = json.loads(lock_path.read_text(encoding="utf-8"))
    if saved.get("identity") != identity:
        raise RuntimeError("lock identity changed; refusing to update it")
    saved["state"] = state
    saved["updated_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = lock_path.with_suffix(lock_path.suffix + ".tmp")
    temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(lock_path)


def _increment_test_load_count(lock_path: Path, identity: dict) -> int:
    saved = json.loads(lock_path.read_text(encoding="utf-8"))
    if saved.get("identity") != identity or saved.get("state") != "in_progress":
        raise RuntimeError("lock identity/state changed during test loading")
    count = int(saved.get("test_archive_load_count", 0)) + 1
    saved["test_archive_load_count"] = count
    temporary = lock_path.with_suffix(lock_path.suffix + ".tmp")
    temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(lock_path)
    return count


def load_v2_test_once(data_dir: Path, results_dir: Path, *,
                      identity: dict | None = None,
                      resume: bool = False) -> dict[str, np.ndarray]:
    """Сначала создаёт/проверяет lock, затем проверяет seal и читает split."""
    acquire_final_test_lock(results_dir / "v2_test.lock",
                            identity=identity, resume=resume)
    test_path = data_dir / "v2_test.npz"
    seal_path = data_dir / "v2_test.sha256"
    expected = seal_path.read_text(encoding="ascii").split()[0]
    payload = test_path.read_bytes()
    _increment_test_load_count(results_dir / "v2_test.lock", identity)
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise ValueError("SHA-256 v2_test не совпадает с зарегистрированной суммой")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def main() -> None:
    raise SystemExit(
        "Используйте `python -m ideal_v2.run_final_eval`; этот модуль содержит только lock.")


if __name__ == "__main__":
    main()