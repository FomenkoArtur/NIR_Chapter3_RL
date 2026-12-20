"""Resume Part 7b final report without changing hash-covered evaluation code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ideal_v2 import run_final_eval2


LOCK_PATH = PROJECT_ROOT / "ideal_v2" / "results" / "v2_test2.lock"
ORIGINAL_RENDER_REPORT = run_final_eval2._render_report


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def adapt_report_payload(result: dict) -> dict:
    """Expose the aggregate's P1-without-sign table where the renderer expects it."""
    if "p1_without_sign" in result:
        return result
    summaries = result.get("summaries")
    if not isinstance(summaries, dict) or "p1_without_sign" not in summaries:
        raise KeyError("aggregate does not contain summaries.p1_without_sign")
    adapted = dict(result)
    adapted["p1_without_sign"] = summaries["p1_without_sign"]
    return adapted


def _render_payload_with_lock(result: dict, config: dict,
                              switch_details: dict, lock: dict) -> str:
    adapted = adapt_report_payload(result)
    report = ORIGINAL_RENDER_REPORT(adapted, config, switch_details)
    return report + "\n".join([
        "",
        "## Сбой отчёта и возобновление",
        "",
        "Первый проход завершил обработку условий и агрегацию, но штатный рендерер завершился с `KeyError: 'p1_without_sign'`: поле создаётся внутри `summaries`, а читалось на верхнем уровне результата.",
        "Для восстановления применён внешний адаптер `tools_post/resume_final2.py`: он копирует `summaries.p1_without_sign` на верхний уровень только для вызова неизменённого `_render_report`; оценщик и агрегатор не изменялись.",
        "Описание поправки сохранено в `ideal_v2/PREREG_AMENDMENT_5.md` и отмечено тегом `part7b2-report-adapter`.",
        f"Возобновление выполнено штатным путём `--final --resume` с совпавшей идентичностью lock; состояние lock после прохода: `{lock.get('state')}`, загрузок архива по lock: {lock.get('test_archive_load_count')}.",
        "Численные значения кэшей и частичного JSON не просматривались вручную перед возобновлением; синтетический тест адаптера выполнен отдельно без обращения к `v2_test2`.",
        "",
    ])


def _render_with_adapter(result: dict, config: dict, switch_details: dict) -> str:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    return _render_payload_with_lock(result, config, switch_details, lock)


def resume() -> None:
    if not LOCK_PATH.is_file():
        raise RuntimeError("resume requires the existing v2_test2 lock")
    saved_lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if saved_lock.get("state") != "in_progress":
        raise RuntimeError("resume is allowed only for an in_progress lock")

    # Identity construction checks source/config/artifact hashes without decoding test data.
    current_identity, _ = run_final_eval2._build_identity()
    if current_identity != saved_lock.get("identity"):
        raise RuntimeError("current source/config/artifact identity differs from lock")
    if current_identity["source_tree_sha256"] != saved_lock["identity"].get("source_tree_sha256"):
        raise RuntimeError("source_tree_sha256 differs from the in-progress lock")
    if current_identity["config_sha256"] != saved_lock["identity"].get("config_sha256"):
        raise RuntimeError("configuration hash differs from the in-progress lock")

    expected_hashes = {
        "ideal_v2/run_final_eval2.py": "b5af314abdcc748511500a0e8a0addf47674184259af3e0f8f379ceeed8b3e21",
        "ideal_v2/final_eval2.py": "8b86225ab4a7ffa8842b87af4ed188ad39d8e7dec6305fee0695c151e68cbf3f",
        "ideal_v2/final2_config.json": "c7856ade5215a122d2d0af60211fb640595ca23487b1fb72b406cbbd6aa135d4",
    }
    for relative_path, expected in expected_hashes.items():
        if _sha256(PROJECT_ROOT / relative_path) != expected:
            raise RuntimeError(f"protected input hash changed: {relative_path}")

    run_final_eval2._render_report = _render_with_adapter
    sys.argv = ["ideal_v2.run_final_eval2", "--final", "--resume"]
    run_final_eval2.main()


if __name__ == "__main__":
    resume()