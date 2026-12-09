"""Fresh B5-C retry adapter; qualification is one-use and baseline-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import b5_seed_registry as SeedRegistry
from tools import qualify_b5_baseline_gap as B5


ATTEMPT_ID = "B5-C-attempt-2-20261209"
PROTOCOL_PATH = "docs/PREREGISTRATION_B5_ATTEMPT_2_AMENDMENT_2.md"
TAG_NAME = "prereg-B5-C-A2-20261209-r2"
MANIFEST_PATH = ROOT / "diagnostics" / "b5_attempt2_prerun_manifest_revision2_20261209.json"
REGISTRY_PATH = ROOT / "diagnostics" / "b5_attempt2_seed_registry_revision2_20261209.json"
SUPERSEDED_REGISTRY_PATH = ROOT / "diagnostics" / "b5_attempt2_seed_registry_revision1_20261209.json"
LOCK_PATH = ROOT / "diagnostics" / "b5_baseline_gap_qualification_attempt2_revision2_20261209.lock"
OUTPUT_PATH = ROOT / "diagnostics" / "b5_baseline_gap_qualification_attempt2_revision2_20261209.json"
FAILURE_PATH = ROOT / "diagnostics" / "b5_baseline_gap_qualification_attempt2_revision2_technical_failure_20261209.json"
DRY_RUN_JSON = ROOT / "diagnostics" / "b5_attempt2_dry_run_20261209.json"
DRY_RUN_REPORT = ROOT / "docs" / "H4_B5_ATTEMPT_2_DRY_RUN.md"

DESIGN_PROFILE_SEED_START = 96_000_000
DESIGN_SENSOR_SEED_START = 96_100_000
DRY_RUN_OPTIMIZER_SEED_START = 96_220_000
ROBUST_OPTIMIZER_SEED_START = 96_300_000
QUALIFICATION_PROFILE_SEED_START = 97_000_000
INDIVIDUAL_TUNING_SENSOR_SEED_START = 97_100_000
EVALUATION_SENSOR_SEED_START = 97_200_000
INDIVIDUAL_OPTIMIZER_SEED_START = 97_300_000
BOOTSTRAP_SEED_START = 97_400_001

PREVIOUS_SEED_LEDGERS = {
    "B5-C-attempt-1-and-design": {
        "design_profiles": [94_000_000, 94_000_039],
        "design_sensor_noise": [94_100_000, 94_100_199],
        "robust_optimizer": [94_200_000, 94_200_004],
        "qualification_profiles": [95_000_000, 95_000_039],
        "individual_tuning_noise": [95_100_000, 95_100_199],
        "held_out_evaluation_noise": [95_200_000, 95_200_799],
        "individual_optimizer": [95_300_000, 95_300_399],
        "bootstrap": [95_400_001, 95_400_064],
    },
    "B5-C-attempt-2-dry-run-run4-design-only": {
        "dry_run_optimizer": [96_210_000, 96_210_003],
    },
}

EXTRA_FROZEN_INPUTS = (
    PROTOCOL_PATH,
    "docs/PREREGISTRATION_B5_ATTEMPT_2_AMENDMENT_1.md",
    "docs/PREREGISTRATION_B5_ATTEMPT_2.md",
    "tools/qualify_b5_baseline_gap_attempt2.py",
    "tools/b5_seed_registry.py",
    "ensemble/acceptance/test_b5_attempt2_qualification.py",
    "diagnostics/b5_attempt2_prerun_manifest_20261209.json",
    "diagnostics/b5_attempt2_seed_registry_20261209.json",
    "diagnostics/b5_attempt2_dry_run_run2_20261209.json",
    "docs/H4_B5_ATTEMPT_2_DRY_RUN_run2.md",
    "diagnostics/b5_attempt2_dry_run_run3_20261209.json",
    "docs/H4_B5_ATTEMPT_2_DRY_RUN_run3.md",
    "diagnostics/b5_attempt2_seed_registry_revision1_20261209.json",
    "diagnostics/b5_attempt2_dry_run_run4_20261209.json",
    "docs/H4_B5_ATTEMPT_2_DRY_RUN_run4.md",
    "diagnostics/b5_attempt2_prerun_manifest_revision1_20261209.json",
    "diagnostics/b5_attempt2_seed_registry_revision2_20261209.json",
    "diagnostics/b5_attempt2_dry_run_run5_20261209.json",
    "docs/H4_B5_ATTEMPT_2_DRY_RUN_run5.md",
)
ATTEMPT2_FROZEN_INPUTS = tuple(dict.fromkeys(B5.FROZEN_INPUT_PATHS + EXTRA_FROZEN_INPUTS))

_ORIGINAL_SEED_LEDGER = B5.seed_ledger
_ORIGINAL_EVALUATE_CONTROLLER = B5._evaluate_controller
_ORIGINAL_EVALUATION_BATCH = B5._evaluation_batch
_ORIGINAL_ATOMIC_CREATE_ONLY = B5._atomic_json_create_only
_ACTIVE_QUALIFICATION = False
_LAST_RESULT_PAYLOAD = None


def configure_b5_module():
    """Bind the unchanged B5 evaluator to the fresh, hash-bound attempt-2 allocation."""
    B5.PROFILE_COUNT = 40
    for name in (
            "DESIGN_PROFILE_SEED_START", "DESIGN_SENSOR_SEED_START",
            "ROBUST_OPTIMIZER_SEED_START", "QUALIFICATION_PROFILE_SEED_START",
            "INDIVIDUAL_TUNING_SENSOR_SEED_START", "EVALUATION_SENSOR_SEED_START",
            "INDIVIDUAL_OPTIMIZER_SEED_START", "BOOTSTRAP_SEED_START"):
        setattr(B5, name, globals()[name])
    B5.MANIFEST_PATH = MANIFEST_PATH
    B5.MANIFEST_RELATIVE_PATH = MANIFEST_PATH.relative_to(ROOT).as_posix()
    B5.REGISTRY_PATH = REGISTRY_PATH
    B5.LOCK_PATH = LOCK_PATH
    B5.OUTPUT_PATH = OUTPUT_PATH
    B5.PROTOCOL_PATH = PROTOCOL_PATH
    B5.TAG_NAME = TAG_NAME
    B5.seed_ledger = seed_ledger

    def verify_attempt2_freeze(manifest_path=None, require_tag=True):
        original_inputs = B5.FROZEN_INPUT_PATHS
        B5.FROZEN_INPUT_PATHS = ATTEMPT2_FROZEN_INPUTS
        try:
            return B5._verify_attempt2_freeze_original(
                manifest_path=MANIFEST_PATH if manifest_path is None else manifest_path,
                require_tag=require_tag)
        finally:
            B5.FROZEN_INPUT_PATHS = original_inputs

    if not hasattr(B5, "_verify_attempt2_freeze_original"):
        B5._verify_attempt2_freeze_original = B5.verify_prerun_freeze
    B5.verify_prerun_freeze = verify_attempt2_freeze

    def evaluation_batch(profiles, sensor_seed_start=None):
        if sensor_seed_start is None:
            sensor_seed_start = (DESIGN_SENSOR_SEED_START if not _ACTIVE_QUALIFICATION
                                 else EVALUATION_SENSOR_SEED_START)
        return _ORIGINAL_EVALUATION_BATCH(profiles, sensor_seed_start=sensor_seed_start)

    B5._evaluation_batch = evaluation_batch
    B5._evaluate_controller = _evaluate_controller_with_consumption
    B5._lock_attempt = _lock_attempt
    B5._atomic_json_create_only = _atomic_result_create_only
    return B5


def seed_ledger():
    profile_count = 40
    scenario_count = len(B5.SCENARIOS)
    evaluation_count = profile_count * scenario_count * B5.EVALUATION_REPEATS
    individual_optimizer_count = profile_count * 10
    return {
        "design_profiles": [DESIGN_PROFILE_SEED_START,
                            DESIGN_PROFILE_SEED_START + profile_count - 1],
        "design_sensor_noise": [DESIGN_SENSOR_SEED_START,
                                DESIGN_SENSOR_SEED_START + profile_count * scenario_count - 1],
        "dry_run_optimizer": [DRY_RUN_OPTIMIZER_SEED_START,
                              DRY_RUN_OPTIMIZER_SEED_START + 3],
        "robust_optimizer": [ROBUST_OPTIMIZER_SEED_START,
                             ROBUST_OPTIMIZER_SEED_START + 4],
        "qualification_profiles": [QUALIFICATION_PROFILE_SEED_START,
                                   QUALIFICATION_PROFILE_SEED_START + profile_count - 1],
        "individual_tuning_noise": [INDIVIDUAL_TUNING_SENSOR_SEED_START,
                                     INDIVIDUAL_TUNING_SENSOR_SEED_START
                                     + profile_count * scenario_count - 1],
        "held_out_evaluation_noise": [EVALUATION_SENSOR_SEED_START,
                                      EVALUATION_SENSOR_SEED_START + evaluation_count - 1],
        "individual_optimizer": [INDIVIDUAL_OPTIMIZER_SEED_START,
                                 INDIVIDUAL_OPTIMIZER_SEED_START + individual_optimizer_count - 1],
        "bootstrap": [BOOTSTRAP_SEED_START, BOOTSTRAP_SEED_START + 63],
    }


def validate_fresh_attempt_ledger():
    return SeedRegistry.validate_fresh_seed_ledger(seed_ledger(), PREVIOUS_SEED_LEDGERS)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text_create_only(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite dry-run artifact: {path}")
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def _validate_profile_batch(profiles, count):
    required = {"K", "T1", "T2", "theta", "class_id"}
    if not required.issubset(profiles):
        raise ValueError("sampled profile batch is missing registered parameter arrays")
    for key in required:
        values = profiles[key]
        if values.shape[0] != count or not __import__("numpy").isfinite(values).all():
            raise ValueError(f"invalid profile array {key}")
    if profiles["K"].ndim != 2 or profiles["K"].shape[1] != B5.B4.N_X:
        raise ValueError("profile K array has unexpected channel dimensions")


def _profile_ids(profiles):
    return [B5._profile_id(profiles, index) for index in range(profiles["K"].shape[0])]


def _mean_iae(result):
    values = result["profile_total_IAE"]
    import numpy as np
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("evaluator returned empty or non-finite IAE metrics")
    return float(values.mean())


def _ensure_registry():
    if REGISTRY_PATH.exists():
        registry = SeedRegistry.read_registry(REGISTRY_PATH)
        if registry["seed_ledger"] != {key: list(value) for key, value in seed_ledger().items()}:
            raise ValueError("seed registry differs from the frozen attempt-2 ledger")
        if registry["seed_block_status"] != "reserved":
            raise RuntimeError("attempt-2 qualification block is not available")
        return registry
    amendment_sha = _sha256(ROOT / PROTOCOL_PATH)
    registry = SeedRegistry.initialize_registry(
        REGISTRY_PATH, attempt_id=ATTEMPT_ID, protocol_sha256=amendment_sha,
        seed_ledger=seed_ledger(), previous_ledgers=PREVIOUS_SEED_LEDGERS)
    old_registry = SeedRegistry.read_registry(SUPERSEDED_REGISTRY_PATH)
    previous_dry_run = next((item for item in old_registry["dry_runs"]
                             if item.get("dry_run_id") == "run4"), None)
    if previous_dry_run is None or previous_dry_run.get("status") != "PASS":
        raise RuntimeError("revision-1 design dry-run PASS is required before revision 2")
    result_path = ROOT / previous_dry_run["result_json"]
    report_path = ROOT / previous_dry_run["report"]
    if (_sha256(result_path) != previous_dry_run["result_json_sha256"]
            or _sha256(report_path) != previous_dry_run["report_sha256"]):
        raise ValueError("revision-1 dry-run result or report differs from its registry hashes")
    SeedRegistry.record_dry_run(REGISTRY_PATH, {
        **previous_dry_run,
        "dry_run_id": "run4-imported-design-evidence",
        "source_registry": SUPERSEDED_REGISTRY_PATH.relative_to(ROOT).as_posix(),
        "held_out_metrics_computed": False,
    })
    return SeedRegistry.read_registry(REGISTRY_PATH)


def _validate_superseded_registry(registry):
    if registry.get("seed_block_status") != "reserved" or registry.get("attempt_status") != "NOT_STARTED":
        raise RuntimeError("superseded attempt-2 registry must remain reserved and unstarted")
    if registry.get("attempt_count") != 0:
        raise RuntimeError("superseded attempt-2 registry records a started attempt")
    dry_runs = registry.get("dry_runs", [])
    if any(run.get("seed_source") != "design_only"
           or run.get("held_out_metrics_computed") is not False for run in dry_runs):
        raise RuntimeError("superseded attempt-2 registry contains non-design or held-out metrics")
    return registry


def _superseded_registry_record():
    registry = _validate_superseded_registry(
        SeedRegistry.read_registry(SUPERSEDED_REGISTRY_PATH))
    return {
        "path": SUPERSEDED_REGISTRY_PATH.relative_to(ROOT).as_posix(),
        "sha256": _sha256(SUPERSEDED_REGISTRY_PATH),
        "seed_block_status": registry["seed_block_status"],
        "attempt_status": registry["attempt_status"],
        "attempt_count": registry["attempt_count"],
        "held_out_metrics_computed": False,
    }


def run_design_dry_run(dry_run_id="run1"):
    """Exercise fit, evaluation, serialization and registry on design-only data."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", dry_run_id):
        raise ValueError("dry-run id must contain only letters, digits, '_' or '-'")
    configure_b5_module()
    validate_fresh_attempt_ledger()
    registry = _ensure_registry()
    if registry["attempt_status"] != "NOT_STARTED":
        raise RuntimeError("qualification attempt has already started")
    superseded_registry = _superseded_registry_record()
    output_json = ROOT / "diagnostics" / f"b5_attempt2_dry_run_{dry_run_id}_20261209.json"
    output_report = ROOT / "docs" / f"H4_B5_ATTEMPT_2_DRY_RUN_{dry_run_id}.md"
    started = time.perf_counter()
    try:
        design_profiles = B5._profiles(DESIGN_PROFILE_SEED_START, count=3)
        _validate_profile_batch(design_profiles, count=3)
        design_ids = _profile_ids(design_profiles)
        if len(set(design_ids)) != len(design_ids):
            raise RuntimeError("design dry-run contains duplicate profile fingerprints")

        scenarios_per_profile = len(B5.SCENARIOS)
        robust_fit = B5._fit_cma_es(
            design_profiles, max_evaluations=20,
            optimizer_seed=DRY_RUN_OPTIMIZER_SEED_START,
            sensor_seed_start=DESIGN_SENSOR_SEED_START, robust=True,
            infrastructure_smoke=True)
        individual_fits = []
        for index in range(3):
            one_profile = {key: value[index:index + 1].copy()
                           for key, value in design_profiles.items()}
            individual_fits.append(B5._fit_cma_es(
                one_profile, max_evaluations=20,
                optimizer_seed=DRY_RUN_OPTIMIZER_SEED_START + index + 1,
                sensor_seed_start=DESIGN_SENSOR_SEED_START + index * scenarios_per_profile,
                robust=False, infrastructure_smoke=True))

        expert_registry = B5.build_expert_registry()
        individual_gains = [fit[0] for fit in individual_fits]
        original_eval_batch = B5._evaluation_batch
        B5._evaluation_batch = lambda profiles, sensor_seed_start=None: original_eval_batch(
            profiles, sensor_seed_start=(DESIGN_SENSOR_SEED_START if sensor_seed_start is None
                                         else sensor_seed_start))
        try:
            evaluations = {
                "robust_pid": _ORIGINAL_EVALUATE_CONTROLLER(
                    "robust_pid", design_profiles, expert_registry,
                    common_gains=robust_fit[0]),
                "individual_pid": _ORIGINAL_EVALUATE_CONTROLLER(
                    "individual_pid", design_profiles, expert_registry,
                    individual_gains=individual_gains),
            }
            for name in ("fixed_pid", "simc_expert", "rls_pid", "class_specialists"):
                evaluations[name] = _ORIGINAL_EVALUATE_CONTROLLER(
                    name, design_profiles, expert_registry)
        finally:
            B5._evaluation_batch = original_eval_batch

        metric_rows = {name: {
            "mean_IAE": _mean_iae(result),
            "mean_FA": result["mean_FA"],
            "mean_static": result["mean_static"],
            "diverged_profiles": int(__import__("numpy").asarray(
                result["profile_diverged"], dtype=bool).sum()),
        } for name, result in evaluations.items()}
        payload = {
            "schema": "b5-c-attempt-2-design-dry-run-v1",
            "status": "DRY_RUN_PASS_NOT_QUALIFICATION",
            "attempt_id": ATTEMPT_ID,
            "seed_source": "design_only",
            "design_profile_seed_range": [DESIGN_PROFILE_SEED_START,
                                          DESIGN_PROFILE_SEED_START + 2],
            "design_sensor_seed_range": [DESIGN_SENSOR_SEED_START,
                                         DESIGN_SENSOR_SEED_START + 3 * scenarios_per_profile * B5.EVALUATION_REPEATS - 1],
            "qualification_block_status": "reserved",
            "qualification_metrics_computed": False,
            "supersedes_registry": superseded_registry,
            "profile_count": 3,
            "profile_ids": design_ids,
            "cmaes": {
                "evaluations_per_candidate": 20,
                "population": B5.POPULATION,
                "robust_optimizer": robust_fit[1],
                "individual_optimizers": [fit[1] for fit in individual_fits],
            },
            "controllers": metric_rows,
            "descriptive_robust_to_individual_mean_IAE_ratio": (
                metric_rows["robust_pid"]["mean_IAE"] /
                max(metric_rows["individual_pid"]["mean_IAE"], 1e-12)),
            "seed_ledger": seed_ledger(),
            "previous_seed_blocks_checked": sorted(PREVIOUS_SEED_LEDGERS),
            "source_sha256": {
                "tools/qualify_b5_baseline_gap_attempt2.py": _sha256(__file__),
                "tools/b5_seed_registry.py": _sha256(ROOT / "tools" / "b5_seed_registry.py"),
                "tools/qualify_b5_baseline_gap.py": _sha256(ROOT / "tools" / "qualify_b5_baseline_gap.py"),
            },
            "elapsed_seconds": time.perf_counter() - started,
            "limitations": [
                "Three development profiles and 20 CMA-ES evaluations are an infrastructure dry-run only.",
                "No held-out evaluation seed or qualification profile is read; no scientific gate is evaluated.",
                "No CNN, learner, Level 1/2, control/final, N=300, or production checkpoint is accessed.",
            ],
        }
        _ORIGINAL_ATOMIC_CREATE_ONLY(output_json, payload)
        report = _dry_run_markdown(payload, output_json)
        _atomic_text_create_only(output_report, report)
        SeedRegistry.record_dry_run(REGISTRY_PATH, {
            "dry_run_id": dry_run_id,
            "status": "PASS",
            "seed_source": "design_only",
            "profile_count": 3,
            "optimizer_evaluations_per_candidate": 20,
            "result_json": output_json.relative_to(ROOT).as_posix(),
            "result_json_sha256": _sha256(output_json),
            "report": output_report.relative_to(ROOT).as_posix(),
            "report_sha256": _sha256(output_report),
            "held_out_metrics_computed": False,
        })
        from tools.create_hash_manifest import write_manifest

        manifest_path, manifest = write_manifest(
            ROOT, ATTEMPT2_FROZEN_INPUTS, MANIFEST_PATH)
        print(json.dumps({"status": payload["status"], "json": str(output_json),
                          "report": str(output_report), "seed_registry": str(REGISTRY_PATH),
                          "manifest": str(manifest_path),
                          "manifest_sha256": _sha256(manifest_path),
                          "manifest_file_count": len(manifest["files"]),
                          "qualification_seed_state": "reserved"}, indent=2))
        return payload
    except Exception as exc:
        SeedRegistry.record_dry_run(REGISTRY_PATH, {
            "dry_run_id": dry_run_id,
            "status": "TECHNICAL_FAILURE",
            "seed_source": "design_only",
            "profile_count": 3,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "held_out_metrics_computed": False,
        })
        raise


def _dry_run_markdown(payload, output_json):
    rows = ["| Controller | Mean IAE | FA | Static | Diverged profiles |",
            "|---|---:|---:|---:|---:|"]
    for name, metrics in payload["controllers"].items():
        fa = "n/a" if metrics["mean_FA"] is None else f"{metrics['mean_FA']:.6g}"
        rows.append(f"| `{name}` | {metrics['mean_IAE']:.6g} | {fa} | "
                    f"{metrics['mean_static']:.6g} | {metrics['diverged_profiles']} |")
    return "\n".join([
        "# B5-C attempt 2 — сквозной design-only dry-run",
        "",
        "**Статус:** `PASS` только для инфраструктурного smoke; это не baseline qualification и не научный gate.",
        "**Дата:** 2026-12-09.",
        "",
        "Проверена цепочка: генерация и валидация профилей → CMA-ES на 3 design-профилях "
        "(20 оценок на кандидата) → метрики шести baseline-контроллеров → JSON и этот отчёт → "
        "SHA-256 фиксация артефактов → атомарное обновление seed registry.",
        "",
        "## Результаты dry-run",
        "",
        *rows,
        "",
        f"Профили: `{payload['profile_count']}`; profile IDs сохранены в "
        f"`{output_json.relative_to(ROOT).as_posix()}`. CMA-ES dry-run seeds принадлежат отдельному "
        "design-only блоку и не совпадают с qualification optimizer seeds.",
        "Qualification block: `reserved`; held-out evaluation метрики не вычислялись.",
        "",
        "## Ограничения",
        "",
        "Результаты по трём design-профилям не используются для выбора семейства, порога или baseline "
        "и не являются оценкой qualification gate. После публикации immutable pre-run freeze "
        "разрешается одна qualification попытка 2; любой её технический сбой завершает линию без повтора.",
        "",
    ])


def _lock_attempt():
    SeedRegistry.start_attempt(REGISTRY_PATH)
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "b5-c-attempt-2-lock-v1",
        "attempt_id": ATTEMPT_ID,
        "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "ATTEMPT_STARTED",
        "seed_ledger": seed_ledger(),
        "consumption_rule": "consumed after the first held-out evaluation metric is computed and atomically recorded",
        "retry_rule": "this is the sole technical retry after B5-C attempt 1; any technical failure stops the line",
    }
    descriptor = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _evaluate_controller_with_consumption(name, profiles, registry, *, common_gains=None,
                                          individual_gains=None):
    result = _ORIGINAL_EVALUATE_CONTROLLER(
        name, profiles, registry, common_gains=common_gains, individual_gains=individual_gains)
    if _ACTIVE_QUALIFICATION:
        state = SeedRegistry.read_registry(REGISTRY_PATH)
        if state["seed_block_status"] == "reserved":
            metric = {
                "controller": name,
                "mean_IAE": _mean_iae(result),
                "profile_count": int(profiles["K"].shape[0]),
                "evaluation_seed_range": seed_ledger()["held_out_evaluation_noise"],
                "metric_computed_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            SeedRegistry.consume_after_metric(REGISTRY_PATH, metric)
    return result


def _atomic_result_create_only(path, payload):
    global _LAST_RESULT_PAYLOAD
    if Path(path).resolve() == OUTPUT_PATH.resolve():
        payload = dict(payload)
        payload["attempt_id"] = ATTEMPT_ID
        payload["retry_number"] = 2
        payload["prior_attempt_status"] = "NOT EVALUATED / TECHNICAL FAILURE; no metrics observed"
        payload["seed_registry_status_at_result_creation"] = SeedRegistry.read_registry(
            REGISTRY_PATH)["seed_block_status"]
        payload["pre_run_tag"] = TAG_NAME
        payload["pre_run_manifest_sha256"] = _sha256(MANIFEST_PATH)
        _LAST_RESULT_PAYLOAD = payload
    return _ORIGINAL_ATOMIC_CREATE_ONLY(path, payload)


def _atomic_replace_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def run_qualification_attempt2():
    global _ACTIVE_QUALIFICATION
    frozen = verify_attempt2_pre_run_freeze()
    _ACTIVE_QUALIFICATION = True
    try:
        result = B5.run_qualification()
        state = SeedRegistry.complete_attempt(REGISTRY_PATH, result["status"])
        result["seed_registry_final"] = state
        result["pre_run_freeze"] = frozen
        _atomic_replace_json(OUTPUT_PATH, result)
        _write_result_report(result, frozen)
        return result
    except Exception as exc:
        state = SeedRegistry.read_registry(REGISTRY_PATH)
        if state["attempt_status"] == "STARTED":
            state = SeedRegistry.record_technical_failure(REGISTRY_PATH, {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "held_out_metric_observed": state["seed_block_status"] == "consumed",
            })
        failure = {
            "schema": "b5-c-attempt-2-technical-failure-v1",
            "status": "NOT EVALUATED / TECHNICAL FAILURE",
            "attempt_id": ATTEMPT_ID,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "seed_registry": state,
            "metrics_observed": state["seed_block_status"] == "consumed",
            "pre_run_freeze": frozen,
        }
        _ORIGINAL_ATOMIC_CREATE_ONLY(FAILURE_PATH, failure)
        _atomic_text_create_only(
            ROOT / "docs" / "H4_B5_ATTEMPT_2_TECHNICAL_FAILURE.md",
            "# B5-C attempt 2 — технический сбой\n\n"
            "**Статус:** `NOT EVALUATED / TECHNICAL FAILURE`; научный PASS/FAIL не присваивается.\n\n"
            f"Ошибка: `{type(exc).__name__}: {exc}`.\n\n"
            f"Qualification seed state: `{state['seed_block_status']}`.\n\n"
            "Это была единственная разрешённая новая техническая попытка; повтор не выполняется. "
            "См. machine-readable traceback в diagnostics.\n")
        raise
    finally:
        _ACTIVE_QUALIFICATION = False


def verify_attempt2_pre_run_freeze():
    configure_b5_module()
    validate_fresh_attempt_ledger()
    registry = SeedRegistry.read_registry(REGISTRY_PATH)
    if registry["seed_block_status"] != "reserved" or registry["attempt_status"] != "NOT_STARTED":
        raise RuntimeError("attempt-2 registry is not in its frozen reserved state")
    frozen = B5.verify_prerun_freeze(require_tag=True)
    if registry["protocol_sha256"] != frozen["protocol_sha256"]:
        raise ValueError("reserved seed registry protocol hash differs from the tagged amendment")
    return frozen


def _write_result_report(result, frozen):
    gate = result["primary_gate"]["comparison"]["overall"]
    report = "\n".join([
        "# B5-C attempt 2 — baseline qualification result",
        "",
        f"**Scientific status:** `{result['status']}`.",
        f"**Protocol:** author DRAFT; supervisor confirmation pending. Pre-run tag `{TAG_NAME}`.",
        f"**Tag commit:** `{frozen['tag_commit']}`.",
        f"**Manifest SHA-256:** `{frozen['manifest_sha256']}`.",
        "",
        "## Primary gate",
        "",
        f"Ratio of mean IAE (robust / per-profile individual PID): `{gate['ratio_of_means']:.6f}`.",
        f"One-sided 95% profile-cluster bootstrap lower bound: `{gate['lower_one_sided_95']:.6f}`; "
        "registered proposal threshold `1.15`.",
        f"Profiles: `{result['profile_counts']['qualification_clusters']}`; "
        f"divergences of individual comparator: `{result['primary_gate']['individual_diverged_profiles']}`.",
        "",
        f"Status basis: {result['status_basis']}.",
        "",
        "No learner was trained or evaluated. This baseline result does not authorize CNN sanity/training, "
        "Level 1/2, control/final, or N=300. A PASS requires a separate decision before any next stage.",
        "",
        "Attempt 1 remains `NOT EVALUATED / TECHNICAL FAILURE`; its block is permanently excluded. "
        "Attempt 2 registry state is preserved in the JSON artifact.",
        "",
    ])
    _atomic_text_create_only(ROOT / "docs" / "H4_B5_QUALIFICATION_ATTEMPT_2_REVISION1.md", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="run a design-only 3-profile pipeline smoke; never uses held-out seeds")
    parser.add_argument("--dry-run-id", default="run1")
    parser.add_argument("--qualify", action="store_true",
                        help="run the one-use qualification after tagged-freeze verification")
    parser.add_argument("--verify-freeze", action="store_true",
                        help="verify the published freeze and reserved registry without evaluating metrics")
    args = parser.parse_args(argv)
    selected = sum((args.dry_run, args.qualify, args.verify_freeze))
    if selected != 1:
        parser.error("choose exactly one of --dry-run, --verify-freeze, or --qualify")
    if args.dry_run:
        run_design_dry_run(args.dry_run_id)
        return 0
    if args.verify_freeze:
        frozen = verify_attempt2_pre_run_freeze()
        print(json.dumps({"status": "PRE_RUN_FREEZE_PASS", **frozen,
                          "qualification_seed_state": "reserved",
                          "held_out_metrics_computed": False}, indent=2))
        return 0
    run_qualification_attempt2()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
