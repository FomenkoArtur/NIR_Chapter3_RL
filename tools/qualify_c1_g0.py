"""One-use, resumable C1 G0 baseline qualification runner.

This command never fits or evaluates a CNN. Use --dry-run, --freeze, and
--verify-freeze before --qualify; the qualification block is consumed by its
first atomically saved evaluation-profile result.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_rollouts as Rollouts
import c1_tuning as Tuning
import plant_c1 as Plant
from c1_controllers import C1RLSGainPID

SCENARIOS = Rollouts.SCENARIOS
PREVIOUS_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g0_manifest.json"
PREVIOUS_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g0_seed_registry.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_g0_manifest_revision2.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_g0_seed_registry_revision2.json"
DRY_RUN_PATH = ROOT / "diagnostics" / "c1_g0_dry_run_revision5.json"
ROBUST_FIT_PATH = ROOT / "diagnostics" / "c1_g0_robust_pid_fit.json"
INDIVIDUAL_DIR = ROOT / "diagnostics" / "c1_g0_individual_fits"
EVALUATION_DIR = ROOT / "diagnostics" / "c1_g0_evaluations"
RESULT_PATH = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
REPORT_PATH = ROOT / "docs" / "C1_G0_BASELINE_QUALIFICATION.md"
WORKERS = 4
RLS_REFERENCE_ARX = np.tile(np.asarray([0.8, -0.1], dtype=float), (Plant.N_X, 1))
FROZEN_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_policy.py", "tools/qualify_c1_g0.py",
    "ensemble/acceptance/test_c1_control.py", "ensemble/acceptance/test_c1_g0_protocol.py",
    "docs/PREREGISTRATION_C1.md", "docs/PREREGISTRATION_C1_AMENDMENT_1.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_2.md",
    "diagnostics/c1_cma_runtime_1worker_20261209.json",
    "diagnostics/c1_cma_runtime_4workers_20261209.json",
    "diagnostics/c1_cma_runtime_1worker_revision2_20261209.json",
    "diagnostics/c1_cma_runtime_4workers_revision2_20261209.json",
    "diagnostics/c1_g0_dry_run.json", "diagnostics/c1_g0_dry_run_revision2.json",
    "diagnostics/c1_g0_dry_run_revision3.json", "diagnostics/c1_g0_dry_run_revision4.json",
    "diagnostics/c1_g0_dry_run_revision5.json",
    "diagnostics/c1_g0_manifest.json", "diagnostics/c1_g0_seed_registry.json",
    "diagnostics/c1_g0_robust_pid_fit.json",
) + tuple(
    f"diagnostics/c1_g0_individual_fits/profile_{index:04d}.json"
    for index in range(G0.PROFILE_COUNT)
)
DRY_RUN_SOURCE_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_policy.py", "tools/qualify_c1_g0.py",
    "ensemble/acceptance/test_c1_control.py", "ensemble/acceptance/test_c1_g0_protocol.py",
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path, payload, create_only=False):
    return G0.atomic_write_json(path, payload, create_only=create_only)


def _one_profile(seed):
    rng = np.random.default_rng(int(seed))
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    return params, switch


def _stack_profiles(profiles):
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def _design_panel(count=40):
    profiles = [_one_profile(G0.DESIGN_PROFILE_START + index) for index in range(count)]
    params = _stack_profiles([item[0] for item in profiles])
    switches = _stack_profiles([item[1] for item in profiles])
    noise = np.asarray([[160_000_000 + index * len(SCENARIOS) + scenario
                         for scenario in range(len(SCENARIOS))]
                        for index in range(count)], dtype=np.int64)
    return params, switches, noise


def _qualification_panel():
    params, switches = [], []
    for index in range(G0.PROFILE_COUNT):
        profile, switch = _one_profile(G0.G0_PROFILE_START + index)
        params.append(profile)
        switches.append(switch)
    return params, switches


def _input_manifest() -> dict[str, Any]:
    G0.validate_seed_ledger()
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("C1 G0 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"frozen C1 G0 input files are missing: {missing}")
    return {
        "schema": "c1-g0-resume-sha256-manifest-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": {name: _sha256(ROOT / name) for name in FROZEN_INPUTS},
        "seed_ledger": G0.SEED_LEDGER,
        "qualification_profile_count": G0.PROFILE_COUNT,
        "optimizer_evaluations_per_fit": Tuning.DEFAULT_BUDGET,
    }


def _dry_run_source_hashes():
    return {name: _sha256(ROOT / name) for name in DRY_RUN_SOURCE_INPUTS}


def _validate_saved_g0_fits(previous_registry, profiles, switches):
    if len(profiles) != G0.PROFILE_COUNT or len(switches) != G0.PROFILE_COUNT:
        raise ValueError("C1 G0 profile reconstruction has the wrong count")
    ledger_profiles = previous_registry.get("profiles", [])
    if len(ledger_profiles) != G0.PROFILE_COUNT:
        raise ValueError("previous C1 G0 registry has an incomplete profile ledger")
    for index, (params, switch, expected) in enumerate(zip(profiles, switches, ledger_profiles)):
        if (expected.get("profile_index") != index
                or expected.get("profile_sha256") != G0.profile_fingerprint(params)
                or expected.get("switch_sha256") != G0.profile_fingerprint(switch)):
            raise ValueError(f"reconstructed G0 profile {index} differs from its reserved fingerprint")

    design_params, design_switches, design_noise = _design_panel()
    robust = _load_json(ROBUST_FIT_PATH)
    expected_design = [G0.profile_fingerprint(
        {key: value[index:index + 1] for key, value in design_params.items()})
        for index in range(40)]
    robust_meta = robust.get("metadata", {})
    robust_gains = np.asarray(robust.get("gains"), dtype=float)
    if (robust.get("design_profile_fingerprints") != expected_design
            or robust.get("design_noise_seeds") != design_noise.tolist()
            or robust.get("optimizer_seed") != G0.ROBUST_OPTIMIZER_SEED
            or robust_meta.get("objective_evaluations") != Tuning.DEFAULT_BUDGET
            or robust_meta.get("optimizer_seed") != G0.ROBUST_OPTIMIZER_SEED
            or robust_meta.get("robust") is not True
            or robust_gains.shape != (3, Plant.N_X)
            or not np.isfinite(robust_gains).all()
            or np.any((robust_gains < 0.01) | (robust_gains > 12.0))):
        raise ValueError("saved robust PID fit does not match the frozen design inputs/budget")

    fit_hashes = []
    for index, (params, switch) in enumerate(zip(profiles, switches)):
        path = INDIVIDUAL_DIR / f"profile_{index:04d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"saved individual PID fit is missing: {path.name}")
        record = _load_json(path)
        metadata = record.get("metadata", {})
        gains = np.asarray(record.get("gains"), dtype=float)
        expected_noise = G0.qualification_tuning_seeds(index)[0].tolist()
        expected_optimizer = G0.INDIVIDUAL_OPTIMIZER_START + index
        if (record.get("profile_index") != index
                or record.get("profile_sha256") != G0.profile_fingerprint(params)
                or record.get("switch_sha256") != G0.profile_fingerprint(switch)
                or record.get("optimizer_seed") != expected_optimizer
                or record.get("tuning_noise_seeds") != expected_noise
                or metadata.get("optimizer_seed") != expected_optimizer
                or metadata.get("objective_evaluations") != Tuning.DEFAULT_BUDGET
                or metadata.get("robust") is not False
                or gains.shape != (3, Plant.N_X)
                or not np.isfinite(gains).all()
                or np.any((gains < 0.01) | (gains > 12.0))):
            raise ValueError(f"saved individual PID fit {index} fails frozen provenance checks")
        fit_hashes.append({"profile_index": index, "sha256": _sha256(path)})
    return robust, fit_hashes


def freeze_resume():
    if not DRY_RUN_PATH.is_file():
        raise RuntimeError("C1 G0 revision-5 design dry-run must pass before resume-freeze")
    dry_run = _load_json(DRY_RUN_PATH)
    if (dry_run.get("status") != "DESIGN_DRY_RUN_PASS"
            or dry_run.get("dry_run_revision") != 5
            or dry_run.get("qualification_metrics_computed")):
        raise RuntimeError("C1 G0 dry-run must be PASS and contain no qualification outcomes")
    if dry_run.get("source_hashes") != _dry_run_source_hashes():
        raise ValueError("C1 G0 dry-run source hashes do not match the current implementation")
    if not PREVIOUS_MANIFEST_PATH.is_file() or not PREVIOUS_REGISTRY_PATH.is_file():
        raise FileNotFoundError("the original C1 G0 manifest/registry are required for same-attempt resume")
    previous_manifest_hash = _sha256(PREVIOUS_MANIFEST_PATH)
    previous_registry = _load_json(PREVIOUS_REGISTRY_PATH)
    if (previous_registry.get("manifest_sha256") != previous_manifest_hash
            or previous_registry.get("seed_block_status") != "reserved"
            or previous_registry.get("attempt_status") != "RUNNING"
            or previous_registry.get("attempt_count") != 1
            or previous_registry.get("evaluation_metrics_computed") is not False
            or previous_registry.get("evaluation_profile_rows_saved") != 0):
        raise RuntimeError("previous C1 G0 attempt is not the expected pre-evaluation reserved state")
    evaluation_files = list(EVALUATION_DIR.glob("profile_*.json")) if EVALUATION_DIR.exists() else []
    if evaluation_files or RESULT_PATH.exists():
        raise RuntimeError("held-out evaluation data/results exist; pre-evaluation continuation is not allowed")
    if REGISTRY_PATH.is_file():
        _, registry = verify_freeze(allow_running=True)
        if (registry.get("seed_block_status") != "reserved"
                or registry.get("evaluation_metrics_computed") is not False
                or registry.get("evaluation_profile_rows_saved") != 0):
            raise RuntimeError("existing revision-2 registry is no longer pre-evaluation")
        return {"manifest_sha256": _sha256(MANIFEST_PATH), "registry": str(REGISTRY_PATH),
                "robust_fit_evaluations": Tuning.DEFAULT_BUDGET,
                "verified_individual_fit_count": G0.PROFILE_COUNT}
    profiles, switches = _qualification_panel()
    robust, fit_hashes = _validate_saved_g0_fits(previous_registry, profiles, switches)
    manifest = _input_manifest()
    manifest["schema"] = "c1-g0-resume-sha256-manifest-v2"
    manifest["resumes_manifest_sha256"] = previous_manifest_hash
    manifest["resumes_registry_sha256"] = _sha256(PREVIOUS_REGISTRY_PATH)
    manifest["saved_robust_fit_sha256"] = _sha256(ROBUST_FIT_PATH)
    manifest["saved_individual_fit_sha256"] = fit_hashes
    if MANIFEST_PATH.is_file():
        existing_manifest = _load_json(MANIFEST_PATH)
        if (existing_manifest.get("files") != manifest["files"]
                or existing_manifest.get("seed_ledger") != manifest["seed_ledger"]
                or existing_manifest.get("resumes_manifest_sha256") != previous_manifest_hash
                or existing_manifest.get("resumes_registry_sha256") != _sha256(PREVIOUS_REGISTRY_PATH)):
            raise ValueError("existing revision-2 manifest differs from the verified saved-fit continuation")
        manifest_hash = _sha256(MANIFEST_PATH)
    else:
        manifest_hash = _write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-g0-seed-registry-v2-resume",
        "attempt_id": previous_registry["attempt_id"],
        "manifest_sha256": manifest_hash,
        "protocol_sha256": manifest["files"]["docs/PREREGISTRATION_C1_AMENDMENT_2.md"],
        "seed_ledger": G0.SEED_LEDGER,
        "seed_block_status": "reserved",
        "attempt_status": "RUNNING",
        "attempt_count": 1,
        "evaluation_metrics_computed": False,
        "evaluation_profile_rows_saved": 0,
        "profiles": previous_registry["profiles"],
        "resumes_manifest_sha256": previous_manifest_hash,
        "resumes_registry_sha256": _sha256(PREVIOUS_REGISTRY_PATH),
        "robust_fit_sha256": _sha256(ROBUST_FIT_PATH),
        "individual_fit_records": fit_hashes,
        "resume_stage": "pre_evaluation_fits_verified",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(REGISTRY_PATH, registry, create_only=True)
    return {"manifest_sha256": manifest_hash, "registry": str(REGISTRY_PATH),
            "robust_fit_evaluations": robust["metadata"]["objective_evaluations"],
            "verified_individual_fit_count": len(fit_hashes)}


def verify_freeze(allow_running=False, repair_partial=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("create-only C1 G0 manifest and seed registry are required")
    manifest = _load_json(MANIFEST_PATH)
    current = {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}
    if manifest.get("files") != current:
        changed = [name for name in FROZEN_INPUTS if manifest.get("files", {}).get(name) != current[name]]
        raise ValueError(f"C1 G0 frozen inputs changed: {changed}")
    registry = _load_json(REGISTRY_PATH)
    if registry.get("manifest_sha256") != _sha256(MANIFEST_PATH):
        raise ValueError("C1 G0 registry manifest hash mismatch")
    if registry.get("seed_ledger") != G0.SEED_LEDGER:
        raise ValueError("C1 G0 registry seed ledger mismatch")
    allowed = {"NOT_STARTED"}
    if allow_running:
        allowed.add("RUNNING")
    if registry.get("attempt_status") not in allowed:
        raise RuntimeError(f"C1 G0 attempt is not available: {registry.get('attempt_status')}")
    evaluation_files = list(EVALUATION_DIR.glob("profile_*.json")) if EVALUATION_DIR.exists() else []
    reconciled = G0.reconcile_evaluation_registry(registry, len(evaluation_files), repair_partial)
    if reconciled != registry:
        _write_json(REGISTRY_PATH, reconciled)
        registry = reconciled
    return manifest, registry


def _update_registry(**fields):
    registry = _load_json(REGISTRY_PATH)
    registry.update(fields)
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(REGISTRY_PATH, registry)
    return registry


def _atomic_record(path, payload):
    path = Path(path)
    if path.exists():
        existing = _load_json(path)
        if existing != payload:
            raise ValueError(f"existing C1 G0 record conflicts: {path}")
        return _sha256(path)
    return _write_json(path, payload, create_only=True)


def _fit_profile_worker(task):
    index, params, switch, noise_seeds, optimizer_seed = task
    started = time.perf_counter()
    gains, metadata = Tuning.tune_pid(
        params, noise_seeds, optimizer_seed=optimizer_seed, robust=False,
        budget=Tuning.DEFAULT_BUDGET, switch_params=switch)
    return {
        "profile_index": index,
        "profile_sha256": G0.profile_fingerprint(params),
        "switch_sha256": G0.profile_fingerprint(switch),
        "optimizer_seed": int(optimizer_seed),
        "tuning_noise_seeds": noise_seeds[0].tolist(),
        "gains": gains.tolist(),
        "metadata": metadata,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _fit_individual_profiles(profiles, switches, workers=WORKERS):
    INDIVIDUAL_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    result_by_index = {}
    for index, (params, switch) in enumerate(zip(profiles, switches)):
        path = INDIVIDUAL_DIR / f"profile_{index:04d}.json"
        expected_profile_hash = G0.profile_fingerprint(params)
        expected_switch_hash = G0.profile_fingerprint(switch)
        if path.is_file():
            saved = _load_json(path)
            if (saved.get("profile_sha256") != expected_profile_hash
                    or saved.get("switch_sha256") != expected_switch_hash):
                raise ValueError(f"saved C1 G0 fit does not match profile {index}")
            result_by_index[index] = saved
            continue
        tasks.append((index, params, switch,
                      G0.qualification_tuning_seeds(index),
                      G0.INDIVIDUAL_OPTIMIZER_START + index))
    if tasks:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            for result in pool.map(_fit_profile_worker, tasks):
                profile_index = int(result["profile_index"])
                path = INDIVIDUAL_DIR / f"profile_{profile_index:04d}.json"
                _atomic_record(path, result)
                result_by_index[profile_index] = result
    if len(result_by_index) != G0.PROFILE_COUNT:
        raise RuntimeError("C1 G0 individual-fit registry is incomplete")
    return [result_by_index[index] for index in range(G0.PROFILE_COUNT)]


def _run_rls_profile(params, switch, seeds, robust_gains):
    noise = seeds.reshape(1, -1)
    batch = Tuning.build_rollout_batch(params, noise, switch_params=switch)
    env = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                 switch_params=batch.switch_params)
    base = {name: robust_gains[index] for index, name in enumerate(("kp", "ki", "kd"))}
    controller = C1RLSGainPID(base, RLS_REFERENCE_ARX)
    rows = Rollouts.run_controller(env, controller)
    return rows


def _controller_summary(repeat_rows):
    scenario_rows = {scenario: [] for scenario in SCENARIOS}
    for rows in repeat_rows:
        for row in rows:
            scenario_rows[row["scenario"]].append(row)
    active = [row for name, rows in scenario_rows.items() if name != "S4" for row in rows]
    quiet = scenario_rows["S4"]
    primary = np.asarray([row["IAE"] for row in active], dtype=float)
    safe_iae = lambda value: float(value) if np.isfinite(value) else None
    return {
        "primary_iae": safe_iae(np.mean(primary)) if np.isfinite(primary).all() else None,
        "divergence": bool(any(row["divergence"] for row in active + quiet)),
        "false_action_s4": float(np.mean([row["FA"] for row in quiet])),
        "scenario_iae": {name: [safe_iae(row["IAE"]) for row in rows]
                         for name, rows in scenario_rows.items()},
        "scenario_divergence": {name: any(row["divergence"] for row in rows)
                                for name, rows in scenario_rows.items()},
    }


def _evaluate_profile(index, params, switch, robust_gains, individual_gains,
                      evaluation_seeds=None):
    started = time.perf_counter()
    noise_by_scenario_repeat = (G0.qualification_evaluation_seeds(index)
                                if evaluation_seeds is None else np.asarray(evaluation_seeds))
    if (noise_by_scenario_repeat.ndim != 2 or noise_by_scenario_repeat.shape[0] != len(SCENARIOS)
            or noise_by_scenario_repeat.shape[1] < 1):
        raise ValueError("evaluation_seeds must have shape (5, repeats)")
    fixed_rows, matched_rows, rls_rows = [], [], []
    for repeat in range(noise_by_scenario_repeat.shape[1]):
        seeds = noise_by_scenario_repeat[:, repeat]
        fixed_rows.append(Tuning.evaluate_pid(
            params, robust_gains, seeds[None, :], switch_params=switch))
        matched_rows.append(Tuning.evaluate_pid(
            params, individual_gains, seeds[None, :], switch_params=switch))
        rls_rows.append(_run_rls_profile(params, switch, seeds, robust_gains))
    return {
        "profile_index": index,
        "profile_sha256": G0.profile_fingerprint(params),
        "switch_sha256": G0.profile_fingerprint(switch),
        "evaluation_noise_seeds": noise_by_scenario_repeat.tolist(),
        "fixed": _controller_summary(fixed_rows),
        "profile_tuned": _controller_summary(matched_rows),
        "rls_pid": _controller_summary(rls_rows),
        "paired_seed_count": int(noise_by_scenario_repeat.shape[1]),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _robust_fit(design_params, design_switches, design_noise):
    if ROBUST_FIT_PATH.is_file():
        saved = _load_json(ROBUST_FIT_PATH)
        expected = [G0.profile_fingerprint({key: value[i:i + 1]
                                            for key, value in design_params.items()})
                    for i in range(40)]
        if saved.get("design_profile_fingerprints") != expected:
            raise ValueError("saved C1 G0 robust fit uses different design profiles")
        return saved
    started = time.perf_counter()
    gains, metadata = Tuning.tune_pid(
        design_params, design_noise, optimizer_seed=G0.ROBUST_OPTIMIZER_SEED,
        robust=True, budget=Tuning.DEFAULT_BUDGET, switch_params=design_switches)
    payload = {
        "controller": "fixed_robust_per_channel_pid",
        "design_profile_fingerprints": [G0.profile_fingerprint(
            {key: value[i:i + 1] for key, value in design_params.items()}) for i in range(40)],
        "design_noise_seeds": design_noise.tolist(),
        "optimizer_seed": G0.ROBUST_OPTIMIZER_SEED,
        "gains": gains.tolist(),
        "metadata": metadata,
        "elapsed_seconds": time.perf_counter() - started,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_record(ROBUST_FIT_PATH, payload)
    return payload


def _manifest_hash_check():
    _, registry = verify_freeze(allow_running=True, repair_partial=True)
    if registry.get("attempt_status") == "NOT_STARTED":
        registry = _update_registry(attempt_status="RUNNING", attempt_count=1,
                                    attempt_started_utc=datetime.now(timezone.utc).isoformat())
    elif registry.get("attempt_count") != 1:
        raise RuntimeError("C1 G0 permits only one qualification attempt")
    return registry


def run_design_dry_run():
    profile_pairs = [_one_profile(seed) for seed in (150_000_010, 150_000_011)]
    profiles = [params for params, _ in profile_pairs]
    switches = [switch for _, switch in profile_pairs]
    params_batch, switch_batch = _stack_profiles(profiles), _stack_profiles(switches)
    tuning_noise = np.arange(160_000_090, 160_000_100, dtype=np.int64).reshape(2, 5)
    evaluation_noise = np.arange(160_000_100, 160_000_110, dtype=np.int64).reshape(2, 5)
    robust, robust_metadata = Tuning.tune_pid(
        params_batch, tuning_noise, optimizer_seed=165_000_017, robust=True,
        budget=Tuning.SMOKE_BUDGET, switch_params=switch_batch, infrastructure_smoke=True)
    individual = []
    for index, (params, switch) in enumerate(zip(profiles, switches)):
        gains, metadata = Tuning.tune_pid(
            params, tuning_noise[index:index + 1], optimizer_seed=165_000_018 + index,
            robust=False, budget=Tuning.SMOKE_BUDGET, switch_params=switch,
            infrastructure_smoke=True)
        individual.append({"gains": gains.tolist(), "metadata": metadata})
    rows = []
    for index, (params, switch) in enumerate(zip(profiles, switches)):
        rows.append(_evaluate_profile(index, params, switch, robust,
                                      np.asarray(individual[index]["gains"]),
                                      evaluation_seeds=evaluation_noise[index][:, None]))
    payload = {
        "status": "DESIGN_DRY_RUN_PASS",
        "dry_run_revision": 5,
        "qualification_metrics_computed": False,
        "seed_source": "design_only",
        "profile_seeds": [150_000_010, 150_000_011],
        "tuning_noise_seed_range": [160_000_090, 160_000_099],
        "evaluation_noise_seed_range": [160_000_100, 160_000_109],
        "optimizer_seeds": [165_000_017, 165_000_019],
        "source_hashes": _dry_run_source_hashes(),
        "profiles": 2,
        "cma_evaluations_per_fit": Tuning.SMOKE_BUDGET,
        "robust_fit_metadata": robust_metadata,
        "individual_fit_metadata": [row["metadata"] for row in individual],
        "paired_design_rows": rows,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    digest = _write_json(DRY_RUN_PATH, payload, create_only=True)
    return {"status": payload["status"], "output": str(DRY_RUN_PATH), "sha256": digest}


def _run_qualification(workers=WORKERS):
    _manifest_hash_check()
    started = time.perf_counter()
    design_params, design_switches, design_noise = _design_panel()
    robust_record = _robust_fit(design_params, design_switches, design_noise)
    registry = _update_registry(robust_fit_completed=True,
                                robust_fit_sha256=_sha256(ROBUST_FIT_PATH),
                                robust_fit_seconds=robust_record["elapsed_seconds"])

    profiles, switches = _qualification_panel()
    registry_profiles = registry.get("profiles", [])
    if len(registry_profiles) != G0.PROFILE_COUNT:
        raise ValueError("C1 G0 registry profile ledger is incomplete")
    for index, (params, switch, expected) in enumerate(zip(profiles, switches, registry_profiles)):
        if (expected.get("profile_index") != index
                or expected.get("profile_sha256") != G0.profile_fingerprint(params)
                or expected.get("switch_sha256") != G0.profile_fingerprint(switch)):
            raise ValueError(f"C1 G0 generated profile {index} differs from its frozen fingerprint")
    fit_records = _fit_individual_profiles(profiles, switches, workers=workers)
    _update_registry(individual_fits_completed=G0.PROFILE_COUNT,
                     stage="individual_fits_complete")
    robust_gains = np.asarray(robust_record["gains"], dtype=float)
    all_rows = []
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    registry = _load_json(REGISTRY_PATH)
    if not registry.get("evaluation_metrics_computed"):
        _update_registry(seed_block_status="consumed",
                         evaluation_metrics_computed=True,
                         evaluation_started_utc=datetime.now(timezone.utc).isoformat(),
                         stage="paired_evaluation")
    for index, (params, switch, fit) in enumerate(zip(profiles, switches, fit_records)):
        path = EVALUATION_DIR / f"profile_{index:04d}.json"
        if path.is_file():
            row = _load_json(path)
            if (row.get("profile_sha256") != G0.profile_fingerprint(params)
                    or row.get("switch_sha256") != G0.profile_fingerprint(switch)):
                raise ValueError(f"saved evaluation row differs from profile {index}")
            all_rows.append(row)
            continue
        row = _evaluate_profile(index, params, switch, robust_gains,
                                np.asarray(fit["gains"], dtype=float))
        _atomic_record(path, row)
        registry = _load_json(REGISTRY_PATH)
        completed = len(list(EVALUATION_DIR.glob("profile_*.json")))
        _update_registry(seed_block_status="consumed",
                         evaluation_metrics_computed=True,
                         evaluation_profile_rows_saved=completed,
                         stage="paired_evaluation",
                         first_metric_utc=registry.get("first_metric_utc")
                         or datetime.now(timezone.utc).isoformat())
        all_rows.append(row)
    if len(all_rows) != G0.PROFILE_COUNT:
        raise RuntimeError("C1 G0 evaluation did not produce all profile rows")
    comparison = G0.aggregate_g0(all_rows)
    rls_iae = np.asarray([row["rls_pid"]["primary_iae"] for row in all_rows], dtype=object)
    try:
        rls_iae_numeric = np.asarray(rls_iae, dtype=float)
    except (TypeError, ValueError):
        rls_iae_numeric = np.full(len(rls_iae), np.nan)
    result = {
        "status": comparison["status"],
        "attempt_status": "COMPLETED",
        "protocol_status": "AUTHOR_DRAFT_SUPERVISOR_APPROVAL_PENDING",
        "qualification_metrics_computed": True,
        "profile_count": G0.PROFILE_COUNT,
        "robust_pid_gains": robust_gains.tolist(),
        "robust_fit_metadata": robust_record["metadata"],
        "g0_comparison": comparison,
        "rls_pid_secondary_summary": {
            "mean_primary_iae": (float(np.mean(rls_iae_numeric))
                                  if np.isfinite(rls_iae_numeric).all() else None),
            "divergence_profiles": int(sum(row["rls_pid"]["divergence"] for row in all_rows)),
            "mean_s4_false_action": float(np.mean([row["rls_pid"]["false_action_s4"] for row in all_rows])),
        },
        "evaluation_profiles": [{"profile_index": row["profile_index"],
                                 "profile_sha256": row["profile_sha256"],
                                 "fixed_primary_iae": row["fixed"]["primary_iae"],
                                 "profile_tuned_primary_iae": row["profile_tuned"]["primary_iae"],
                                 "profile_tuned_divergence": row["profile_tuned"]["divergence"]}
                                for row in all_rows],
        "elapsed_seconds": time.perf_counter() - started,
        "machine": {"platform": platform.platform(), "python": platform.python_version(),
                    "logical_cpu_count": os.cpu_count(), "workers": int(workers)},
        "seed_ledger": G0.SEED_LEDGER,
        "manifest_sha256": _sha256(MANIFEST_PATH),
    }
    if RESULT_PATH.is_file():
        existing_result = _load_json(RESULT_PATH)
        if (existing_result.get("g0_comparison") != result["g0_comparison"]
                or existing_result.get("manifest_sha256") != result["manifest_sha256"]):
            raise ValueError("existing C1 G0 aggregate differs from resumed profile records")
        result = existing_result
    else:
        _write_json(RESULT_PATH, result, create_only=True)
    _write_report(result)
    _update_registry(attempt_status="COMPLETED", seed_block_status="consumed",
                     evaluation_metrics_computed=True,
                     evaluation_profile_rows_saved=G0.PROFILE_COUNT,
                     final_status=result["status"], completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def _render_report(result):
    comparison = result["g0_comparison"]
    lines = [
        "# C1 G0 baseline qualification result",
        "",
        "**Status:** `" + result["status"] + "` — baseline need only; not a CNN result.",
        "**Protocol status:** author DRAFT; supervisor confirmation pending.",
    ]
    if comparison["status"] == "UNDEFINED":
        lines.extend(["", f"- Reason: `{comparison.get('reason', 'unspecified')}`."])
    else:
        lines.extend([
            "",
            f"- Profiles: `{result['profile_count']}` independent profile clusters.",
            f"- Mean fixed PID IAE: `{comparison['mean_iae_fixed']:.6g}`.",
            f"- Mean profile-tuned PID IAE: `{comparison['mean_iae_profile_tuned']:.6g}`.",
            f"- Ratio of means fixed/profile-tuned: `{comparison['ratio_of_means_fixed_over_profile_tuned']:.6g}`.",
            f"- One-sided profile-cluster bootstrap 95% LCB: `{comparison['profile_cluster_bootstrap_one_sided_95_lcb']:.6g}`; gate `>= {G0.MINIMUM_GAP_RATIO}`.",
            f"- Profile-tuned PID divergences: `{comparison['profile_tuned_divergence_count']}`.",
        ])
    lines.extend([
        f"- Manifest SHA-256: `{result['manifest_sha256']}`.",
        "",
        "This result neither trains nor evaluates a CNN. If G0 is not PASS, C1 learner training stays stopped.",
        "",
    ])
    return "\n".join(lines)


def _write_report(result):
    text = _render_report(result)
    if REPORT_PATH.is_file():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if existing != text:
            raise ValueError("existing C1 G0 report differs from resumed qualification result")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
    return G0.atomic_write_text(REPORT_PATH, text, create_only=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--dry-run", action="store_true")
    actions.add_argument("--freeze", action="store_true",
                         help="validate saved pre-evaluation fits and freeze the same G0 attempt")
    actions.add_argument("--verify-freeze", action="store_true")
    actions.add_argument("--qualify", action="store_true")
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args(argv)
    if args.dry_run:
        result = run_design_dry_run()
        print(json.dumps(result, indent=2))
        return 0
    if args.freeze:
        result = freeze_resume()
        print(json.dumps(result, indent=2))
        return 0
    if args.verify_freeze:
        manifest, registry = verify_freeze(allow_running=True)
        if (registry.get("seed_block_status") != "reserved"
                or registry.get("evaluation_metrics_computed") is not False
                or registry.get("evaluation_profile_rows_saved") != 0):
            raise RuntimeError("C1 G0 resume preflight must remain reserved with zero evaluation rows")
        print(json.dumps({"status": "C1_G0_RESUME_FREEZE_PASS",
                          "manifest_sha256": _sha256(MANIFEST_PATH),
                          "seed_block_status": registry["seed_block_status"],
                          "attempt_status": registry["attempt_status"],
                          "qualification_metrics_computed": False}, indent=2))
        return 0
    result = _run_qualification(args.workers)
    print(json.dumps({"status": result["status"], "result": str(RESULT_PATH),
                      "report": str(REPORT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
