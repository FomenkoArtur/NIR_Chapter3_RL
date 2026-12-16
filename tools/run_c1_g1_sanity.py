"""Run the frozen C1 train-only screen, PID parity and sequential learner sanity."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_rollouts as Rollouts
import c1_training as Training
import c1_tuning as Tuning
import plant_c1 as Plant
from c1_experts import class_rule_gain_initialization
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_g1 as Freeze

SCREEN_FIT_DIR = ROOT / "diagnostics" / "c1_g1_profile_tuning"
SCREEN_RESULT_PATH = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
HISTORICAL_PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity.json"
PREVIOUS_PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity_revision3.json"
PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity_revision4.json"
PREVIOUS_PRECHECK_PATH = ROOT / "diagnostics" / "c1_g1_baseline_precheck.json"
PRECHECK_PATH = ROOT / "diagnostics" / "c1_g1_baseline_precheck_revision7.json"
OVERFIT_PATH = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
FAMILY_PATH = ROOT / "diagnostics" / "c1_g1_family_result.json"
DAGGER_PATH = ROOT / "diagnostics" / "c1_g1_dagger_result.json"
FINAL_PATH = ROOT / "diagnostics" / "c1_g1_sanity_result.json"
RUN_DIR = ROOT / "checkpoints" / f"c1_g1_sanity_seed{G1.SANITY_INITIALIZATION_SEED}"
WORKERS = 4


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_create(path, payload):
    return G0.atomic_write_json(path, payload, create_only=True)


def _update_registry(**changes):
    registry = _read(Freeze.REGISTRY_PATH)
    registry.update(changes)
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return registry


def _verify_manifest(allow_running=False):
    manifest_path, registry_path = Freeze.MANIFEST_PATH, Freeze.REGISTRY_PATH
    manifest, registry = _read(manifest_path), _read(registry_path)
    current_files = Freeze.current_frozen_files()
    changed = [name for name in Freeze.FROZEN_INPUTS
               if manifest.get("files", {}).get(name) != current_files[name]]
    if changed:
        raise ValueError(f"C1 G1 frozen source/test inputs changed: {changed}")
    if registry.get("manifest_sha256") != _sha256(manifest_path):
        raise ValueError("C1 G1 registry manifest digest mismatch")
    allowed = {"NOT_STARTED"} | ({"RUNNING"} if allow_running else set())
    if registry.get("attempt_status") not in allowed:
        raise RuntimeError(f"C1 G1 sanity attempt is not available: {registry.get('attempt_status')}")
    if registry.get("independent_test_opened") is not False:
        raise RuntimeError("C1 independent test must remain sealed during sanity")
    G1.validate_g0_pass(_read(Freeze.G0_RESULT_PATH))
    return manifest, registry


def _one_profile(index):
    rng = np.random.default_rng(G1.profile_seed(index))
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    return params, switch


def _stack_profiles(profiles):
    if isinstance(profiles, dict):
        return {key: np.asarray(value).copy() for key, value in profiles.items()}
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def _fit_screen_profile(task: tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]) -> dict[str, Any]:
    index, params, switch = task
    initial_noise = (G1.INITIAL_TUNING_NOISE_START + index * 5
                     + np.arange(5, dtype=np.int64))[None, :]
    switch_noise = (G1.SWITCH_TUNING_NOISE_START + index * 5
                    + np.arange(5, dtype=np.int64))[None, :]
    optimizer_seed = G1.PROFILE_TUNING_OPTIMIZER_START + index * 2
    started = time.perf_counter()
    initial, initial_meta = Tuning.tune_pid(
        params, initial_noise, optimizer_seed=optimizer_seed, robust=False,
        budget=Tuning.DEFAULT_BUDGET, switch_params=params)
    switch_gains, switch_meta = Tuning.tune_pid(
        switch, switch_noise, optimizer_seed=optimizer_seed + 1, robust=False,
        budget=Tuning.DEFAULT_BUDGET, switch_params=switch)
    return {
        "profile_index": int(index),
        "profile_seed": G1.profile_seed(index),
        "profile_sha256": G0.profile_fingerprint(params),
        "switch_sha256": G0.profile_fingerprint(switch),
        "initial_tuning_noise": initial_noise[0].tolist(),
        "switch_tuning_noise": switch_noise[0].tolist(),
        "optimizer_seeds": [optimizer_seed, optimizer_seed + 1],
        "initial_gains": initial.tolist(),
        "switch_gains": switch_gains.tolist(),
        "initial_fit": initial_meta,
        "switch_fit": switch_meta,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _fit_records(profiles, switches):
    SCREEN_FIT_DIR.mkdir(parents=True, exist_ok=True)
    records = {}
    tasks = []
    for index, (params, switch) in enumerate(zip(profiles, switches)):
        path = SCREEN_FIT_DIR / f"profile_{index:03d}.json"
        if path.is_file():
            record = _read(path)
            if (record.get("profile_sha256") != G0.profile_fingerprint(params)
                    or record.get("switch_sha256") != G0.profile_fingerprint(switch)):
                raise ValueError(f"saved C1 G1 screening gains mismatch profile {index}")
            records[index] = record
        else:
            tasks.append((index, params, switch))
    if tasks:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(_fit_screen_profile, task): task[0] for task in tasks}
            for future in as_completed(futures):
                record = future.result()
                profile_index = int(record["profile_index"])
                path = SCREEN_FIT_DIR / f"profile_{profile_index:03d}.json"
                _write_create(path, record)
                records[profile_index] = record
    if len(records) != G1.PROFILE_COUNT:
        raise RuntimeError("C1 G1 baseline screen did not produce all profile fits")
    return [records[index] for index in range(G1.PROFILE_COUNT)]


def run_baseline_screen():
    _, registry = _verify_manifest(allow_running=False)
    if registry.get("parity_status") != "PASS":
        raise RuntimeError("C1 G1 PID interface parity must PASS before any CMA-ES profile fit")
    if SCREEN_RESULT_PATH.is_file():
        result = _read(SCREEN_RESULT_PATH)
        if result.get("profile_count") != G1.PROFILE_COUNT:
            raise ValueError("existing C1 G1 screen result has an unexpected profile count")
        _update_registry(baseline_screen_status=result["status"],
                         baseline_screen_rows=G1.PROFILE_COUNT,
                         selected_hard_profiles=result["selected_hard_profiles"],
                         train_seed_status="consumed")
        return result
    _update_registry(baseline_screen_status="RUNNING",
                     baseline_screen_started_utc=datetime.now(timezone.utc).isoformat())
    profiles_and_switches = [_one_profile(index) for index in range(G1.PROFILE_COUNT)]
    profiles = [item[0] for item in profiles_and_switches]
    switches = [item[1] for item in profiles_and_switches]
    fits = _fit_records(profiles, switches)
    params_batch, switches_batch = _stack_profiles(profiles), _stack_profiles(switches)
    fixed_gains = np.asarray(_read(Freeze.G0_RESULT_PATH)["robust_pid_gains"], dtype=float)
    initial_gains = np.asarray([row["initial_gains"] for row in fits], dtype=float)
    switch_gains = np.asarray([row["switch_gains"] for row in fits], dtype=float)
    screen_seeds = G1.screen_noise_matrix(G1.PROFILE_COUNT)
    paired = Evaluation.evaluate_paired(params_batch, switches_batch, fixed_gains,
                                        initial_gains, switch_gains, screen_seeds)
    rows = []
    selected = []
    for index in range(G1.PROFILE_COUNT):
        fixed = paired["fixed"][index]
        matched = paired["profile_tuned"][index]
        denominator = (fixed["primary_iae"] - matched["primary_iae"]
                       if fixed["primary_iae"] is not None and matched["primary_iae"] is not None
                       else None)
        ratio = (fixed["primary_iae"] / matched["primary_iae"]
                 if fixed["primary_iae"] is not None and matched["primary_iae"] not in (None, 0.0)
                 else None)
        qualifies = G1.profile_needs_retuning(
            fixed["primary_iae"], matched["primary_iae"], matched["divergence"])
        if qualifies:
            selected.append(index)
        rows.append({
            "profile_index": index,
            "profile_seed": G1.profile_seed(index),
            "profile_sha256": fits[index]["profile_sha256"],
            "switch_sha256": fits[index]["switch_sha256"],
            "iae_fixed": fixed["primary_iae"],
            "iae_switch_aware_profile_tuned": matched["primary_iae"],
            "fixed_over_profile_tuned_ratio": ratio,
            "denominator": denominator,
            "matched_divergence": matched["divergence"],
            "fixed_fa_s4": fixed["false_action_s4"],
            "matched_fa_s4": matched["false_action_s4"],
            "qualifies": bool(qualifies),
        })
    status = "PASS" if len(selected) >= G1.SELECTED_HARD_PROFILES else "UNDEFINED"
    result = {
        "status": status,
        "profile_count": G1.PROFILE_COUNT,
        "selected_hard_profiles": selected[:G1.SELECTED_HARD_PROFILES],
        "minimum_required": G1.SELECTED_HARD_PROFILES,
        "screen_ratio_gate": G1.SCREEN_RATIO_MINIMUM,
        "evaluation_noise_block": G1.SEED_BLOCKS["train_profile_screen_eval"],
        "profiles": rows,
        "g0_manifest_sha256": _read(Freeze.MANIFEST_PATH)["g0_manifest_sha256"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_create(SCREEN_RESULT_PATH, result)
    _update_registry(baseline_screen_status=status,
                     baseline_screen_rows=G1.PROFILE_COUNT,
                     selected_hard_profiles=result["selected_hard_profiles"],
                     train_seed_status="consumed",
                     baseline_screen_completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def run_interface_parity():
    _, registry = _verify_manifest(allow_running=True)
    if not HISTORICAL_PARITY_PATH.is_file() or not PREVIOUS_PARITY_PATH.is_file():
        raise FileNotFoundError("historical G1 parity records are required for provenance")
    if registry.get("parity_status") == "PASS" and PARITY_PATH.is_file():
        return _read(PARITY_PATH)
    if registry.get("parity_status") != "NOT_RUN":
        raise RuntimeError("C1 G1 revision-3 parity is not available in a resumable state")
    if PARITY_PATH.is_file():
        existing = _read(PARITY_PATH)
        if (existing.get("source_manifest_sha256") != _sha256(Freeze.MANIFEST_PATH)
                or existing.get("noise_seeds") != G1.parity_noise().reshape(-1).tolist()):
            raise ValueError("existing revision-3 PID parity record has mismatched provenance")
        status = existing.get("status")
        _update_registry(parity_status=status, parity_seed_status="consumed",
                         parity_result_sha256=_sha256(PARITY_PATH), stage="pid_parity_complete")
        return existing
    params, switch = _one_profile(0)
    gains = class_rule_gain_initialization(params)
    switch_gains = class_rule_gain_initialization(switch)
    parity_noise = G1.parity_noise()
    result = Training.incremental_pid_parity(
        params, switch, gains, switch_gains, parity_noise)
    result.update({"profile_seed": G1.profile_seed(0),
                   "profile_sha256": G0.profile_fingerprint(params),
                   "switch_sha256": G0.profile_fingerprint(switch),
                   "previous_parity_sha256": _sha256(PREVIOUS_PARITY_PATH),
                   "historical_parity_sha256": _sha256(HISTORICAL_PARITY_PATH),
                   "source_manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
                   "noise_seeds": parity_noise.reshape(-1).tolist()})
    _write_create(PARITY_PATH, result)
    status = result["status"]
    if status != "PASS":
        _update_registry(parity_status="FAIL", attempt_status="STOPPED",
                         learner_status="STOPPED_PID_PARITY_FAIL",
                         parity_seed_status="consumed", stage="pid_parity_failed")
    else:
        _update_registry(parity_status="PASS", parity_seed_status="consumed",
                         parity_result_sha256=_sha256(PARITY_PATH), stage="pid_parity_complete")
    return result


def _selected_training_data(screen):
    selected = screen["selected_hard_profiles"]
    profiles, switches, initial_gains, switch_gains = [], [], [], []
    fit_records = []
    for index in selected:
        params, switch = _one_profile(index)
        record = _read(SCREEN_FIT_DIR / f"profile_{index:03d}.json")
        if (record["profile_sha256"] != G0.profile_fingerprint(params)
                or record["switch_sha256"] != G0.profile_fingerprint(switch)):
            raise ValueError(f"selected profile {index} no longer matches the train screen")
        profiles.append(params)
        switches.append(switch)
        initial_gains.append(record["initial_gains"])
        switch_gains.append(record["switch_gains"])
        fit_records.append(record)
    return (_stack_profiles(profiles), _stack_profiles(switches),
            np.asarray(initial_gains, dtype=float), np.asarray(switch_gains, dtype=float),
            fit_records)


def _repeated_seeds(seed_start, profile_count, repeats=G1.NOISE_REPEATS):
    return (seed_start + np.arange(profile_count * len(Rollouts.SCENARIOS) * repeats,
                                   dtype=np.int64).reshape(profile_count, len(Rollouts.SCENARIOS), repeats))


def _collect_repeats(profiles, switches, initial, target, seeds, behavior=None):
    datasets = []
    for repeat in range(seeds.shape[2]):
        datasets.append(Training.collect_expert_sequences(
            profiles, switches, initial, seeds[:, :, repeat], switch_gains=target,
            behavior_controller=behavior, stride=4))
    return Training.concatenate_datasets(*datasets)


def _has_divergence(rows):
    return any(row["divergence"] for row in rows)


def _write_stage_result(path, payload):
    if Path(path).is_file():
        existing = _read(path)
        if existing != payload:
            raise ValueError(f"existing C1 G1 stage result conflicts: {path}")
        return
    _write_create(path, payload)


def _baseline_precheck(profiles, switches, initial_gains, switch_gains, fixed_gains):
    overfit_profiles = {key: value[:1].copy() for key, value in profiles.items()}
    overfit_switches = {key: value[:1].copy() for key, value in switches.items()}
    groups: dict[str, tuple[Any, ...]] = {
        "overfit": (overfit_profiles, overfit_switches, initial_gains[:1], switch_gains[:1],
                    G1.overfit_evaluation_noise()[None, :, :]),
        "family": (profiles, switches, initial_gains, switch_gains,
                   G1.family_evaluation_noise()),
        "dagger": (profiles, switches, initial_gains, switch_gains,
                   G1.dagger_evaluation_noise()),
    }
    fingerprints = [G0.profile_fingerprint({key: value[index:index + 1]
                                            for key, value in profiles.items()})
                    for index in range(profiles["K"].shape[0])]
    result: dict[str, Any]
    if PRECHECK_PATH.is_file():
        result = _read(PRECHECK_PATH)
        if (result.get("profile_fingerprints") != fingerprints
                or result.get("evaluation_seed_blocks") != {
                    name: G1.SEED_BLOCKS[f"{name}_evaluation_noise"] for name in groups}):
            raise ValueError("saved C1 G1 precheck does not match frozen profiles/noise allocations")
        if result.get("status") in {"FAIL", "UNDEFINED"}:
            return result
        if result.get("status") == "NOT EVALUATED / TECHNICAL FAILURE":
            return result
        active_group = result.get("active_group")
        if active_group is not None and active_group not in result.get("groups", {}):
            result.update({"status": "NOT EVALUATED / TECHNICAL FAILURE",
                           "stopped_at": active_group,
                           "reason": "active group has no atomically saved evaluation row; seed will not be replayed"})
            G0.atomic_write_json(PRECHECK_PATH, result)
            return result
        for name, saved_group in result.get("groups", {}).items():
            if saved_group.get("status") in {"FAIL", "UNDEFINED"}:
                result["status"] = saved_group["status"]
                result["stopped_at"] = name
                G0.atomic_write_json(PRECHECK_PATH, result)
                return result
    else:
        result = {"status": "RESERVED", "groups": {}, "active_group": None,
                  "profile_fingerprints": fingerprints,
                  "evaluation_seed_blocks": {
                      name: G1.SEED_BLOCKS[f"{name}_evaluation_noise"] for name in groups},
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        G0.atomic_write_json(PRECHECK_PATH, result, create_only=True)
    for name, (group_profiles, group_switches, group_initial, group_target, group_noise) in groups.items():
        if name in result["groups"]:
            continue
        result.update({"status": "RUNNING", "active_group": name})
        G0.atomic_write_json(PRECHECK_PATH, result)
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("sanity_evaluation_seed_status") == "reserved":
            _update_registry(sanity_evaluation_seed_status="consumed",
                             stage=f"baseline_precheck_{name}_started")
        params_batch = _stack_profiles(group_profiles)
        switches_batch = _stack_profiles(group_switches)
        paired = Evaluation.evaluate_paired(
            params_batch, switches_batch, fixed_gains, group_initial, group_target, group_noise)
        fixed_rows, matched_rows = paired["fixed"], paired["profile_tuned"]
        matched_divergence = any(row["divergence"] for row in matched_rows)
        gap_defined = G1.baseline_gap_is_defined(fixed_rows, matched_rows)
        group_status = "PASS" if gap_defined else ("FAIL" if matched_divergence else "UNDEFINED")
        result["groups"][name] = {
            "status": group_status,
            "profile_count": len(group_profiles["K"]),
            "fixed_mean_primary_iae": (float(np.mean([row["primary_iae"] for row in fixed_rows]))
                                       if all(row["primary_iae"] is not None for row in fixed_rows) else None),
            "matched_mean_primary_iae": (float(np.mean([row["primary_iae"] for row in matched_rows]))
                                         if all(row["primary_iae"] is not None for row in matched_rows) else None),
            "matched_divergence_profiles": int(sum(row["divergence"] for row in matched_rows)),
            "fixed_fa_s4": float(np.mean([row["false_action_s4"] for row in fixed_rows])),
            "matched_fa_s4": float(np.mean([row["false_action_s4"] for row in matched_rows])),
            "evaluation_noise_seeds": group_noise.tolist(),
        }
        result["active_group"] = None
        if group_status != "PASS":
            result["status"] = group_status
            result["stopped_at"] = name
            G0.atomic_write_json(PRECHECK_PATH, result)
            return result
        result["status"] = "RUNNING"
        G0.atomic_write_json(PRECHECK_PATH, result)
    result["status"] = "PASS"
    result["completed_utc"] = datetime.now(timezone.utc).isoformat()
    G0.atomic_write_json(PRECHECK_PATH, result)
    return result


def _stop_sanity(status, stage, details):
    payload = {"status": status, "stopped_at": stage, "stage_result": details,
               "independent_test_opened": False,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    _write_stage_result(FINAL_PATH, payload)
    _update_registry(attempt_status="STOPPED", learner_status=status,
                     stopped_at=stage, independent_test_opened=False)
    return payload


def run_sanity():
    manifest, registry = _verify_manifest(allow_running=True)
    if registry.get("parity_status") != "PASS" or not PARITY_PATH.is_file():
        raise RuntimeError("C1 G1 interface parity must PASS before learner sanity")
    if registry.get("attempt_status") == "NOT_STARTED":
        screen = _read(SCREEN_RESULT_PATH)
        if screen.get("status") != "PASS" or len(screen.get("selected_hard_profiles", [])) != G1.SELECTED_HARD_PROFILES:
            raise RuntimeError("baseline-only screen did not qualify eight hard train profiles")
        _update_registry(attempt_status="RUNNING", attempt_count=1,
                         learner_status="RUNNING",
                         sanity_started_utc=datetime.now(timezone.utc).isoformat())
    elif registry.get("attempt_count") != 1:
        raise RuntimeError("C1 G1 permits exactly one sanity learner run")
    screen = _read(SCREEN_RESULT_PATH)
    if screen.get("status") != "PASS":
        raise RuntimeError("C1 G1 cannot train until the baseline-only train screen passes")
    profiles, switches, initial_gains, switch_gains, _ = _selected_training_data(screen)
    g0_result = _read(Freeze.G0_RESULT_PATH)
    fixed_gains = np.asarray(g0_result["robust_pid_gains"], dtype=float)
    checkpoint_dir = RUN_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    source_hashes = manifest["files"]

    baseline_precheck = _baseline_precheck(
        profiles, switches, initial_gains, switch_gains, fixed_gains)
    _update_registry(baseline_precheck_status=baseline_precheck["status"],
                     stage="baseline_precheck_complete")
    if baseline_precheck["status"] != "PASS":
        return _stop_sanity(baseline_precheck["status"], "baseline_precheck", baseline_precheck)
    _update_registry(learner_seed_status="consumed", stage="overfit_training_started")

    parity_record = _read(PARITY_PATH)
    if parity_record["status"] != "PASS":
        return _stop_sanity("FAIL", "pid_parity", parity_record)

    overfit_seed_idx = 0
    overfit_profile = {key: value[overfit_seed_idx:overfit_seed_idx + 1].copy()
                       for key, value in profiles.items()}
    overfit_switch = {key: value[overfit_seed_idx:overfit_seed_idx + 1].copy()
                      for key, value in switches.items()}
    overfit_initial = initial_gains[:1]
    overfit_target = switch_gains[:1]
    overfit_demo_noise = _repeated_seeds(G1.OVERFIT_DEMO_NOISE_START, 1)
    overfit_eval_noise = G1.overfit_evaluation_noise()[None, :, :]
    overfit_data = _collect_repeats(overfit_profile, overfit_switch, overfit_initial,
                                    overfit_target, overfit_demo_noise)
    torch.manual_seed(G1.SANITY_INITIALIZATION_SEED)
    model = C1CNN()
    _update_registry(learner_update_started=True, learner_status="SANITY_TRAINING",
                     stage="overfit_training_started")
    Training.train_updates(model, overfit_data, updates=2_000,
                           seed=G1.SANITY_INITIALIZATION_SEED,
                           run_directory=checkpoint_dir, stage="overfit",
                           batch_size=128, learning_rate=1e-3,
                           source_hashes=source_hashes, resume=True)
    overfit_eval = Evaluation.evaluate_paired(
        overfit_profile, overfit_switch, fixed_gains, overfit_initial, overfit_target,
        overfit_eval_noise, policy=model)
    overfit_closure = Evaluation.gap_closure(
        overfit_eval["fixed"], overfit_eval["profile_tuned"], overfit_eval["cnn"])
    overfit_status = "PASS" if (
        overfit_closure["status"] == "DEFINED"
        and overfit_closure["closure_ratio_of_means"] >= 0.90
        and not _has_divergence(overfit_eval["cnn"])) else "FAIL"
    overfit_result = {"status": overfit_status, "closure": overfit_closure,
                      "cnn_divergence": _has_divergence(overfit_eval["cnn"]),
                      "fixed": overfit_eval["fixed"],
                      "profile_tuned": overfit_eval["profile_tuned"],
                      "cnn": overfit_eval["cnn"],
                      "training_dataset_sha256": Training.sequence_dataset_sha256(overfit_data)}
    _write_stage_result(OVERFIT_PATH, overfit_result)
    _update_registry(overfit_status=overfit_status, stage="overfit_complete")
    if overfit_status != "PASS":
        return _stop_sanity("FAIL", "overfit", overfit_result)

    family_demo_noise = _repeated_seeds(G1.FAMILY_DEMO_NOISE_START, G1.SELECTED_HARD_PROFILES)
    family_eval_noise = G1.family_evaluation_noise()
    family_data = _collect_repeats(profiles, switches, initial_gains, switch_gains,
                                   family_demo_noise)
    Training.train_updates(model, family_data, updates=8_000,
                           seed=G1.SANITY_INITIALIZATION_SEED,
                           run_directory=checkpoint_dir, stage="family",
                           batch_size=128, learning_rate=1e-3,
                           source_hashes=source_hashes, resume=True)
    family_eval = Evaluation.evaluate_paired(
        profiles, switches, fixed_gains, initial_gains, switch_gains,
        family_eval_noise, policy=model)
    family_closure = Evaluation.gap_closure(
        family_eval["fixed"], family_eval["profile_tuned"], family_eval["cnn"])
    family_status = "PASS" if (
        family_closure["status"] == "DEFINED"
        and family_closure["closure_ratio_of_means"] >= G1.FAMILY_CLOSURE_MINIMUM
        and not _has_divergence(family_eval["cnn"])) else "FAIL"
    family_result = {"status": family_status, "closure": family_closure,
                     "cnn_divergence": _has_divergence(family_eval["cnn"]),
                     "fixed": family_eval["fixed"],
                     "profile_tuned": family_eval["profile_tuned"],
                     "cnn": family_eval["cnn"],
                     "training_dataset_sha256": Training.sequence_dataset_sha256(family_data)}
    _write_stage_result(FAMILY_PATH, family_result)
    _update_registry(family_status=family_status, stage="family_complete")
    if family_status != "PASS":
        return _stop_sanity("FAIL", "family", family_result)

    import copy
    family_bc_state = copy.deepcopy(model.state_dict())
    dagger_datasets = []
    for round_index in range(3):
        round_seed = G1.DAGGER_ROLLOUT_NOISE_START + round_index * G1.SELECTED_HARD_PROFILES * 20
        round_noise = _repeated_seeds(round_seed, G1.SELECTED_HARD_PROFILES)
        behavior = C1CNNController(model, device="cpu")
        dagger_datasets.append(_collect_repeats(
            profiles, switches, initial_gains, switch_gains, round_noise,
            behavior=behavior))
        aggregate_data = Training.concatenate_datasets(family_data, *dagger_datasets)
        Training.train_updates(model, aggregate_data, updates=1_000,
                               seed=G1.SANITY_INITIALIZATION_SEED + round_index + 1,
                               run_directory=checkpoint_dir, stage=f"dagger_{round_index + 1}",
                               batch_size=128, learning_rate=1e-3,
                               source_hashes=source_hashes, resume=True)
    bc_model = C1CNN()
    bc_model.load_state_dict(family_bc_state)
    dagger_eval_noise = G1.dagger_evaluation_noise()
    bc_eval = Evaluation.evaluate_paired(
        profiles, switches, fixed_gains, initial_gains, switch_gains,
        dagger_eval_noise, policy=bc_model)
    dagger_eval = Evaluation.evaluate_paired(
        profiles, switches, fixed_gains, initial_gains, switch_gains,
        dagger_eval_noise, policy=model)
    bc_closure = Evaluation.gap_closure(bc_eval["fixed"], bc_eval["profile_tuned"], bc_eval["cnn"])
    dagger_closure = Evaluation.gap_closure(
        dagger_eval["fixed"], dagger_eval["profile_tuned"], dagger_eval["cnn"])
    if (bc_closure["status"] != "DEFINED" or bc_closure["closure_ratio_of_means"] <= 0.0
            or dagger_closure["status"] != "DEFINED"):
        retention = None
        dagger_status = "UNDEFINED"
    else:
        retention = float(dagger_closure["closure_ratio_of_means"]
                          / bc_closure["closure_ratio_of_means"])
        dagger_status = "PASS" if (
            retention >= G1.DAGGER_RETENTION_MINIMUM
            and not _has_divergence(dagger_eval["cnn"])) else "FAIL"
    dagger_result = {"status": dagger_status,
                     "retention_vs_family_bc": retention,
                     "family_bc_closure": bc_closure,
                     "dagger_closure": dagger_closure,
                     "cnn_divergence": _has_divergence(dagger_eval["cnn"]),
                     "fixed": dagger_eval["fixed"],
                     "profile_tuned": dagger_eval["profile_tuned"],
                     "dagger": dagger_eval["cnn"]}
    _write_stage_result(DAGGER_PATH, dagger_result)
    if dagger_status != "PASS":
        return _stop_sanity(dagger_status, "dagger", dagger_result)
    result = {"status": "PASS", "gates": {"parity": parity_record,
                                            "overfit": overfit_result,
                                            "family": family_result,
                                            "dagger": dagger_result},
              "independent_test_opened": False,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    _write_stage_result(FINAL_PATH, result)
    _update_registry(attempt_status="COMPLETED", learner_status="SANITY_PASS",
                     stage="completed", completed_utc=datetime.now(timezone.utc).isoformat(),
                     independent_test_opened=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--parity", action="store_true")
    actions.add_argument("--screen", action="store_true")
    actions.add_argument("--sanity", action="store_true")
    args = parser.parse_args(argv)
    if args.parity:
        result = run_interface_parity()
    elif args.screen:
        result = run_baseline_screen()
    else:
        result = run_sanity()
    print(json.dumps({"status": result.get("status"), "result": str(
        PARITY_PATH if args.parity else SCREEN_RESULT_PATH if args.screen else FINAL_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
