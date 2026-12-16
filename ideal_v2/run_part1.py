"""Smoke-оценка и воспроизведение протокола Части 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from step2_family import KINDS, _indices, find_common_pid
from step5b_switch import _tune_val_cma
from step9_baselines_ci import _fit_group_pid

from .baselines import (all_train_groups, expand_type_gains, fit_fixed_and_type_pid,
                        load_baseline_fit, load_current_cnn,
                        load_individual_reference, load_report_selected_cnn,
                        load_split, load_step5c_selected_cnn,
                        save_baseline_fit, save_individual_reference,
                        tune_individual_pid)
from .evalkit import (BOOTSTRAP_SEED, PIDRegulator, SCENARIOS,
                      evaluate_profile, summarize_outcomes)
from .prepare_data import verify_existing_splits


ROOT = Path(__file__).resolve().parent
IDEAL_DIR = ROOT.parent / "ideal"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _write_progress(progress: dict) -> None:
    payload = {"updated_unix_time": time.time(), **progress}
    (RESULTS_DIR / "part_1_progress.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _common_pid(train):
    rows = np.concatenate([_indices(train, kind)[:24] for kind in KINDS])
    design = {key: values[rows] for key, values in train.items()}
    return find_common_pid(design)


def _run_controller(objects, regulator, *, noise_std=0.0,
                    actuator_limit=None, slew_limit=None, seed=BOOTSTRAP_SEED):
    outcomes = {}
    signatures = {}
    for profile_index, profile in enumerate(SCENARIOS):
        result = evaluate_profile(
            regulator, objects, profile, noise_std=noise_std,
            actuator_limit=actuator_limit, slew_limit=slew_limit,
            seed=seed + profile_index)
        signatures[profile] = result.pop("common_start_signature_by_kind")
        outcomes[profile] = result
    return outcomes, signatures


def run_smoke() -> dict:
    """Замерит 1/20 набора и CMA-ES бюджет до полного прогона."""
    split_verification = verify_existing_splits()
    train = load_split(DATA_DIR / "v2_train.npz")
    val = load_split(DATA_DIR / "v2_val.npz")
    started = time.perf_counter()
    fixed_pid, fixed_info = _common_pid(train)
    common_fit_seconds = time.perf_counter() - started

    unstable_rows = _indices(train, "unstable")
    started = time.perf_counter()
    _fit_group_pid(train, unstable_rows[:10], unstable_rows[:40], fixed_pid)
    type_fit_smoke_seconds = time.perf_counter() - started

    subset = {key: values[:25] for key, values in val.items()}
    started = time.perf_counter()
    _tune_val_cma(subset, np.arange(len(subset["kind"])), seed=412005)
    cma_seconds = time.perf_counter() - started

    started = time.perf_counter()
    static = PIDRegulator(fixed_pid)
    profile_result = evaluate_profile(
        static, subset, SCENARIOS[0], seed=BOOTSTRAP_SEED)
    simulation_seconds = time.perf_counter() - started

    smoke_cnn, smoke_cnn_details = load_current_cnn(IDEAL_DIR / "data")
    started = time.perf_counter()
    evaluate_profile(smoke_cnn, subset, SCENARIOS[0], seed=BOOTSTRAP_SEED)
    cnn_simulation_seconds = time.perf_counter() - started

    scale = len(val["kind"]) / len(subset["kind"])
    estimated_pid_evaluation = simulation_seconds * scale * 18
    estimated_cnn_evaluation = cnn_simulation_seconds * scale * 12
    estimated_cma = cma_seconds * scale * 2
    type_fit_objective_multiplier = 240
    estimated_type_fits = type_fit_smoke_seconds * type_fit_objective_multiplier
    estimated_common_fits = common_fit_seconds * 2
    estimate = {
        "split_verification": split_verification,
        "common_pid_fit_seconds": common_fit_seconds,
        "cma_25_objects_seconds": cma_seconds,
        "cma_500_objects_estimated_seconds": cma_seconds * scale,
        "one_controller_one_profile_25_objects_seconds": simulation_seconds,
        "one_cnn_profile_25_objects_seconds": cnn_simulation_seconds,
        "type_pid_fit_10_fit_40_validation_objects_seconds": type_fit_smoke_seconds,
        "type_pid_fit_scale_factor": type_fit_objective_multiplier,
        "type_pid_fit_full_estimated_seconds": estimated_type_fits,
        "pid_simulation_full_estimated_seconds": estimated_pid_evaluation,
        "cnn_simulation_full_estimated_seconds": estimated_cnn_evaluation,
        "old_and_new_common_pid_fits_estimated_seconds": estimated_common_fits,
        "combined_estimated_seconds": (
            estimated_common_fits + estimated_type_fits + estimated_cma
            + estimated_pid_evaluation + estimated_cnn_evaluation),
        "full_run_cpu_budget_seconds": 7_200,
        "full_run_within_two_hours": (
            estimated_common_fits + estimated_type_fits + estimated_cma
            + estimated_pid_evaluation + estimated_cnn_evaluation < 7_200),
        "common_pid_search": fixed_info,
        "smoke_cnn_checkpoint": smoke_cnn_details,
        "subset_objects": int(len(subset["kind"])),
        "cma_settings": {"population": 10, "iterations": 18,
                         "evaluations_per_object_max": 180},
        "test_split_loaded": False,
        "smoke_stabilized_count": int(profile_result["settled"].sum()),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "part_1_smoke_recheck.json").write_text(
        json.dumps(estimate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(estimate, ensure_ascii=False, indent=2))
    if not estimate["full_run_within_two_hours"]:
        print("Оценка превышает лимит CPU; полный прогон не запускается.")
    return estimate


def run_group_preflight() -> dict:
    train = load_split(DATA_DIR / "v2_train.npz")
    groups = all_train_groups(train)
    result = {name: int(len(indices)) for name, indices in groups.items()}
    path = RESULTS_DIR / "part_1_group_preflight.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def _load_old_retuned_reference(old_val):
    reference_path = IDEAL_DIR / "data" / "step5b_cma_val.npz"
    with np.load(reference_path, allow_pickle=False) as archive:
        gains = archive["gains"].copy()
    if gains.shape != (len(old_val["kind"]), 3):
        raise ValueError(f"invalid saved old-val CMA reference shape: {gains.shape}")
    return gains


def _save_baseline_gains(objects, fitted, individual):
    expanded = {
        name: expand_type_gains(objects, fitted, name)
        for name in ("fixed_pid", "pid_a", "pid_b")
    }
    expanded["retuned_pid"] = np.asarray(individual, dtype=float)
    path = DATA_DIR / "v2_val_baseline_gains.npz"
    np.savez_compressed(path, **{
        f"{name}_gains": gains.astype(np.float32)
        for name, gains in expanded.items()
    })
    return expanded, path


def _save_controller_outcomes(path, outcomes, signatures):
    arrays = {"signatures_json": np.asarray(
        json.dumps(signatures, ensure_ascii=False))}
    for profile, metrics in outcomes.items():
        for name, value in metrics.items():
            if isinstance(value, np.ndarray):
                arrays[f"{profile}__{name}"] = value
            else:
                arrays[f"{profile}__{name}"] = np.asarray(value)
    np.savez_compressed(path, **arrays)


def _load_controller_outcomes(path):
    outcomes = {}
    with np.load(path, allow_pickle=False) as archive:
        signatures = json.loads(str(archive["signatures_json"].item()))
        for profile in SCENARIOS:
            metrics = {"profile": profile}
            for key in archive.files:
                prefix = f"{profile}__"
                if key.startswith(prefix):
                    value = archive[key]
                    metrics[key[len(prefix):]] = (
                        value.copy() if value.ndim else value.item())
            outcomes[profile] = metrics
    return outcomes, signatures


def _evaluate_set(objects, regulators, *, cache_prefix, progress_callback=None):
    outcomes, signatures = {}, {}
    for index, (name, regulator) in enumerate(regulators.items(), start=1):
        cache_path = RESULTS_DIR / f"part_1_{cache_prefix}_{name}.npz"
        if cache_path.exists():
            outcomes[name], signatures[name] = _load_controller_outcomes(cache_path)
        else:
            outcomes[name], signatures[name] = _run_controller(objects, regulator)
            _save_controller_outcomes(cache_path, outcomes[name], signatures[name])
        if progress_callback is not None:
            progress_callback({
                "phase": f"evaluate_{cache_prefix}",
                "completed_controllers": index,
                "total_controllers": len(regulators),
                "last_controller": name,
                "checkpoint": cache_path.name,
            })
    baseline = outcomes["retuned_pid"]
    summaries = {
        name: summarize_outcomes(
            objects, rows,
            comparator=(baseline if name != "retuned_pid" else None),
            seed=BOOTSTRAP_SEED)
        for name, rows in outcomes.items()
    }
    return outcomes, summaries, signatures


def _old_val_reproduction(old_val, old_train, cnn, cnn_details,
                          report_cnn, report_cnn_details,
                          step5c_cnn, step5c_cnn_details,
                          progress_callback=None):
    fixed_pid, fixed_info = _common_pid(old_train)
    tuned = _load_old_retuned_reference(old_val)
    outcomes, summaries, signatures = _evaluate_set(old_val, {
        "fixed_pid": PIDRegulator(fixed_pid),
        "retuned_pid": PIDRegulator(tuned),
        "cnn_step8_final": cnn,
        "cnn_step8_report_fallback": report_cnn,
        "cnn_step5c_selected": step5c_cnn,
    }, cache_prefix="old_val", progress_callback=progress_callback)
    saved_selection_path = IDEAL_DIR / "data" / "step5c_selection.json"
    saved_selection = json.loads(saved_selection_path.read_text(encoding="utf-8"))
    saved_cnn_val = float(saved_selection["selected_val_stabilization_fraction"])
    observed = summaries["cnn_step5c_selected"][
        "stabilization"]["stabilized_fraction"]
    current_observed = summaries["cnn_step8_final"][
        "stabilization"]["stabilized_fraction"]
    report_fallback_observed = summaries["cnn_step8_report_fallback"][
        "stabilization"]["stabilized_fraction"]
    reproduction = {
        "split": "ideal/data/val.npz",
        "fixed_pid_gains": [float(value) for value in fixed_pid],
        "fixed_pid_search": fixed_info,
        "retuned_pid_reference": str(
            Path("ideal") / "data" / "step5b_cma_val.npz"),
        "cnn_checkpoints": {
            "step8_final": cnn_details,
            "step8_report_fallback": report_cnn_details,
            "step5c_selected": step5c_cnn_details,
        },
        "saved_validation_cnn_fraction_from_step5c_selection": saved_cnn_val,
        "observed_cnn_fraction": observed,
        "observed_step8_final_cnn_fraction": current_observed,
        "observed_step8_report_fallback_cnn_fraction": report_fallback_observed,
        "cnn_fraction_difference_percentage_points": 100.0 * (observed - saved_cnn_val),
        "within_three_percentage_points_of_saved_selection_metric": (
            abs(observed - saved_cnn_val) <= 0.03),
        "summaries": summaries,
        "shared_start_signatures": signatures,
        "raw_outcomes": outcomes,
    }
    return reproduction


def run_full() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_progress({"phase": "start", "v2_test_opened": False})
    split_verification = verify_existing_splits()
    torch.set_num_threads(2)
    started = time.perf_counter()
    train = load_split(DATA_DIR / "v2_train.npz")
    val = load_split(DATA_DIR / "v2_val.npz")
    valb = load_split(DATA_DIR / "v2_valb.npz")
    if len(val["kind"]) != 500 or len(valb["kind"]) != 500:
        raise ValueError("v2 validation splits must each contain 500 objects")

    baseline_path = DATA_DIR / "v2_train_pid_baselines.npz"
    fit_started = time.perf_counter()
    if baseline_path.exists():
        fitted, fit_details = load_baseline_fit(baseline_path)
    else:
        _write_progress({"phase": "fit_pid_baselines", "completed_groups": 0,
                         "total_groups": 5, "v2_test_opened": False})
        fitted, fit_details = fit_fixed_and_type_pid(
            train, progress_callback=_write_progress)
        save_baseline_fit(baseline_path, fitted, fit_details)
    fit_seconds = time.perf_counter() - fit_started
    _write_progress({"phase": "pid_baselines_ready", "checkpoint": baseline_path.name,
                     "elapsed_seconds": fit_seconds, "v2_test_opened": False})

    val_reference_path = DATA_DIR / "v2_val_pid_reference.npz"
    if val_reference_path.exists():
        tuned_val, tune_val_details = load_individual_reference(val_reference_path)
    else:
        _write_progress({"phase": "tune_v2_val_individual_pid",
                         "v2_test_opened": False})
        tuned_val, tune_val_details = tune_individual_pid(val, seed=412005)
        save_individual_reference(val_reference_path, tuned_val, tune_val_details)
    valb_reference_path = DATA_DIR / "v2_valb_pid_reference.npz"
    if valb_reference_path.exists():
        tuned_valb, tune_valb_details = load_individual_reference(valb_reference_path)
    else:
        _write_progress({"phase": "tune_v2_valb_individual_pid",
                         "v2_test_opened": False})
        tuned_valb, tune_valb_details = tune_individual_pid(valb, seed=412006)
        save_individual_reference(valb_reference_path, tuned_valb, tune_valb_details)

    cnn, cnn_details = load_current_cnn(IDEAL_DIR / "data")
    expanded, gain_path = _save_baseline_gains(val, fitted, tuned_val)
    controllers = {
        "fixed_pid": PIDRegulator(expanded["fixed_pid"]),
        "pid_a": PIDRegulator(expanded["pid_a"]),
        "pid_b": PIDRegulator(expanded["pid_b"]),
        "retuned_pid": PIDRegulator(expanded["retuned_pid"]),
        "cnn": cnn,
    }
    val_outcomes, val_summaries, val_signatures = _evaluate_set(
        val, controllers, cache_prefix="v2_val", progress_callback=_write_progress)

    old_val = load_split(IDEAL_DIR / "data" / "val.npz")
    old_train = load_split(IDEAL_DIR / "data" / "train.npz")
    old_cnn, old_cnn_details = load_current_cnn(IDEAL_DIR / "data")
    report_cnn, report_cnn_details = load_report_selected_cnn(
        IDEAL_DIR / "data")
    step5c_cnn, step5c_cnn_details = load_step5c_selected_cnn(
        IDEAL_DIR / "data")
    old_reproduction = _old_val_reproduction(
        old_val, old_train, old_cnn, old_cnn_details,
        report_cnn, report_cnn_details, step5c_cnn, step5c_cnn_details,
        progress_callback=_write_progress)

    same_start = all(
        val_signatures[name] == val_signatures["fixed_pid"]
        for name in val_signatures
    )
    result = {
        "part": 1,
        "prereg_tag": "prereg-ideal-v2",
        "seeds": {"v2_train": 412001, "v2_val": 412002,
                  "v2_valb": 412003, "individual_val": 412005,
                  "individual_valb": 412006, "common_pid_search": 260613,
                  "type_pid_search": 269614, "bootstrap": BOOTSTRAP_SEED,
                  "evaluation_noise_base": BOOTSTRAP_SEED},
        "baseline_fit_seconds": fit_seconds,
        "baseline_fit": fit_details,
        "individual_tuning": {
            "v2_val": tune_val_details,
            "v2_valb": tune_valb_details,
        },
        "cnn": cnn_details,
        "v2_val": {
            "controllers": val_summaries,
            "shared_start_identical_signatures": same_start,
            "shared_start_signatures": val_signatures,
            "reference_details": {
                "pid_gain_file": str(gain_path.relative_to(ROOT)),
                "individual_reference_file": "data/v2_val_pid_reference.npz",
            },
        },
        "old_val_reproduction": {
            key: value for key, value in old_reproduction.items()
            if key != "raw_outcomes"
        },
        "elapsed_seconds": time.perf_counter() - started,
        "v2_test_loaded_or_evaluated": False,
        "split_verification": split_verification,
    }
    out = RESULTS_DIR / "part_1.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_progress({"phase": "complete", "result": out.name,
                     "v2_test_opened": False})
    print(json.dumps({
        "part": 1,
        "v2_val_fractions": {
            name: row["stabilization"]["stabilized_fraction"]
            for name, row in val_summaries.items()
        },
        "old_val_cnn_fraction": old_reproduction["observed_cnn_fraction"],
        "old_val_step8_final_cnn_fraction": (
            old_reproduction["observed_step8_final_cnn_fraction"]),
        "old_val_step8_report_fallback_cnn_fraction": (
            old_reproduction["observed_step8_report_fallback_cnn_fraction"]),
        "saved_old_val_cnn_fraction": (
            old_reproduction["saved_validation_cnn_fraction_from_step5c_selection"]),
        "elapsed_seconds": result["elapsed_seconds"],
        "results": str(out),
    }, ensure_ascii=False, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--groups-check", action="store_true")
    args = parser.parse_args()
    if args.groups_check:
        run_group_preflight()
        return
    if args.smoke:
        estimate = run_smoke()
        if not estimate["full_run_within_two_hours"]:
            raise SystemExit(2)
        return
    run_full()


if __name__ == "__main__":
    main()