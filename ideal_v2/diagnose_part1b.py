"""Сверка оригинального step8_final и общего оценщика на старом val."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import step8_final as legacy_step8
from step3_data import _load_train
from step5_adapt import _load_policy

from .evalkit import (LegacyCNNRegulator, SCENARIOS, _cluster_mean_ci,
                      evaluate_profile)


ROOT = Path(__file__).resolve().parent
IDEAL_DATA_DIR = ROOT.parent / "ideal" / "data"
RESULTS_DIR = ROOT / "results"
TRACE_TOLERANCE = 1.0e-6
TRACE_COUNTS = {"unstable": 4, "oscillatory": 3, "sign": 3}


def _file_fingerprint(path: Path) -> dict:
    payload = path.read_bytes()
    return {
        "path": str(path.relative_to(ROOT.parent)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _checkpoint_comparison(paths: dict[str, Path]) -> dict:
    result = {}
    loaded = {}
    for label, path in paths.items():
        with np.load(path, allow_pickle=False) as archive:
            loaded[label] = {key: archive[key].copy() for key in archive.files}
    reference = loaded["step5c_baseline"]
    for label, arrays in loaded.items():
        keys = sorted(key for key in reference if key.startswith("weight_"))
        deltas = [np.max(np.abs(reference[key].astype(float) - arrays[key].astype(float)))
                  for key in keys if key in arrays]
        comparable_keys = [key for key in keys if key in arrays]
        exact = (len(comparable_keys) == len(keys)
                 and all(np.array_equal(reference[key], arrays[key])
                         for key in keys))
        metadata_keys = ("input_scales", "target_mean", "target_scale")
        same_metadata = all(
            key in arrays and key in reference
            and np.array_equal(reference[key], arrays[key])
            for key in metadata_keys)
        result[label] = {
            "same_weight_keys": len(comparable_keys) == len(keys),
            "weight_tensors_bitwise_equal_to_step5c_baseline": bool(exact),
            "max_abs_weight_difference": float(max(deltas)) if deltas else None,
            "normalization_metadata_bitwise_equal_to_step5c_baseline": bool(
                same_metadata),
        }
    return result


def _choose_trace_indices(objects: dict[str, np.ndarray]) -> np.ndarray:
    selected = []
    for kind, count in TRACE_COUNTS.items():
        rows = np.flatnonzero(objects["kind"] == kind)
        if len(rows) < count:
            raise ValueError(f"not enough old-val objects for trace group {kind}")
        selected.extend(int(index) for index in rows[:count])
    return np.asarray(selected, dtype=np.int64)


def _run_original(objects, indices, gains, model, input_scales, target_mean,
                  target_scale, policy, profile, record_indices,
                  derivative_alpha, gain_scale):
    original_window = legacy_step8._window
    captured_u_histories = []

    def capture_u_history(y_history, u_history, tick):
        if not captured_u_histories or captured_u_histories[-1] is not u_history:
            captured_u_histories.append(u_history)
        return original_window(y_history, u_history, tick)

    legacy_step8._window = capture_u_history
    try:
        outcome = legacy_step8._simulate(
            objects, indices, gains, "cnn", profile,
            model=model, input_scales=input_scales,
            target_mean=target_mean, target_scale=target_scale,
            policy=policy, record_indices=record_indices,
            derivative_alpha=derivative_alpha, gain_scale=gain_scale,
        )
    finally:
        legacy_step8._window = original_window

    commands_by_object = {}
    history_cursor = 0
    for kind in legacy_step8.KINDS:
        local_rows = np.flatnonzero(objects["kind"][indices] == kind)
        if not local_rows.size:
            continue
        u_history = captured_u_histories[history_cursor]
        history_cursor += 1
        for batch_row, local_row in enumerate(local_rows):
            object_index = int(indices[local_row])
            if object_index in record_indices:
                commands_by_object[object_index] = u_history[batch_row].copy()
    if history_cursor != len(captured_u_histories):
        raise RuntimeError("could not map captured command histories to object kinds")
    return outcome, commands_by_object


def _first_divergent_tick(left: np.ndarray, right: np.ndarray) -> int | None:
    different = np.flatnonzero(np.abs(left.astype(float) - right.astype(float))
                               > TRACE_TOLERANCE)
    return int(different[0]) if different.size else None


def _stability_summary(objects, outcomes) -> dict:
    flags = np.column_stack([outcomes[profile]["settled"]
                             for profile in SCENARIOS])
    by_kind = {}
    for kind_index, kind in enumerate(legacy_step8.KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        selected = flags[rows]
        by_kind[kind] = {
            "objects": int(len(rows)),
            "stabilized_fraction": float(selected.mean()),
            "stabilized_ci95": _cluster_mean_ci(
                selected, seed=20_261_215 + kind_index + 1),
        }
    return {
        "objects": int(len(objects["kind"])),
        "episodes": int(flags.size),
        "stabilized_fraction": float(flags.mean()),
        "stabilized_ci95": _cluster_mean_ci(flags, seed=20_261_215),
        "by_kind": by_kind,
        "by_profile": {
            profile: {
                "stabilized_fraction": float(flags[:, index].mean()),
                "stabilized_ci95": _cluster_mean_ci(
                    flags[:, index:index + 1], seed=20_261_225 + index),
            }
            for index, profile in enumerate(SCENARIOS)
        },
        "bootstrap": {
            "method": "percentile cluster bootstrap by object",
            "repeats": 10_000,
            "seed": 20_261_215,
        },
    }


def run() -> dict:
    started = time.perf_counter()
    result_path = RESULTS_DIR / "part_1b_diagnostics.json"
    trace_path = RESULTS_DIR / "part_1b_runtime_trace.npz"
    if result_path.exists() or trace_path.exists():
        raise FileExistsError("Part 1b artifacts already exist; refusing to overwrite")

    torch.set_num_threads(2)
    val_path = IDEAL_DATA_DIR / "val.npz"
    objects = _load_train(val_path)
    indices = np.arange(len(objects["kind"]), dtype=np.int64)
    trace_indices = _choose_trace_indices(objects)
    trace_set = {int(index) for index in trace_indices}

    model, input_scales, target_mean, target_scale, architecture = \
        legacy_step8._load_selected_encoder(IDEAL_DATA_DIR)
    policy = _load_policy(IDEAL_DATA_DIR)
    selection = json.loads(
        (IDEAL_DATA_DIR / "step6b_selection.json").read_text(encoding="utf-8"))
    derivative_alpha = float(selection.get("derivative_alpha", 0.90))
    gain_scale = float(selection.get("gain_scale", 1.0))

    checkpoint_paths = {
        "runtime_step8_final": IDEAL_DATA_DIR / "adapt_encoder_noisy.npz",
        "step5c_baseline": IDEAL_DATA_DIR / "adapt_encoder.npz",
        "step8_report_fallback": IDEAL_DATA_DIR / "adapt_encoder_mixed.npz",
        "shared_pid_policy": IDEAL_DATA_DIR / "rung0_model.npz",
    }
    fingerprints = {label: _file_fingerprint(path)
                    for label, path in checkpoint_paths.items()}
    weights = _checkpoint_comparison({
        label: checkpoint_paths[label]
        for label in ("runtime_step8_final", "step5c_baseline",
                      "step8_report_fallback")
    })

    regulator = LegacyCNNRegulator(
        model, input_scales, target_mean, target_scale, policy,
        gain_scale=gain_scale, derivative_alpha=derivative_alpha)

    original_outcomes = {}
    evaluator_outcomes = {}
    trace_arrays = {
        "object_indices": trace_indices,
        "object_kinds": objects["kind"][trace_indices],
        "profiles": np.asarray(SCENARIOS),
    }
    trace_rows = {int(index): row for row, index in enumerate(trace_indices)}
    divergence = {int(index): {} for index in trace_indices}

    for profile_index, profile in enumerate(SCENARIOS):
        original, original_commands = _run_original(
            objects, indices, None, model, input_scales, target_mean,
            target_scale, policy, profile, trace_set,
            derivative_alpha, gain_scale,
        )
        evaluator = evaluate_profile(
            regulator, objects, profile, noise_std=0.0,
            seed=20_261_215 + profile_index, record_indices=trace_indices,
        )
        original_outcomes[profile] = {
            "settled": original["settled"], "iae": original["iae"]}
        evaluator_outcomes[profile] = {
            "settled": evaluator["settled"], "iae": evaluator["iae"]}

        original_y_rows = []
        original_u_rows = []
        evaluator_y_rows = []
        evaluator_u_rows = []
        for index in trace_indices:
            object_index = int(index)
            row = trace_rows[object_index]
            y_original = original["traces"][object_index]
            u_original = original_commands[object_index]
            evaluator_trace = evaluator["traces"][object_index]
            y_evaluator = evaluator_trace["y"]
            u_evaluator = evaluator_trace["u"]
            original_y_rows.append(y_original)
            original_u_rows.append(u_original)
            evaluator_y_rows.append(y_evaluator)
            evaluator_u_rows.append(u_evaluator)

            y_difference = np.abs(y_original.astype(float) - y_evaluator.astype(float))
            u_difference = np.abs(u_original.astype(float) - u_evaluator.astype(float))
            divergence[object_index][profile] = {
                "first_y_divergence_tick": _first_divergent_tick(
                    y_original, y_evaluator),
                "first_u_divergence_tick": _first_divergent_tick(
                    u_original, u_evaluator),
                "max_abs_y_difference": float(y_difference.max()),
                "max_abs_u_difference": float(u_difference.max()),
            }
        prefix = f"{profile_index}_"
        trace_arrays[prefix + "original_y"] = np.asarray(original_y_rows)
        trace_arrays[prefix + "original_u"] = np.asarray(original_u_rows)
        trace_arrays[prefix + "evalkit_y"] = np.asarray(evaluator_y_rows)
        trace_arrays[prefix + "evalkit_u"] = np.asarray(evaluator_u_rows)

    original_summary = _stability_summary(objects, original_outcomes)
    evaluator_summary = _stability_summary(objects, evaluator_outcomes)
    mask_mismatch_count = int(sum(
        np.count_nonzero(original_outcomes[profile]["settled"]
                         != evaluator_outcomes[profile]["settled"])
        for profile in SCENARIOS))
    results = {
        "task": "Part 1b: direct step8_final._simulate versus ideal_v2.evalkit",
        "split": "ideal/data/val.npz",
        "val_fingerprint": _file_fingerprint(val_path),
        "objects": int(len(indices)),
        "profiles": list(SCENARIOS),
        "runtime_checkpoint_selection": {
            "loader": "ideal/step8_final.py::_load_selected_encoder",
            "selected_architecture": architecture,
            "selected_model": selection.get("selected_model"),
            "derivative_alpha": derivative_alpha,
            "gain_scale": gain_scale,
        },
        "weight_files": fingerprints,
        "checkpoint_weight_comparison_to_step5c_baseline": weights,
        "original_step8_final": original_summary,
        "ideal_v2_evalkit": evaluator_summary,
        "settled_flag_mismatch_episodes": mask_mismatch_count,
        "settled_flag_total_episodes": int(len(indices) * len(SCENARIOS)),
        "trace_comparison": {
            "selected_objects": [
                {"index": int(index), "kind": str(objects["kind"][index])}
                for index in trace_indices
            ],
            "comparison_tolerance": TRACE_TOLERANCE,
            "controller_u_definition": (
                "Exact u_history array captured by wrapping step8_final._window; "
                "compared with evalkit command history."),
            "first_divergence_by_object_and_profile": divergence,
            "all_y_equal_within_tolerance": all(
                row[profile]["first_y_divergence_tick"] is None
                for row in divergence.values() for profile in SCENARIOS),
            "all_u_equal_within_tolerance": all(
                row[profile]["first_u_divergence_tick"] is None
                for row in divergence.values() for profile in SCENARIOS),
            "trace_archive": str(trace_path.relative_to(ROOT.parent)),
        },
        "metric_definition_caveat": {
            "original_step8_final": (
                "settling uses tail error only; IAE sums all ticks 0..STEPS-1."),
            "ideal_v2_evalkit": (
                "settling also requires peak |y|<20; IAE starts at activation tick 300."),
            "consequence": (
                "stabilization flags can differ for peak violations, and IAE values "
                "are not directly comparable between these two implementations."),
        },
        "v2_test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    np.savez_compressed(trace_path, **trace_arrays)
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({
        "step8_final_fraction": original_summary["stabilized_fraction"],
        "evalkit_fraction": evaluator_summary["stabilized_fraction"],
        "settled_flag_mismatch_episodes": mask_mismatch_count,
        "all_10x3_y_equal": results["trace_comparison"][
            "all_y_equal_within_tolerance"],
        "all_10x3_u_equal": results["trace_comparison"][
            "all_u_equal_within_tolerance"],
        "results": str(result_path),
    }, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    run()