"""Recalculate final test-3 reporting metrics without training or tuning."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from plants import PlantBatch
from step2_family import DT, KINDS
from step3_data import STEPS, _load_train
from step5_adapt import (ADAPT_STRIDE, MAX_U, PROBE_U, _infer_encoder,
                         _load_encoder, _load_policy, _pid_from_estimate,
                         _window, _kwargs_for_kind)
from step8_final import (IDENTIFICATION_TICKS, PROBE_TICKS, SCENARIOS,
                         SETTLING_BAND, TAIL_TICKS, _reference_signals)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _plant(objects, rows, kind):
    values = {name: array[rows] for name, array in objects.items()
              if name not in ("kind", "teacher_pid")}
    return PlantBatch(**_kwargs_for_kind(kind, values))


def _common_warmup(objects, rows, kind, scenario):
    """Create the exact shared open-loop state immediately before activation."""
    count = len(rows)
    plant = _plant(objects, rows, kind)
    y_history = np.zeros((count, STEPS), dtype=np.float32)
    u_history = np.zeros_like(y_history)
    previous_error = np.zeros(count, dtype=float)
    derivative = np.zeros(count, dtype=float)

    for tick in range(IDENTIFICATION_TICKS):
        y = plant.output()
        y_history[:, tick] = y
        reference, disturbance = _reference_signals(scenario, tick)
        error = reference - y
        derivative = 0.90 * derivative + 0.10 * (error - previous_error) / DT
        previous_error = error.copy()
        command = np.full(count, PROBE_U if tick < PROBE_TICKS else 0.0)
        u_history[:, tick] = command
        plant.step(command + disturbance)

    return {
        "state": plant.state.copy(),
        "u_history_state": plant._u_history.copy(),
        "write_index": plant._write_index,
        "y_history": y_history,
        "u_history": u_history,
        "previous_error": previous_error,
        "derivative": derivative,
        "peak": np.max(np.abs(y_history[:, :IDENTIFICATION_TICKS]), axis=1),
    }


def _run_from_warmup(objects, rows, kind, scenario, warmup, controller,
                     gains, model, input_scales, target_mean, target_scale,
                     policy, derivative_alpha, gain_scale):
    count = len(rows)
    plant = _plant(objects, rows, kind)
    plant.state = warmup["state"].copy()
    plant._u_history = warmup["u_history_state"].copy()
    plant._write_index = warmup["write_index"]
    if not (np.array_equal(plant.state, warmup["state"])
            and np.array_equal(plant._u_history, warmup["u_history_state"])):
        raise RuntimeError("could not restore the common pre-activation plant state")

    y_history = warmup["y_history"].copy()
    u_history = warmup["u_history"].copy()
    errors = np.zeros((count, STEPS), dtype=np.float32)
    integral = np.zeros(count, dtype=float)
    previous_error = warmup["previous_error"].copy()
    derivative = warmup["derivative"].copy()
    peak = warmup["peak"].copy()
    initialized = np.zeros(count, dtype=bool)
    if controller == "cnn":
        pid_gains = np.zeros((count, 3), dtype=float)
    else:
        pid_gains = np.asarray(gains, dtype=float)[rows].copy()

    for tick in range(IDENTIFICATION_TICKS, STEPS):
        y = plant.output()
        y_history[:, tick] = y
        peak = np.maximum(peak, np.abs(y))
        reference, disturbance = _reference_signals(scenario, tick)
        error = reference - y
        derivative = (derivative_alpha * derivative
                      + (1.0 - derivative_alpha) * (error - previous_error) / DT)
        previous_error = error.copy()

        if controller == "cnn" and tick % ADAPT_STRIDE == 0:
            window = _window(y_history, u_history, tick)
            estimate = _infer_encoder(model, window, input_scales,
                                      target_mean, target_scale)
            fresh = ~initialized
            pid_gains[fresh] = _pid_from_estimate(estimate[fresh], policy) * gain_scale
            initialized[fresh] = True

        integral += np.clip(error, -1.0e4, 1.0e4) * DT
        command = (pid_gains[:, 0] * error + pid_gains[:, 1] * integral
                   + pid_gains[:, 2] * derivative)
        command = np.clip(command, -MAX_U, MAX_U)
        u_history[:, tick] = command
        next_y = plant.step(command + disturbance)
        errors[:, tick] = reference - next_y
        peak = np.maximum(peak, np.abs(next_y))

    tail_max_error = np.max(np.abs(errors[:, -TAIL_TICKS:]), axis=1)
    settled = (tail_max_error < SETTLING_BAND) & (peak < 20.0)
    iae_since_activation = (
        np.sum(np.abs(errors[:, IDENTIFICATION_TICKS:]), axis=1, dtype=np.float64) * DT)
    return {"settled": settled, "iae": iae_since_activation}


def _common_state_iae(objects, gains, model, scales, target_mean,
                      target_scale, policy, alpha, gain_scale):
    rows_by_scenario = {}
    for scenario in SCENARIOS:
        controller_results = {"cnn": {}, "retuned_pid": {}}
        for kind in KINDS:
            rows = np.flatnonzero(objects["kind"] == kind)
            warmup = _common_warmup(objects, rows, kind, scenario)
            for controller in ("cnn", "retuned_pid"):
                controller_results[controller][kind] = _run_from_warmup(
                    objects, rows, kind, scenario, warmup, controller, gains,
                    model, scales, target_mean, target_scale, policy, alpha,
                    gain_scale)

        by_kind = {}
        all_cnn_iae, all_pid_iae = [], []
        common_count = 0
        for kind in KINDS:
            cnn = controller_results["cnn"][kind]
            pid = controller_results["retuned_pid"][kind]
            common = cnn["settled"] & pid["settled"]
            cnn_values, pid_values = cnn["iae"][common], pid["iae"][common]
            common_count += int(common.sum())
            all_cnn_iae.extend(cnn_values.tolist())
            all_pid_iae.extend(pid_values.tolist())
            cnn_median = float(np.median(cnn_values)) if common.any() else None
            pid_median = float(np.median(pid_values)) if common.any() else None
            by_kind[kind] = {
                "common_stabilized_objects": int(common.sum()),
                "cnn_median_iae": cnn_median,
                "retuned_pid_median_iae": pid_median,
                "cnn_to_pid_ratio": (cnn_median / pid_median
                                     if cnn_median is not None and pid_median else None),
            }
        cnn_all = float(np.median(all_cnn_iae)) if all_cnn_iae else None
        pid_all = float(np.median(all_pid_iae)) if all_pid_iae else None
        rows_by_scenario[scenario] = {
            "common_stabilized_objects": common_count,
            "by_kind": by_kind,
            "all_types": {
                "cnn_median_iae": cnn_all,
                "retuned_pid_median_iae": pid_all,
                "cnn_to_pid_ratio": (cnn_all / pid_all
                                     if cnn_all is not None and pid_all else None),
            },
        }

    return {
        "activation_tick": IDENTIFICATION_TICKS,
        "activation_time_seconds": IDENTIFICATION_TICKS * DT,
        "time_line": "Network and retuned PID activate at tick 300 (6.0 s).",
        "iae_definition": "sum(abs(r-y))*dt from tick 300 inclusive to tick 2999; 54 s.",
        "common_state": (
            "Both controllers receive the same open-loop prehistory: the same initial "
            "plant state, a 0.08 probe for ticks 0-5, then zero input through tick 299. "
            "Each controller is restored from the identical plant and delay-buffer state."),
        "common_stabilized_definition": (
            "Both controllers have max absolute tracking error <0.05 over the final "
            "10% of the run and peak absolute output <20."),
        "selection": "per scenario, objects stabilized by both controllers in this run",
        "by_scenario": rows_by_scenario,
    }


def _stabilization_table(final_result):
    result = {}
    for controller in ("fixed_pid", "retuned_pid", "cnn"):
        totals = {kind: {"count": 0, "total": 0} for kind in KINDS}
        overall_count = 0
        overall_total = 0
        for scenario in SCENARIOS:
            outcome = final_result["profiles"][controller][scenario]
            overall_count += int(outcome["stabilized_count"])
            overall_total += int(outcome["objects"])
            for kind in KINDS:
                row = outcome["stabilized_by_kind"][kind]
                totals[kind]["count"] += int(row["count"])
                totals[kind]["total"] += int(row["total"])
        result[controller] = {
            "stabilized_count": overall_count,
            "episodes": overall_total,
            "stabilized_fraction": overall_count / overall_total,
            "by_kind": {
                kind: {**values,
                       "fraction": values["count"] / values["total"]
                       if values["total"] else None}
                for kind, values in totals.items()},
        }
    return result


def _version_table(version1, version2, test2_diagnostic, final_result):
    rows = {}
    for label, result in (("test", version1), ("test-2", version2),
                          ("test-3", final_result)):
        summary = result["overall_across_three_profiles"]
        rows[label] = {
            "purpose": ("historical final run" if label == "test" else
                       "historical noisy-checkpoint run; diagnostic only" if label == "test-2"
                       else "final new split"),
            "fixed_pid_fraction": summary["fixed_pid"]["stabilized_fraction"],
            "retuned_pid_fraction": summary["retuned_pid"]["stabilized_fraction"],
            "cnn_fraction": summary["cnn"]["stabilized_fraction"],
        }
    rows["test-2"]["baseline_checkpoint_diagnostic_fraction"] = (
        test2_diagnostic["overall_stabilized_fraction"])
    rows["test-2"]["baseline_checkpoint_diagnostic_is_not_selection"] = True
    return rows


def _limitations_table(step6c, test2_result, test2_diagnostic, test1_result,
                       test3_result):
    val_factors = step6c["factorial_results"]["val"]
    noise = {
        name: {
            "retuned_pid_fraction": val_factors[name]["retuned_pid"][
                "stabilized_fraction"],
            "cnn_fraction": val_factors[name]["mixed_noise_cnn"][
                "stabilized_fraction"],
        }
        for name in ("noise_0.5pct", "noise_1pct", "noise_2pct")
    }
    sweep = step6c["actuator_saturation_limit_sweep_val"]["limits"]
    saturation = {
        str(limit): {
            "pid_fraction": sweep[str(float(limit))]["pid"]["stabilized_fraction"],
            "cnn_fraction": sweep[str(float(limit))]["cnn"]["stabilized_fraction"],
        }
        for limit in (1, 5)
    }
    slew = val_factors["slew_only"]
    switching = test2_result["switching_limitation_reference"][
        "by_source_target_kind"]
    return {
        "validation_noise": noise,
        "validation_actuator_saturation_only": saturation,
        "validation_slew_only": {
            "limit_per_tick": 0.1,
            "pid_fraction": slew["retuned_pid"]["stabilized_fraction"],
            "cnn_fraction": slew["mixed_noise_cnn"]["stabilized_fraction"],
        },
        "in_run_switching": {
            "validation_holdout_oracle_fraction": 1.0,
            "validation_holdout_cnn_fraction": 0.256,
            "pairs": switching,
        },
        "cold_start_peaks_abs_y": {
            "test": test1_result["cold_start_cnn_peak_before_300_ticks"],
            "test-2_selected_checkpoint": test2_result[
                "cold_start_cnn_peak_before_300_ticks"],
            "test-2_baseline_diagnostic": test2_diagnostic[
                "cold_start_before_tick_300"],
            "test-3": test3_result["cold_start"],
        },
    }


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir, results_dir = ideal_dir / "data", ideal_dir / "results"
    test3_path = data_dir / "test-3.npz"
    if not test3_path.exists():
        raise FileNotFoundError(
            "test-3.npz is missing; this reporting script never creates or tunes test data")
    objects = _load_train(test3_path)
    if "teacher_pid" not in objects or objects["teacher_pid"].shape != (
            len(objects["kind"]), 3):
        raise ValueError("test-3 is missing the already-saved per-object PID reference")

    final_path = results_dir / "final.json"
    final_result = _read_json(final_path)
    if final_result.get("split") != "test-3":
        raise ValueError("final.json must already contain the completed test-3 result")
    selection = _read_json(data_dir / "step6c_selection.json")
    if selection.get("model") != "baseline_fallback":
        raise ValueError("report is pinned to the validation-selected baseline fallback")
    checkpoint = data_dir / Path(selection["checkpoint"]).name
    model, scales, target_mean, target_scale = _load_encoder(checkpoint)
    policy = _load_policy(data_dir)

    iae_report = _common_state_iae(
        objects, objects["teacher_pid"], model, scales, target_mean,
        target_scale, policy, float(selection["derivative_alpha"]),
        float(selection["gain_scale"]))
    stabilization_table = _stabilization_table(final_result)

    version1 = _read_json(results_dir / "final_v1.json")
    test2_result = _read_json(results_dir / "final_test2.json")
    step6c = _read_json(results_dir / "step6c_mixed_noise.json")
    test2_diagnostic = step6c["test2_baseline_diagnostic"]
    version_table = _version_table(version1, test2_result,
                                   test2_diagnostic, final_result)
    limitations = _limitations_table(
        step6c, test2_result, test2_diagnostic, version1, final_result)

    final_result["common_state_iae_since_activation"] = iae_report
    final_result["test3_stabilization_by_controller_and_kind"] = stabilization_table
    final_result["final_version_table"] = version_table
    final_result["limitations_table"] = limitations
    final_result["reporting_note"] = (
        "Reporting-only rerun: no model training, no optimizer, no PID search, and no "
        "test split used for parameter selection. Test-3 PID references were loaded "
        "from the existing file.")
    final_result["report_elapsed_seconds"] = time.perf_counter() - started

    report_path = results_dir / "step8_report.json"
    report = {
        "split": "test-3",
        "test3_iae_since_activation": iae_report,
        "test3_stabilization_by_controller_and_kind": stabilization_table,
        "final_version_table": version_table,
        "limitations_table": limitations,
        "training_or_test_selection_performed": False,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    final_path.write_text(json.dumps(final_result, ensure_ascii=False, indent=2),
                          encoding="utf-8")

    print("Final report — test-3, IAE measured from common activation state")
    print(f"Network activation: tick {IDENTIFICATION_TICKS}, "
          f"t={IDENTIFICATION_TICKS * DT:.2f} s")
    print("\nIAE (median on objects stabilized by both; dt=0.02 s, post-activation 54 s)")
    print(f"{'Профиль':<20} {'Тип':<15} {'Общих':>7} {'CNN':>12} "
          f"{'PID':>12} {'CNN/PID':>9}")
    for scenario, scenario_row in iae_report["by_scenario"].items():
        for kind in KINDS:
            row = scenario_row["by_kind"][kind]
            cnn_value = row["cnn_median_iae"]
            pid_value = row["retuned_pid_median_iae"]
            print(f"{scenario:<20} {kind:<15} {row['common_stabilized_objects']:>7} "
                  f"{cnn_value if cnn_value is not None else float('nan'):>12.5g} "
                  f"{pid_value if pid_value is not None else float('nan'):>12.5g} "
                  f"{row['cnn_to_pid_ratio'] if row['cnn_to_pid_ratio'] is not None else float('nan'):>9.3f}")
        row = scenario_row["all_types"]
        print(f"{'':<20} {'all types':<15} "
              f"{scenario_row['common_stabilized_objects']:>7} "
              f"{row['cnn_median_iae'] if row['cnn_median_iae'] is not None else float('nan'):>12.5g} "
              f"{row['retuned_pid_median_iae'] if row['retuned_pid_median_iae'] is not None else float('nan'):>12.5g} "
              f"{row['cnn_to_pid_ratio'] if row['cnn_to_pid_ratio'] is not None else float('nan'):>9.3f}")

    print("\nTest-3 stabilization, 1,500 episodes pooled across three profiles")
    print(f"{'Controller':<16} {'Overall':>12} "
          f"{'Unstable':>12} {'Oscillatory':>12} {'Sign ±':>12}")
    for controller, label in (("fixed_pid", "fixed PID"),
                              ("retuned_pid", "retuned PID"), ("cnn", "CNN")):
        row = stabilization_table[controller]
        values = [row["by_kind"][kind]["fraction"] for kind in KINDS]
        print(f"{label:<16} {row['stabilized_fraction']:>11.1%} "
              f"{values[0]:>11.1%} {values[1]:>11.1%} {values[2]:>11.1%}")
    print(f"\nSaved: {report_path.relative_to(ideal_dir.parent)} and "
          f"{final_path.relative_to(ideal_dir.parent)}")


if __name__ == "__main__":
    main()