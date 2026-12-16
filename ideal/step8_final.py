"""Финальный тест фиксированного ПИД, перенастроенного ПИД и одной CNN."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from plants import PlantBatch
from step2_family import (DT, KINDS, SEED, _indices, find_common_pid,
                          sample_family)
from step3_data import STEPS, _load_train
from step5_adapt import (ADAPT_STRIDE, MAX_U, PROBE_U, _infer_encoder,
                         _load_encoder, _load_policy, _pid_from_estimate,
                         _window, _kwargs_for_kind)
from step5b_switch import (INTEGRATOR_DECAY, SWITCH_HORIZON_MULTIPLIER,
                           _load_action_head, _make_pairs, _run_pairs,
                           _tune_val_cma)
from step5c_multiscale import TriWindowEncoder


IDENTIFICATION_TICKS = 300
PROBE_TICKS = 6
TAIL_TICKS = int(0.10 * STEPS)
DISTURBANCE_TICK = int(0.40 * STEPS)
TREND_END_TICK = int(0.40 * STEPS)
SETTLING_BAND = 0.05
DEVICE = torch.device("cpu")
TEST2_SEED = SEED + 20_261_214


def _load_selected_encoder(data_dir):
    noise_selection_path = data_dir / "step6b_selection.json"
    if noise_selection_path.exists():
        noise_selection = json.loads(noise_selection_path.read_text(encoding="utf-8"))
        if noise_selection.get("selected_model") == "noise_augmented":
            model, scales, target_mean, target_scale = _load_encoder(
                data_dir / "adapt_encoder_noisy.npz")
            return (model, scales, target_mean, target_scale,
                    "noise_augmented")
    selection_path = data_dir / "step5c_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["selected_model"] == "tri_window":
        candidate_path = data_dir / "step5c_multiscale_candidate.npz"
        with np.load(candidate_path, allow_pickle=False) as archive:
            target_mean = archive["target_mean"].copy()
            model = TriWindowEncoder(len(target_mean)).to(DEVICE)
            state = {key[len("weight_"):]: torch.from_numpy(archive[key].copy())
                     for key in archive.files if key.startswith("weight_")}
            model.load_state_dict(state)
            model.eval()
            return (model, archive["input_scales"].copy(), target_mean,
                    archive["target_scale"].copy(), selection["selected_model"])
    model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    return model, scales, target_mean, target_scale, selection["selected_model"]


def _reference_signals(scenario, tick):
    if scenario == "linear_trend":
        return min(tick / TREND_END_TICK, 1.0), 0.0
    disturbance = (0.15 if scenario == "input_disturbance"
                   and tick >= DISTURBANCE_TICK else 0.0)
    return 1.0, disturbance


def _simulate(objects, indices, gains, controller, scenario, *, model=None,
              input_scales=None, target_mean=None, target_scale=None,
              policy=None, record_indices=(), derivative_alpha=0.90,
              gain_scale=1.0, identification_tick=IDENTIFICATION_TICKS):
    count = len(indices)
    settled = np.zeros(count, dtype=bool)
    iae = np.full(count, np.inf, dtype=float)
    overshoot = np.zeros(count, dtype=float)
    cold_peaks = np.zeros(count, dtype=float)
    startup_peaks = np.zeros(count, dtype=float)
    traces = {}
    global_to_local = {int(index): row for row, index in enumerate(indices)}
    record_rows = {global_to_local[int(index)] for index in record_indices
                   if int(index) in global_to_local}

    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        values = {name: array[selected] for name, array in objects.items()
                  if name not in ("kind", "teacher_pid")}
        plant = PlantBatch(**_kwargs_for_kind(kind, values))
        y_history = np.zeros((len(local), STEPS), dtype=np.float32)
        u_history = np.zeros_like(y_history)
        errors = np.zeros((len(local), STEPS), dtype=np.float32)
        integral = np.zeros(len(local), dtype=float)
        previous_error = np.zeros(len(local), dtype=float)
        derivative = np.zeros(len(local), dtype=float)
        if controller == "cnn":
            pid_gains = np.zeros((len(local), 3), dtype=float)
        else:
            pid_gains = (np.broadcast_to(gains, (len(local), 3)).copy()
                         if np.asarray(gains).ndim == 1
                         else np.asarray(gains)[selected].copy())
        initialized = np.zeros(len(local), dtype=bool)
        local_cold_peak = np.zeros(len(local), dtype=float)
        local_startup_peak = np.zeros(len(local), dtype=float)
        local_overshoot = np.zeros(len(local), dtype=float)

        for tick in range(STEPS):
            y = plant.output()
            y_history[:, tick] = y
            reference, disturbance = _reference_signals(scenario, tick)
            error = reference - y
            derivative = (derivative_alpha * derivative
                          + (1.0 - derivative_alpha) * (error - previous_error) / DT)
            previous_error = error.copy()
            active = tick >= identification_tick
            integrate = active if controller == "cnn" else True
            integral += np.where(integrate, np.clip(error, -1.0e4, 1.0e4) * DT, 0.0)

            if controller == "cnn":
                if active and tick % ADAPT_STRIDE == 0:
                    window = _window(y_history, u_history, tick)
                    estimate = _infer_encoder(model, window, input_scales,
                                              target_mean, target_scale)
                    fresh = ~initialized
                    if fresh.any():
                        pid_gains[fresh] = (
                            _pid_from_estimate(estimate[fresh], policy) * gain_scale)
                        initialized[fresh] = True
                local_cold_peak = np.where(
                    active, local_cold_peak,
                    np.maximum(local_cold_peak, np.abs(y)))

            command = (pid_gains[:, 0] * error + pid_gains[:, 1] * integral
                       + pid_gains[:, 2] * derivative)
            command = np.clip(command, -MAX_U, MAX_U)
            if controller == "cnn":
                command = np.where(active, command, 0.0)
                if tick < PROBE_TICKS:
                    command = np.full(len(local), PROBE_U)

            u_history[:, tick] = command
            next_y = plant.step(command + disturbance)
            errors[:, tick] = reference - next_y
            local_overshoot = np.maximum(local_overshoot, next_y - 1.0)
            if tick < IDENTIFICATION_TICKS:
                local_startup_peak = np.maximum(local_startup_peak, np.abs(next_y))

        tail_error = np.max(np.abs(errors[:, -TAIL_TICKS:]), axis=1)
        settled[local] = tail_error < SETTLING_BAND
        iae[local] = np.sum(np.abs(errors), axis=1, dtype=np.float64) * DT
        overshoot[local] = np.maximum(local_overshoot, 0.0) * 100.0
        cold_peaks[local] = local_cold_peak
        startup_peaks[local] = local_startup_peak
        for row, global_row in enumerate(local):
            if int(global_row) in record_rows:
                traces[int(indices[global_row])] = y_history[row].copy()

    return {"settled": settled, "iae": iae, "overshoot_percent": overshoot,
            "cold_peak": cold_peaks, "startup_peak_300": startup_peaks,
            "traces": traces}


def _aggregate(objects, indices, outcome):
    settled = outcome["settled"]
    iae = outcome["iae"]
    overshoot = outcome["overshoot_percent"]
    return {
        "objects": int(len(indices)),
        "stabilized_count": int(settled.sum()),
        "stabilized_fraction": float(settled.mean()),
        "median_iae_stabilized": (float(np.median(iae[settled]))
                                  if settled.any() else None),
        "median_overshoot_percent": (float(np.median(overshoot[settled]))
                                     if settled.any() else None),
        "stabilized_by_kind": {
            kind: {"count": int(np.sum((objects["kind"][indices] == kind) & settled)),
                   "total": int(np.sum(objects["kind"][indices] == kind)),
                   "fraction": (float(np.sum((objects["kind"][indices] == kind)
                                             & settled)
                                      / max(1, np.sum(objects["kind"][indices] == kind))))}
            for kind in KINDS},
    }


def _switch_horizon(switch_ticks):
    ends = switch_ticks + SWITCH_HORIZON_MULTIPLIER * (STEPS - switch_ticks)
    return ends.astype(np.int32), int(ends.max())


def _ensure_test2(data_dir):
    path = data_dir / "test-2.npz"
    if path.exists():
        split = _load_train(path)
        if "teacher_pid" in split:
            return split
    else:
        split = sample_family(np.random.default_rng(TEST2_SEED), 500)
    indices = np.arange(len(split["kind"]))
    gains, settled, iae = _tune_val_cma(split, indices, seed=TEST2_SEED + 1)
    split["teacher_pid"] = gains.astype(np.float32)
    split["teacher_pid_cma_stable"] = settled
    split["teacher_pid_cma_iae"] = iae.astype(np.float32)
    np.savez_compressed(path, **split)
    return split


def _cold_start_object_report(objects, peaks):
    index = int(np.argmax(peaks))
    kind = str(objects["kind"][index])
    record = {"index": index, "kind": kind, "peak_abs_y": float(peaks[index]),
              "delay_ticks": int(objects["delay"][index])}
    for name in ("K", "T", "omega_n", "zeta"):
        value = float(objects[name][index])
        record[name] = value if np.isfinite(value) else None
    return record


def _save_dashboard(path, all_results, all_traces, objects, examples,
                    switch_plot, switch_tick):
    colors = {"fixed_pid": "#d95f02", "retuned_pid": "#1b9e77", "cnn": "#7570b3"}
    names = {"fixed_pid": "Fixed PID", "retuned_pid": "Retuned PID", "cnn": "CNN"}
    fig = plt.figure(figsize=(15, 15), constrained_layout=True)
    grid = fig.add_gridspec(4, 2, height_ratios=(0.8, 1.0, 1.0, 1.2))
    axis = fig.add_subplot(grid[0, :])
    kind_labels = {"unstable": "Unstable", "oscillatory": "Oscillatory", "sign": "Sign ±"}
    x = np.arange(len(KINDS))
    width = 0.23
    for number, controller in enumerate(("fixed_pid", "retuned_pid", "cnn")):
        values = [np.mean([all_results[controller][scenario]["stabilized_by_kind"][kind]["fraction"]
                           for scenario in SCENARIOS]) for kind in KINDS]
        axis.bar(x + (number - 1) * width, values, width,
                 label=names[controller], color=colors[controller])
    axis.set_xticks(x, [kind_labels[kind] for kind in KINDS])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Stabilization fraction")
    axis.set_title("Test-2: mean stabilization by plant type (three input profiles)")
    axis.legend(ncol=3, loc="upper right")
    axis.grid(axis="y", alpha=0.25)

    for number, index in enumerate(examples):
        row, col = 1 + number // 2, number % 2
        axis = fig.add_subplot(grid[row, col])
        for controller in ("fixed_pid", "retuned_pid", "cnn"):
            axis.plot(TIME_SECONDS, all_traces[controller][index],
                      color=colors[controller], linewidth=1.1,
                      label=names[controller])
        axis.axhline(1.0, color="black", linewidth=0.8)
        axis.axhspan(0.95, 1.05, color="grey", alpha=0.12)
        kind = str(objects["kind"][index])
        axis.set_title(f"Step response — test-2 object {index}, {kind}")
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("y")
        axis.grid(alpha=0.2)
        if number == 0:
            axis.legend(fontsize=8)

    axis = fig.add_subplot(grid[3, :])
    for label, y in switch_plot.items():
        axis.plot(np.arange(len(y)) * DT, y, linewidth=1.2, label=label)
    axis.axvline(switch_tick * DT, color="black", linestyle="--",
                 linewidth=0.9, label="Product switch")
    axis.axhline(1.0, color="black", linewidth=0.7)
    axis.axhspan(0.95, 1.05, color="grey", alpha=0.12)
    axis.set_title("Example of an in-run product change (test-2 pair)")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel("y")
    axis.grid(alpha=0.2)
    axis.legend(ncol=4, fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)


SCENARIOS = ("setpoint_step", "input_disturbance", "linear_trend")
TIME_SECONDS = np.arange(STEPS) * DT
TIME_SECONDS_EXTENDED = np.arange(2 * STEPS) * DT


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir = ideal_dir / "data"
    results_dir = ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)
    train = _load_train(data_dir / "train.npz")
    test2 = _ensure_test2(data_dir)
    indices = np.arange(len(test2["kind"]))
    if test2["teacher_pid"].shape != (len(indices), 3):
        raise ValueError("test-2 must include per-object CMA-ES PID coefficients")
    noise_selection_path = data_dir / "step6b_selection.json"
    derivative_alpha = 0.90
    gain_scale = 1.0
    if noise_selection_path.exists():
        noise_selection = json.loads(noise_selection_path.read_text(encoding="utf-8"))
        derivative_alpha = float(noise_selection["derivative_alpha"])
        gain_scale = float(noise_selection.get("gain_scale", 1.0))

    design_indices = np.concatenate([_indices(train, kind)[:24] for kind in KINDS])
    design = {key: value[design_indices] for key, value in train.items()}
    fixed_pid, search_info = find_common_pid(design)
    retuned_pid = test2["teacher_pid"].astype(float)
    model, input_scales, target_mean, target_scale, selected_architecture = \
        _load_selected_encoder(data_dir)
    policy = _load_policy(data_dir)
    controllers = {
        "fixed_pid": fixed_pid,
        "retuned_pid": retuned_pid,
        "cnn": None,
    }
    examples = []
    for kind in KINDS:
        found = np.flatnonzero(test2["kind"] == kind)
        if found.size:
            examples.append(int(found[0]))
    if examples:
        extra_unstable = np.flatnonzero(test2["kind"] == KINDS[0])
        if extra_unstable.size > 1:
            examples.append(int(extra_unstable[1]))
    examples = examples[:4]

    all_results = {name: {} for name in controllers}
    all_outcomes = {name: {} for name in controllers}
    all_traces = {name: {} for name in controllers}
    for scenario in SCENARIOS:
        for name, gains in controllers.items():
            outcome = _simulate(
                test2, indices, gains, name, scenario,
                model=model if name == "cnn" else None,
                input_scales=input_scales if name == "cnn" else None,
                target_mean=target_mean if name == "cnn" else None,
                target_scale=target_scale if name == "cnn" else None,
                policy=policy if name == "cnn" else None,
                record_indices=examples if scenario == "setpoint_step" else (),
                derivative_alpha=derivative_alpha,
                gain_scale=gain_scale if name == "cnn" else 1.0)
            all_results[name][scenario] = _aggregate(test2, indices, outcome)
            all_outcomes[name][scenario] = outcome
            if scenario == "setpoint_step":
                all_traces[name] = outcome["traces"]
            if name == "cnn" and scenario == "setpoint_step":
                cnn_cold_peak = outcome["cold_peak"]

    # In-run switching remains a documented limitation; this new split is only
    # used for the single stage-8 evaluation, not for controller development.
    rng = np.random.default_rng(TEST2_SEED + 880)
    sources, targets = _make_pairs(test2, len(indices), rng)
    switch_ticks = rng.integers(int(0.38 * STEPS), int(0.62 * STEPS),
                                size=len(sources), dtype=np.int32)
    recovery_ends, switch_steps = _switch_horizon(switch_ticks)
    gains_by_index = retuned_pid
    action_model, action_scale = _load_action_head(data_dir / "step5b_action_head.npz")
    common_args = (test2, sources, targets, switch_ticks, gains_by_index, model,
                   input_scales, target_mean, target_scale, policy)
    oracle = _run_pairs(
        *common_args, integrator_decay=INTEGRATOR_DECAY, window_mode="long",
        action_model=action_model, action_scale=action_scale,
        oracle_known_parameters=True, steps=switch_steps,
        recovery_ends=recovery_ends)
    network = _run_pairs(
        *common_args, integrator_decay=INTEGRATOR_DECAY, window_mode="long",
        action_model=action_model, action_scale=action_scale,
        steps=switch_steps, recovery_ends=recovery_ends)
    oracle_returns = oracle["recovered"]
    network_returns = network["recovered"]
    speed_passes = (oracle_returns & network_returns
                    & (network["recovery"]
                       <= 2.0 * np.maximum(oracle["recovery"], DT)))
    return_ratio = float(network_returns.mean() / oracle_returns.mean()) \
        if oracle_returns.any() else None
    relative_speed_fraction = float(speed_passes.sum() / oracle_returns.sum()) \
        if oracle_returns.any() else None

    example_position = 0
    switch_plot = {}
    single_args = (test2, sources[example_position:example_position + 1],
                   targets[example_position:example_position + 1],
                   switch_ticks[example_position:example_position + 1],
                   gains_by_index, model, input_scales, target_mean,
                   target_scale, policy)
    cnn_example = _run_pairs(
        *single_args, integrator_decay=INTEGRATOR_DECAY, window_mode="long",
        action_model=action_model, action_scale=action_scale,
        return_traces=True, steps=switch_steps,
        recovery_ends=recovery_ends[example_position:example_position + 1])
    oracle_example = _run_pairs(
        *single_args, integrator_decay=INTEGRATOR_DECAY, window_mode="long",
        action_model=action_model, action_scale=action_scale,
        return_traces=True, oracle_known_parameters=True, steps=switch_steps,
        recovery_ends=recovery_ends[example_position:example_position + 1])
    switch_plot["CNN"] = cnn_example["y"][0]
    switch_plot["Oracle parameters"] = oracle_example["y"][0]
    switch_plot["setpoint"] = np.full(switch_steps, 1.0)

    overall = {}
    for name in controllers:
        rows = [all_results[name][scenario] for scenario in SCENARIOS]
        total_stabilized = sum(row["stabilized_count"] for row in rows)
        total = sum(row["objects"] for row in rows)
        stable = np.concatenate([all_outcomes[name][scenario]["settled"]
                                 for scenario in SCENARIOS])
        iae = np.concatenate([all_outcomes[name][scenario]["iae"]
                              for scenario in SCENARIOS])
        overshoot = np.concatenate([
            all_outcomes[name][scenario]["overshoot_percent"]
            for scenario in SCENARIOS])
        overall[name] = {
            "episodes": total,
            "stabilized_count": total_stabilized,
            "stabilized_fraction": total_stabilized / total,
            "median_iae_stabilized": (float(np.median(iae[stable]))
                                       if stable.any() else None),
            "median_overshoot_percent_stabilized": (
                float(np.median(overshoot[stable])) if stable.any() else None),
        }

    shared_iae = {}
    for scenario in SCENARIOS:
        cnn_outcome = all_outcomes["cnn"][scenario]
        pid_outcome = all_outcomes["retuned_pid"][scenario]
        common = cnn_outcome["settled"] & pid_outcome["settled"]
        cnn_iae = (float(np.median(cnn_outcome["iae"][common]))
                   if common.any() else None)
        pid_iae = (float(np.median(pid_outcome["iae"][common]))
                   if common.any() else None)
        shared_iae[scenario] = {
            "common_stabilized_objects": int(common.sum()),
            "cnn_median_iae": cnn_iae,
            "retuned_pid_median_iae": pid_iae,
            "cnn_to_pid_ratio": cnn_iae / pid_iae if cnn_iae and pid_iae else None,
        }

    cold_object = _cold_start_object_report(test2, cnn_cold_peak)
    legacy_final_path = results_dir / "final.json"
    legacy_cold = None
    if legacy_final_path.exists():
        try:
            previous = json.loads(legacy_final_path.read_text(encoding="utf-8"))
            if previous.get("split") == "test":
                legacy_cold = previous.get("cold_start_cnn_peak_before_300_ticks")
        except (json.JSONDecodeError, OSError):
            legacy_cold = None
    pair_source = json.loads(
        (results_dir / "step5b_preflight_extended.json").read_text(encoding="utf-8"))
    oracle_pairs = {(row["source"], row["target"]): row
                    for row in pair_source["oracle_by_type_pair"]}
    cnn_pairs = {(row["source"], row["target"]): row
                 for row in pair_source["network_by_type_pair"]}
    switch_pair_table = []
    for pair in ((source, target) for source in KINDS for target in KINDS):
        oracle_row, cnn_row = oracle_pairs[pair], cnn_pairs[pair]
        switch_pair_table.append({
            "source": pair[0], "target": pair[1],
            "episodes": int(oracle_row["count"]),
            "oracle_return_fraction": float(oracle_row["recovered_fraction"]),
            "cnn_return_fraction": float(cnn_row["recovered_fraction"]),
            "oracle_recovery_p50_seconds": oracle_row["return_p50_seconds"],
            "cnn_recovery_p50_seconds": cnn_row["return_p50_seconds"],
        })
    switch_holdout = json.loads(
        (results_dir / "step5c_multiscale.json").read_text(encoding="utf-8"))[
            "val_b_holdout"]

    # Keep the original one-time test report and plot intact as version 1.
    final_v1_path = results_dir / "final_v1.json"
    plot_v1_path = results_dir / "final_v1.png"
    if legacy_final_path.exists() and not final_v1_path.exists():
        shutil.copy2(legacy_final_path, final_v1_path)
    if (results_dir / "final.png").exists() and not plot_v1_path.exists():
        shutil.copy2(results_dir / "final.png", plot_v1_path)

    results = {
        "split": "test-2",
        "objects": int(len(indices)),
        "test2_seed": TEST2_SEED,
        "selected_cnn_architecture": selected_architecture,
        "fixed_pid_tuning_used_test2": False,
        "individual_pid_cmaes_uses_test2_object_parameters": True,
        "cnn_training_or_selection_used_test2": False,
        "cnn_derivative_filter_alpha": derivative_alpha,
        "cnn_pid_gain_scale": gain_scale,
        "fixed_pid_tuning_split": "train, balanced 24 objects per plant kind",
        "fixed_pid_gains": {"Kp": float(fixed_pid[0]), "Ki": float(fixed_pid[1]),
                            "Kd": float(fixed_pid[2])},
        "fixed_pid_search": search_info,
        "retuned_pid_source": "CMA-ES optimized per test-2 object; ideal retuned reference",
        "settling_definition": "absolute tracking error below 0.05 for final 10% of each run",
        "profiles": {name: {scenario: all_results[name][scenario]
                            for scenario in SCENARIOS}
                     for name in controllers},
        "overall_across_three_profiles": overall,
        "common_stabilized_iae_cnn_vs_retuned_pid": shared_iae,
        "cold_start_cnn_peak_before_300_ticks": {
            "p95": float(np.quantile(cnn_cold_peak, 0.95)),
            "maximum": float(np.max(cnn_cold_peak)),
            "maximum_object": cold_object,
            "cause": "6-tick open-loop probe followed by zero actuator until tick 300; unstable plant response grows before CNN control starts",
        },
        "version1_cold_start_record": {
            "reported_p95": (legacy_cold.get("p95") if legacy_cold else None),
            "reported_maximum": (legacy_cold.get("maximum") if legacy_cold else None),
            "object_identity_saved": False,
            "note": "The version-1 artifact has only aggregate p95/max. test.npz was deliberately not reopened, so the exact old object is unavailable.",
        },
        "in_run_product_change": {
            "test_pairs": int(len(sources)),
            "episode_steps_max": switch_steps,
            "post_switch_horizon_seconds_p50": float(
                np.median((recovery_ends - switch_ticks) * DT)),
            "oracle_actual_return_fraction": float(oracle_returns.mean()),
            "cnn_actual_return_fraction": float(network_returns.mean()),
            "cnn_to_oracle_return_fraction_ratio": return_ratio,
            "cnn_within_2x_oracle_given_oracle_returns": relative_speed_fraction,
            "oracle_return_count": int(oracle_returns.sum()),
            "cnn_within_2x_oracle_count": int(speed_passes.sum()),
            "example_pair": {"source_index": int(sources[example_position]),
                             "target_index": int(targets[example_position]),
                             "source_kind": str(test2["kind"][sources[example_position]]),
                             "target_kind": str(test2["kind"][targets[example_position]]),
                             "switch_tick": int(switch_ticks[example_position])},
        },
        "switching_limitation_reference": {
            "development_split": "val-b holdout; no test access",
            "extended_horizon": "twice the original post-switch duration",
            "oracle_return_fraction": float(switch_holdout["oracle_actual_return_fraction"]),
            "cnn_return_fraction": float(switch_holdout["network_actual_return_fraction"]),
            "source": "ideal/results/step5c_multiscale.json#val_b_holdout",
            "nine_pair_table_source": "ideal/results/step5b_preflight_extended.json",
            "by_source_target_kind": switch_pair_table,
            "status": "known limitation; no further controller development",
        },
        "artifacts": {"json": "ideal/results/final.json",
                      "plot": "ideal/results/final.png",
                      "version1_json": "ideal/results/final_v1.json",
                      "version1_plot": "ideal/results/final_v1.png"},
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "final.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    plot_path = results_dir / "final.png"
    _save_dashboard(plot_path, all_results, all_traces, test2, examples,
                    switch_plot, int(switch_ticks[example_position]))

    print("Этап 8 — итоговый тест-2 (500 объектов; три профиля)")
    print(f"Общий ПИД из train: Kp={fixed_pid[0]:.6g}, Ki={fixed_pid[1]:.6g}, "
          f"Kd={fixed_pid[2]:.6g}; CNN={selected_architecture}")
    print(f"{'Регулятор':<15} {'Профиль':<20} {'Стабилизация':>14} "
          f"{'IAE мед. стаб.':>16} {'Перерег.':>12}")
    controller_labels = {"fixed_pid": "Fixed PID", "retuned_pid": "Retuned PID", "cnn": "CNN"}
    for name in controllers:
        for scenario in SCENARIOS:
            row = all_results[name][scenario]
            median_iae = row["median_iae_stabilized"]
            median_overshoot = row["median_overshoot_percent"]
            print(f"{controller_labels[name]:<15} {scenario:<20} "
                  f"{row['stabilized_fraction']:>13.1%} "
                  f"{median_iae if median_iae is not None else float('nan'):>16.5g} "
                  f"{median_overshoot if median_overshoot is not None else float('nan'):>11.2f}%")
    print("Сводка по трём профилям:")
    for name in controllers:
        row = overall[name]
        print(f"{controller_labels[name]:<15} {row['stabilized_count']}/{row['episodes']} "
              f"({row['stabilized_fraction']:.1%}); median IAE stabilized="
              f"{row['median_iae_stabilized']:.5g}; median overshoot="
              f"{row['median_overshoot_percent_stabilized']:.2f}%")
    print(f"Смена на test-2: CNN {network_returns.mean():.1%}, oracle "
          f"{oracle_returns.mean():.1%}, CNN/oracle {return_ratio:.1%}; "
          f"≤2× oracle среди oracle-возвратов {relative_speed_fraction:.1%}")
    print(f"test-2 cold-start max={cold_object['peak_abs_y']:.4g} на объекте "
          f"{cold_object['index']} ({cold_object['kind']}, K={cold_object['K']:.4g}, "
          f"T={cold_object['T']}); version-1 max object identity was not saved")
    print(f"Смена на val-b holdout (удвоенный горизонт): oracle "
          f"{switch_holdout['oracle_actual_return_fraction']:.1%}, CNN "
          f"{switch_holdout['network_actual_return_fraction']:.1%}; "
          f"девять пар: {results['switching_limitation_reference']['nine_pair_table_source']}")
    print(f"CNN cold-start peak p95/max={np.quantile(cnn_cold_peak, 0.95):.3g}/"
          f"{np.max(cnn_cold_peak):.3g}; сохранено {output} и {plot_path}; "
          f"время {results['elapsed_seconds']:.1f} с")


if __name__ == "__main__":
    main()