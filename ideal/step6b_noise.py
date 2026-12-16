"""Noise-robustness factor study and noise-augmented encoder selection."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plants import PlantBatch
from step2_family import DT, KINDS, SEED
from step3_data import STEPS, _load_train
from step4_rung0 import privileged_features
from step5_adapt import (ADAPT_STRIDE, MAX_U, PROBE_U, WINDOW, HistoryEncoder,
                         _infer_encoder, _load_encoder, _load_policy,
                         _pid_from_estimate, _transform_windows, _window,
                         _kwargs_for_kind)


NOISE_LEVELS = (0.005, 0.01, 0.02)
FILTER_ALPHAS = (0.90, 0.95, 0.98, 0.99)
GAIN_SCALES = (0.50, 0.75, 1.00, 1.25, 1.50, 2.00)
ACTUATOR_LIMIT = 1.0
SLEW_LIMIT = 0.1
PROBE_TICKS = 6
IDENTIFICATION_TICK = 300
DEVICE = torch.device("cpu")


def _pid_reference(data_dir, split, objects):
    cache = data_dir / f"step5b_cma_{split.replace('-', '')}.npz"
    if not cache.exists():
        raise FileNotFoundError(f"missing CMA-ES reference for {split}: {cache}")
    with np.load(cache, allow_pickle=False) as archive:
        gains = archive["gains"].copy()
    if gains.shape != (len(objects["kind"]), 3):
        raise ValueError(f"invalid CMA-ES gain shape in {cache}")
    return gains


def _simulate(objects, gains, controller, model, input_scales, target_mean,
              target_scale, policy, *, noise_std=0.0, saturation=False,
              slew=False, delay=0, derivative_alpha=0.90, gain_scale=1.0,
              actuator_limit=ACTUATOR_LIMIT,
              identification_tick=IDENTIFICATION_TICK, seed=SEED + 660):
    count = len(objects["kind"])
    settled = np.zeros(count, dtype=bool)
    iae = np.full(count, np.inf, dtype=float)
    peaks = np.zeros(count, dtype=float)
    cold_peak = np.zeros(count, dtype=float)
    startup_peak = np.zeros(count, dtype=float)
    rng = np.random.default_rng(seed)

    for kind in KINDS:
        local = np.flatnonzero(objects["kind"] == kind)
        if not local.size:
            continue
        values = {name: array[local] for name, array in objects.items()
                  if name not in ("kind", "teacher_pid")}
        plant = PlantBatch(**_kwargs_for_kind(kind, values))
        y_history = np.zeros((len(local), STEPS), dtype=np.float32)
        u_history = np.zeros_like(y_history)
        errors = np.zeros_like(y_history)
        integral = np.zeros(len(local), dtype=float)
        previous_error = np.zeros(len(local), dtype=float)
        derivative = np.zeros(len(local), dtype=float)
        previous_u = np.zeros(len(local), dtype=float)
        previous_raw_y = np.zeros(len(local), dtype=float)
        local_gains = (np.zeros((len(local), 3), dtype=float) if controller == "cnn"
                       else np.asarray(gains, dtype=float)[local].copy())
        initialized = np.zeros(len(local), dtype=bool)
        local_peak = np.zeros(len(local), dtype=float)
        local_cold_peak = np.zeros(len(local), dtype=float)
        local_startup_peak = np.zeros(len(local), dtype=float)

        for tick in range(STEPS):
            raw_y = plant.output()
            if delay:
                measured_y = previous_raw_y.copy()
                previous_raw_y = raw_y.copy()
            else:
                measured_y = raw_y
            if noise_std:
                measured_y = measured_y + rng.normal(0.0, noise_std, len(local))
            y_history[:, tick] = measured_y
            error = 1.0 - measured_y
            derivative = (derivative_alpha * derivative
                          + (1.0 - derivative_alpha) * (error - previous_error) / DT)
            previous_error = error.copy()

            active = tick >= identification_tick
            if controller == "cnn":
                local_cold_peak = np.where(
                    active, local_cold_peak,
                    np.maximum(local_cold_peak, np.abs(raw_y)))
                if active and not initialized.all():
                    windows = _window(y_history, u_history, tick)
                    estimate = _infer_encoder(model, windows, input_scales,
                                              target_mean, target_scale)
                    fresh = ~initialized
                    local_gains[fresh] = (
                        _pid_from_estimate(estimate[fresh], policy) * gain_scale)
                    initialized[fresh] = True

            if controller == "cnn":
                integral += np.where(active, np.clip(error, -1.0e4, 1.0e4) * DT, 0.0)
                command = (local_gains[:, 0] * error + local_gains[:, 1] * integral
                           + local_gains[:, 2] * derivative)
                command = np.where(active, command, 0.0)
                if tick < PROBE_TICKS:
                    command.fill(PROBE_U)
            else:
                integral += np.clip(error, -1.0e4, 1.0e4) * DT
                command = (local_gains[:, 0] * error + local_gains[:, 1] * integral
                           + local_gains[:, 2] * derivative)
            command = np.clip(command, -MAX_U, MAX_U)
            if saturation:
                command = np.clip(command, -actuator_limit, actuator_limit)
            if slew:
                command = previous_u + np.clip(command - previous_u,
                                                -SLEW_LIMIT, SLEW_LIMIT)
            if saturation and controller == "cnn" and tick < PROBE_TICKS:
                command = np.clip(command, -actuator_limit, actuator_limit)
            u_history[:, tick] = command
            previous_u = command.copy()
            next_y = plant.step(command)
            errors[:, tick] = 1.0 - next_y
            local_peak = np.maximum(local_peak, np.abs(next_y))
            if tick < IDENTIFICATION_TICK:
                local_startup_peak = np.maximum(local_startup_peak, np.abs(next_y))

        tail_start = int(0.85 * STEPS)
        tail_ok = np.max(np.abs(errors[:, tail_start:]), axis=1) < 0.05
        peaks[local] = local_peak
        cold_peak[local] = local_cold_peak
        startup_peak[local] = local_startup_peak
        settled[local] = tail_ok & (local_peak < 20.0)
        iae[local] = np.sum(np.abs(errors), axis=1, dtype=np.float64) * DT

    return {"settled": settled, "iae": iae, "peak": peaks,
            "cold_peak": cold_peak, "startup_peak_300": startup_peak}


def _aggregate(outcome):
    settled = outcome["settled"]
    return {"stabilized_count": int(settled.sum()),
            "objects": int(len(settled)),
            "stabilized_fraction": float(settled.mean()),
            "median_iae_stabilized": (float(np.median(outcome["iae"][settled]))
                                       if settled.any() else None),
            "median_peak_abs_y": float(np.median(outcome["peak"]))}


def _teacher_windows(data_dir, train, rng, samples_per_object=3):
    teacher = _load_train(data_dir / "teacher_train.npz")
    sources = teacher["source_index"].astype(np.int64)
    y = teacher["y"]
    u = teacher["u"]
    windows = np.zeros((len(sources) * samples_per_object, 2, WINDOW), dtype=np.float32)
    for row in range(len(sources)):
        for sample in range(samples_per_object):
            end = int(rng.integers(64, y.shape[1] + 1))
            start = max(0, end - WINDOW)
            length = end - start
            dest = row * samples_per_object + sample
            windows[dest, 0, WINDOW - length:] = (
                y[row, start:end] + rng.normal(0.0, 0.01, length))
            windows[dest, 1, WINDOW - length:] = u[row, start:end]
    targets = privileged_features(train, np.repeat(sources, samples_per_object))
    teacher_iae = np.repeat(teacher["teacher_tuning_iae"], samples_per_object).astype(float)
    weights = np.sqrt(np.median(teacher_iae) / np.maximum(teacher_iae, 1e-8))
    weights = np.clip(weights, 0.5, 2.0)
    weights /= weights.mean()
    return windows, targets, weights


def _noise_augmented_fit(model, windows, targets, sample_weights, scales,
                         target_mean, target_scale, seed, epochs=4):
    x = torch.from_numpy(_transform_windows(windows, scales))
    y = torch.from_numpy(((targets - target_mean) / target_scale).astype(np.float32))
    weights = torch.from_numpy(sample_weights.astype(np.float32))
    loader = DataLoader(TensorDataset(x, y, weights), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    model.train()
    losses = []
    for _ in range(epochs):
        epoch_losses = []
        for batch_x, batch_y, batch_weights in loader:
            optimizer.zero_grad(set_to_none=True)
            residual = (model(batch_x) - batch_y).square().mean(dim=1)
            # Low-teacher-IAE objects get higher identification weight when
            # the measured common-set CNN/PID IAE ratio exceeds the target.
            loss = (0.5 * residual.mean()
                    + 0.5 * (residual * batch_weights).mean())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
    model.eval()
    return losses


def _scenario_set():
    return {
        "baseline": (0.0, False, False, 0),
        "noise_0.5pct": (0.005, False, False, 0),
        "noise_1pct": (0.01, False, False, 0),
        "noise_2pct": (0.02, False, False, 0),
        "saturation_only": (0.0, True, False, 0),
        "slew_only": (0.0, False, True, 0),
        "measurement_delay_1": (0.0, False, False, 1),
        "noise_1pct_plus_saturation": (0.01, True, False, 0),
        "noise_1pct_plus_slew": (0.01, False, True, 0),
        "noise_1pct_plus_saturation_and_slew": (0.01, True, True, 0),
        "noise_1pct_all_factors": (0.01, True, True, 1),
    }


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir, results_dir = ideal_dir / "data", ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)
    train = _load_train(data_dir / "train.npz")
    splits = {name: _load_train(data_dir / f"{name}.npz")
              for name in ("val", "val-b")}
    references = {name: _pid_reference(data_dir, name, objects)
                  for name, objects in splits.items()}
    baseline, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)

    common_iae = {}
    for split, objects in splits.items():
        indices = np.arange(len(objects["kind"]))
        cnn = _simulate(objects, references[split], "cnn", baseline, scales,
                        target_mean, target_scale, policy)
        pid = _simulate(objects, references[split], "pid", baseline, scales,
                        target_mean, target_scale, policy)
        common = cnn["settled"] & pid["settled"]
        cnn_iae = float(np.median(cnn["iae"][common])) if common.any() else None
        pid_iae = float(np.median(pid["iae"][common])) if common.any() else None
        ratio = cnn_iae / pid_iae if cnn_iae is not None and pid_iae else None
        common_iae[split] = {"common_stabilized_count": int(common.sum()),
                             "cnn_median_iae": cnn_iae,
                             "retuned_pid_median_iae": pid_iae,
                             "cnn_to_pid_iae_ratio": ratio}

    ratio_values = [row["cnn_to_pid_iae_ratio"] for row in common_iae.values()
                    if row["cnn_to_pid_iae_ratio"] is not None]
    add_iae_weight = bool(ratio_values and max(ratio_values) > 1.5)

    rng = np.random.default_rng(SEED + 661)
    teacher_windows, teacher_targets, teacher_weights = _teacher_windows(
        data_dir, train, rng)
    with np.load(data_dir / "step5b_mixed_replay.npz", allow_pickle=False) as archive:
        dagger_windows = archive["windows"].copy()
        dagger_targets = archive["privileged"].copy()
    dagger_windows[:, 0] += rng.normal(0.0, 0.01, dagger_windows[:, 0].shape)
    all_windows = np.concatenate((teacher_windows, dagger_windows)).astype(np.float32)
    all_targets = np.concatenate((teacher_targets, dagger_targets)).astype(np.float32)
    all_weights = np.concatenate((teacher_weights, np.ones(len(dagger_windows))))
    if not add_iae_weight:
        all_weights.fill(1.0)
    augmented_data_path = data_dir / "step6b_noise_augmented_data.npz"
    np.savez_compressed(augmented_data_path, windows=all_windows,
                        privileged=all_targets, sample_weights=all_weights,
                        teacher_window_count=np.asarray(len(teacher_windows)),
                        dagger_window_count=np.asarray(len(dagger_windows)))

    candidate = HistoryEncoder(len(target_mean)).to(DEVICE)
    candidate.load_state_dict(baseline.state_dict())
    losses = _noise_augmented_fit(candidate, all_windows, all_targets, all_weights,
                                  scales, target_mean, target_scale, SEED + 662)
    candidate_path = data_dir / "adapt_encoder_noisy.npz"
    payload = {f"weight_{key}": value.detach().cpu().numpy()
               for key, value in candidate.state_dict().items()}
    payload.update(input_scales=scales, target_mean=target_mean,
                   target_scale=target_scale, window=np.asarray(WINDOW))
    np.savez_compressed(candidate_path, **payload)

    strict = (0.01, True, True, 0)
    candidates = {"baseline": baseline, "noise_augmented": candidate}
    tuned = {}
    for split, objects in splits.items():
        if split != "val-b":
            continue
        for model_name, model in candidates.items():
            for alpha in FILTER_ALPHAS:
                outcome = _simulate(objects, references[split], "cnn", model,
                                    scales, target_mean, target_scale, policy,
                                    noise_std=strict[0], saturation=strict[1],
                                    slew=strict[2], delay=strict[3],
                                    derivative_alpha=alpha, seed=SEED + 670)
                row = _aggregate(outcome)
                tuned[(model_name, alpha)] = row

    selected_model_name, selected_alpha = max(
        tuned, key=lambda key: (tuned[key]["stabilized_fraction"],
                                -(tuned[key]["median_iae_stabilized"] or float("inf"))))
    selected_model = candidates[selected_model_name]

    pid_strict_valb = _simulate(
        splits["val-b"], references["val-b"], "pid", selected_model, scales,
        target_mean, target_scale, policy, noise_std=strict[0],
        saturation=strict[1], slew=strict[2], delay=strict[3],
        derivative_alpha=selected_alpha, seed=SEED + 680)
    pid_strict_metrics = _aggregate(pid_strict_valb)
    iae_scale_candidates = {}
    for scale in GAIN_SCALES:
        outcome = _simulate(
            splits["val-b"], references["val-b"], "cnn", selected_model,
            scales, target_mean, target_scale, policy, noise_std=strict[0],
            saturation=strict[1], slew=strict[2], delay=strict[3],
            derivative_alpha=selected_alpha, gain_scale=scale,
            seed=SEED + 680)
        row = _aggregate(outcome)
        reference_iae = pid_strict_metrics["median_iae_stabilized"] or 1.0
        row["closed_loop_iae_loss"] = (
            1.0 - row["stabilized_fraction"]
            + 0.05 * np.log1p((row["median_iae_stabilized"] or 1e3)
                              / reference_iae))
        iae_scale_candidates[str(scale)] = row
    selected_gain_scale = float(min(
        GAIN_SCALES,
        key=lambda scale: iae_scale_candidates[str(scale)]["closed_loop_iae_loss"]))

    factor_results = {"val": {}}
    for scenario_name, (noise, saturation, slew, delay) in _scenario_set().items():
        factor_results["val"][scenario_name] = {}
        for controller in ("retuned_pid", "cnn_baseline"):
            outcome = _simulate(
                splits["val"], references["val"],
                "pid" if controller == "retuned_pid" else "cnn",
                baseline, scales, target_mean, target_scale, policy,
                noise_std=noise, saturation=saturation, slew=slew, delay=delay,
                derivative_alpha=0.90, seed=SEED + 680)
            factor_results["val"][scenario_name][controller] = _aggregate(outcome)

    selected_condition = {}
    for split, objects in splits.items():
        selected_condition[split] = {}
        for controller in ("retuned_pid", "cnn"):
            outcome = _simulate(
                objects, references[split], "pid" if controller == "retuned_pid" else "cnn",
                selected_model, scales, target_mean, target_scale, policy,
                noise_std=strict[0], saturation=strict[1], slew=strict[2],
                delay=strict[3], derivative_alpha=selected_alpha,
                gain_scale=(selected_gain_scale if controller == "cnn" else 1.0),
                seed=SEED + 680)
            selected_condition[split][controller] = _aggregate(outcome)

    metrics = {
        "validation_splits_only": ["val", "val-b"],
        "test_accessed": False,
        "noise_augmentation": {
            "teacher_rollout_windows": int(len(teacher_windows)),
            "dagger_windows": int(len(dagger_windows)),
            "sensor_noise_std": 0.01,
            "dagger_source": "step5b_mixed_replay.npz; y-channel perturbed, privileged labels retained",
            "candidate_checkpoint": str(candidate_path.relative_to(ideal_dir.parent)),
            "augmented_data_file": str(augmented_data_path.relative_to(ideal_dir.parent)),
            "training_loss": "MSE with teacher-IAE-derived sample weighting when common-set ratio > 1.5",
            "iaE_weight_enabled": add_iae_weight,
            "epoch_losses": losses,
        },
        "common_stabilized_iae": common_iae,
        "selected_model": selected_model_name,
        "selected_derivative_alpha": float(selected_alpha),
        "filter_candidates_val_b_strict_condition": {
            f"{name}_alpha_{alpha:.2f}": row
            for (name, alpha), row in tuned.items()},
        "factorial_results": factor_results,
        "required_condition": {
            "split": "val",
            "scenario": "noise_1pct_plus_saturation_and_slew",
            "cnn_stabilized_fraction": selected_condition["val"][
                "cnn"]["stabilized_fraction"],
            "validation_results": selected_condition,
            "iae_controller_loss": {
                "tuning_split": "val-b",
                "objective": "1 - stabilization_fraction + 0.05 * log1p(CNN median IAE / retuned-PID median IAE)",
                "retuned_pid_strict_reference": pid_strict_metrics,
                "gain_scale_candidates": iae_scale_candidates,
                "selected_gain_scale": selected_gain_scale,
            },
            "threshold": 0.85,
            "pass": selected_condition["val"]["cnn"]["stabilized_fraction"] >= 0.85,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "step6b_noise.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    selection = {"selected_model": selected_model_name,
                 "checkpoint": str(candidate_path) if selected_model_name == "noise_augmented"
                 else "ideal/data/adapt_encoder.npz",
                 "derivative_alpha": float(selected_alpha),
                 "gain_scale": selected_gain_scale,
                 "validation_split": "val-b",
                 "test_accessed": False}
    (data_dir / "step6b_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Факторная робастность (доля стабилизации; IAE — только стабилизированные)")
    print(f"{'Сценарий':<43} {'PID val':>10} {'CNN base val':>13}")
    for scenario_name in _scenario_set():
        row = factor_results["val"][scenario_name]
        print(f"{scenario_name:<43} "
              f"{row['retuned_pid']['stabilized_fraction']:>9.1%} "
              f"{row['cnn_baseline']['stabilized_fraction']:>12.1%}")
    print("\nОбщие стабилизированные объекты: медианная IAE и отношение CNN/PID")
    for split, row in common_iae.items():
        print(f"{split}: n={row['common_stabilized_count']}, "
              f"CNN={row['cnn_median_iae']:.5g}, PID="
              f"{row['retuned_pid_median_iae']:.5g}, "
              f"ratio={row['cnn_to_pid_iae_ratio']:.3f}x")
    print(f"Выбор по val-b: {selected_model_name}, derivative alpha={selected_alpha:.2f}, "
          f"gain scale={selected_gain_scale:.2f}; IAE-weighted fit="
          f"{'on' if add_iae_weight else 'not required'}")
    print(f"Итог при 1% шуме + saturation + slew на val: "
          f"{metrics['required_condition']['cnn_stabilized_fraction']:.1%} "
          f"({'PASS' if metrics['required_condition']['pass'] else 'FAIL'}, цель 85%)")
    print(f"JSON: {output}; runtime={metrics['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()