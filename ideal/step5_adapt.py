"""Исторический CNN-адаптер и проверка робастного выбора PID-учителей."""

from __future__ import annotations

from pathlib import Path
import itertools
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plants import PlantBatch
from step2_family import (DT, KINDS, SEED, SIM_STEPS, _gain_population,
                          _simulate_pid, tune_individual)
from step3_data import STEPS, _load_train, _simulate_teacher, make_excitations
from step4_rung0 import _forward, _predict_gains, privileged_features


WINDOW = 640  # max(3*Tmax/dt=600, 4*theta_max/dt=480), округлено вверх
ADAPT_STRIDE = 10
MIN_IDENTIFICATION_TICKS = 380
MAX_U = 1_000.0
PROBE_U = 0.08
RUNG_SIZE = 100
DAGGER_ITERATIONS = 10
DEVICE = torch.device("cpu")
TORCH_SEED = SEED + 5


class HistoryEncoder(nn.Module):
    def __init__(self, output_size: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(48 * (WINDOW // 8), 128),
            nn.GELU(),
            nn.Linear(128, output_size),
        )

    def forward(self, history):
        return self.encoder(history)


def _window(history_y, history_u, end, width=WINDOW):
    """Construct zero-left-padded trailing (y,u) windows from per-episode traces."""
    start = max(0, end - width)
    values = np.zeros((history_y.shape[0], 2, width), dtype=np.float32)
    length = max(0, end - start)
    if length:
        values[:, 0, width - length:] = history_y[:, start:end]
        values[:, 1, width - length:] = history_u[:, start:end]
    return values


def _window_bank(trajectories, objects, rows, rng, samples_per_object=4,
                 post_switch_objects=None, switch_tick=None):
    y = trajectories["y"]
    u = trajectories["u"]
    count, steps = y.shape
    endpoints = np.empty((count, samples_per_object), dtype=np.int32)
    for row in range(count):
        # Half the windows focus on cold-start response; the rest cover settled dynamics.
        early_count = (samples_per_object + 1) // 2
        late_count = samples_per_object - early_count
        endpoints[row, :early_count] = rng.integers(
            30, min(WINDOW, steps) + 1, early_count)
        if late_count:
            endpoints[row, early_count:] = rng.integers(
                min(WINDOW, steps), steps + 1, late_count)
    bank = np.zeros((count * samples_per_object, 2, WINDOW), dtype=np.float32)
    for j, (row, end) in enumerate((r, t) for r in range(count) for t in endpoints[r]):
        start = max(0, int(end) - WINDOW)
        length = int(end) - start
        if length:
            bank[j, 0, WINDOW - length:] = y[row, start:int(end)]
            bank[j, 1, WINDOW - length:] = u[row, start:int(end)]
    target_rows = np.repeat(rows, samples_per_object)
    targets = privileged_features(objects, target_rows)
    if post_switch_objects is not None and switch_tick is not None:
        post_targets = privileged_features(post_switch_objects, target_rows)
        targets[endpoints.reshape(-1) >= switch_tick] = \
            post_targets[endpoints.reshape(-1) >= switch_tick]
    return bank, targets


def _probe_rollouts(objects, indices, probe_amplitude=PROBE_U, probe_ticks=6):
    """Open-loop identification traces: a short positive pulse followed by zero input."""
    count = len(indices)
    y = np.zeros((count, WINDOW), dtype=np.float32)
    u = np.zeros_like(y)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        plant = PlantBatch(**_kwargs_for_kind(
            kind, {name: values[selected] for name, values in objects.items()
                   if name != "kind"}))
        for tick in range(WINDOW):
            y[local, tick] = plant.output()
            command = probe_amplitude if tick < probe_ticks else 0.0
            u[local, tick] = command
            plant.step(command)
    return {"y": y, "u": u}


def _final_probe_windows(trajectories):
    windows = np.zeros((len(trajectories["y"]), 2, WINDOW), dtype=np.float32)
    windows[:, 0] = trajectories["y"]
    windows[:, 1] = trajectories["u"]
    return windows


def _input_scales(train_windows):
    flat = train_windows.reshape(-1, 2)
    scales = np.quantile(np.abs(flat), 0.9, axis=0)
    return np.maximum(scales.astype(np.float32), 0.1)


def _transform_windows(windows, scales):
    return np.arcsinh(windows / scales[None, :, None]).astype(np.float32)


def _r2(target, predicted):
    target = np.asarray(target, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    numerator = np.sum((target - predicted) ** 2, axis=0)
    denominator = np.sum((target - target.mean(axis=0)) ** 2, axis=0)
    return np.where(denominator > 1e-12, 1.0 - numerator / denominator, np.nan)


def _fit_encoder(train_windows, train_targets, val_windows, val_targets, scales, rng):
    target_mean = train_targets.mean(axis=0).astype(np.float32)
    target_scale = train_targets.std(axis=0).astype(np.float32)
    target_scale[target_scale < 1e-5] = 1.0
    train_x = _transform_windows(train_windows, scales)
    val_x = _transform_windows(val_windows, scales)
    train_y = (train_targets - target_mean) / target_scale
    val_y = (val_targets - target_mean) / target_scale

    torch.manual_seed(TORCH_SEED)
    model = HistoryEncoder(train_targets.shape[1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-5)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(TORCH_SEED),
    )
    val_x_tensor = torch.from_numpy(val_x).to(DEVICE)
    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    for epoch in range(60):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch_x), batch_y.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(x) for x in val_x_tensor.split(128)])
            val_loss = float(nn.functional.mse_loss(predicted, torch.from_numpy(val_y)).item())
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= 8:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predicted = torch.cat([model(x) for x in val_x_tensor.split(128)]).cpu().numpy()
    predicted = predicted * target_scale + target_mean
    return model, target_mean, target_scale, predicted, epoch + 1


def _infer_encoder(model, windows, scales, target_mean, target_scale):
    transformed = _transform_windows(windows, scales)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(transformed), 128):
            batch = torch.from_numpy(transformed[start:start + 128]).to(DEVICE)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs) * target_scale + target_mean


def _load_policy(data_dir):
    with np.load(data_dir / "rung0_model.npz", allow_pickle=False) as archive:
        parameters = [archive[f"param_{i}"] for i in range(6)]
        return parameters, archive["x_mean"], archive["x_scale"]


def _pid_from_estimate(z, policy):
    parameters, x_mean, x_scale = policy
    normalized = (z - x_mean) / x_scale
    _, _, log_gains = _forward(normalized.astype(np.float32), parameters)
    effective = np.exp(np.clip(log_gains, -8.0, 8.0))
    kind_weights = np.clip(z[:, :3], 0.0, 1.0)
    is_oscillatory = kind_weights[:, 1] > np.maximum(kind_weights[:, 0], kind_weights[:, 2])
    gain = np.exp(np.clip(z[:, 4], -8.0, 8.0))
    tau = np.exp(np.clip(z[:, 5], -8.0, 8.0))
    omega = np.exp(np.clip(z[:, 6], -8.0, 8.0))
    denominators = np.column_stack((
        gain,
        np.where(is_oscillatory, gain / omega, gain * tau),
        np.where(is_oscillatory, gain * omega, gain / tau),
    ))
    return np.sign(z[:, 3:4]) * effective / np.maximum(denominators, 1e-6)


def _changed_parameters(kind, objects, indices):
    changed = {key: value[indices].copy() for key, value in objects.items() if key != "kind"}
    if kind == "unstable":
        K, tau = changed["K"], changed["T"]
        changed["K"] = np.where(K < 1.2, np.minimum(K * 1.6, 2.5), np.maximum(K * 0.65, 0.4))
        changed["T"] = np.where(tau < 2.2, np.minimum(tau * 1.4, 4.0), np.maximum(tau * 0.7, 1.0))
    elif kind == "oscillatory":
        omega = changed["omega_n"]
        changed["omega_n"] = np.where(omega < 2.0, np.minimum(omega * 1.5, 8.0), np.maximum(omega * 0.65, 0.5))
        changed["zeta"] = np.where(changed["zeta"] < 0.12,
                                    np.minimum(changed["zeta"] * 1.5, 0.2),
                                    np.maximum(changed["zeta"] * 0.7, 0.05))
    else:
        changed["K"] = -changed["K"]
    return changed


def _kwargs_for_kind(kind, values):
    plant_kind = "unstable" if kind == "sign" else kind
    kwargs = {"kind": plant_kind, "K": values["K"], "dt": DT,
              "delay": values["delay"]}
    if plant_kind == "unstable":
        kwargs["T"] = values["T"]
    else:
        kwargs["omega_n"] = values["omega_n"]
        kwargs["zeta"] = values["zeta"]
    return kwargs


def _simulate_adaptive(objects, indices, model, input_scales, target_mean,
                       target_scale, policy, seed, do_switch=False, use_oracle=False,
                       min_identification_ticks=MIN_IDENTIFICATION_TICKS,
                       freeze_after_start=False, probe_amplitude=PROBE_U,
                       probe_ticks=6, gain_scale=1.0, adaptation_rate=0.05,
                       return_traces=False):
    count = len(indices)
    y_history = np.zeros((count, STEPS), dtype=np.float32)
    u_history = np.zeros_like(y_history)
    errors = np.zeros_like(y_history)
    peaks = np.zeros(count, dtype=np.float64)
    cold_peak = np.zeros(count, dtype=np.float64)
    pid_integral = np.zeros(count)
    previous_error = np.zeros(count)
    derivative = np.zeros(count)
    previous_u = np.zeros(count)
    gains = np.zeros((count, 3))
    identified = np.zeros(count, dtype=bool)
    initialized = np.zeros(count, dtype=bool)
    switch_tick = STEPS // 2
    switch_params = {}

    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        current = {key: value[selected].copy() for key, value in objects.items() if key != "kind"}
        plant = PlantBatch(**_kwargs_for_kind(kind, current))
        for tick in range(STEPS):
            if do_switch and tick == switch_tick:
                switch_params = _changed_parameters(kind, objects, selected)
                next_plant = PlantBatch(**_kwargs_for_kind(kind, switch_params))
                next_plant.state = plant.state.copy()
                next_plant._u_history = plant._u_history.copy()
                next_plant._write_index = plant._write_index
                plant = next_plant

            y = plant.output()
            y_history[local, tick] = y
            error = 1.0 - y
            detected = np.max(np.abs(y_history[local, :tick + 1]), axis=1) > 1e-5
            identified[local] |= detected
            active = identified[local] & (tick >= min_identification_ticks)
            cold_peak[local] = np.where(
                active, cold_peak[local], np.maximum(cold_peak[local], np.abs(y)))
            pid_integral[local] += np.where(active,
                                             np.clip(error, -1e4, 1e4) * DT, 0.0)
            derivative[local] = 0.9 * derivative[local] + 0.1 * (error - previous_error[local]) / DT
            previous_error[local] = error

            if tick % ADAPT_STRIDE == 0:
                if use_oracle:
                    estimated = privileged_features(objects, selected)
                else:
                    window = _window(y_history[local], u_history[local], tick)
                    estimated = _infer_encoder(model, window, input_scales,
                                               target_mean, target_scale)
                estimated_gains = gain_scale * _pid_from_estimate(estimated, policy)
                first = active & ~initialized[local]
                gains[local[first]] = estimated_gains[first]
                initialized[local[first]] = True
                later = active & initialized[local] & ~first
                if not freeze_after_start and np.any(later):
                    gains[local[later]] = ((1.0 - adaptation_rate) * gains[local[later]]
                                           + adaptation_rate * estimated_gains[later])
            command = np.clip(gains[local, 0] * error
                              + gains[local, 1] * pid_integral[local]
                              + gains[local, 2] * derivative[local], -MAX_U, MAX_U)
            command = np.where(active, command, 0.0)
            if tick < probe_ticks:
                command = np.full(local.size, probe_amplitude)
            u_history[local, tick] = command
            next_y = plant.step(command)
            errors[local, tick] = 1.0 - next_y
            peaks[local] = np.maximum(peaks[local], np.abs(next_y))

    tail = errors[:, int(0.85 * STEPS):]
    settled = (np.max(np.abs(tail), axis=1) < 0.05) & (peaks < 20.0)
    iae = np.sum(np.abs(errors), axis=1, dtype=np.float64) * DT
    unstable = objects["kind"][indices] == "unstable"
    cold_peak = cold_peak[unstable] if unstable.any() else np.empty(0)
    if return_traces:
        return settled, iae, peaks, cold_peak, y_history, u_history
    return settled, iae, peaks, cold_peak


def _post_switch_objects(objects, indices):
    changed = {key: value.copy() for key, value in objects.items()}
    for kind in KINDS:
        selected = indices[objects["kind"][indices] == kind]
        if not selected.size:
            continue
        values = _changed_parameters(kind, objects, selected)
        for key, array in values.items():
            changed[key][selected] = array
    return changed


def _finetune_encoder(model, windows, targets, scales, target_mean,
                      target_scale, rng, epochs=3):
    x = torch.from_numpy(_transform_windows(windows, scales))
    y = torch.from_numpy(((targets - target_mean) / target_scale).astype(np.float32))
    loader = DataLoader(
        TensorDataset(x, y), batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(int(rng.integers(0, 2**31 - 1))),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()


def _teacher_ceiling(objects, indices):
    gains, _, _ = tune_individual(objects, indices)
    count = len(indices)
    setpoint, disturbance = make_excitations(
        count, STEPS, np.random.default_rng(SEED + 80))
    errors = np.zeros((count, STEPS), dtype=np.float32)
    peaks = np.zeros(count)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        selected = indices[local]
        plant = PlantBatch(**_kwargs_for_kind(
            kind, {name: values[selected] for name, values in objects.items()
                   if name != "kind"}))
        kp, ki, kd = gains[local].T
        integral = np.zeros(local.size)
        previous_error = np.zeros(local.size)
        derivative = np.zeros(local.size)
        previous_u = np.zeros(local.size)
        for tick in range(STEPS):
            y = plant.output()
            error = setpoint[local, tick] - y
            integral += np.clip(error, -1e4, 1e4) * DT
            derivative = 0.9 * derivative + 0.1 * (error - previous_error) / DT
            previous_error = error.copy()
            target_u = np.clip(kp * error + ki * integral + kd * derivative,
                               -MAX_U, MAX_U)
            delta_u = np.clip(target_u - previous_u, -MAX_U, MAX_U)
            command = np.clip(previous_u + delta_u, -MAX_U, MAX_U)
            next_y = plant.step(command + disturbance[local, tick])
            errors[local, tick] = setpoint[local, tick] - next_y
            peaks[local] = np.maximum(peaks[local], np.abs(next_y))
            previous_u = command
    settled = (np.max(np.abs(errors[:, int(0.85 * STEPS):]), axis=1) < 0.05) & (peaks < 20.0)
    iae = np.sum(np.abs(errors), axis=1, dtype=np.float64) * DT
    return gains, settled, iae


def _diverse_stable_candidates(population, stable, areas, max_count=6):
    candidates = np.flatnonzero(stable)
    if not candidates.size:
        return np.empty((0, 3)), np.empty(0)
    candidates = candidates[np.argsort(areas[candidates])]
    chosen = [int(candidates[0])]
    log_gains = np.log(np.maximum(np.abs(population[candidates]), 1e-9))
    candidate_position = {int(index): pos for pos, index in enumerate(candidates)}
    while len(chosen) < min(max_count, len(candidates)):
        chosen_positions = [candidate_position[index] for index in chosen]
        distances = np.min(
            np.linalg.norm(log_gains[:, None, :] - log_gains[chosen_positions][None, :, :], axis=2),
            axis=1,
        )
        distances[[candidate_position[index] for index in chosen]] = -1.0
        next_index = int(candidates[int(np.argmax(distances))])
        chosen.append(next_index)
    return population[chosen], areas[chosen]


def _robust_teacher_rung(train, selected_indices):
    """Choose max tested relative PID-gain tolerance among stable candidates.

    Margin is an empirical robustness radius: all eight simultaneous +/- gain
    perturbation corners must still settle. It is not a continuous-time certificate.
    """
    vertices = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))
    radii = (0.10, 0.25)
    records = []
    for kind in KINDS:
        kind_rows = selected_indices[train["kind"][selected_indices] == kind]
        for start in range(0, len(kind_rows), 20):
            rows = kind_rows[start:start + 20]
            params = {name: values[rows] for name, values in train.items() if name != "kind"}
            population = _gain_population(kind, params)
            grid_size = population.shape[1]
            flat = population.reshape(-1, 3)
            repeated = np.repeat(rows, grid_size)
            settled, areas, _ = _simulate_pid(train, repeated, flat, SIM_STEPS)
            settled = settled.reshape(len(rows), grid_size)
            areas = areas.reshape(len(rows), grid_size)
            population = population.reshape(len(rows), grid_size, 3)
            for row_number, object_index in enumerate(rows):
                candidates, candidate_areas = _diverse_stable_candidates(
                    population[row_number], settled[row_number], areas[row_number])
                for gains, area in zip(candidates, candidate_areas):
                    records.append((int(object_index), gains.copy(), float(area), 0.0))

    for radius in radii:
        for kind in KINDS:
            record_ids = [i for i, record in enumerate(records)
                          if train["kind"][record[0]] == kind]
            for start in range(0, len(record_ids), 20):
                batch_ids = record_ids[start:start + 20]
                base_indices = np.asarray([records[i][0] for i in batch_ids])
                base_gains = np.stack([records[i][1] for i in batch_ids])
                perturbed = base_gains[:, None, :] * (1.0 + radius * vertices[None, :, :])
                gains = perturbed.reshape(-1, 3)
                repeated = np.repeat(base_indices, len(vertices))
                stable, _, _ = _simulate_pid(train, repeated, gains, SIM_STEPS)
                robust = stable.reshape(-1, len(vertices)).all(axis=1)
                for record_id, passed in zip(batch_ids, robust):
                    if passed:
                        records[record_id] = (*records[record_id][:3], radius)

    selected_gains = np.zeros((len(selected_indices), 3), dtype=float)
    selected_margin = np.zeros(len(selected_indices), dtype=float)
    selected_iae = np.full(len(selected_indices), np.inf)
    for local, object_index in enumerate(selected_indices):
        options = [record for record in records if record[0] == int(object_index)]
        if not options:
            continue
        best = max(options, key=lambda record: (record[3], -record[2]))
        selected_gains[local] = best[1]
        selected_iae[local] = best[2]
        selected_margin[local] = best[3]
    flags = np.zeros(len(selected_indices), dtype=bool)
    final_iae = np.full(len(selected_indices), np.inf)
    for kind in KINDS:
        local = np.flatnonzero(train["kind"][selected_indices] == kind)
        if local.size:
            settled, areas, _ = _simulate_pid(
                train, selected_indices[local], selected_gains[local], SIM_STEPS)
            flags[local], final_iae[local] = settled, areas
    return selected_gains, flags, final_iae, selected_margin, records


def _save_encoder(path, model, scales, target_mean, target_scale, metrics):
    payload = {f"weight_{key}": value.detach().cpu().numpy()
               for key, value in model.state_dict().items()}
    payload.update({"input_scales": scales, "target_mean": target_mean,
                    "target_scale": target_scale, "window": np.asarray(WINDOW),
                    "metrics_json": np.asarray(str(metrics))})
    np.savez_compressed(path, **payload)


def _load_encoder(path):
    with np.load(path, allow_pickle=False) as archive:
        state = {key[len("weight_"):]: torch.from_numpy(archive[key].copy())
                 for key in archive.files if key.startswith("weight_")}
        scales = archive["input_scales"]
        target_mean = archive["target_mean"]
        target_scale = archive["target_scale"]
    model = HistoryEncoder(len(target_mean)).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model, scales, target_mean, target_scale


def _inspect_saved_model(data_dir):
    val = _load_train(data_dir / "val.npz")
    indices = np.arange(len(val["kind"]))
    model, input_scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    probe = _probe_rollouts(val, indices)
    target = privileged_features(val, indices)
    print("Диагностика CNN по длине пробной истории")
    print(f"{'такты':>8} {'R² log|K|':>12} {'R² log T':>12} "
          f"{'тип acc':>10} {'знак acc':>10} {'медиана max|z|':>16}")
    for ticks in (30, 60, 120, 180, 240, 360, 480, WINDOW):
        windows = _window(probe["y"][:, :ticks], probe["u"][:, :ticks], ticks)
        predicted = _infer_encoder(model, windows, input_scales, target_mean, target_scale)
        class_true = np.argmax(target[:, :3], axis=1)
        class_pred = np.argmax(predicted[:, :3], axis=1)
        type_accuracy = np.mean(class_true == class_pred)
        sign_accuracy = np.mean(np.sign(target[:, 3]) == np.sign(predicted[:, 3]))
        r2 = _r2(target, predicted)
        print(f"{ticks:>8} {r2[4]:>12.4f} {r2[5]:>12.4f} "
              f"{type_accuracy:>10.1%} {sign_accuracy:>10.1%} "
              f"{np.median(np.max(np.abs(predicted), axis=1)):>16.4g}")

    unstable = val["kind"] == "unstable"
    print("\nПик пробного отклика до подключения регулятора")
    for ticks in (120, 240, 360, 480, WINDOW):
        peak = np.max(np.abs(probe["y"][unstable, :ticks]), axis=1)
        print(f"t={ticks * DT:>5.1f} s: p95={np.quantile(peak, 0.95):.5g}, "
              f"max={np.max(peak):.5g}")

    policy = _load_policy(data_dir)
    estimated_gains = _pid_from_estimate(target, policy)
    exact_gains = _predict_gains(val, indices, *policy)
    difference = np.max(np.abs(estimated_gains - exact_gains))
    relative = np.median(np.abs(estimated_gains - exact_gains)
                         / np.maximum(np.abs(exact_gains), 1e-8))
    print(f"\nPID-bypass exact-feature parity: max abs diff={difference:.4g}; "
          f"median relative diff={relative:.4g}")
    oracle_settled, _, _, oracle_cold_peak = _simulate_adaptive(
        val, indices, model, input_scales, target_mean, target_scale,
        policy, SEED + 506, use_oracle=True, min_identification_ticks=360)
    print(f"Oracle PID after the same cold-start wait: "
          f"{oracle_settled.sum()}/{len(oracle_settled)} "
          f"({oracle_settled.mean():.1%}); cold unstable p95="
          f"{np.quantile(oracle_cold_peak, 0.95):.5g}")
    for min_ticks in (380, 400, 410, 420, 430):
        adapted_settled, _, _, adapted_cold_peak = _simulate_adaptive(
            val, indices, model, input_scales, target_mean, target_scale,
            policy, SEED + 507 + min_ticks, min_identification_ticks=min_ticks,
            freeze_after_start=True)
        print(f"CNN-PID after {min_ticks} ticks, frozen estimate: "
              f"{adapted_settled.sum()}/{len(adapted_settled)} "
              f"({adapted_settled.mean():.1%}); cold unstable p95/max="
              f"{np.quantile(adapted_cold_peak, 0.95):.5g}/"
              f"{np.max(adapted_cold_peak):.5g}")
    for adaptation_rate in (0.02, 0.05, 0.1, 0.2, 0.4):
        switched_settled, _, _, switched_cold_peak = _simulate_adaptive(
            val, indices, model, input_scales, target_mean, target_scale,
            policy, SEED + 508 + int(adaptation_rate * 10_000),
            min_identification_ticks=MIN_IDENTIFICATION_TICKS, do_switch=True,
            adaptation_rate=adaptation_rate)
        print(f"CNN-PID with product switch, EMA={adaptation_rate:.3f}: "
              f"{switched_settled.sum()}/{len(switched_settled)} "
              f"({switched_settled.mean():.1%}); cold unstable p95="
              f"{np.quantile(switched_cold_peak, 0.95):.5g}")


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    data_dir = Path(__file__).resolve().parent / "data"
    if len(sys.argv) > 1 and sys.argv[1] == "--inspect":
        _inspect_saved_model(data_dir)
        return
    train = _load_train(data_dir / "train.npz")
    teacher_data = _load_train(data_dir / "teacher_train.npz")
    val = _load_train(data_dir / "val.npz")
    indices = np.arange(len(val["kind"]))

    val_pid, val_pid_ok, val_pid_iae = _teacher_ceiling(val, indices)
    policy = _load_policy(data_dir)
    direct_model = _load_policy(data_dir)
    direct_settled, direct_iae = __import__("step4_rung0")._evaluate(
        val, indices, direct_model[0], direct_model[1], direct_model[2], SEED + 80)

    eligible_indices = teacher_data["source_index"].astype(np.int64)
    rung_indices = np.random.default_rng(SEED + 100).permutation(
        eligible_indices)[:RUNG_SIZE]
    robust_gains, robust_ok, robust_iae, margins, records = _robust_teacher_rung(
        train, rung_indices)

    example = None
    for object_index in rung_indices:
        options = [record for record in records if record[0] == int(object_index)]
        if len(options) >= 2:
            first = min(options, key=lambda item: item[2])
            second = max(options, key=lambda item: np.linalg.norm(
                np.log(np.maximum(np.abs(item[1]), 1e-9))
                - np.log(np.maximum(np.abs(first[1]), 1e-9))))
            if not np.allclose(first[1], second[1]):
                example = (int(object_index), first, second)
                break

    print("Этап 5 — проверки до адаптации")
    print(f"{'Критерий':<47} {'Значение':>22} {'Требование':>14} {'Итог':>8}")
    print(f"{'индивидуальный PID (grid) val':<47} "
          f"{val_pid_ok.sum()}/{len(val_pid_ok)} ({val_pid_ok.mean():.1%})".rjust(22)
          + f" {'сравнить с 97%':>14} {'INFO':>8}")
    print(f"{'CNN не требуется: privileged policy rung0 val':<47} "
          f"{direct_settled.sum()}/{len(direct_settled)} ({direct_settled.mean():.1%})".rjust(22)
          + f" {'97% report':>14} {'PASS' if direct_settled.mean() >= 0.95 else 'FAIL':>8}")
    print(f"{'100 робастно выбранных PID стабилизируют':<47} "
          f"{robust_ok.sum()}/{len(robust_ok)} ({robust_ok.mean():.1%})".rjust(22)
          + f" {'≥ 95%':>14} {'PASS' if robust_ok.mean() >= 0.95 else 'FAIL':>8}")
    print(f"{'эмпирический запас PID-кандидатов, медиана':<47} "
          f"{np.median(margins):.0%}".rjust(22) + f" {'max corner radius':>14} {'INFO':>8}")
    if example is not None:
        object_index, first, second = example
        print("\nПример неоднозначности до введения критерия запаса")
        print(f"object={object_index}, kind={train['kind'][object_index]}, "
              f"K={train['K'][object_index]:.4g}, T={train['T'][object_index]:.4g}, "
              f"delay={train['delay'][object_index]} ticks")
        print(f"PID A={first[1]}, IAE={first[2]:.5g}, margin={first[3]:.0%}")
        print(f"PID B={second[1]}, IAE={second[2]:.5g}, margin={second[3]:.0%}")
    print("\nПочему прежняя прямая сеть дала 31.4%: проверки знака, масштаба, "
          "дискретизации и качества учителя подтверждали корректность среды и "
          "меток, но не закрытую устойчивость обученной политики. MSE на состояниях "
          "траекторий учителя не штрафует ошибки, которые уводят сеть в новые состояния; "
          "ошибки команды там накапливаются. Разные стабилизирующие PID для одного "
          "объекта дополнительно делают целевое действие неоднозначным.")

    train_rows = np.arange(len(teacher_data["kind"]))
    train_object_indices = teacher_data["source_index"].astype(np.int64)
    train_probe = _probe_rollouts(train, train_object_indices)
    train_windows, train_targets = _window_bank(
        train_probe, train, train_object_indices,
        np.random.default_rng(SEED + 502), samples_per_object=8)
    val_probe = _probe_rollouts(val, indices)
    val_windows = _final_probe_windows(val_probe)
    val_targets = privileged_features(val, indices)
    input_scales = _input_scales(train_windows)
    encoder, target_mean, target_scale, val_prediction, epochs = _fit_encoder(
        train_windows, train_targets, val_windows, val_targets, input_scales,
        np.random.default_rng(SEED + 503))

    dagger_rng = np.random.default_rng(SEED + 504)
    aggregated_windows, aggregated_targets = train_windows, train_targets
    print(f"\nDAgger: {DAGGER_ITERATIONS} итераций по {RUNG_SIZE} train-объектам "
          "со скрытой сменой изделия")
    for iteration in range(DAGGER_ITERATIONS):
        dagger_indices = dagger_rng.permutation(train_object_indices)[:RUNG_SIZE]
        post_switch = _post_switch_objects(train, dagger_indices)
        dagger_ok, _, _, _, dagger_y, dagger_u = _simulate_adaptive(
            train, dagger_indices, encoder, input_scales, target_mean,
            target_scale, policy, SEED + 510 + iteration, do_switch=True,
            min_identification_ticks=MIN_IDENTIFICATION_TICKS,
            adaptation_rate=0.02, return_traces=True)
        dagger_windows, dagger_targets = _window_bank(
            {"y": dagger_y, "u": dagger_u}, train, dagger_indices,
            dagger_rng, samples_per_object=6,
            post_switch_objects=post_switch, switch_tick=STEPS // 2)
        aggregated_windows = np.concatenate((aggregated_windows, dagger_windows))
        aggregated_targets = np.concatenate((aggregated_targets, dagger_targets))
        _finetune_encoder(encoder, aggregated_windows, aggregated_targets,
                          input_scales, target_mean, target_scale, dagger_rng, epochs=3)
        val_prediction = _infer_encoder(
            encoder, val_windows, input_scales, target_mean, target_scale)
        iter_r2 = _r2(val_targets, val_prediction)
        print(f"DAgger {iteration + 1}/{DAGGER_ITERATIONS}: teacher-context rows="
              f"{len(aggregated_windows)}, rollout stabilized="
              f"{dagger_ok.mean():.1%}, val R²(logK/logT)="
              f"{iter_r2[4]:.3f}/{iter_r2[5]:.3f}")

    val_r2 = _r2(val_targets, val_prediction)
    logk_r2, logt_r2 = float(val_r2[4]), float(val_r2[5])

    settled, iae, peaks, cold_peak = _simulate_adaptive(
        val, indices, encoder, input_scales, target_mean, target_scale,
        policy, SEED + 600, do_switch=False,
        min_identification_ticks=MIN_IDENTIFICATION_TICKS,
        freeze_after_start=True)
    switch_settled, switch_iae, switch_peaks, _ = _simulate_adaptive(
        val, indices, encoder, input_scales, target_mean, target_scale,
        policy, SEED + 601, do_switch=True,
        min_identification_ticks=MIN_IDENTIFICATION_TICKS,
        adaptation_rate=0.02)
    model_path = data_dir / "adapt_encoder.npz"
    _save_encoder(model_path, encoder, input_scales, target_mean, target_scale,
                  {"val_r2_log_k": logk_r2, "val_r2_log_t": logt_r2,
                   "val_stability": float(settled.mean()),
                   "switch_stability": float(switch_settled.mean())})

    rows = (
        ("R² log|K|, val", logk_r2, "> 0.90", logk_r2 > 0.90),
        ("R² log T, val", logt_r2, "> 0.90", logt_r2 > 0.90),
        ("стабилизация val после адаптации", float(settled.mean()), "≥ 90%", settled.mean() >= 0.90),
        ("медиана IAE только стабилизированных", float(np.median(iae[settled]))
         if settled.any() else float("nan"), "справочно", True),
        ("пик |y| cold start, unstable p95", float(np.quantile(cold_peak, 0.95))
         if cold_peak.size else float("nan"), "измерить", True),
        ("пик |y| cold start, unstable max", float(np.max(cold_peak))
         if cold_peak.size else float("nan"), "измерить", True),
        ("стабилизация после смены изделия", float(switch_settled.mean()), "измерить",
         True),
        ("медиана IAE после смены, стаб.", float(np.median(switch_iae[switch_settled]))
         if switch_settled.any() else float("nan"), "справочно", True),
    )
    print("\nЭтап 5 — CNN по окну (y,u), W=640 (12.8 s)")
    print(f"CNN training: {len(aggregated_windows)} окон после DAgger "
          f"(исходно {len(train_windows)}); val: {len(val_windows)} окон; "
          f"initial epochs={epochs}; входные масштабы y/u={input_scales}")
    print(f"{'Критерий':<47} {'Значение':>22} {'Требование':>14} {'Итог':>8}")
    for name, value, requirement, passed in rows:
        status = "INFO" if requirement == "измерить" else "PASS" if passed else "FAIL"
        print(f"{name:<47} {value:>22.5g} {requirement:>14} "
              f"{status:>8}")
    print(f"{'модель':<47} {str(model_path):>22} {'saved':>14} {'PASS':>8}")
    print(f"{'время запуска':<47} {time.perf_counter() - started:>21.2f} s {'—':>14} {'INFO':>8}")

    # Keep baseline values available in the final report; they also expose any
    # accidental regression in the previous privileged-information controller.
    print(f"\nМедиана IAE: индивидуальный PID val (стаб.)="
          f"{np.median(val_pid_iae[val_pid_ok]):.5g}; direct rung0="
          f"{np.median(direct_iae[direct_settled]):.5g}; "
          f"CNN={np.median(iae[settled]) if settled.any() else float('nan'):.5g}")
    if (not robust_ok.mean() >= 0.95 or not settled.mean() >= 0.90
            or not logk_r2 > 0.90 or not logt_r2 > 0.90):
        raise SystemExit(1)


if __name__ == "__main__":
    main()