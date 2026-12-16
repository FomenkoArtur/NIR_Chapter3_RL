"""Этап 6: поочерёдные проверки шума, ограничений привода и задержки."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from plants import PlantBatch
from step2_family import DT, KINDS, SEED
from step3_data import STEPS, _load_train
from step5_adapt import (ADAPT_STRIDE, MAX_U, PROBE_U, _infer_encoder, _kwargs_for_kind,
                         _load_encoder, _load_policy, _pid_from_estimate, _window)


ACTUATOR_LIMIT = 1.0
SLEW_LIMIT_PER_TICK = 0.1
PROBE_TICKS = 6
IDENTIFICATION_TICKS = 300
DEVICE = torch.device("cpu")


def _simulate(objects, model, input_scales, target_mean, target_scale, policy,
              *, noise_std=0.0, actuator_limits=False, measurement_delay=0,
              seed=SEED + 660):
    count = len(objects["kind"])
    settled = np.zeros(count, dtype=bool)
    iae = np.full(count, np.inf, dtype=float)
    peaks = np.zeros(count, dtype=float)
    rng = np.random.default_rng(seed)

    for kind in KINDS:
        local = np.flatnonzero(objects["kind"] == kind)
        if not local.size:
            continue
        values = {name: array[local] for name, array in objects.items()
                  if name != "kind"}
        plant = PlantBatch(**_kwargs_for_kind(kind, values))
        y_history = np.zeros((len(local), STEPS), dtype=np.float32)
        u_history = np.zeros_like(y_history)
        errors = np.zeros_like(y_history)
        integral = np.zeros(len(local), dtype=float)
        previous_error = np.zeros(len(local), dtype=float)
        derivative = np.zeros(len(local), dtype=float)
        previous_u = np.zeros(len(local), dtype=float)
        last_raw_y = np.zeros(len(local), dtype=float)
        gains = np.zeros((len(local), 3), dtype=float)
        initialized = np.zeros(len(local), dtype=bool)
        local_peaks = np.zeros(len(local), dtype=float)

        for tick in range(STEPS):
            raw_y = plant.output()
            if measurement_delay:
                measured_y = last_raw_y.copy()
                last_raw_y = raw_y.copy()
            else:
                measured_y = raw_y
            if noise_std:
                measured_y = measured_y + rng.normal(0.0, noise_std, len(local))

            y_history[:, tick] = measured_y
            error = 1.0 - measured_y
            derivative = 0.9 * derivative + 0.1 * (error - previous_error) / DT
            previous_error = error.copy()
            active = tick >= IDENTIFICATION_TICKS
            integral += np.where(active, np.clip(error, -1.0e4, 1.0e4) * DT, 0.0)

            if active and tick % ADAPT_STRIDE == 0:
                windows = _window(y_history, u_history, tick)
                estimate = _infer_encoder(model, windows, input_scales,
                                          target_mean, target_scale)
                fresh = ~initialized
                if fresh.any():
                    gains[fresh] = _pid_from_estimate(estimate[fresh], policy)
                    initialized[fresh] = True

            command = (gains[:, 0] * error + gains[:, 1] * integral
                       + gains[:, 2] * derivative)
            command = np.clip(command, -MAX_U, MAX_U)
            if actuator_limits:
                command = np.clip(command, -ACTUATOR_LIMIT, ACTUATOR_LIMIT)
                command = previous_u + np.clip(
                    command - previous_u, -SLEW_LIMIT_PER_TICK,
                    SLEW_LIMIT_PER_TICK)
            command = np.where(tick < PROBE_TICKS, PROBE_U, command)
            if actuator_limits:
                command = np.clip(command, -ACTUATOR_LIMIT, ACTUATOR_LIMIT)
                command = previous_u + np.clip(
                    command - previous_u, -SLEW_LIMIT_PER_TICK,
                    SLEW_LIMIT_PER_TICK)

            u_history[:, tick] = command
            previous_u = command.copy()
            next_y = plant.step(command)
            errors[:, tick] = 1.0 - next_y
            local_peaks = np.maximum(local_peaks, np.abs(next_y))

        tail_start = int(0.85 * STEPS)
        tail_ok = np.max(np.abs(errors[:, tail_start:]), axis=1) < 0.05
        peaks[local] = local_peaks
        peak_ok = local_peaks < 20.0
        settled[local] = tail_ok & peak_ok
        iae[local] = np.sum(np.abs(errors), axis=1, dtype=np.float64) * DT

    return settled, iae, peaks


def _metrics(objects, outcome):
    settled, iae, peaks = outcome
    return {
        "stabilized_fraction": float(settled.mean()),
        "stabilized_count": int(settled.sum()),
        "objects": int(len(settled)),
        "median_iae_stabilized": (float(np.median(iae[settled]))
                                  if settled.any() else None),
        "median_peak_abs_y": float(np.median(peaks)),
        "stabilized_by_kind": {
            kind: {"count": int(np.sum((objects["kind"] == kind) & settled)),
                   "total": int(np.sum(objects["kind"] == kind))}
            for kind in KINDS},
    }


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir = ideal_dir / "data"
    results_dir = ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)
    val = _load_train(data_dir / "val.npz")
    model, input_scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)

    scenarios = (
        ("baseline", 0.0, False, 0),
        ("noise_0.5pct", 0.005, False, 0),
        ("noise_1pct", 0.01, False, 0),
        ("noise_2pct", 0.02, False, 0),
        ("actuator_limit_and_slew", 0.0, True, 0),
        ("noise_1pct_plus_actuator", 0.01, True, 0),
        ("noise_1pct_actuator_delay_1", 0.01, True, 1),
    )
    results = {}
    rows = []
    for offset, (name, noise, actuator, delay) in enumerate(scenarios):
        outcome = _simulate(
            val, model, input_scales, target_mean, target_scale, policy,
            noise_std=noise, actuator_limits=actuator,
            measurement_delay=delay, seed=SEED + 660 + offset)
        row = _metrics(val, outcome)
        row.update({"measurement_noise_std": noise,
                    "actuator_saturation_abs_u": ACTUATOR_LIMIT if actuator else None,
                    "actuator_slew_limit_per_tick": SLEW_LIMIT_PER_TICK if actuator else None,
                    "measurement_delay_ticks": delay})
        results[name] = row
        rows.append((name, row["stabilized_fraction"],
                     row["median_iae_stabilized"]))

    required = results["noise_1pct_plus_actuator"]["stabilized_fraction"]
    baseline = results["baseline"]["stabilized_fraction"]
    metrics = {
        "split": "val",
        "baseline_encoder": "ideal/data/adapt_encoder.npz",
        "actuator_limit_abs_u": ACTUATOR_LIMIT,
        "actuator_slew_limit_per_tick": SLEW_LIMIT_PER_TICK,
        "scenarios": results,
        "required_noise_1pct_plus_saturation_fraction": required,
        "required_fraction_threshold": 0.85,
        "required_condition_pass": bool(required >= 0.85),
        "baseline_fraction": baseline,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "step6_robust.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Этап 6 — робастность базовой CNN (val)")
    print(f"Привод: |u|≤{ACTUATOR_LIMIT:g}; |Δu|≤{SLEW_LIMIT_PER_TICK:g}/такт; "
          "задержка измерения — 1 такт")
    print(f"{'Сценарий':<38} {'Стабилизация':>14} {'IAE мед. стаб.':>16} {'Итог':>8}")
    for name, fraction, median_iae in rows:
        is_required = name == "noise_1pct_plus_actuator"
        status = ("PASS" if fraction >= 0.85 else "FAIL") if is_required else "INFO"
        iae_text = f"{median_iae:.5g}" if median_iae is not None else "нет"
        print(f"{name:<38} {fraction:>13.1%} {iae_text:>16} "
              f"{status:>8}")
    print(f"{'объектов val':<38} {len(val['kind']):>14d} {'—':>16} {'PASS':>8}")
    print(f"{'итоговый JSON':<38} {str(output):>14} {'saved':>16} {'PASS':>8}")
    print(f"{'время запуска':<38} {metrics['elapsed_seconds']:>13.2f} s {'—':>16} {'INFO':>8}")
    if required < 0.85:
        print("FAIL: цель этапа 6 не достигнута при 1% шуме и ограничении привода.")


if __name__ == "__main__":
    main()