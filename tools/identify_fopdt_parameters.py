"""Measure held-out recovery of FOPDT K, tau, and theta from measured history."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import plant_fopdt as F
from h4_rollouts import H4RolloutEnvironment


HISTORY_WINDOW = 32
RIDGE_ALPHA = 10.0
PROBE_AMPLITUDE = 0.12
PROBE_HOLD_TICKS = 4


def _ridge_predict(train_x, train_y, test_x, alpha=RIDGE_ALPHA):
    train_x = np.asarray(train_x, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    test_x = np.asarray(test_x, dtype=float)
    if train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]:
        raise ValueError("ridge features must be 2D with matching feature counts")
    if train_y.shape != (train_x.shape[0],) or not np.isfinite(train_y).all():
        raise ValueError("ridge targets must be finite and match training rows")
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    train_z = (train_x - mean) / scale
    test_z = (test_x - mean) / scale
    target_mean = float(train_y.mean())
    centered_target = train_y - target_mean
    gram = train_z @ train_z.T
    weights = np.linalg.solve(gram + float(alpha) * np.eye(len(train_z)), centered_target)
    return test_z @ train_z.T @ weights + target_mean


def _r2(actual, predicted):
    residual = float(np.sum((actual - predicted) ** 2))
    total = float(np.sum((actual - np.mean(actual)) ** 2))
    return 1.0 - residual / total if total > 1e-12 else None


def collect_probe_history(level, profiles=240, seed=None, horizon=140):
    if level not in (0, 1):
        raise ValueError("parameter identifiability diagnostic supports FOPDT levels 0 and 1")
    if int(profiles) != profiles or profiles < 40:
        raise ValueError("profiles must be an integer >= 40")
    if seed is None:
        seed = 64_500_000 + int(level) * 100_000
    if int(seed) != seed or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    env = H4RolloutEnvironment(
        level, int(profiles), seed, adr_progress=1.0, horizon=horizon,
        split="validation", profile_seed=seed, disturbance_seed=seed + 1,
        sensor_seed=seed + 2, scenario_names=["S4"] * int(profiles),
        setpoint_excitation=False)
    probe_rng = np.random.default_rng(seed + 3)
    block_count = int(np.ceil(horizon / PROBE_HOLD_TICKS))
    signs = probe_rng.choice((-1.0, 1.0), size=(profiles, block_count, F.N_X))
    probes = PROBE_AMPLITUDE * np.repeat(signs, PROBE_HOLD_TICKS, axis=1)[:, :horizon]
    for tick in range(horizon - 1):
        env.step(probes[:, tick])
    output_window = env.measured_history[:, -HISTORY_WINDOW:, :]
    input_window = env.applied_history[:, -HISTORY_WINDOW - 1:-1, :]
    if input_window.shape[1] != HISTORY_WINDOW:
        raise RuntimeError("probe command history is not aligned with the measurement window")
    features = np.concatenate((output_window, input_window), axis=2).reshape(profiles, -1)
    targets = {
        "K": np.log(env.params["K"] / F.BASE_GAIN),
        "tau": np.log(env.params["tau"] / F.BASE_TAU),
        "theta": env.params["theta"] / F.BASE_THETA,
    }
    return features, targets, env


def evaluate_parameter_recovery(level, profiles=240, seed=None, alpha=RIDGE_ALPHA):
    if seed is None:
        seed = 64_500_000 + int(level) * 100_000
    features, targets, env = collect_probe_history(level, profiles, seed)
    rng = np.random.default_rng(seed + 4)
    order = rng.permutation(profiles)
    train_count = int(np.floor(0.75 * profiles))
    train_indices, test_indices = order[:train_count], order[train_count:]
    metrics = {}
    for parameter, values in targets.items():
        metrics[parameter] = {}
        for channel in range(F.N_X):
            train_target = values[train_indices, channel]
            predicted = _ridge_predict(features[train_indices], train_target,
                                       features[test_indices], alpha)
            actual = values[test_indices, channel]
            item = {
                "r2": _r2(actual, predicted),
                "rmse_transformed": float(np.sqrt(np.mean((actual - predicted) ** 2))),
                "mae_transformed": float(np.mean(np.abs(actual - predicted))),
                "n_train_profiles": int(train_count),
                "n_test_profiles": int(len(test_indices)),
            }
            if parameter in ("K", "tau"):
                base = F.BASE_GAIN if parameter == "K" else F.BASE_TAU
                actual_physical = base * np.exp(actual)
                predicted_physical = base * np.exp(predicted)
                item["rmse_physical"] = float(np.sqrt(np.mean((actual_physical - predicted_physical) ** 2)))
                item["physical_unit"] = "K_ratio" if parameter == "K" else "ticks"
            else:
                item["rmse_physical"] = float(
                    np.sqrt(np.mean(((actual - predicted) * F.BASE_THETA) ** 2)))
                item["physical_unit"] = "ticks"
            metrics[parameter][f"x{channel + 1}"] = item
    return {
        "schema": "h4-fopdt-history-identifiability-v1",
        "level": int(level),
        "status": "diagnostic_only",
        "profile_split": "independent validation-profile sample; no control/final access",
        "profiles": int(profiles),
        "train_test_split_by_profile": {"train_fraction": 0.75, "test_fraction": 0.25},
        "profile_seed": int(seed),
        "probe_seed": int(seed) + 3,
        "probe": {"type": "independent multichannel PRBS", "amplitude": PROBE_AMPLITUDE,
                  "hold_ticks": PROBE_HOLD_TICKS, "actuator_limits_respected": True},
        "features": {"inputs": ["measured N history", "actually applied u history"],
                     "window_ticks": HISTORY_WINDOW, "ridge_alpha": float(alpha)},
        "family_ranges": {"K_over_K0": [0.3, 3.0], "tau_over_tau0": [0.5, 2.0],
                          "theta_over_theta0": [0.5, 3.0]},
        "sensor_noise_and_quantization": "enabled using the configured FOPDT measurement model",
        "metrics": metrics,
        "interpretation_limit": "Linear ridge recovery is a finite-sample diagnostic, not proof of structural identifiability.",
        "profile_hashes": env.profile_hashes,
    }


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite an existing identification report: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(0, 1), required=True)
    parser.add_argument("--profiles", type=int, default=240)
    parser.add_argument("--seed", type=int, default=None,
                        help="optional seed; defaults to a level-specific independent block")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    result = evaluate_parameter_recovery(args.level, args.profiles, args.seed)
    destination = args.output or (
        f"diagnostics/h4_parameter_identifiability_b1_sanity_20261207_level_{args.level}.json")
    path = _atomic_json(destination, result)
    for parameter, channels in result["metrics"].items():
        r2_values = [value["r2"] for value in channels.values() if value["r2"] is not None]
        print(f"{parameter}: mean held-out R2={np.mean(r2_values):.4f}; "
              f"channel range=[{np.min(r2_values):.4f}, {np.max(r2_values):.4f}]")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())