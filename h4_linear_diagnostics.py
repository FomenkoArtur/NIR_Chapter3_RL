"""Level-0 expert-action identifiability diagnostics for H4 B2."""

from __future__ import annotations

import numpy as np

import plant_fopdt as F
from h4_experts import FOPDTSIMCExpert
from h4_rollouts import H4RolloutEnvironment


WINDOW = 32
DU_MAX = 0.25
DEFAULT_PROFILE_SEED = 65_700_000
DEFAULT_TRAIN_SENSOR_SEEDS = tuple(range(65_500_000, 65_500_016))
DEFAULT_VALIDATION_SENSOR_SEEDS = tuple(range(65_600_000, 65_600_016))


def ridge_predict(train_x, train_y, test_x, alpha=1e-6):
    """Fit a standardized multi-output ridge model using training rows only."""
    train_x = np.asarray(train_x, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    test_x = np.asarray(test_x, dtype=float)
    if train_x.ndim != 2 or test_x.ndim != 2 or train_y.ndim != 2:
        raise ValueError("ridge inputs and targets must be two-dimensional")
    if train_x.shape[0] != train_y.shape[0] or train_x.shape[1] != test_x.shape[1]:
        raise ValueError("ridge train/test dimensions do not match")
    if train_x.shape[0] < 2 or train_y.shape[1] < 1:
        raise ValueError("ridge requires at least two rows and one target")
    if not np.isfinite(train_x).all() or not np.isfinite(train_y).all() or not np.isfinite(test_x).all():
        raise ValueError("ridge data must be finite")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and nonnegative")

    x_mean = train_x.mean(axis=0)
    x_scale = train_x.std(axis=0)
    x_scale[x_scale < 1e-12] = 1.0
    y_mean = train_y.mean(axis=0)
    x_train = (train_x - x_mean) / x_scale
    x_test = (test_x - x_mean) / x_scale
    y_train = train_y - y_mean

    gram = x_train.T @ x_train
    gram.flat[::gram.shape[0] + 1] += float(alpha)
    coefficients = np.linalg.solve(gram, x_train.T @ y_train)
    return x_test @ coefficients + y_mean


def regression_metrics(target, prediction):
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("target and prediction must have matching (samples, outputs) shapes")
    residual = target - prediction
    centered = target - target.mean(axis=0, keepdims=True)
    denominator = np.square(centered).sum(axis=0)
    numerator = np.square(residual).sum(axis=0)
    r2 = np.full_like(denominator, np.nan)
    variable = denominator > 1e-12
    r2[variable] = 1.0 - numerator[variable] / denominator[variable]
    return {
        "r2_pooled": float(1.0 - numerator.sum() / denominator.sum())
        if denominator.sum() > 1e-12 else None,
        "r2_by_channel": [float(value) if np.isfinite(value) else None for value in r2],
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        "mae": float(np.mean(np.abs(residual))),
        "rmse_by_channel": np.sqrt(np.mean(np.square(residual), axis=0)).tolist(),
        "mae_by_channel": np.mean(np.abs(residual), axis=0).tolist(),
    }


def _collect_trajectory(sensor_seed, split, profile_seed, disturbance_seed, horizon):
    env = H4RolloutEnvironment(
        level=0, batch_size=1, seed=int(sensor_seed), adr_progress=1.0,
        horizon=horizon, split=split, profile_seed=profile_seed,
        disturbance_seed=disturbance_seed, sensor_seed=int(sensor_seed),
        scenario_names=["S1"], setpoint_excitation=True)
    expert = FOPDTSIMCExpert(env.params, level=0)
    expert.reset(1)
    history = np.zeros((1, 2 * F.N_X, WINDOW), dtype=float)
    rows = {key: [] for key in ("measurement_window", "measurement_action_window",
                                "window_plus_integral", "window_plus_integral_and_error",
                                "policy_deadband_pi_basis", "policy_state_basis")}
    targets, integrals, raw_commands = [], [], []
    saturated, slew_limited, clipped_du = [], [], []

    for tick in range(horizon - 1):
        measurement = env.measurement.copy()
        history = np.roll(history, shift=-1, axis=2)
        history[:, :F.N_X, -1] = np.clip(measurement, -4.0, 4.0)
        history[:, F.N_X:, -1] = env.previous_applied
        integral = expert.integral.copy()
        previous_error = expert.previous_error.copy()
        previous_command = expert.previous_command.copy()
        active = np.abs(measurement) > float(expert.config["deadband"])
        raw = np.where(active, expert.kp * measurement, 0.0) + integral
        bounded = np.clip(raw, -1.0, 1.0)
        requested = expert.previous_command + np.clip(
            bounded - expert.previous_command,
            -float(expert.config["action_slew"]), float(expert.config["action_slew"]))
        was_saturated = (np.abs(raw - bounded) > 1e-12) & (measurement * raw > 0.0)
        was_slew_limited = ((np.abs(bounded - requested) > 1e-12)
                            & (measurement * (bounded - requested) > 0.0))
        expert_command = expert.act(measurement, tick)
        if not np.allclose(expert_command, requested, rtol=0.0, atol=1e-12):
            raise RuntimeError("expert command reconstruction differs from the frozen SIMC PI implementation")

        previous_applied = env.previous_applied.copy()
        _, _, applied = env.step(expert_command)
        delta = (applied - previous_applied) / DU_MAX
        # Regression labels are the normalized command increments consumed by H4CNN.command().
        measurement_flat = history[:, :F.N_X].reshape(1, -1)
        full_window = history.reshape(1, -1)
        rows["measurement_window"].append(measurement_flat[0])
        rows["measurement_action_window"].append(full_window[0])
        rows["window_plus_integral"].append(np.concatenate((full_window[0], integral[0])))
        rows["window_plus_integral_and_error"].append(
            np.concatenate((full_window[0], integral[0], previous_error[0])))
        previous_active = np.where(np.abs(previous_error) > float(expert.config["deadband"]),
                                   previous_error, 0.0)
        rows["policy_deadband_pi_basis"].append(
            np.concatenate((np.where(active, measurement, 0.0)[0], previous_active[0])))
        rows["policy_state_basis"].append(
            np.concatenate((np.where(active, measurement, 0.0)[0], integral[0],
                            previous_command[0])))
        targets.append(delta[0])
        integrals.append(integral[0])
        raw_commands.append(raw[0])
        saturated.append(was_saturated[0])
        slew_limited.append(was_slew_limited[0])
        clipped_du.append(np.isclose(np.abs(delta[0]), 1.0, rtol=0.0, atol=1e-8))

    return {
        "features": {key: np.asarray(value, dtype=float) for key, value in rows.items()},
        "target": np.asarray(targets, dtype=float),
        "integral": np.asarray(integrals, dtype=float),
        "raw_command": np.asarray(raw_commands, dtype=float),
        "saturated": np.asarray(saturated, dtype=bool),
        "slew_limited": np.asarray(slew_limited, dtype=bool),
        "clipped_du": np.asarray(clipped_du, dtype=bool),
        "profile_id": env.profile_hashes[0],
        "diverged": bool(env.diverged[0]),
    }


def diagnose_expert_linear_mapping(train_sensor_seeds=DEFAULT_TRAIN_SENSOR_SEEDS,
                                    validation_sensor_seeds=DEFAULT_VALIDATION_SENSOR_SEEDS,
                                    profile_seed=DEFAULT_PROFILE_SEED, horizon=140, alpha=1e-6):
    """Held-out trajectory ridge diagnostic on one fixed level-0 FOPDT profile."""
    train_sensor_seeds = tuple(int(seed) for seed in train_sensor_seeds)
    validation_sensor_seeds = tuple(int(seed) for seed in validation_sensor_seeds)
    if not train_sensor_seeds or not validation_sensor_seeds:
        raise ValueError("train and held-out sensor seed blocks must be nonempty")
    if set(train_sensor_seeds) & set(validation_sensor_seeds):
        raise ValueError("train and held-out sensor seed blocks must be disjoint")
    if int(horizon) != horizon or horizon < 40:
        raise ValueError("horizon must be an integer of at least 40 ticks")

    def collect_block(seeds, split, offset):
        trajectories = []
        for index, sensor_seed in enumerate(seeds):
            trajectories.append(_collect_trajectory(
                sensor_seed, split, int(profile_seed), int(offset + index), int(horizon)))
        return trajectories

    train = collect_block(train_sensor_seeds, "train", 65_800_000)
    validation = collect_block(validation_sensor_seeds, "validation", 65_900_000)
    profile_ids = {row["profile_id"] for row in train + validation}
    if len(profile_ids) != 1:
        raise RuntimeError("train/held-out trajectories do not share the same fixed physical profile")

    targets_train = np.concatenate([row["target"] for row in train], axis=0)
    targets_validation = np.concatenate([row["target"] for row in validation], axis=0)
    feature_names = tuple(train[0]["features"])
    regressions = {}
    for name in feature_names:
        x_train = np.concatenate([row["features"][name] for row in train], axis=0)
        x_validation = np.concatenate([row["features"][name] for row in validation], axis=0)
        prediction = ridge_predict(x_train, targets_train, x_validation, alpha=alpha)
        regressions[name] = regression_metrics(targets_validation, prediction)
        regressions[name]["input_dimension"] = int(x_train.shape[1])

    all_rows = train + validation
    n_actions = sum(row["target"].size for row in all_rows)
    return {
        "schema": "h4-b2-expert-linear-diagnostic-v1",
        "level": 0,
        "expert": "FOPDTSIMCExpert",
        "scenario": "S1 plus registered setpoint excitation",
        "profile_id": next(iter(profile_ids)),
        "profile_seed": int(profile_seed),
        "train_sensor_seeds": list(train_sensor_seeds),
        "heldout_sensor_seeds": list(validation_sensor_seeds),
        "train_trajectories": len(train),
        "heldout_trajectories": len(validation),
        "horizon": int(horizon),
        "train_action_rows": int(targets_train.shape[0]),
        "heldout_action_rows": int(targets_validation.shape[0]),
        "ridge_alpha": float(alpha),
        "target": "applied expert command increment divided by H4 du_max",
        "regressions": regressions,
        "expert_action_diagnostics": {
            "fraction_per_channel_du_at_limit": float(
                np.concatenate([row["clipped_du"].reshape(-1) for row in all_rows]).mean()),
            "fraction_steps_any_channel_du_at_limit": float(
                np.concatenate([row["clipped_du"].any(axis=1) for row in all_rows]).mean()),
            "fraction_per_channel_raw_pi_saturated": float(
                np.concatenate([row["saturated"].reshape(-1) for row in all_rows]).mean()),
            "fraction_steps_any_channel_raw_pi_saturated": float(
                np.concatenate([row["saturated"].any(axis=1) for row in all_rows]).mean()),
            "fraction_per_channel_slew_limited": float(
                np.concatenate([row["slew_limited"].reshape(-1) for row in all_rows]).mean()),
            "fraction_steps_any_channel_slew_limited": float(
                np.concatenate([row["slew_limited"].any(axis=1) for row in all_rows]).mean()),
            "all_trajectories_finite": bool(all(not row["diverged"] for row in all_rows)),
            "action_values_count": int(n_actions),
        },
    }
