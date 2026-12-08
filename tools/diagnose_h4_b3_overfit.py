"""Diagnose the frozen B3 level-0 overfit attempt without opening holdouts.

This is a non-confirmatory reproduction/diagnostic: it reuses attempt-1 train
and evaluation seeds, runs the same 160 BC-only updates, and never writes a
checkpoint or selects a candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import plant_reduced as R
from h4_b3_experts import b3_expert_builder, b3_policy_factory, expert_registry_sha256
from h4_b3_rollouts import B3ReducedRolloutEnvironment
from h4_rollouts import ACTION_SLEW, H4RolloutCollector
from h4_sanity import evaluate
from h4_training import H4ThreePhaseTrainer
from tools.qualify_b3_reduced_family import (
    DELAY_GRID_TICKS,
    FROZEN_FAMILY_K_EXPANSION_FACTOR,
    FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
    FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SANITY_REPORT = ROOT / "diagnostics" / "h4_b3_learning_sanity_20261208_level_0.json"
DEFAULT_IDENTIFICATION = ROOT / "diagnostics" / "h4_b3_reduced_model_identification_20261207_run4.json"
DEFAULT_QUALIFICATION = ROOT / "diagnostics" / "h4_b3_reduced_family_qualification_B3_20261207_run1.json"
WINDOW = 32
HORIZON = 140
EPOCHS = 160


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regression_metrics(target, prediction):
    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if target.shape != prediction.shape or target.ndim != 2 or not target.size:
        raise ValueError("regression arrays must be nonempty 2D arrays with matching shapes")
    residual = target - prediction
    variance = np.square(target - target.mean(axis=0, keepdims=True)).sum()
    r2 = 1.0 - float(np.square(residual).sum()) / variance if variance > 1e-12 else None
    return {
        "samples": int(target.shape[0]),
        "outputs": int(target.shape[1]),
        "r2_global": r2,
        "r2_per_output": [
            (1.0 - float(np.square(residual[:, i]).sum()) /
             float(np.square(target[:, i] - target[:, i].mean()).sum()))
            if float(np.square(target[:, i] - target[:, i].mean()).sum()) > 1e-12 else None
            for i in range(target.shape[1])
        ],
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "mae": float(np.abs(residual).mean()),
    }


def _ridge_predict(train_x, train_y, test_x, alpha=1e-4):
    train_x = np.asarray(train_x, dtype=float)
    train_y = np.asarray(train_y, dtype=float)
    test_x = np.asarray(test_x, dtype=float)
    if train_x.ndim != 2 or test_x.ndim != 2 or train_x.shape[1] != test_x.shape[1]:
        raise ValueError("ridge features must be 2D with matching feature counts")
    if train_y.ndim != 2 or train_y.shape[0] != train_x.shape[0]:
        raise ValueError("ridge targets must be 2D and match training rows")
    if alpha <= 0.0 or not np.isfinite(alpha):
        raise ValueError("ridge alpha must be finite and positive")
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    x_train = (train_x - mean) / scale
    x_test = (test_x - mean) / scale
    y_mean = train_y.mean(axis=0)
    y_centered = train_y - y_mean
    gram = x_train @ x_train.T
    dual = np.linalg.solve(gram + alpha * np.eye(len(x_train)), y_centered)
    weights = x_train.T @ dual
    return x_test @ weights + y_mean


def _features(batch, include_privileged):
    history = batch["history"].detach().cpu().numpy().reshape(len(batch["history"]), -1)
    if include_privileged:
        privileged = batch["privileged_z"].detach().cpu().numpy()
        history = np.concatenate((history, privileged), axis=1)
    return history


def _targets(batch, du_max):
    raw = batch["expert_raw"].detach().cpu().numpy()
    return raw, raw * float(du_max)


def _torch_regression_metrics(batch, model, device):
    model.eval()
    with torch.no_grad():
        output = model(batch["history"].to(device), batch["privileged_z"].to(device))
        prediction = output["mean"].detach().cpu().numpy()
    raw_target = batch["expert_raw"].detach().cpu().numpy()
    return _regression_metrics(raw_target, prediction), prediction


def _collect(collector, model, identification, profile_seed, disturbance_seed,
             sensor_seed, scenario, split="train"):
    env_kwargs = {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }
    return collector.collect(
        model, level=0, batch_size=1, seed=profile_seed,
        adr_progress=1.0, phase="privileged", device="cpu", split=split,
        horizon=HORIZON, behavior="expert",
        seed_streams={"profile_seed": profile_seed,
                      "disturbance_seed": disturbance_seed,
                      "sensor_seed": sensor_seed},
        scenario_names=[scenario], setpoint_excitation=True,
        environment_kwargs=env_kwargs)


def _combine_batches(batches):
    keys = tuple(batches[0])
    return {key: torch.cat([batch[key] for batch in batches], dim=0) for key in keys}


def _evaluate_stochastic(model, identification, profile_seed, disturbance_seed,
                         sensor_seed, device="cpu"):
    env_kwargs = {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }
    env = B3ReducedRolloutEnvironment(
        level=0, batch_size=1, seed=profile_seed, adr_progress=1.0,
        horizon=HORIZON, split="train", profile_seed=profile_seed,
        disturbance_seed=disturbance_seed, sensor_seed=sensor_seed,
        scenario_names=["S1"], setpoint_excitation=True, **env_kwargs)
    model = model.to(device).eval()
    torch.manual_seed(int(sensor_seed))
    history = torch.zeros((1, 16, WINDOW), dtype=torch.float32, device=device)
    previous = torch.zeros((1, 8), dtype=torch.float32, device=device)
    privileged = torch.as_tensor(env.privileged, dtype=torch.float32, device=device)
    with torch.no_grad():
        for _ in range(HORIZON - 1):
            measurement = torch.as_tensor(env.measurement, dtype=torch.float32, device=device)
            history = torch.roll(history, shifts=-1, dims=2)
            history[:, :8, -1] = torch.clamp(measurement, -4.0, 4.0)
            history[:, 8:, -1] = previous
            output = model(history, privileged)
            raw = model.distribution(output).sample()
            request = model.command(raw, previous)
            _, _, applied = env.step(request.detach().cpu().numpy())
            previous = torch.as_tensor(applied, dtype=torch.float32, device=device)
    from h4_sanity import _episode_rows

    return _episode_rows(env)[0]


def _run_closed_loop(model, identification, seeds, profile_seed, disturbance_seed):
    env_kwargs = {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }
    registry = {"registry_sha256": expert_registry_sha256(identification)}
    common = {
        "level": 0, "registry": registry, "seed": profile_seed, "batch_size": 1,
        "scenario_names": ["S1"], "profile_seed": profile_seed,
        "disturbance_seed": disturbance_seed, "horizon": HORIZON,
        "controller": "policy", "model": model, "phase": "privileged",
        "split": "train", "device": "cpu", "setpoint_excitation": True,
        "environment_factory": B3ReducedRolloutEnvironment,
        "expert_builder": b3_expert_builder, "environment_kwargs": env_kwargs,
    }
    deterministic = []
    stochastic = []
    for sensor_seed in seeds:
        deterministic.extend(evaluate(sensor_seed=sensor_seed, **common))
        stochastic.append(_evaluate_stochastic(
            model, identification, profile_seed, disturbance_seed, sensor_seed))
    return deterministic, stochastic


def _mean(values):
    return float(np.mean(values)) if values else None


def run_diagnostic(sanity_report_path, identification_path, qualification_path,
                   output_path, seed=None, epochs=EPOCHS):
    if int(epochs) != epochs or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite diagnostic report: {output_path}")
    sanity_path = Path(sanity_report_path)
    identification_path = Path(identification_path)
    qualification_path = Path(qualification_path)
    previous = json.loads(sanity_path.read_text(encoding="utf-8"))
    identification = R.load_identification(identification_path)
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if qualification.get("status") != "PASS" or qualification.get("level") != 0:
        raise ValueError("diagnostic requires the frozen level-0 baseline qualification")
    if qualification.get("expert_registry_sha256") != expert_registry_sha256(identification):
        raise ValueError("expert registry hash does not match the qualification")
    expected_identification_hash = qualification.get("identification_sha256")
    if expected_identification_hash and _sha256(identification_path) != expected_identification_hash:
        raise ValueError("identification report hash does not match the qualification")

    overfit = previous["overfit_one_profile"]
    collector_meta = overfit["collector"]
    train_seeds = collector_meta["environment_seeds"]
    evaluation_seeds = [int(value) for value in overfit["evaluation_sensor_seeds"]]
    profile_seed = int(train_seeds["profile"])
    disturbance_seed = int(train_seeds["disturbance"])
    training_sensor_seed = int(train_seeds["sensor"])
    if seed is None:
        seed = int(previous["seed_root"]) + 10
    seed = int(seed)

    collector = H4RolloutCollector(
        lambda env: b3_expert_builder(env, "expert"), window=WINDOW,
        environment_factory=B3ReducedRolloutEnvironment)
    initialization_seed = seed - 1
    torch.manual_seed(initialization_seed)
    model = b3_policy_factory()
    training_batch, training_telemetry = _collect(
        collector, model, identification, profile_seed, disturbance_seed,
        training_sensor_seed, "S1")
    if training_telemetry["profile_ids"] != collector_meta["profile_ids"]:
        raise RuntimeError("reconstructed training profile differs from attempt 1")
    if training_telemetry["environment_seeds"] != train_seeds:
        raise RuntimeError("reconstructed training seeds differ from attempt 1")

    heldout_batches = []
    heldout_telemetry = []
    for sensor_seed in evaluation_seeds:
        batch, telemetry = _collect(
            collector, model, identification, profile_seed, disturbance_seed,
            sensor_seed, "S1")
        heldout_batches.append(batch)
        heldout_telemetry.append(telemetry)
    heldout_batch = _combine_batches(heldout_batches)
    training_data = _combine_batches([training_batch])

    target_raw, target_du = _targets(training_data, model.du_max)
    heldout_raw, heldout_du = _targets(heldout_batch, model.du_max)
    ridge = {}
    for include_privileged in (False, True):
        name = "window_plus_privileged_z" if include_privileged else "window_N_u_only"
        ridge_prediction = _ridge_predict(
            _features(training_data, include_privileged), target_du,
            _features(heldout_batch, include_privileged), alpha=1e-4)
        ridge[name] = {
            "alpha": 1e-4,
            "feature_description": "flattened 32-tick (N,u) history" +
                                  (" plus privileged z" if include_privileged else ""),
            "train": _regression_metrics(target_du, _ridge_predict(
                _features(training_data, include_privileged), target_du,
                _features(training_data, include_privileged), alpha=1e-4)),
            "heldout_trajectories": _regression_metrics(heldout_du, ridge_prediction),
        }

    initial_train_metrics, initial_train_prediction = _torch_regression_metrics(
        training_data, model, "cpu")
    initial_heldout_metrics, initial_heldout_prediction = _torch_regression_metrics(
        heldout_batch, model, "cpu")
    initial = {
        "train": initial_train_metrics,
        "heldout_trajectories": initial_heldout_metrics,
        "train_command_increment_rmse": float(np.sqrt(np.square(
            (initial_train_prediction - target_raw) * model.du_max).mean())),
        "heldout_command_increment_rmse": float(np.sqrt(np.square(
            (initial_heldout_prediction - heldout_raw) * model.du_max).mean())),
    }

    trainer = H4ThreePhaseTrainer(model, device="cpu", learning_rate=2e-3,
                                  imitation_weight=1.0, latent_weight=0.1)
    torch.manual_seed(seed)
    curve = []
    heldout_curve = []
    with torch.no_grad():
        output = model(heldout_batch["history"], heldout_batch["privileged_z"])
        initial_heldout_mse = float(torch.nn.functional.mse_loss(
            output["mean"], heldout_batch["expert_raw"]))
    heldout_curve.append({"epoch": 0, "imitation_mse_raw": initial_heldout_mse})
    for epoch in range(1, int(epochs) + 1):
        losses = trainer.privileged_imitation_update(training_batch)
        curve.append({"epoch": epoch, **losses})
        if epoch % 10 == 0 or epoch == int(epochs):
            with torch.no_grad():
                output = model(heldout_batch["history"], heldout_batch["privileged_z"])
                validation_loss = float(torch.nn.functional.mse_loss(
                    output["mean"], heldout_batch["expert_raw"]))
            heldout_curve.append({"epoch": epoch, "imitation_mse_raw": validation_loss})

    final_train_metrics, final_train_prediction = _torch_regression_metrics(
        training_data, model, "cpu")
    final_heldout_metrics, final_heldout_prediction = _torch_regression_metrics(
        heldout_batch, model, "cpu")
    final = {
        "train": final_train_metrics,
        "heldout_trajectories": final_heldout_metrics,
        "train_command_increment_rmse": float(np.sqrt(np.square(
            (final_train_prediction - target_raw) * model.du_max).mean())),
        "heldout_command_increment_rmse": float(np.sqrt(np.square(
            (final_heldout_prediction - heldout_raw) * model.du_max).mean())),
    }
    train_raw_abs = np.abs(target_raw)
    heldout_raw_abs = np.abs(heldout_raw)
    target_range = {
        "du_max": float(model.du_max),
        "environment_slew_limit": float(ACTION_SLEW),
        "train": {
            "expert_raw_min": float(target_raw.min()),
            "expert_raw_max": float(target_raw.max()),
            "fraction_abs_raw_gt_1": float(np.mean(train_raw_abs > 1.0)),
            "fraction_requested_abs_du_gt_slew_limit": float(
                np.mean(np.abs(target_du) > ACTION_SLEW)),
        },
        "heldout_trajectories": {
            "expert_raw_min": float(heldout_raw.min()),
            "expert_raw_max": float(heldout_raw.max()),
            "fraction_abs_raw_gt_1": float(np.mean(heldout_raw_abs > 1.0)),
            "fraction_requested_abs_du_gt_slew_limit": float(
                np.mean(np.abs(heldout_du) > ACTION_SLEW)),
        },
        "semantics": "actuator_only head is unbounded before the environment; raw>1 is diagnostic, while environment clips the applied increment to the slew limit",
    }

    deterministic_rows, stochastic_rows = _run_closed_loop(
        model, identification, evaluation_seeds, profile_seed, disturbance_seed)
    expert_rows = []
    env_kwargs = {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }
    for sensor_seed in evaluation_seeds:
        expert_rows.extend(evaluate(
            level=0, registry={"registry_sha256": expert_registry_sha256(identification)},
            seed=profile_seed, batch_size=1, scenario_names=["S1"],
            profile_seed=profile_seed, disturbance_seed=disturbance_seed,
            sensor_seed=sensor_seed, horizon=HORIZON, controller="expert",
            split="train", device="cpu", setpoint_excitation=True,
            environment_factory=B3ReducedRolloutEnvironment,
            expert_builder=b3_expert_builder, environment_kwargs=env_kwargs))

    def episode_summary(rows):
        return {
            "episodes": len(rows),
            "mean_IAE": _mean([row["IAE"] for row in rows]),
            "median_IAE": float(np.median([row["IAE"] for row in rows])) if rows else None,
            "mean_static": _mean([row["static"] for row in rows]),
            "mean_FA": _mean([row["FA"] for row in rows]),
            "divergences": int(sum(bool(row["diverged"]) for row in rows)),
            "per_episode_IAE": [float(row["IAE"]) for row in rows],
        }

    # PPO was not part of attempt 1 or this BC-only diagnostic. The scorer uses
    # the deterministic policy mean, as confirmed by h4_sanity.evaluate().
    log_std = model.log_std.detach().cpu().numpy()
    result = {
        "schema": "h4-b3-overfit-diagnostic-v1",
        "status": "DIAGNOSTIC_ONLY_NOT_AN_ATTEMPT",
        "scope": "level 0, train split only; control/final, family/DAgger, Level 1/2, main budget, and N=300 were not accessed",
        "historical_attempt_1": {
            "status": overfit.get("status"),
            "closure": overfit.get("value"),
            "policy_IAE": overfit.get("policy_IAE"),
            "expert_IAE": overfit.get("expert_IAE"),
            "PPO_executed": False,
            "scoring_policy": "deterministic actor mean",
            "attempt_model_checkpoint_available": False,
        },
        "seed_provenance": {
            "source_sanity_report_sha256": _sha256(sanity_path),
            "identification_sha256": _sha256(identification_path),
            "qualification_sha256": _sha256(qualification_path),
            "profile_seed": profile_seed,
            "disturbance_seed": disturbance_seed,
            "training_sensor_seed": training_sensor_seed,
            "heldout_sensor_seeds_reused_from_attempt1_evaluation": evaluation_seeds,
            "diagnostic_initialization_and_training_seed": seed,
            "heldout_profile_hashes": [row["profile_ids"] for row in heldout_telemetry],
        },
        "reconstruction": {
            "training_profile_matches_attempt1": True,
            "training_sensor_seed_matches_attempt1": True,
            "training_transitions": int(training_batch["history"].shape[0]),
            "heldout_transitions": int(heldout_batch["history"].shape[0]),
            "training_epochs": int(epochs),
            "training_configuration": {
                "algorithm": "BC-only privileged imitation; PPO disabled",
                "learning_rate": 2e-3,
                "imitation_weight": 1.0,
                "latent_weight": 0.1,
                "loss": "MSE(actor raw target) + 0.1*MSE(latent, privileged z)",
                "initialization_seed": initialization_seed,
                "training_seed": seed,
                "checkpoint_written": False,
            },
            "attempt1_random_initialization_recoverable": False,
            "note": "attempt 1 initialized its model before _train_privileged called manual_seed; the original checkpoint was not saved, so its exact training curve cannot be recreated",
        },
        "expert_action_range": target_range,
        "ridge_regression": {
            "target_unit": "requested command increment du = du_max * expert_raw",
            "train_trajectory_count": 1,
            "heldout_trajectory_count": len(evaluation_seeds),
            "temporal_dependence_note": "139 adjacent transitions per trajectory are correlated; held-out metrics aggregate independent sensor-seed trajectories for the same fixed profile and disturbance",
            "models": ridge,
        },
        "bc_only_cnn": {
            "initial": initial,
            "final": final,
            "training_curve_by_epoch": curve,
            "heldout_curve_every_10_epochs": heldout_curve,
            "last_20_epoch_imitation_mean": float(np.mean(
                [row["imitation"] for row in curve[-20:]])),
            "last_20_epoch_imitation_relative_change": float(
                (curve[-20]["imitation"] - curve[-1]["imitation"]) /
                max(abs(curve[-20]["imitation"]), 1e-12)),
        },
        "closed_loop": {
            "expert": episode_summary(expert_rows),
            "cnn_deterministic_mean": episode_summary(deterministic_rows),
            "cnn_stochastic_sample": episode_summary(stochastic_rows),
            "stochastic_policy_log_std": log_std.tolist(),
            "stochastic_policy_std": np.exp(log_std).tolist(),
            "original_attempt_scoring_was_deterministic": True,
        },
        "ppo_diagnostics": {
            "attempt1_PPO_executed": False,
            "attempt1_KL": None,
            "attempt1_policy_std_from_saved_artifact": None,
            "explanation": "the attempt-1 runner called privileged_imitation_update only; no PPO update, KL record, or model checkpoint exists. The fresh diagnostic also disables PPO.",
        },
        "guardrails": {
            "control_final_accessed": False,
            "family_dagger_run": False,
            "level_1_or_2_run": False,
            "main_training_budget_run": False,
            "n300_run": False,
            "production_weights_modified": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sanity-report", type=Path, default=DEFAULT_SANITY_REPORT)
    parser.add_argument("--identification", type=Path, default=DEFAULT_IDENTIFICATION)
    parser.add_argument("--qualification", type=Path, default=DEFAULT_QUALIFICATION)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diagnostics" / "h4_b3_overfit_diagnostic_20261208.json")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    result = run_diagnostic(args.sanity_report, args.identification,
                            args.qualification, args.output, args.seed, args.epochs)
    overfit = result["historical_attempt_1"]
    print("B3 overfit diagnostic only; not a new sanity attempt")
    print(f"attempt 1: {overfit['status']}, closure={overfit['closure']:.4f}; PPO={overfit['PPO_executed']}")
    print(f"BC-only deterministic IAE={result['closed_loop']['cnn_deterministic_mean']['mean_IAE']:.4f}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())