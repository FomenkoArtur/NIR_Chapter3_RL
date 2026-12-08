"""Run the single preregistered B3 level-0 overfit retry after its A4 tag is published."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

import plant_reduced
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
AMENDMENT = ROOT / "docs" / "PREREGISTRATION_B3_AMENDMENT_4_OVERFIT.md"
ATTEMPT1 = ROOT / "diagnostics" / "h4_b3_learning_sanity_20261208_level_0.json"
IDENTIFICATION = ROOT / "diagnostics" / "h4_b3_reduced_model_identification_20261207_run4.json"
QUALIFICATION = ROOT / "diagnostics" / "h4_b3_reduced_family_qualification_B3_20261207_run1.json"
OUTPUT = ROOT / "diagnostics" / "h4_b3_overfit_attempt2_20261208.json"
CHECKPOINT = ROOT / "checkpoints" / "h4_b3_overfit_attempt2.pt"
TAG = "prereg-B3-A4-overfit"
HORIZON = 140
WINDOW = 32
TRAIN_SENSOR_SEEDS = tuple(range(66_730_000, 66_730_016))
VALIDATION_SENSOR_SEEDS = tuple(range(66_740_000, 66_740_008))
EVALUATION_SENSOR_SEEDS = tuple(range(66_750_000, 66_750_020))
ATTEMPT1_EVALUATION_SEEDS = tuple(range(66_710_000, 66_710_020))
PROFILE_SEED = 66_000_000
DISTURBANCE_SEED = 66_000_101
INITIALIZATION_SEED = 66_760_000
MAX_UPDATES = 1000
EVALUATE_EVERY = 10
PATIENCE_CHECKS = 10
MIN_DELTA = 1e-6
LEARNING_RATE = 5e-4
LATENT_WEIGHT = 0.1
OVERFIT_THRESHOLD = 0.90


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def applied_increment_targets(batch, du_max=0.25, action_slew=ACTION_SLEW):
    """Convert requested expert deltas to increments actually applied by the environment."""
    if not np.isfinite(du_max) or du_max <= 0.0:
        raise ValueError("du_max must be finite and positive")
    if not np.isfinite(action_slew) or action_slew <= 0.0:
        raise ValueError("action_slew must be finite and positive")
    history = batch["history"]
    raw = batch["expert_raw"]
    if history.ndim != 3 or history.shape[1] != 16 or raw.shape != (history.shape[0], 8):
        raise ValueError("expected history (N,16,window) and expert_raw (N,8)")
    previous = history[:, 8:, -1]
    requested = previous + float(du_max) * raw
    bounded_request = torch.clamp(requested, -1.0, 1.0)
    applied = previous + torch.clamp(bounded_request - previous,
                                      -float(action_slew), float(action_slew))
    return ((applied - previous) / float(du_max)).clamp(-1.0, 1.0)


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _verify_source_manifest(text):
    registered_sources = dict(re.findall(
        r"^- `([^`]+)` SHA-256: `([0-9A-Fa-f]{64})`$", text, flags=re.MULTILINE))
    runner_path = "tools/run_h4_b3_overfit_attempt2.py"
    if runner_path not in registered_sources:
        raise RuntimeError("A4 amendment does not register the retry runner source")
    for relative_path, expected_hash in registered_sources.items():
        source_path = (ROOT / relative_path).resolve()
        if ROOT.resolve() not in source_path.parents:
            raise RuntimeError("A4 source manifest contains a path outside the project")
        if not source_path.is_file() or sha256_file(source_path).upper() != expected_hash.upper():
            raise RuntimeError(f"registered source hash mismatch: {relative_path}")
    return registered_sources


def _assert_registered_source():
    if not AMENDMENT.is_file():
        raise RuntimeError("A4 amendment is missing; attempt 2 is not authorized")
    text = AMENDMENT.read_text(encoding="utf-8")
    if "Status: authored DRAFT; supervisor confirmation pending" not in text:
        raise RuntimeError("A4 amendment must remain explicitly marked as author DRAFT")
    if f"{OVERFIT_THRESHOLD:.2f}" not in text or "PPO: disabled" not in text:
        raise RuntimeError("A4 amendment does not match the fixed gate/no-PPO runner")
    registered_sources = _verify_source_manifest(text)
    blocks = (set(TRAIN_SENSOR_SEEDS), set(VALIDATION_SENSOR_SEEDS),
              set(EVALUATION_SENSOR_SEEDS), set(ATTEMPT1_EVALUATION_SEEDS),
              {INITIALIZATION_SEED})
    if any(left.intersection(right) for index, left in enumerate(blocks)
           for right in blocks[index + 1:]):
        raise RuntimeError("A4 training, validation, evaluation, and initialization seeds overlap")
    if any(seed < 66_000_000 or seed >= 67_000_000 for block in blocks for seed in block):
        raise RuntimeError("A4 seeds must remain inside the reserved B3 sanity block")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.strip()
    tagged = subprocess.run(["git", "rev-parse", f"refs/tags/{TAG}^{{commit}}"], cwd=ROOT,
                            check=True, capture_output=True, text=True).stdout.strip()
    if head != tagged:
        raise RuntimeError("checkout is not the exact published A4 tag; refuse to run")
    return {"amendment_sha256": sha256_file(AMENDMENT),
            "registered_source_hashes": registered_sources,
            "source_commit": head, "preregistration_tag": TAG}


def _environment_kwargs(identification):
    return {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }


def _collect(collector, model, identification, sensor_seed):
    return collector.collect(
        model, level=0, batch_size=1, seed=PROFILE_SEED, adr_progress=1.0,
        phase="privileged", device="cpu", split="train", horizon=HORIZON,
        behavior="expert", seed_streams={"profile_seed": PROFILE_SEED,
                                         "disturbance_seed": DISTURBANCE_SEED,
                                         "sensor_seed": int(sensor_seed)},
        scenario_names=["S1"], setpoint_excitation=True,
        environment_kwargs=_environment_kwargs(identification))


def _combine(batches):
    keys = tuple(batches[0])
    combined = {key: torch.cat([batch[key] for batch in batches], dim=0) for key in keys}
    combined["expert_raw"] = applied_increment_targets(combined)
    return combined


def _validation_mse(model, batch):
    model.eval()
    with torch.no_grad():
        output = model(batch["history"], batch["privileged_z"])
        return float(torch.nn.functional.mse_loss(output["mean"], batch["expert_raw"]))


def _evaluate_seed(model, identification, sensor_seed, controller):
    return evaluate(
        level=0, registry={"registry_sha256": expert_registry_sha256(identification)},
        seed=PROFILE_SEED, batch_size=1, scenario_names=["S1"],
        profile_seed=PROFILE_SEED, disturbance_seed=DISTURBANCE_SEED,
        sensor_seed=int(sensor_seed), horizon=HORIZON, controller=controller,
        model=model if controller == "policy" else None, phase="privileged",
        split="train", device="cpu", setpoint_excitation=True,
        environment_factory=B3ReducedRolloutEnvironment,
        expert_builder=b3_expert_builder,
        environment_kwargs=_environment_kwargs(identification))


def _mean_iae(rows):
    return float(np.mean([row["IAE"] for row in rows]))


def _episode_summary(rows):
    return {"episodes": len(rows), "mean_IAE": _mean_iae(rows),
            "mean_static": float(np.mean([row["static"] for row in rows])),
            "mean_FA": float(np.mean([row["FA"] for row in rows])),
            "divergences": int(sum(bool(row["diverged"]) for row in rows)),
            "per_episode_IAE": [float(row["IAE"]) for row in rows]}


def run_attempt2():
    if OUTPUT.exists():
        raise FileExistsError(f"attempt-2 record already exists; refusing a second run: {OUTPUT}")
    if CHECKPOINT.exists():
        raise FileExistsError(f"attempt-2 checkpoint already exists; refusing to overwrite: {CHECKPOINT}")
    provenance = _assert_registered_source()
    attempt1 = json.loads(ATTEMPT1.read_text(encoding="utf-8"))
    overfit1 = attempt1["overfit_one_profile"]
    if overfit1.get("status") != "FAIL" or abs(float(overfit1.get("value")) + 6.4559) > 1e-3:
        raise RuntimeError("attempt-1 frozen result does not match the registered fail/retry condition")
    qualification = json.loads(QUALIFICATION.read_text(encoding="utf-8"))
    identification = plant_reduced.load_identification(IDENTIFICATION)
    if qualification.get("status") != "PASS" or qualification.get("level") != 0:
        raise RuntimeError("the source-relative level-0 family qualification is not PASS")
    if qualification.get("expert_registry_sha256") != expert_registry_sha256(identification):
        raise RuntimeError("expert registry hash differs from the frozen qualification")
    expected_id_hash = qualification.get("identification_sha256")
    if expected_id_hash and expected_id_hash != sha256_file(IDENTIFICATION):
        raise RuntimeError("identification report differs from the frozen qualification")

    production_hash_before = sha256_file(ROOT / "controller_rl.pt")
    record: dict[str, Any] = {
        "schema": "h4-b3-overfit-attempt2-v1", "status": "RUNNING",
        "attempt": 2, "attempt1_status": "FAIL", "scope": "level 0, one profile, S1 only",
        "provenance": {**provenance,
                       "identification_sha256": sha256_file(IDENTIFICATION),
                       "qualification_sha256": sha256_file(QUALIFICATION),
                       "attempt1_sha256": sha256_file(ATTEMPT1),
                       "production_checkpoint_sha256_before": production_hash_before},
        "seed_blocks": {"profile": PROFILE_SEED, "disturbance": DISTURBANCE_SEED,
                        "train_sensor": list(TRAIN_SENSOR_SEEDS),
                        "validation_sensor": list(VALIDATION_SENSOR_SEEDS),
                        "evaluation_sensor": list(EVALUATION_SENSOR_SEEDS),
                        "initialization": INITIALIZATION_SEED},
        "training": {"method": "privileged BC-only; PPO: disabled",
                     "max_updates": MAX_UPDATES, "evaluation_interval": EVALUATE_EVERY,
                     "validation_patience_checks": PATIENCE_CHECKS,
                     "validation_min_delta": MIN_DELTA, "learning_rate": LEARNING_RATE,
                     "latent_weight": LATENT_WEIGHT, "target": "environment-applied incremental command",
                     "checkpoint": str(CHECKPOINT.relative_to(ROOT))},
        "guardrails": {"control_final_accessed": False, "family_dagger_run": False,
                       "level_1_or_2_run": False, "main_budget_run": False,
                       "n300_run": False, "production_weights_modified": False},
    }
    _atomic_json(OUTPUT, record)  # A started retry consumes the sole retry slot.
    try:
        collector = H4RolloutCollector(
            lambda env: b3_expert_builder(env, "expert"), window=WINDOW,
            environment_factory=B3ReducedRolloutEnvironment)
        torch.manual_seed(INITIALIZATION_SEED)
        torch.use_deterministic_algorithms(True)
        model = b3_policy_factory()
        train_batches = []
        train_telemetry = []
        for sensor_seed in TRAIN_SENSOR_SEEDS:
            batch, telemetry = _collect(collector, model, identification, sensor_seed)
            train_batches.append(batch)
            train_telemetry.append(telemetry)
        validation_batches = []
        validation_telemetry = []
        for sensor_seed in VALIDATION_SENSOR_SEEDS:
            batch, telemetry = _collect(collector, model, identification, sensor_seed)
            validation_batches.append(batch)
            validation_telemetry.append(telemetry)
        train = _combine(train_batches)
        validation = _combine(validation_batches)
        profile_ids = {tuple(row["profile_ids"]) for row in train_telemetry + validation_telemetry}
        if len(profile_ids) != 1:
            raise RuntimeError("train and validation must use the exact same frozen single profile")
        record["data"] = {"train_trajectories": len(train_batches),
                          "validation_trajectories": len(validation_batches),
                          "train_transitions": int(train["history"].shape[0]),
                          "validation_transitions": int(validation["history"].shape[0]),
                          "profile_id": next(iter(profile_ids))[0],
                          "expert_requested_increment_clipped_to_environment_applied_increment": True}
        trainer = H4ThreePhaseTrainer(model, device="cpu", learning_rate=LEARNING_RATE,
                                      imitation_weight=1.0, latent_weight=LATENT_WEIGHT)
        best_state = None
        best_validation = float("inf")
        best_update = 0
        no_improvement_checks = 0
        training_curve: list[dict[str, Any]] = []
        validation_curve: list[dict[str, Any]] = []
        training_metadata = record["training"]
        record["training_curve"] = training_curve
        record["validation_curve"] = validation_curve
        for update in range(1, MAX_UPDATES + 1):
            loss = trainer.privileged_imitation_update(train)
            training_curve.append({"update": update, **loss})
            if update % EVALUATE_EVERY:
                continue
            validation_loss = _validation_mse(model, validation)
            validation_curve.append({"update": update, "applied_action_mse": validation_loss})
            if validation_loss < best_validation - MIN_DELTA:
                best_validation = validation_loss
                best_update = update
                best_state = copy.deepcopy(model.state_dict())
                no_improvement_checks = 0
                trainer.save_checkpoint(CHECKPOINT, {
                    "attempt": 2, "update": update, "validation_applied_action_mse": validation_loss,
                    "amendment_sha256": provenance["amendment_sha256"],
                    "source_commit": provenance["source_commit"],
                    "seed_blocks": record["seed_blocks"],
                })
            else:
                no_improvement_checks += 1
            record["best_validation_update"] = best_update
            record["best_validation_applied_action_mse"] = best_validation
            record["stale_validation_checks"] = no_improvement_checks
            _atomic_json(OUTPUT, record)
            if no_improvement_checks >= PATIENCE_CHECKS:
                break

        if best_state is None:
            raise RuntimeError("no validation checkpoint was produced")
        model.load_state_dict(best_state)
        evaluation_rows = {name: [] for name in ("zero", "expert", "policy")}
        for sensor_seed in EVALUATION_SENSOR_SEEDS:
            for name in evaluation_rows:
                evaluation_rows[name].extend(_evaluate_seed(
                    model, identification, sensor_seed, name))
        summaries = {name: _episode_summary(rows)
                     for name, rows in evaluation_rows.items()}
        zero_iae = _mean_iae(evaluation_rows["zero"])
        expert_iae = _mean_iae(evaluation_rows["expert"])
        policy_iae = _mean_iae(evaluation_rows["policy"])
        denominator = zero_iae - expert_iae
        defined = np.isfinite(denominator) and denominator > 1e-10
        closure = float((zero_iae - policy_iae) / denominator) if defined else None
        status = "UNDEFINED"
        if closure is not None:
            status = "PASS" if closure >= OVERFIT_THRESHOLD else "FAIL"
        record["evaluation"] = summaries
        record["gate"] = {"threshold": OVERFIT_THRESHOLD, "defined": bool(defined),
                          "zero_minus_expert_IAE": float(denominator),
                          "zero_minus_policy_IAE": float(zero_iae - policy_iae),
                          "closure": closure, "status": status,
                          "deterministic_policy_mean": True}
        training_metadata["completed_updates"] = len(training_curve)
        training_metadata["best_validation_update"] = best_update
        training_metadata["best_validation_applied_action_mse"] = best_validation
        record["status"] = status
        record["production_checkpoint_sha256_after"] = sha256_file(ROOT / "controller_rl.pt")
        if record["production_checkpoint_sha256_after"] != production_hash_before:
            raise RuntimeError("production checkpoint changed during the retry")
        _atomic_json(OUTPUT, record)
        return record
    except Exception as error:
        record["status"] = "TECHNICAL_FAILURE_ATTEMPT_CONSUMED"
        record["error"] = {"type": type(error).__name__, "message": str(error)}
        _atomic_json(OUTPUT, record)
        raise


def main():
    result = run_attempt2()
    gate = result["gate"]
    print(f"B3 level-0 overfit attempt 2: {gate['status']}; closure={gate['closure']}")
    print(f"best validation update: {result['training']['best_validation_update']}")
    print(f"report: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())