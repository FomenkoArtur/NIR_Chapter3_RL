"""Small, split-safe H4 learning sanity checks; never opens control/final data."""

from __future__ import annotations

import copy

import numpy as np
import torch

import plant_fopdt as F
from config import DELTA, G, IDLE_THRESHOLD, N_CONS
from h4_experts import expert_factory
from h4_policy import H4CNN
from h4_rollouts import H4RolloutCollector, H4RolloutEnvironment, SCENARIOS
from h4_training import H4ThreePhaseTrainer
from gui.ahp_weights import weighted_k


SANITY_PROFILES = 8
SANITY_ADR_PROGRESS = 1.0
OVERFIT_EPOCHS = 160
FAMILY_EPOCHS = 100
DAGGER_ROUNDS = 10
_WINDOW = 32


def _sanity_setpoint_excitation(level):
    return level in (0, 1)


_FOPDT_SIGNATURE_BLOCKS = (
    "gain_K", "time_constant_tau", "dead_time_theta",
    "actuator_lag", "coupling_row_sum", "sensor_signature",
)
_ODE_SIGNATURE_BLOCKS = (
    "control_authority", "time_constants", "transport_delay",
    "actuator_lag", "coupling_parameters", "sensor_signature",
)


def _episode_rows(env):
    commands = env.applied_history[:, :env.horizon - 1]
    active = np.max(np.abs(env.disturbances), axis=1) > 0.0
    active |= np.max(np.abs(env.setpoint), axis=1) > 0.0
    rows = []
    for index in range(env.batch_size):
        true = np.asarray(env.true_history[index], dtype=float)
        measured = np.asarray(env.measured_history[index], dtype=float)
        start = int(env.onset[index])
        quiet = ~active[index]
        quiet_command = np.abs(commands[index, :, quiet]) > IDLE_THRESHOLD
        if quiet.any():
            false_alarm = float(quiet_command.mean())
        else:
            false_alarm = 0.0
        tail = true[-min(20, env.horizon):]
        segment = true[start:]
        inside = np.all(np.abs(segment) <= DELTA, axis=1)
        settling = float(len(segment))
        if len(inside) >= N_CONS:
            settled = np.convolve(inside.astype(np.int8), np.ones(N_CONS, dtype=np.int8), mode="valid") == N_CONS
            found = np.flatnonzero(settled)
            if found.size:
                settling = float(found[0])
        true_k = weighted_k(G + true)
        measured_k = weighted_k(G + measured)
        rows.append({
            "profile_id": env.profile_hashes[index],
            "product": env.product_names[index],
            "scenario": env.scenario_names[index],
            "sensor_seed": int(env.seeds["sensor"]),
            "IAE": float(np.abs(segment).sum()),
            "static": float(np.abs(tail.mean(axis=0)).mean()),
            "Ts": settling,
            "FA": false_alarm,
            "diverged": bool(env.diverged[index]),
            "K_true_raw_exits": int(np.count_nonzero(np.abs(true_k - G) > DELTA)),
            "K_measured_raw_exits": int(np.count_nonzero(np.abs(measured_k - G) > DELTA)),
        })
    return rows


def evaluate(level, registry, seed, batch_size, scenario_names, profile_seed,
             disturbance_seed, sensor_seed, adr_progress=SANITY_ADR_PROGRESS,
             horizon=140, controller="expert", model=None, phase="adaptation",
             split="train", device="cpu", setpoint_excitation=False,
             incremental_fopdt=False, environment_factory=None,
             expert_builder=None, environment_kwargs=None):
    """Evaluate one controller on paired, explicitly seeded profile/scenario data."""
    if split not in ("train", "validation", "development", "family_qualification"):
        raise ValueError("sanity evaluator cannot access control/final splits")
    if controller not in ("zero", "fixed", "expert", "mpc", "policy"):
        raise ValueError("controller must be zero, fixed, expert, mpc, or policy")
    if controller == "mpc" and level != 2:
        raise ValueError("registered exact-model MPC reference is available only at level 2")
    if controller == "fixed" and level == 2:
        raise ValueError("the fixed nominal PI comparator is defined only for FOPDT levels 0 and 1")
    if split == "family_qualification" and controller == "policy":
        raise ValueError("family_qualification is baseline-only and cannot evaluate a neural policy")
    if controller == "policy" and not isinstance(model, H4CNN):
        raise TypeError("policy evaluation requires an H4CNN model")
    environment_factory = environment_factory or H4RolloutEnvironment
    env_options = dict(environment_kwargs or {})
    env = environment_factory(
        level, batch_size, seed, adr_progress=adr_progress, horizon=horizon,
        split=split, profile_seed=profile_seed, disturbance_seed=disturbance_seed,
        sensor_seed=sensor_seed, scenario_names=scenario_names,
        setpoint_excitation=setpoint_excitation, **env_options)
    if expert_builder is not None:
        expert = expert_builder(env, controller) if controller in ("fixed", "expert", "mpc") else None
    else:
        expert = (expert_factory(registry,
                             level2_controller="mpc" if controller == "mpc" else "pid",
                             fixed_fopdt=controller == "fixed",
                             incremental_fopdt=incremental_fopdt)(env)
                  if controller in ("fixed", "expert", "mpc") else None)
    if expert is not None:
        expert.reset(batch_size)
    dev = torch.device(device)
    if model is not None:
        model = model.to(dev).eval()
    history = torch.zeros((batch_size, 16, _WINDOW), dtype=torch.float32, device=dev)
    previous = torch.zeros((batch_size, 8), dtype=torch.float32, device=dev)
    privileged = torch.as_tensor(env.privileged, dtype=torch.float32, device=dev)
    for tick in range(env.horizon - 1):
        if controller == "zero":
            requested = np.zeros((batch_size, 8), dtype=float)
        elif controller in ("fixed", "expert"):
            if getattr(expert, "action_interface", None) == "incremental_request":
                requested = expert.act(env.measurement, tick, previous_command=env.previous_applied)
            else:
                requested = expert.act(env.measurement, tick)
        else:
            measurement = torch.as_tensor(env.measurement, dtype=torch.float32, device=dev)
            history = torch.roll(history, shifts=-1, dims=2)
            history[:, :8, -1] = torch.clamp(measurement, -4.0, 4.0)
            history[:, 8:, -1] = previous
            z = privileged if phase == "privileged" else None
            output = model(history, z)
            if model.actuator_only:
                previous = torch.as_tensor(env.previous_applied, dtype=torch.float32, device=dev)
            requested_tensor = model.command(output["mean"], previous)
            _, _, applied = env.step(requested_tensor.detach().cpu().numpy())
            previous = torch.as_tensor(applied, dtype=torch.float32, device=dev)
            continue
        env.step(requested)
    return _episode_rows(env)


def _mean_iae(rows):
    return float(np.mean([row["IAE"] for row in rows])) if rows else float("nan")


def latent_recovery_metrics(model, batch, level, device="cpu"):
    """Report held-out R2/RMSE for each normalized latent system-signature component."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    history = batch["history"].to(dev)
    target = batch["privileged_z"].to(dev)
    with torch.no_grad():
        prediction = model(history)["estimated_z"]
    truth = target.detach().cpu().numpy()
    estimate = prediction.detach().cpu().numpy()
    residual = truth - estimate
    variance = np.square(truth - truth.mean(axis=0)).sum(axis=0)
    error = np.square(residual).sum(axis=0)
    r2 = np.where(variance > 1e-12, 1.0 - error / np.maximum(variance, 1e-12), np.nan)
    rmse = np.sqrt(np.square(residual).mean(axis=0))
    blocks = _FOPDT_SIGNATURE_BLOCKS if level in (0, 1) else _ODE_SIGNATURE_BLOCKS
    per_block = {}
    for index, name in enumerate(blocks):
        section = slice(index * 8, (index + 1) * 8)
        values = r2[section]
        finite = values[np.isfinite(values)]
        per_block[name] = {
            "mean_r2": float(finite.mean()) if finite.size else None,
            "mean_rmse": float(rmse[section].mean()),
            "per_output_r2": [float(value) if np.isfinite(value) else None for value in values],
        }
    finite_r2 = r2[np.isfinite(r2)]
    return {
        "samples": int(truth.shape[0]),
        "overall_mean_r2": float(finite_r2.mean()) if finite_r2.size else None,
        "overall_mean_rmse": float(rmse.mean()),
        "per_signature_block": per_block,
        "interpretation": "R2 describes normalized latent signatures, not direct physical-parameter certification",
    }


def _gap_closure(zero_rows, expert_rows, policy_rows):
    zero_iae, expert_iae, policy_iae = map(_mean_iae, (zero_rows, expert_rows, policy_rows))
    denominator = zero_iae - expert_iae
    if not np.isfinite(denominator) or denominator <= 1e-10:
        return {"value": None, "defined": False, "zero_IAE": zero_iae,
                "expert_IAE": expert_iae, "policy_IAE": policy_iae,
                "numerator_IAE": zero_iae - policy_iae,
                "denominator_IAE": denominator}
    return {"value": float((zero_iae - policy_iae) / denominator), "defined": True,
            "zero_IAE": zero_iae, "expert_IAE": expert_iae, "policy_IAE": policy_iae,
            "numerator_IAE": zero_iae - policy_iae,
            "denominator_IAE": denominator}


def _gap_closure_from_reference(reference_rows, expert_rows, policy_rows, reference_name):
    reference_iae, expert_iae, policy_iae = map(
        _mean_iae, (reference_rows, expert_rows, policy_rows))
    denominator = reference_iae - expert_iae
    numerator = reference_iae - policy_iae
    defined = np.isfinite(denominator) and denominator > 1e-10
    return {
        "value": float(numerator / denominator) if defined else None,
        "defined": bool(defined),
        "reference_controller": reference_name,
        "reference_IAE": reference_iae,
        "expert_IAE": expert_iae,
        "policy_IAE": policy_iae,
        "numerator_IAE": numerator,
        "denominator_IAE": denominator,
    }


def _overfit_pipeline_failed(overfit):
    return overfit.get("status") != "PASS"


def _paired_profile_gap(reference_rows, expert_rows, seed, resamples=2000):
    reference = {row["sensor_seed"]: row["IAE"] for row in reference_rows}
    expert = {row["sensor_seed"]: row["IAE"] for row in expert_rows}
    shared = sorted(set(reference).intersection(expert))
    if len(shared) < 2:
        return {"defined": False, "paired_noise_replicates": len(shared)}
    ref = np.asarray([reference[key] for key in shared], dtype=float)
    exp = np.asarray([expert[key] for key in shared], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(shared), size=(resamples, len(shared)))
    differences = (ref[indices] - exp[indices]).mean(axis=1)
    denominator = exp[indices].mean(axis=1)
    ratios = np.divide(ref[indices].mean(axis=1), denominator,
                       out=np.full(resamples, np.nan), where=denominator > 1e-12)
    ratios = ratios[np.isfinite(ratios)]
    return {
        "defined": bool(ratios.size),
        "paired_noise_replicates": len(shared),
        "gap_ci95": [float(np.quantile(differences, 0.025)),
                     float(np.quantile(differences, 0.975))],
        "ratio_ci95": [float(np.quantile(ratios, 0.025)),
                       float(np.quantile(ratios, 0.975))] if ratios.size else None,
        "bootstrap_resamples": int(resamples),
        "bootstrap_unit": "paired sensor-noise seed within profile",
    }


def _train_privileged(model, batch, epochs, seed, device):
    torch.manual_seed(int(seed))
    trainer = H4ThreePhaseTrainer(model, device=device, learning_rate=2e-3,
                                  imitation_weight=1.0, latent_weight=0.1)
    final = {}
    for _ in range(int(epochs)):
        final = trainer.privileged_imitation_update(batch)
    return trainer, final


def run_level_sanity(level, registry, seed=None, device="cpu", qualification=None,
                     environment_factory=None, expert_builder=None,
                     environment_kwargs=None, model_factory=None,
                     scenario_names=None, identifiability_reporter=None):
    """Run overfit, family, and DAgger checks in order; stop on the first failed gate."""
    if level not in (0, 1, 2):
        raise ValueError("level must be 0, 1, or 2")
    if level in (0, 1) and (not isinstance(qualification, dict)
                            or qualification.get("status") != "PASS"
                            or qualification.get("level") != level
                            or qualification.get("expert_registry_sha256") != registry["registry_sha256"]):
        return {"schema": "h4-learning-sanity-v2", "level": level,
                "status": "STOP_FAMILY_UNQUALIFIED",
                "qualification": qualification,
                "overfit_one_profile": {"status": "NOT_RUN"},
                "family_5_to_10_profiles": {"status": "NOT_RUN"},
                "dagger_vs_privileged": {"status": "NOT_RUN"}}
    if seed is None:
        seed = {0: 64_700_000, 1: 64_800_000, 2: 64_900_000}[level]
    environment_factory = environment_factory or H4RolloutEnvironment
    collector_expert_factory = (lambda env: expert_builder(env, "expert")) if expert_builder else expert_factory(registry)
    collector = H4RolloutCollector(collector_expert_factory, window=_WINDOW,
                                   environment_factory=environment_factory)

    def evaluate_controller(*args, **kwargs):
        kwargs.setdefault("environment_factory", environment_factory)
        kwargs.setdefault("expert_builder", expert_builder)
        kwargs.setdefault("environment_kwargs", environment_kwargs)
        return evaluate(*args, **kwargs)

    def create_model():
        return (model_factory() if model_factory is not None else
                H4CNN(window=_WINDOW, latent_dim=48, hidden=64, du_max=0.25))
    horizon = 140
    one_profile_seed = seed + level * 100_000
    scenario_names = tuple(scenario_names or SCENARIOS)
    if not scenario_names or any(name not in SCENARIOS and name not in {"S5"}
                                 for name in scenario_names):
        raise ValueError("scenario_names must contain supported sanity scenarios")
    one_scenario = [scenario_names[0]]
    family_count = SANITY_PROFILES
    family_scenarios = [scenario_names[index % len(scenario_names)]
                        for index in range(family_count)]
    one_train = {"profile_seed": one_profile_seed,
                 "disturbance_seed": seed + 101 + level * 100_000,
                 "sensor_seed": seed + 201 + level * 100_000}

    def collect_parameter_identifiability(model, phase, role):
        if identifiability_reporter is None:
            return None
        diagnostic_seed = seed + 800_000 + level * 100_000
        diagnostic_streams = {
            "profile_seed": diagnostic_seed,
            "disturbance_seed": diagnostic_seed + 1_000,
            "sensor_seed": diagnostic_seed + 2_000,
        }
        diagnostic_batch, telemetry = collector.collect(
            model, level, family_count, diagnostic_seed,
            adr_progress=SANITY_ADR_PROGRESS, phase=phase, device=device,
            split="validation", horizon=horizon, behavior="policy",
            seed_streams=diagnostic_streams, scenario_names=family_scenarios,
            setpoint_excitation=_sanity_setpoint_excitation(level),
            environment_kwargs=environment_kwargs)
        metrics = identifiability_reporter(
            model, diagnostic_batch, level, device=device,
            identification=(environment_kwargs or {}).get("identification"))
        metrics.update({"status": "REPORTED", "policy_role": role,
                        "split": "validation", "seed_streams": diagnostic_streams,
                        "collector": telemetry})
        return metrics

    overfit_model = create_model()
    overfit_batch, overfit_telemetry = collector.collect(
        overfit_model, level, 1, seed + level, adr_progress=SANITY_ADR_PROGRESS,
        phase="privileged", device=device, split="train", horizon=horizon,
        behavior="expert", seed_streams=one_train, scenario_names=one_scenario,
        setpoint_excitation=_sanity_setpoint_excitation(level),
        environment_kwargs=environment_kwargs)
    _, overfit_loss = _train_privileged(overfit_model, overfit_batch, OVERFIT_EPOCHS,
                                        seed + 10 + level, device)
    overfit_zero, overfit_fixed, overfit_expert, overfit_policy = [], [], [], []
    overfit_per_seed = []
    evaluation_sensor_seeds = []
    for replicate in range(20):
        sensor_seed = seed + 710_000 + level * 100_000 + replicate
        evaluation_sensor_seeds.append(sensor_seed)
        paired_one = dict(profile_seed=one_profile_seed,
                          disturbance_seed=one_train["disturbance_seed"],
                          sensor_seed=sensor_seed)
        common = dict(horizon=horizon, split="train",
                      setpoint_excitation=_sanity_setpoint_excitation(level))
        zero_rows = evaluate_controller(level, registry, seed + 1, 1, one_scenario, **paired_one,
                             controller="zero", **common)
        overfit_zero.extend(zero_rows)
        fixed_rows = []
        if level in (0, 1):
            fixed_rows = evaluate_controller(level, registry, seed + 1, 1, one_scenario, **paired_one,
                                 controller="fixed", **common)
            overfit_fixed.extend(fixed_rows)
        expert_rows = evaluate_controller(level, registry, seed + 1, 1, one_scenario, **paired_one,
                               controller="expert", **common)
        policy_rows = evaluate_controller(level, registry, seed + 1, 1, one_scenario, **paired_one,
                               controller="policy", model=overfit_model,
                               phase="privileged", device=device, **common)
        overfit_expert.extend(expert_rows)
        overfit_policy.extend(policy_rows)
        numerator = zero_rows[0]["IAE"] - policy_rows[0]["IAE"]
        denominator = zero_rows[0]["IAE"] - expert_rows[0]["IAE"]
        overfit_per_seed.append({
            "sensor_seed": sensor_seed,
            "IAE_zero": zero_rows[0]["IAE"],
            "IAE_fixed_PI": fixed_rows[0]["IAE"] if fixed_rows else None,
            "IAE_expert": expert_rows[0]["IAE"],
            "IAE_policy": policy_rows[0]["IAE"],
            "closure_numerator_IAE": numerator,
            "closure_denominator_IAE": denominator,
            "closure": numerator / denominator if denominator > 1e-10 else None,
            "policy_diverged": policy_rows[0]["diverged"],
        })
    overfit = _gap_closure(overfit_zero, overfit_expert, overfit_policy)
    overfit.update({"fixed_PI_IAE": _mean_iae(overfit_fixed) if overfit_fixed else None,
                    "evaluation_noise_replicates": len(evaluation_sensor_seeds),
                    "training_sensor_seed": one_train["sensor_seed"],
                    "evaluation_sensor_seeds": evaluation_sensor_seeds,
                    "per_noise_seed": overfit_per_seed,
                    "policy_IAE_numerator": overfit["zero_IAE"] - overfit["policy_IAE"],
                    "expert_IAE_denominator": overfit["denominator_IAE"]})
    overfit["threshold"] = 0.90
    overfit["divergences"] = sum(row["diverged"] for row in overfit_policy)
    overfit["training_loss"] = overfit_loss
    overfit["collector"] = overfit_telemetry
    overfit_identifiability = collect_parameter_identifiability(
        overfit_model, "privileged", "single_profile_privileged_policy")
    if overfit_identifiability is not None:
        overfit["parameter_identifiability"] = overfit_identifiability
    overfit["status"] = ("UNDEFINED" if not overfit["defined"] else
                          "PASS" if overfit["value"] >= 0.90 and overfit["divergences"] == 0
                          else "FAIL")
    result = {"schema": "h4-learning-sanity-v2", "level": level,
              "profile_split": "train", "adr_progress": SANITY_ADR_PROGRESS,
              "expert_registry_sha256": registry["registry_sha256"],
              "family_qualification": qualification,
              "thresholds": {"single_profile_gap_closure": 0.90,
                             "family_gap_closure": 0.70,
                             "dagger_retained_vs_privileged": 0.90,
                             "family_profiles": [5, 10],
                             "no_divergence": True},
              "overfit_one_profile": overfit,
              "parameter_identifiability": {
                  "privileged_overfit": overfit_identifiability or {"status": "NOT_RUN"},
                  "privileged_family": {"status": "NOT_RUN"},
                  "adapted_dagger": {"status": "NOT_RUN"},
              }}
    if _overfit_pipeline_failed(overfit):
        result.update(status="STOP_OVERFIT_" + overfit["status"],
                      family_5_to_10_profiles={"status": "NOT_RUN"},
                      dagger_vs_privileged={"status": "NOT_RUN"})
        return result

    family_profiles_seed = seed + 300_000 + level * 100_000
    family_disturbance_seed = seed + 301_000 + level * 100_000
    family_sensor_seed = seed + 302_000 + level * 100_000
    family_streams = {"profile_seed": family_profiles_seed,
                      "disturbance_seed": family_disturbance_seed,
                      "sensor_seed": family_sensor_seed}
    family_model = create_model()
    family_batch, family_telemetry = collector.collect(
        family_model, level, family_count, seed + 2 + level,
        adr_progress=SANITY_ADR_PROGRESS, phase="privileged", device=device,
        split="train", horizon=horizon, behavior="expert",
        seed_streams=family_streams, scenario_names=family_scenarios,
        setpoint_excitation=_sanity_setpoint_excitation(level),
        environment_kwargs=environment_kwargs)
    _, family_loss = _train_privileged(family_model, family_batch, FAMILY_EPOCHS,
                                       seed + 20 + level, device)
    family_eval_profile_seed = seed + 400_000 + level * 100_000
    family_eval = {"profile_seed": family_eval_profile_seed,
                   "disturbance_seed": seed + 401_000 + level * 100_000}

    def evaluate_family(controller, seed_offset, model=None, phase="adaptation"):
        rows = []
        for replicate in range(4):
            rows.extend(evaluate_controller(
                level, registry, seed + seed_offset + replicate, family_count,
                family_scenarios, **family_eval,
                sensor_seed=seed + 402_000 + level * 100_000 + replicate,
                horizon=horizon, controller=controller, model=model, phase=phase,
                device=device, split="validation",
                setpoint_excitation=_sanity_setpoint_excitation(level)))
        return rows

    family_zero = evaluate_family("zero", 30)
    family_expert = evaluate_family("expert", 40)
    family_fixed = evaluate_family("fixed", 50) if level in (0, 1) else []
    family_policy = evaluate_family("policy", 60, family_model, "privileged")
    family_reference = family_fixed if family_fixed else family_zero
    family_reference_name = "fixed_base_PI" if family_fixed else "zero_action"
    family_closure = _gap_closure_from_reference(
        family_reference, family_expert, family_policy, family_reference_name)
    family_divergences = sum(row["diverged"] for row in family_policy)
    def group_profile_rows(rows):
        grouped = {}
        for row in rows:
            grouped.setdefault(row["profile_id"], []).append(row)
        return grouped

    grouped_zero = group_profile_rows(family_zero)
    grouped_fixed = group_profile_rows(family_fixed)
    grouped_expert = group_profile_rows(family_expert)
    grouped_policy = group_profile_rows(family_policy)
    family_profile_table = []
    for profile_id in grouped_policy:
        zero_rows = grouped_zero[profile_id]
        fixed_rows = grouped_fixed.get(profile_id, [])
        expert_rows = grouped_expert[profile_id]
        policy_rows = grouped_policy[profile_id]
        reference_rows = fixed_rows if fixed_rows else zero_rows
        paired_gap = _paired_profile_gap(
            reference_rows, expert_rows, seed + int(profile_id[:8], 16))
        family_profile_table.append({
            "profile_id": profile_id,
            "scenario": policy_rows[0]["scenario"],
            "IAE_zero": _mean_iae(zero_rows),
            "IAE_fixed_PI": _mean_iae(fixed_rows) if fixed_rows else None,
            "IAE_expert": _mean_iae(expert_rows),
            "IAE_policy": _mean_iae(policy_rows),
            "policy_over_expert_IAE_ratio": (
                _mean_iae(policy_rows) / _mean_iae(expert_rows)
                if _mean_iae(expert_rows) > 1e-12 else None),
            "fixed_PI_minus_expert_IAE": _mean_iae(fixed_rows) - _mean_iae(expert_rows)
            if fixed_rows else None,
            "gap_denominator_reference_minus_expert": _mean_iae(reference_rows) - _mean_iae(expert_rows),
            "gap_numerator_reference_minus_policy": _mean_iae(reference_rows) - _mean_iae(policy_rows),
            "reference_vs_expert_uncertainty": paired_gap,
            "fixed_PI_divergence_fraction": float(np.mean([row["diverged"] for row in fixed_rows]))
            if fixed_rows else None,
            "expert_divergence_fraction": float(np.mean([row["diverged"] for row in expert_rows])),
            "policy_divergence_fraction": float(np.mean([row["diverged"] for row in policy_rows])),
        })
    family_closure.update({"threshold": 0.70, "profiles": family_count,
                           "reference_controller": family_reference_name,
                           "divergences": family_divergences, "training_loss": family_loss,
                           "collector": family_telemetry,
                           "fixed_PI_mean_IAE": _mean_iae(family_fixed) if family_fixed else None,
                           "policy_over_expert_IAE_ratio": (
                               _mean_iae(family_policy) / _mean_iae(family_expert)
                               if _mean_iae(family_expert) > 1e-12 else None),
                           "profile_results": family_profile_table})
    family_closure["status"] = ("UNDEFINED" if not family_closure["defined"] else
                                 "PASS" if family_closure["value"] >= 0.70 and family_divergences == 0
                                 else "FAIL")
    family_identifiability = collect_parameter_identifiability(
        family_model, "privileged", "family_privileged_policy")
    if family_identifiability is not None:
        family_closure["parameter_identifiability"] = family_identifiability
    result["family_5_to_10_profiles"] = family_closure
    if family_identifiability is not None:
        result["parameter_identifiability"]["privileged_family"] = family_identifiability
    if family_closure["status"] != "PASS":
        result.update(status="STOP_FAMILY_" + family_closure["status"],
                      dagger_vs_privileged={"status": "NOT_RUN"})
        return result
    if level == 2:
        mpc_rows = evaluate(level, registry, seed + 30, family_count, family_scenarios,
                            **family_eval, horizon=horizon, controller="mpc",
                            split="validation")
        result["exact_model_mpc_reference"] = {
            "mean_IAE": _mean_iae(mpc_rows),
            "mean_FA": float(np.mean([row["FA"] for row in mpc_rows])),
            "divergences": sum(row["diverged"] for row in mpc_rows),
            "profile_results": mpc_rows,
            "role": "model-informed reference; not the deployment expert policy",
        }
    privileged_rows = evaluate_family("policy", 70, family_model, "privileged")
    dagger_model = copy.deepcopy(family_model)
    dagger_trainer = H4ThreePhaseTrainer(
        dagger_model, device=device, learning_rate=1e-3,
        imitation_weight=1.0, latent_weight=0.1)
    dagger_rounds = []
    for round_index in range(DAGGER_ROUNDS):
        round_seed = seed + 500_000 + level * 100_000 + round_index
        dagger_batch, telemetry = collector.collect(
            dagger_model, level, family_count, round_seed,
            adr_progress=SANITY_ADR_PROGRESS, phase="adaptation", device=device,
            split="train", horizon=horizon, behavior="policy",
            seed_streams={"profile_seed": family_profiles_seed,
                          "disturbance_seed": round_seed + 1_000,
                          "sensor_seed": round_seed + 2_000},
            scenario_names=family_scenarios,
            setpoint_excitation=_sanity_setpoint_excitation(level),
            environment_kwargs=environment_kwargs)
        metrics = dagger_trainer.adaptation_update(dagger_batch)
        dagger_rounds.append({"round": round_index + 1, "training": metrics,
                              "rollout": telemetry})
    dagger_rows = evaluate_family("policy", 80, dagger_model, "adaptation")
    privileged_iae, dagger_iae = _mean_iae(privileged_rows), _mean_iae(dagger_rows)
    dagger_reference = family_fixed if family_fixed else family_zero
    dagger_reference_name = "fixed_base_PI" if family_fixed else "zero_action"
    dagger_reference_iae = _mean_iae(dagger_reference)
    privileged_gain = dagger_reference_iae - privileged_iae
    retained = ((dagger_reference_iae - dagger_iae) / privileged_gain
                if privileged_gain > 1e-10 else None)
    dagger_divergences = sum(row["diverged"] for row in dagger_rows)
    dagger = {"retained_improvement_vs_privileged": retained,
              "threshold": 0.90, "privileged_IAE": privileged_iae,
              "adapted_IAE": dagger_iae,
              "reference_controller": dagger_reference_name,
              "reference_IAE": dagger_reference_iae,
              "retention_numerator_IAE": dagger_reference_iae - dagger_iae,
              "retention_denominator_IAE": privileged_gain,
              "divergences": dagger_divergences, "rounds": dagger_rounds,
              "profile_results": dagger_rows}
    dagger["status"] = ("UNDEFINED" if retained is None else
                        "PASS" if retained >= 0.90 and dagger_divergences == 0
                        else "FAIL")
    dagger_identifiability = collect_parameter_identifiability(
        dagger_model, "adaptation", "adapted_dagger_policy")
    if dagger_identifiability is not None:
        dagger["parameter_identifiability"] = dagger_identifiability
        result["parameter_identifiability"]["adapted_dagger"] = dagger_identifiability
    if dagger["status"] != "PASS":
        diagnostic_seed = seed + 600_000 + level * 100_000
        diagnostic_batch, diagnostic_telemetry = collector.collect(
            dagger_model, level, family_count, diagnostic_seed,
            adr_progress=SANITY_ADR_PROGRESS, phase="adaptation", device=device,
            split="validation", horizon=horizon, behavior="policy",
            seed_streams={"profile_seed": family_eval_profile_seed,
                          "disturbance_seed": diagnostic_seed + 1_000,
                          "sensor_seed": diagnostic_seed + 2_000},
            scenario_names=family_scenarios,
            setpoint_excitation=_sanity_setpoint_excitation(level),
            environment_kwargs=environment_kwargs)
        dagger["identifiability"] = (identifiability_reporter(
            dagger_model, diagnostic_batch, level, device=device,
            identification=(environment_kwargs or {}).get("identification"))
            if identifiability_reporter else latent_recovery_metrics(
                dagger_model, diagnostic_batch, level, device=device))
        dagger["identifiability"]["collector"] = diagnostic_telemetry
    result["dagger_vs_privileged"] = dagger
    if overfit["status"] != "PASS":
        result["status"] = "STOP_OVERFIT_" + overfit["status"]
    elif family_closure["status"] != "PASS":
        result["status"] = "STOP_FAMILY_" + family_closure["status"]
    elif dagger["status"] != "PASS":
        result["status"] = "STOP_DAGGER_" + dagger["status"]
    else:
        result["status"] = "PASS"
    return result