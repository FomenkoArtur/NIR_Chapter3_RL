"""Paired development/validation benchmark for the H4 plant-controller ladder.

This module deliberately has no final/holdout loader. Controller tuning uses
only a reproducible development ensemble; validation profiles and rollout
seeds are sampled independently and every controller sees identical episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import h4_baselines as B
import plant_fopdt as F
from config import DELTA, G, IDLE_THRESHOLD, N_CONS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k

SCENARIOS = ("S1", "S2", "S3", "S4")
DISTURBED_CHANNEL = {"S1": 0, "S2": 5, "S3": 7, "S4": None}


def scenario_bank(horizon=T_TOTAL, start=None):
    """Return fixed, normalized FOPDT disturbances and event ticks for S1-S4."""
    horizon = int(horizon)
    start = min(int(T_START if start is None else start), horizon - 1)
    if horizon < 2 or start < 0 or start >= horizon:
        raise ValueError("horizon must be >= 2 and start must be inside the episode")
    return {
        "S1": (F.disturbance_profile("ramp", 0.45, start, horizon, 0), start),
        "S2": (F.disturbance_profile("pulse", 0.80, start, horizon, 5), start),
        "S3": (F.disturbance_profile("step", 0.45, start, horizon, 7), start),
        "S4": (F.disturbance_profile("quiet", 0.0, 0, horizon, 0), 0),
    }


def _repeat_params(params, repeats):
    return {key: np.repeat(np.asarray(value), repeats, axis=0) for key, value in params.items()}


def _single_profile(params, index):
    return {key: np.asarray(value)[index:index + 1].copy() for key, value in params.items()}


def _make_design_data(params, noise_rng, horizon, start):
    bank = scenario_bank(horizon, start)
    disturbances = np.tile(np.stack([bank[name][0] for name in SCENARIOS]), (params["K"].shape[0], 1, 1))
    tiled = _repeat_params(params, len(SCENARIOS))
    noise = noise_rng.standard_normal(disturbances.shape)
    return tiled, disturbances, noise


def _tuning_dict(tuning):
    return {"kp": tuning.kp.tolist(), "ki": tuning.ki.tolist(), "kd": tuning.kd.tolist(),
            "objective": float(tuning.objective), "evaluations": int(tuning.evaluations)}


def _pid_factory(tuning):
    return lambda: B.FOPDTPID(tuning.kp, tuning.ki, tuning.kd)


def _profile_hash(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _settling_time(y, start, horizon):
    tail = np.all(np.abs(y[start:]) <= DELTA, axis=1)
    if len(tail) < N_CONS:
        return float(horizon - start)
    settled = np.convolve(tail.astype(np.int8), np.ones(N_CONS, dtype=np.int8), mode="valid") == N_CONS
    found = np.flatnonzero(settled)
    return float(found[0]) if found.size else float(horizon - start)


def episode_metrics(result, disturbance, start):
    """Compute paired process, command, and raw/true dynamic-K diagnostics."""
    y_true = np.asarray(result["Y_TRUE"], dtype=float)[0]
    y_measured = np.asarray(result["Y_MEASURED"], dtype=float)[0]
    command = np.asarray(result["U"], dtype=float)[0]
    disturbance = np.asarray(disturbance, dtype=float)
    horizon = len(y_true)
    active = np.max(np.abs(disturbance), axis=0) > 0.0
    quiet = ~active
    from_tick = min(max(int(start), 0), horizon - 1)
    true_k = weighted_k(0.5 + 0.5 * y_true, start=0)
    measured_k = weighted_k(0.5 + 0.5 * y_measured, start=0)
    low, high = G - DELTA, G + DELTA
    if quiet.any():
        false_alarm = float(np.mean(np.abs(command[:, quiet]) > IDLE_THRESHOLD))
    else:
        false_alarm = 0.0
    finite = bool(np.isfinite(y_true).all() and np.isfinite(y_measured).all() and np.isfinite(command).all())
    return {
        "IAE": float(np.abs(y_true[from_tick:]).sum()),
        "static": float(np.abs(y_true[-min(20, horizon):]).mean()),
        "Ts": _settling_time(y_true, from_tick, horizon),
        "OS": float(np.maximum(-np.sign(y_true[from_tick:from_tick + 5].mean(axis=0))
                                * y_true[from_tick + 5:], 0.0).max()) if horizon > from_tick + 5 else 0.0,
        "FA": false_alarm,
        "max_abs_u": float(np.max(np.abs(command))) if command.size else 0.0,
        "saturation_fraction": float(np.mean(np.abs(command) >= 1.0 - 1e-9)),
        "max_abs_du": float(np.max(np.abs(np.diff(command, axis=0)))) if horizon > 1 else 0.0,
        "K_true_raw_exit": bool(np.any((true_k < low) | (true_k > high))),
        "K_measured_raw_exit": bool(np.any((measured_k < low) | (measured_k > high))),
        "K_true": true_k.tolist(),
        "K_measured": measured_k.tolist(),
        "diverged": bool(not finite or np.max(np.abs(y_true)) > 1e6),
    }


def run_baseline_benchmark(*, level=0, n_development=8, n_validation=4,
                           seed=63_000_000, expert_seed=64_000_000,
                           validation_seed=62_000_000,
                           horizon=T_TOTAL, start=None, cma_iterations=12, cma_population=8,
                           mpc_horizon=6, mpc_iterations=12):
    """Tune baselines on development data and evaluate paired S1-S4 episodes.

    The returned validation outcomes are development diagnostics, not the
    preregistered final certificate. ``level=0`` is independent FOPDT and
    ``level=1`` adds bounded cross-channel coupling. Level 2 remains the
    existing full ``plant_equations`` path and is not silently approximated.
    """
    if level not in (0, 1):
        raise ValueError("this benchmark supports FOPDT levels 0/1; level 2 uses plant_equations")
    if min(n_development, n_validation, cma_iterations, cma_population, mpc_horizon, mpc_iterations) < 1:
        raise ValueError("profile counts and optimizer/controller budgets must be positive")
    horizon = int(horizon)
    start_tick = min(int(T_START if start is None else start), horizon - 1)
    design_rng = np.random.default_rng(seed)
    design_profiles = F.sample_params(design_rng, n_development, level=level, split="train", adr_progress=1.0)
    expert_rng = np.random.default_rng(expert_seed)
    design_params, design_disturbances, design_noise = _make_design_data(
        design_profiles, expert_rng, horizon, start_tick)

    # Nominal-product PID is the fixed-transfer baseline; unified PID is
    # optimized once on the predeclared development ensemble.
    nominal = F.product_params("nominal", len(SCENARIOS))
    bank = scenario_bank(horizon, start_tick)
    nominal_disturbances = np.stack([bank[name][0] for name in SCENARIOS])
    nominal_noise = expert_rng.standard_normal(nominal_disturbances.shape)
    fixed_tuning = B.tune_pid_cmaes(nominal, nominal_disturbances, nominal_noise,
                                    seed=expert_seed + 1, max_iterations=cma_iterations,
                                    population_size=cma_population)
    unified_tuning = B.tune_pid_cmaes(design_params, design_disturbances, design_noise,
                                      seed=expert_seed + 2, max_iterations=cma_iterations,
                                      population_size=cma_population)
    robust_models = [_single_profile(design_profiles, idx)
                     for idx in range(min(n_development, 4))]

    validation_rng = np.random.default_rng(validation_seed)
    validation_expert_rng = np.random.default_rng(expert_seed + 10_000)
    validation_noise_root = 62_100_000
    validation_profiles = F.sample_params(validation_rng, n_validation, level=level, split="validation")
    rows = []
    for profile_index in range(n_validation):
        profile = _single_profile(validation_profiles, profile_index)
        profile_hash = _profile_hash(profile)
        # Matched PID tuning sees a separate deterministic disturbance/noise
        # bank for this known object; evaluation below uses a different seed.
        matched_params = _repeat_params(profile, len(SCENARIOS))
        matched_noise = validation_expert_rng.standard_normal(nominal_disturbances.shape)
        matched_tuning = B.tune_pid_cmaes(matched_params, nominal_disturbances, matched_noise,
                                          seed=expert_seed + 10_001 + profile_index,
                                          max_iterations=cma_iterations,
                                          population_size=cma_population)
        factories = {
            "pid_nominal_fixed": _pid_factory(fixed_tuning),
            "pid_unified_cmaes": _pid_factory(unified_tuning),
            "pid_retuned_matched": _pid_factory(matched_tuning),
            "rls_pid": lambda: B.FOPDTRLSAdaptivePID(_pid_factory(fixed_tuning)()),
            "mpc_robust_ensemble": lambda: B.FOPDTRobustMPC(
                robust_models, horizon=mpc_horizon, iterations=mpc_iterations),
            "mpc_matched": lambda: B.FOPDTRobustMPC(
                [profile], horizon=mpc_horizon, iterations=mpc_iterations, worst_case_weight=0.0),
        }
        for scenario_name in SCENARIOS:
            disturbance, event_tick = bank[scenario_name]
            for rollout in range(2):
                rollout_seed = (validation_noise_root + profile_index * 1_000
                                + SCENARIOS.index(scenario_name) * 2 + rollout)
                noise = np.random.default_rng(rollout_seed).standard_normal((1, horizon, F.N_X))
                for controller_name, factory in factories.items():
                    controller = factory()
                    result = B.simulate_fopdt(profile, disturbance[None, ...], noise, controller)
                    row = {
                        "level": level,
                        "profile_index": profile_index,
                        "profile_sha256": profile_hash,
                        "scenario": scenario_name,
                        "seed": rollout_seed,
                        "controller": controller_name,
                    }
                    row.update(episode_metrics(result, disturbance, event_tick))
                    rows.append(row)

    summary = []
    for controller_name in factories:
        for scenario_name in SCENARIOS:
            cell = [row for row in rows if row["controller"] == controller_name and row["scenario"] == scenario_name]
            summary.append({
                "controller": controller_name,
                "scenario": scenario_name,
                "n_profile_seed_pairs": len(cell),
                "mean_IAE": float(np.mean([row["IAE"] for row in cell])),
                "mean_static": float(np.mean([row["static"] for row in cell])),
                "mean_Ts": float(np.mean([row["Ts"] for row in cell])),
                "mean_FA": float(np.mean([row["FA"] for row in cell])),
                "divergences": int(sum(row["diverged"] for row in cell)),
                "raw_K_measured_exit_episodes": int(sum(row["K_measured_raw_exit"] for row in cell)),
                "raw_K_true_exit_episodes": int(sum(row["K_true_raw_exit"] for row in cell)),
            })
    return {
        "schema": "h4-baseline-benchmark-v1",
        "protocol_status": "development diagnostic; author DRAFT, supervisor approval pending",
        "level": level,
        "horizon": horizon,
        "seed": int(seed),
        "seed_blocks": {"development_profiles": int(seed), "expert_design": int(expert_seed),
                        "validation_profiles": int(validation_seed),
                        "validation_rollout_noise": validation_noise_root},
        "split_policy": "CMA-ES tuning: train/development only; evaluation: fresh validation profiles and paired rollout seeds",
        "budgets": {"development_profiles": n_development, "validation_profiles": n_validation,
                    "cma_iterations": cma_iterations, "cma_population": cma_population,
                    "mpc_horizon": mpc_horizon, "mpc_iterations": mpc_iterations},
        "tuning": {"pid_nominal_fixed": _tuning_dict(fixed_tuning),
                   "pid_unified_cmaes": _tuning_dict(unified_tuning)},
        "rows": rows,
        "summary": summary,
        "limitations": [
            "Only FOPDT levels 0/1 are evaluated here; level 2 requires the full plant_equations benchmark path.",
            "The two rollout seeds per profile/scenario are a smoke-sized paired sample, not a population certificate.",
            "K excursions are raw diagnostics; this script does not calibrate or replace the official raw-K gate or EWMA shadow protocol.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--development-profiles", type=int, default=8)
    parser.add_argument("--validation-profiles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=63_000_000)
    parser.add_argument("--expert-seed", type=int, default=64_000_000)
    parser.add_argument("--validation-seed", type=int, default=62_000_000)
    parser.add_argument("--horizon", type=int, default=T_TOTAL)
    parser.add_argument("--cma-iterations", type=int, default=12)
    parser.add_argument("--cma-population", type=int, default=8)
    parser.add_argument("--mpc-horizon", type=int, default=6)
    parser.add_argument("--mpc-iterations", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_baseline_benchmark(
        level=args.level, n_development=args.development_profiles,
        n_validation=args.validation_profiles, seed=args.seed,
        expert_seed=args.expert_seed, validation_seed=args.validation_seed,
        horizon=args.horizon, cma_iterations=args.cma_iterations,
        cma_population=args.cma_population, mpc_horizon=args.mpc_horizon,
        mpc_iterations=args.mpc_iterations,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {len(report['rows'])} paired controller episodes to {args.output}")
    for item in report["summary"]:
        print(f"{item['scenario']:>2} {item['controller']:<24} IAE={item['mean_IAE']:.4f} "
              f"static={item['mean_static']:.4f} FA={item['mean_FA']:.4f} "
              f"raw-K exits={item['raw_K_measured_exit_episodes']}/{item['n_profile_seed_pairs']}")


if __name__ == "__main__":
    main()
