"""Paired development/validation baselines on the full physical ODE plant.

This diagnostic is for ladder level 2 only. It has no final/holdout loader and
does not load CNN checkpoints or change production weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import h4_baselines as H4
from hybrid_controller import RLSAdaptivePID
import ode_regulators as R
import ode_scenarios as Sc
import plant_batch as PB
import plant_equations as O
from config import DELTA, G, IDLE_THRESHOLD, N_CONS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from tools.stage4_hybrid_benchmark import _true_k, nominal_rls_reference


PRODUCTS = tuple(name for name in O.PRODUCTS if name != O.NEW_PRODUCT)
SCENARIOS = ("S1", "S2", "S3", "S4")


def _profile_hash(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def sample_profiles(count, seed, strength=0.5):
    """Generate synthetic profile clusters from development product families."""
    if int(count) != count or count < 1:
        raise ValueError("profile count must be a positive integer")
    if not np.isfinite(strength) or strength < 0.0:
        raise ValueError("randomization strength must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    profiles = []
    for index in range(int(count)):
        product = PRODUCTS[index % len(PRODUCTS)]
        params = O.product_params(product, 1)
        if strength:
            params = O.randomize(params, rng, strength=strength)
        profiles.append({
            "profile_id": f"{product}:profile-{index:04d}",
            "product": product,
            "params": params,
            "sha256": _profile_hash(params),
        })
    return profiles


def _load_base_gains():
    path = Path(__file__).resolve().parents[1] / "tuned" / "pid_ode_profiles.json"
    if path.exists():
        profiles = json.loads(path.read_text(encoding="utf-8"))["products"]
        saved = profiles.get(O.BASE_PRODUCT)
        if saved is not None:
            return {key: np.asarray(saved[key], dtype=float) for key in ("kp", "ki", "kd")}
    tuned = R.tune_pid(O.BASE_PRODUCT, n_cand=128, seed=64_000_001)
    return {key: np.asarray(getattr(tuned, key), dtype=float) for key in ("kp", "ki", "kd")}


def _new_pid(gains, du_limit=0.25):
    return R.PID(gains["kp"], gains["ki"], gains["kd"], du_limit=du_limit)


def _settling_time(error, start):
    inside = np.all(np.abs(error[start:]) <= DELTA, axis=1)
    if len(inside) < N_CONS:
        return float(len(inside))
    settled = np.convolve(inside.astype(np.int8), np.ones(N_CONS, dtype=np.int8), mode="valid") == N_CONS
    found = np.flatnonzero(settled)
    return float(found[0]) if found.size else float(len(inside))


def _episode_metrics(env, disturbance, start):
    true_error = np.asarray(env.Y_TRUE[0], dtype=float)
    commands = np.asarray(env.U[0], dtype=float)
    measured_k = G + weighted_k(np.asarray(env.N[0], dtype=float) - G)
    true_k = _true_k(true_error)
    affected = np.max(np.abs(disturbance), axis=0) > 0.0
    quiet = ~affected
    if not quiet.any():
        false_alarm = 0.0
        false_alarm_episode = False
    else:
        quiet_commands = np.abs(commands[:, quiet]) > IDLE_THRESHOLD
        false_alarm = float(quiet_commands.mean())
        false_alarm_episode = bool(quiet_commands.any())
    window = true_error[start:]
    sign = np.sign(window[:min(5, len(window))].mean(axis=0)) if len(window) else np.zeros(8)
    overshoot = np.maximum(0.0, -sign * window)
    return {
        "IAE": float(np.abs(window).sum()),
        "static": float(np.abs(true_error[-min(20, len(true_error)):].mean(axis=0)).mean()),
        "Ts": _settling_time(true_error, start),
        "OS": float(overshoot.max()) if overshoot.size else 0.0,
        "FA": false_alarm,
        "FA_episode": false_alarm_episode,
        "max_abs_u": float(np.abs(commands).max()),
        "max_abs_du": float(np.abs(np.diff(commands, axis=0)).max()) if len(commands) > 1 else 0.0,
        "saturation_fraction": float((np.abs(commands) >= 1.0 - 1e-12).mean()),
        "K_measured_raw_exit": bool(np.any(np.abs(measured_k - G) > DELTA)),
        "K_true_raw_exit": bool(np.any(np.abs(true_k - G) > DELTA)),
        "diverged": bool(not np.isfinite(true_error).all() or np.abs(true_error).max() > 1e6),
    }


class _SlewLimitedODEMPC:
    """Apply common actuator/slew limits to the ODE MPC and its state estimate."""

    def __init__(self, model, du_limit=0.25):
        self.model = model
        self.du_limit = float(du_limit)

    def reset(self, batch_size):
        self.model.reset(batch_size)
        self.u = np.zeros((batch_size, 8), dtype=float)

    def act(self, measured, tick):
        index = min(int(tick), len(self.model.A) - 1)
        prior_state = self.model.dS.copy()
        proposed = self.model.act(measured, tick)
        applied = np.clip(proposed, self.u - self.du_limit, self.u + self.du_limit)
        applied = np.clip(applied, -1.0, 1.0)
        self.model.dS = prior_state @ self.model.A[index].T + applied @ self.model.Bm[index].T
        self.model.u = applied.copy()
        self.u = applied.copy()
        return applied


class _ODEEnsembleRobustMPC:
    """Finite-candidate scenario MPC using a frozen development-model ensemble.

    Each member proposes its finite-horizon MPC action. The applied action is
    selected by minimizing the worst one-step output prediction across the
    declared ensemble, then every member observer is advanced with that common
    applied action. This is a scenario-robust benchmark, not a global min-max
    optimality or stability certificate.
    """

    def __init__(self, profiles, horizon=5, moves=3, du_limit=0.25,
                 output_weight=1.0, command_weight=0.02, slew_weight=0.1):
        self.members = [
            _SlewLimitedODEMPC(
                R.MPC(profile["product"], Np=horizon, M=moves, P=profile["params"]),
                du_limit=du_limit,
            )
            for profile in profiles
        ]
        if not self.members:
            raise ValueError("robust ODE MPC requires a nonempty development ensemble")
        self.output_weight = float(output_weight)
        self.command_weight = float(command_weight)
        self.slew_weight = float(slew_weight)

    def reset(self, batch_size):
        for member in self.members:
            member.reset(batch_size)
        self.u = np.zeros((batch_size, 8), dtype=float)

    def act(self, measured, tick):
        batch_size = measured.shape[0]
        indices = [min(int(tick), len(member.model.A) - 1) for member in self.members]
        prior_states = [member.model.dS.copy() for member in self.members]
        candidates = np.stack([member.act(measured, tick) for member in self.members], axis=0)
        worst_cost = np.full((len(self.members), batch_size), -np.inf, dtype=float)

        for candidate_index in range(len(self.members)):
            candidate = candidates[candidate_index]
            model_costs = []
            for model_index, member in enumerate(self.members):
                model = member.model
                index = indices[model_index]
                next_index = min(index + 1, len(model.C) - 1)
                next_state = (prior_states[model_index] @ model.A[index].T
                              + candidate @ model.Bm[index].T)
                predicted_output = next_state @ model.C[next_index].T + model.d
                tracking = self.output_weight * np.mean(predicted_output ** 2, axis=1)
                command_cost = self.command_weight * np.mean(candidate ** 2, axis=1)
                slew_cost = self.slew_weight * np.mean((candidate - self.u) ** 2, axis=1)
                model_costs.append(tracking + command_cost + slew_cost)
            worst_cost[candidate_index] = np.max(np.stack(model_costs, axis=0), axis=0)

        chosen_index = np.argmin(worst_cost, axis=0)
        batch_indices = np.arange(batch_size)
        applied = candidates[chosen_index, batch_indices]
        applied = np.clip(applied, self.u - self.members[0].du_limit,
                          self.u + self.members[0].du_limit)
        applied = np.clip(applied, -1.0, 1.0)

        for model_index, member in enumerate(self.members):
            model = member.model
            index = indices[model_index]
            model.dS = (prior_states[model_index] @ model.A[index].T
                        + applied @ model.Bm[index].T)
            model.u = applied.copy()
            member.u = applied.copy()
        self.u = applied.copy()
        return applied


def _simulate(params, disturbance, noise, controller, start):
    env = PB.PlantBatch(params, disturbance[None, :, :], noise[None, :, :])
    controller.reset(1)
    commands = np.zeros((T_TOTAL, 8), dtype=float)
    for tick in range(T_TOTAL):
        commands[tick] = controller.act(env.N[:, tick], tick)[0]
        env.step(commands[tick:tick + 1])
    return _episode_metrics(env, disturbance, start)


def _controller_factories(profile, gains, unified_gains, rls_reference, include_mpc,
                          mpc_horizon, mpc_moves, pid_candidates, development_profiles):
    product, params = profile["product"], profile["params"]
    tuning_seed = 64_000_000 + int(profile["sha256"][:8], 16) % 100_000
    matched = R.tune_pid_for_params(params, n_cand=pid_candidates, seed=tuning_seed)
    matched_gains = {key: np.asarray(getattr(matched, key), dtype=float)
                     for key in ("kp", "ki", "kd")}
    factories = {
        "pid_shaft_fixed": lambda: _new_pid(gains),
        "pid_unified_cmaes": lambda: _new_pid(unified_gains),
        "pid_retuned_matched": lambda: _new_pid(matched_gains),
        "rls_pid": lambda: RLSAdaptivePID(
            _new_pid(gains), rls_reference, forgetting_factor=0.99,
            scale_bounds=(0.5, 2.0), adaptation_deadband=0.12),
    }
    if include_mpc:
        factories["mpc_robust_ensemble"] = lambda: _ODEEnsembleRobustMPC(
            development_profiles, horizon=mpc_horizon, moves=mpc_moves)
        factories["mpc_matched_model"] = lambda: _SlewLimitedODEMPC(R.MPC(
            product, Np=mpc_horizon, M=mpc_moves, P=params))
    return factories, matched_gains


def run_benchmark(n_development=4, n_validation=2, replicates=2,
                  seed=63_000_000, expert_seed=64_000_000,
                  validation_seed=62_000_000, validation_noise_seed=62_100_000,
                  cma_iterations=2, cma_population=4, pid_candidates=64,
                  include_mpc=True, mpc_horizon=5, mpc_moves=3,
                  scenarios=SCENARIOS):
    """Tune on nominal development families; evaluate only fresh validation profiles."""
    if n_development < 1 or n_validation < 1 or replicates < 1:
        raise ValueError("development, validation, and replicate counts must be positive")
    if not scenarios or any(name not in SCENARIOS for name in scenarios):
        raise ValueError("scenarios must be a nonempty subset of S1-S4")
    if int(replicates) != replicates or int(pid_candidates) != pid_candidates or pid_candidates < 1:
        raise ValueError("replicates and PID candidate count must be positive integers")
    if int(cma_iterations) != cma_iterations or cma_iterations < 1:
        raise ValueError("CMA-ES iterations must be a positive integer")
    if int(cma_population) != cma_population or cma_population < 4:
        raise ValueError("CMA-ES population must be an integer of at least four")

    development = sample_profiles(n_development, seed, strength=0.35)
    validation = sample_profiles(n_validation, validation_seed, strength=0.65)
    fixed_gains = _load_base_gains()
    unified = H4.tune_unified_ode_pid_cmaes(
        products=list(PRODUCTS), seed=expert_seed + 1,
        max_iterations=cma_iterations, population_size=cma_population,
        horizon=T_TOTAL,
        profile_params=[{"product": profile["product"], "params": profile["params"]}
                        for profile in development])
    unified_gains = {key: np.asarray(getattr(unified, key), dtype=float)
                     for key in ("kp", "ki", "kd")}
    rls_reference = nominal_rls_reference(O.product_params(O.BASE_PRODUCT, 1), seed=expert_seed + 2)

    rows = []
    matched_pid_targets = []
    for profile in validation:
        factories, matched_gains = _controller_factories(
            profile, fixed_gains, unified_gains, rls_reference, include_mpc,
            mpc_horizon, mpc_moves, pid_candidates, development)
        matched_pid_targets.append({
            "profile_id": profile["profile_id"],
            "profile_sha256": profile["sha256"],
            "gains": {key: value.tolist() for key, value in matched_gains.items()},
        })
        # Matched tuning is an oracle/reference: it knows the validation model,
        # and its tuning episodes are separate from the paired evaluation seeds.
        controllers = {name: factory() for name, factory in factories.items()}
        for scenario_name in scenarios:
            disturbance = Sc.scenario(scenario_name, T=T_TOTAL)[0]
            nz = np.flatnonzero(np.max(np.abs(disturbance), axis=1) > 0.0)
            start = int(nz[0]) if nz.size else T_START
            for replicate in range(replicates):
                eval_seed = (validation_noise_seed
                             + int(profile["sha256"][:8], 16) % 100_000 + replicate)
                noise = np.random.default_rng(eval_seed).standard_normal((T_TOTAL, 8))
                for controller_name, controller in controllers.items():
                    result = _simulate(profile["params"], disturbance, noise,
                                       controller, start)
                    rows.append({
                        "split": "validation",
                        "profile_id": profile["profile_id"],
                        "profile_sha256": profile["sha256"],
                        "product": profile["product"],
                        "scenario": scenario_name,
                        "replicate": replicate,
                        "seed": int(eval_seed),
                        "controller": controller_name,
                        **result,
                    })

    summary = []
    for scenario_name in scenarios:
        for controller_name in dict.fromkeys(row["controller"] for row in rows):
            cell = [row for row in rows if row["scenario"] == scenario_name
                    and row["controller"] == controller_name]
            summary.append({
                "scenario": scenario_name,
                "controller": controller_name,
                "profile_clusters": len({row["profile_id"] for row in cell}),
                "episodes": len(cell),
                "mean_IAE": float(np.mean([row["IAE"] for row in cell])),
                "mean_static": float(np.mean([row["static"] for row in cell])),
                "mean_Ts": float(np.mean([row["Ts"] for row in cell])),
                "mean_OS": float(np.mean([row["OS"] for row in cell])),
                "mean_FA": float(np.mean([row["FA"] for row in cell])),
                "divergences": int(sum(row["diverged"] for row in cell)),
                "raw_K_measured_exit_episodes": int(sum(row["K_measured_raw_exit"] for row in cell)),
                "raw_K_true_exit_episodes": int(sum(row["K_true_raw_exit"] for row in cell)),
            })

    return {
        "schema": "h4-full-ode-baseline-v1",
        "protocol_status": "development/validation diagnostic; author DRAFT, supervisor approval pending",
        "level": 2,
        "plant": "plant_equations.PlantBatch; physical parameters are synthetic and uncalibrated",
        "seed": int(seed),
        "seed_blocks": {"development_profiles": int(seed), "expert_design": int(expert_seed),
                        "validation_profiles": int(validation_seed),
                        "validation_rollout_noise": int(validation_noise_seed)},
        "split_policy": "CMA-ES on declared development product families; separate expert-design, validation-profile and paired validation-noise streams; no final/holdout API",
        "budgets": {"development_profiles": len(development), "validation_profiles": len(validation),
                    "replicates_per_profile_scenario": int(replicates),
                    "cma_iterations": int(cma_iterations), "cma_population": int(cma_population),
                    "matched_pid_candidates": int(pid_candidates),
                    "mpc_horizon": int(mpc_horizon), "mpc_moves": int(mpc_moves)},
        "development_profiles": [{"profile_id": profile["profile_id"],
                                   "product": profile["product"],
                                   "sha256": profile["sha256"]} for profile in development],
        "validation_profiles": [{"profile_id": profile["profile_id"],
                                  "product": profile["product"],
                                  "sha256": profile["sha256"]} for profile in validation],
        "matched_pid_targets": matched_pid_targets,
        "tuning": {"pid_shaft_fixed": {key: value.tolist() for key, value in fixed_gains.items()},
                   "pid_unified_cmaes": {"kp": unified.kp.tolist(), "ki": unified.ki.tolist(),
                                         "kd": unified.kd.tolist(), "objective": float(unified.objective),
                                         "evaluations": int(unified.evaluations)}},
        "rows": rows,
        "summary": summary,
        "limitations": [
            "This is a small validation diagnostic, not a population certificate; independent units are profile clusters, not rollout seeds.",
            "The matched PID and matched MPC know the validation model and are oracle references, not deployment candidates.",
            "The full-ODE MPC comparators are nominal-model and matched-model MPC; robust scenario MPC is evaluated only on FOPDT levels 0/1.",
            "No CNN candidate is available or loaded; this run evaluates baselines only.",
            "Raw K excursions are reported without recalibrating the official gate or EWMA shadow protocol.",
            "No final/control profiles, production checkpoint, or training path is accessed.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-profiles", type=int, default=4)
    parser.add_argument("--validation-profiles", type=int, default=2)
    parser.add_argument("--replicates", type=int, default=2)
    parser.add_argument("--seed", type=int, default=63_000_000)
    parser.add_argument("--expert-seed", type=int, default=64_000_000)
    parser.add_argument("--validation-seed", type=int, default=62_000_000)
    parser.add_argument("--validation-noise-seed", type=int, default=62_100_000)
    parser.add_argument("--cma-iterations", type=int, default=12)
    parser.add_argument("--cma-population", type=int, default=8)
    parser.add_argument("--pid-candidates", type=int, default=64)
    parser.add_argument("--mpc-horizon", type=int, default=5)
    parser.add_argument("--mpc-moves", type=int, default=3)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--skip-mpc", action="store_true", help="fast smoke path without frozen-ODE MPC construction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    scenarios = tuple(value.strip() for value in args.scenarios.split(",") if value.strip())
    report = run_benchmark(
        n_development=args.development_profiles,
        n_validation=args.validation_profiles,
        replicates=args.replicates,
        seed=args.seed,
        expert_seed=args.expert_seed,
        validation_seed=args.validation_seed,
        validation_noise_seed=args.validation_noise_seed,
        cma_iterations=args.cma_iterations,
        cma_population=args.cma_population,
        pid_candidates=args.pid_candidates,
        include_mpc=not args.skip_mpc,
        mpc_horizon=args.mpc_horizon,
        mpc_moves=args.mpc_moves,
        scenarios=scenarios,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {len(report['rows'])} paired controller episodes to {args.output}")
    for row in report["summary"]:
        print(f"{row['scenario']:>2} {row['controller']:<24} IAE={row['mean_IAE']:.4f} "
              f"static={row['mean_static']:.4f} FA={row['mean_FA']:.4f} "
              f"raw-K exits={row['raw_K_measured_exit_episodes']}/{row['episodes']}")
    print("No CNN training/checkpoint loading, final-holdout access, or production-weight changes were performed.")


if __name__ == "__main__":
    main()