"""Development-only CMA-ES search for a high-IAE FOPDT profile.

No holdout/final profile can be sampled. Search results are diagnostics for the
declared synthetic family, not a population certificate or a robustness proof.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import h4_baselines as B
import plant_fopdt as F
from tools.benchmark_h4_baselines import SCENARIOS, scenario_bank


def _profile_from_vector(vector, level, seed):
    rng = np.random.default_rng(seed)
    gain_ratio, tau_ratio = np.exp(vector[:2])
    delay, actuator_lag, coupling_strength, noise_multiplier, bias_scale = vector[2:]
    channel_gain = np.exp(rng.uniform(-0.04, 0.04, F.N_X))
    channel_tau = np.exp(rng.uniform(-0.04, 0.04, F.N_X))
    params = {
        "K": np.clip(F.BASE_GAIN * gain_ratio * channel_gain,
                     F.BASE_GAIN * F.FAMILY_GAIN_RANGE[0],
                     F.BASE_GAIN * F.FAMILY_GAIN_RANGE[1])[None, :],
        "tau": np.clip(F.BASE_TAU * tau_ratio * channel_tau,
                       F.BASE_TAU * F.FAMILY_TAU_RANGE[0],
                       F.BASE_TAU * F.FAMILY_TAU_RANGE[1])[None, :],
        "theta": np.full((1, F.N_X), float(delay), dtype=float),
        "actuator_tau": np.full((1, F.N_X), actuator_lag),
        "coupling": np.broadcast_to(np.eye(F.N_X), (1, F.N_X, F.N_X)).copy(),
        "sensor_bias": np.sign(rng.standard_normal((1, F.N_X))) * bias_scale,
        "sensor_ar": np.full((1, F.N_X), 0.65),
        "sensor_quantization": np.full((1, F.N_X), 0.02),
        "sensor_noise_multiplier": np.full(1, noise_multiplier),
    }
    if level == 1:
        for row in range(F.N_X):
            direction = rng.uniform(-1.0, 1.0, F.N_X)
            direction[row] = 0.0
            norm = np.abs(direction).sum()
            if norm:
                params["coupling"][0, row] += direction * coupling_strength / norm
    F.validate_params(params)
    return params


def _parameter_hash(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(value.tobytes())
    return digest.hexdigest()


class _FOPDTH4Adapter:
    def __init__(self, runner):
        self.runner = runner

    def reset(self, batch_size):
        self.runner.reset(batch_size)

    def act(self, measured_error, t=0):
        measured_n = np.clip(0.5 + 0.5 * np.asarray(measured_error), 0.0, 1.0)
        return self.runner.act(measured_n, t)


def _controller_factory(name, development_ensemble, checkpoint=None, device="cpu"):
    if name == "fixed_pid":
        return lambda: B.FOPDTPID(kp=0.6, ki=0.05, kd=0.0)
    if name == "rls_pid":
        return lambda: B.FOPDTRLSAdaptivePID(B.FOPDTPID(kp=0.6, ki=0.05, kd=0.0))
    if name == "robust_mpc":
        return lambda: B.FOPDTRobustMPC(development_ensemble, horizon=5, iterations=10)
    if name == "h4_cnn":
        if checkpoint is None:
            raise ValueError("an H4 checkpoint path is required for h4_cnn worst-case search")
        from h4_policy import build_h4_runner

        return lambda: _FOPDTH4Adapter(build_h4_runner(checkpoint, device=device))
    raise ValueError(f"unsupported controller: {name}")


def search_worst_case(level=0, seed=64000, max_evaluations=128, population_size=8,
                      controller_name="fixed_pid", horizon=140, checkpoint=None,
                      device="cpu"):
    """Search continuous profile factors while keeping every candidate in development bounds."""
    try:
        import cma
    except ImportError as error:
        raise RuntimeError("worst-case CMA-ES requires the declared cma package") from error
    if level not in (0, 1):
        raise ValueError("worst-case FOPDT search supports development levels 0 and 1 only")
    if int(max_evaluations) != max_evaluations or max_evaluations < population_size:
        raise ValueError("max_evaluations must be an integer at least as large as population_size")
    if int(population_size) != population_size or population_size < 4:
        raise ValueError("population_size must be an integer of at least four")
    if int(horizon) != horizon or horizon < 40:
        raise ValueError("horizon must be an integer of at least 40 ticks for S1-S3")

    design_rng = np.random.default_rng(seed)
    development_ensemble = [F.sample_params(design_rng, 1, level=level, split="development")
                            for _ in range(4)]
    make_controller = _controller_factory(controller_name, development_ensemble,
                                          checkpoint=checkpoint, device=device)
    bank = scenario_bank(horizon)
    fixed_noise = {name: np.random.default_rng(seed + 100 + index).standard_normal(
        (1, horizon, F.N_X)) for index, name in enumerate(SCENARIOS)}
    # Seven optimized profile-level coordinates: gain, tau, delay, actuator
    # lag, coupling magnitude, noise multiplier, and sensor bias magnitude.
    lower = [np.log(F.FAMILY_GAIN_RANGE[0]), np.log(F.FAMILY_TAU_RANGE[0]),
             F.FAMILY_THETA_RATIO_RANGE[0], 0.0, 0.0, 0.5, 0.0]
    upper = [np.log(F.FAMILY_GAIN_RANGE[1]), np.log(F.FAMILY_TAU_RANGE[1]),
             F.FAMILY_THETA_RATIO_RANGE[1], 1.5, 0.20, 1.5, 0.02]
    initial = [0.0, 0.0, 1.0, 0.5, 0.05, 1.0, 0.01]
    effective_budget = (int(max_evaluations) // int(population_size)) * int(population_size)
    options = {
        "seed": int(seed), "popsize": int(population_size),
        "maxiter": effective_budget // int(population_size), "bounds": [lower, upper],
        "verbose": -9, "verb_log": 0, "verb_disp": 0,
    }
    strategy = cma.CMAEvolutionStrategy(initial, 0.35, options)
    history = []

    def objective(candidate):
        params = _profile_from_vector(candidate, level, seed + 2)
        F.validate_params(params)
        controller = make_controller()
        scenario_iaes = {}
        for scenario_name in ("S1", "S2", "S3"):
            disturbance, start = bank[scenario_name]
            result = B.simulate_fopdt(params, disturbance[None, :, :],
                                      fixed_noise[scenario_name], controller)
            y = result["Y_TRUE"][0, start:]
            scenario_iaes[scenario_name] = float(np.abs(y).sum())
        score = float(np.mean(list(scenario_iaes.values())))
        history.append({"score": score, "scenario_IAE": scenario_iaes,
                        "profile_sha256": _parameter_hash(params),
                        "vector": np.asarray(candidate, dtype=float).tolist()})
        return -score

    while not strategy.stop():
        candidates = strategy.ask()
        values = [objective(candidate) for candidate in candidates]
        strategy.tell(candidates, values)

    best = min(history, key=lambda row: -row["score"])
    result = {
        "schema": "h4-development-worst-case-v1",
        "protocol_status": "development-only diagnostic; no final/control profiles",
        "level": int(level), "controller": controller_name,
        "checkpoint_sha256": (_parameter_hash({"checkpoint": np.frombuffer(
            Path(checkpoint).read_bytes(), dtype=np.uint8)}) if checkpoint is not None else None),
        "seed": int(seed), "max_evaluations": int(max_evaluations),
        "evaluation_budget": effective_budget, "evaluations": len(history), "best": best,
        "parameters": _profile_from_vector(best["vector"], level, seed + 2),
        "search_support": {"K_ratio": list(F.FAMILY_GAIN_RANGE),
                           "tau_ratio": list(F.FAMILY_TAU_RANGE),
                           "theta_ratio": list(F.FAMILY_THETA_RATIO_RANGE),
                           "theta_ticks": [F.BASE_THETA * F.FAMILY_THETA_RATIO_RANGE[0],
                                           F.BASE_THETA * F.FAMILY_THETA_RATIO_RANGE[1]],
                           "actuator_lag": [0.0, 1.5],
                           "coupling_row_sum": [0.0, 0.20], "noise_multiplier": [0.5, 1.5],
                           "sensor_bias": [0.0, 0.02]},
        "history": history,
        "limitations": [
            "The search covers global profile factors with small fixed channel jitter, not the full Cartesian family.",
            "The objective is mean S1-S3 IAE for the selected baseline; this is not the H4 final certificate.",
            "No final/control profile generator or CNN checkpoint is accessed.",
        ],
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=64000)
    parser.add_argument("--max-evaluations", type=int, default=128)
    parser.add_argument("--population-size", type=int, default=8)
    parser.add_argument("--controller", choices=("fixed_pid", "rls_pid", "robust_mpc", "h4_cnn"), default="fixed_pid")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--horizon", type=int, default=140)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = search_worst_case(args.level, args.seed, args.max_evaluations,
                               args.population_size, args.controller, args.horizon,
                               checkpoint=args.checkpoint, device=args.device)
    report["parameters"] = {key: np.asarray(value).tolist() for key, value in report["parameters"].items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"evaluated {report['evaluations']} development candidates; worst mean S1-S3 IAE="
          f"{report['best']['score']:.6f}; profile={report['best']['profile_sha256']}")
    print("Final/control profiles and CNN checkpoints were not accessed.")


if __name__ == "__main__":
    main()