"""Paired PID/MPC benchmark on predeclared synthetic hard-product profiles.

This diagnostic measures whether fixed shaft PID gains degrade under large
parameter changes. Stress profiles are specified before evaluation and are
not selected using CNN results. It does not train CNN or modify checkpoints.
"""

import argparse
import csv
import json
import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.stats import t as student_t

import closed_loop as CL
import ode_regulators as Regulators
import ode_scenarios as Sc
import plant_equations as O
from config import IDLE_THRESHOLD, N_PARAMS, T_START, T_TOTAL
from config_rl import RL
from plant_batch import PlantBatch, S_MIN
from tools import validate_graphs as Validator
from tools.scalability_profiles import HARD_PRODUCT_SPECS, hard_product_profiles

DEFAULT_JSON = os.path.join(ROOT, "diagnostics", "hard_product_benchmark.json")
DEFAULT_CSV = os.path.splitext(DEFAULT_JSON)[0] + ".csv"
DEFAULT_EVAL_SEED = 20261220
DEFAULT_DESIGN_SEED = 7120400
ACTUATOR_DU_LIMIT = float(RL["HEAD"]["DU_MAX"])
SCENARIOS = ("S1", "S2", "S3", "S4")
POLICIES = ("pid_shaft_fixed", "pid_profile_retuned", "mpc_exact_ode")
TAIL = 30


class CommandDelay:
    """Apply shared amplitude/slew limits, then a fixed command delay."""

    def __init__(self, controller, delay_ticks, du_limit=ACTUATOR_DU_LIMIT):
        if int(delay_ticks) < 0 or not np.isfinite(du_limit) or du_limit <= 0.0:
            raise ValueError("delay_ticks must be nonnegative and du_limit must be positive")
        self.controller = controller
        self.delay_ticks = int(delay_ticks)
        self.du_limit = float(du_limit)

    def reset(self, batch_size):
        self.controller.reset(batch_size)
        self.pending = np.zeros((batch_size, self.delay_ticks, N_PARAMS), dtype=float)
        self.last_requested = np.zeros((batch_size, N_PARAMS), dtype=float)

    def act(self, measured, tick=0):
        requested = np.asarray(self.controller.act(measured, tick), dtype=float)
        requested = np.clip(requested, -1.0, 1.0)
        limited = self.last_requested + np.clip(requested - self.last_requested,
                                                -self.du_limit, self.du_limit)
        self.last_requested = limited
        if self.delay_ticks == 0:
            return limited
        applied = self.pending[:, 0].copy()
        if self.delay_ticks > 1:
            self.pending[:, :-1] = self.pending[:, 1:]
        self.pending[:, -1] = limited
        return applied


def _base_pid():
    path = os.path.join(ROOT, "tuned", "pid_ode.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as stream:
            gains = json.load(stream)
        values = [np.asarray(gains[key], dtype=float) for key in ("kp", "ki", "kd")]
        if all(value.shape == (N_PARAMS,) and np.isfinite(value).all() for value in values):
            return tuple(values), "tuned/pid_ode.json"
    pid = Regulators.tune_pid(O.BASE_PRODUCT)
    return (pid.kp.copy(), pid.ki.copy(), pid.kd.copy()), "fallback tune_pid(base product)"


def _broadcast_params(P, batch_size):
    return {key: np.broadcast_to(value, (batch_size,) + value.shape[1:]).copy()
            for key, value in P.items()}


def tune_pid_for_profile(P, delay_ticks, n_candidates=128, seed=DEFAULT_DESIGN_SEED):
    """Tune one PID profile on separate design episodes, including known dead time."""
    if n_candidates < 2:
        raise ValueError("n_candidates must be at least 2")
    base, _ = _base_pid()
    rng = np.random.default_rng(seed)
    shape = (n_candidates, N_PARAMS)
    log_uniform = lambda low, high: np.exp(rng.uniform(np.log(low), np.log(high), shape))
    kp, ki = log_uniform(0.02, 10.0), log_uniform(0.0005, 0.8)
    kd = log_uniform(0.001, 5.0) * (rng.random(shape) < 0.7)
    kp[0], ki[0], kd[0] = base

    scenario_data = [Sc.scenario(name, T=T_TOTAL) for name in SCENARIOS]
    batch_size = n_candidates * len(SCENARIOS)
    disturbance = np.concatenate([np.repeat(item, n_candidates, axis=0) for item in scenario_data], axis=0)
    rng_noise = np.random.default_rng(seed + 1)
    one_noise = rng_noise.standard_normal((len(SCENARIOS), T_TOTAL, N_PARAMS))
    noise = np.concatenate([np.repeat(one_noise[index:index + 1], n_candidates, axis=0)
                            for index in range(len(SCENARIOS))], axis=0)
    params = _broadcast_params(P, batch_size)
    env = PlantBatch(params, disturbance, noise)
    pid = Regulators.PID(np.tile(kp, (len(SCENARIOS), 1)),
                         np.tile(ki, (len(SCENARIOS), 1)),
                         np.tile(kd, (len(SCENARIOS), 1)))
    actuator = CommandDelay(pid, delay_ticks)
    actuator.reset(batch_size)
    for tick in range(T_TOTAL):
        env.step(actuator.act(env.N[:, tick], tick))

    error = 0.5 * np.tanh(env.Y_TRUE / (2.0 * S_MIN))
    errors = error.reshape(len(SCENARIOS), n_candidates, T_TOTAL, N_PARAMS)
    commands = env.U.reshape(len(SCENARIOS), n_candidates, T_TOTAL, N_PARAMS)
    disturbed_costs, tail_costs = [], []
    for index, name in enumerate(SCENARIOS[:3]):
        mask, _ = Validator.respond_mask(scenario_data[index], "shaft", P=P)
        onset = int(np.flatnonzero(np.max(np.abs(scenario_data[index][0]), axis=1) > 0.0)[0])
        selected = errors[index, :, onset:, :][:, :, mask]
        disturbed_costs.append(np.abs(selected).sum(axis=(1, 2)))
        tail_costs.append(np.abs(selected[:, -TAIL:, :].mean(axis=1)).mean(axis=1))
    quiet_u = commands[3, :, T_TOTAL - 60:]
    false_alarm = (np.abs(quiet_u) > IDLE_THRESHOLD).any(axis=2).mean(axis=1)
    effort = np.square(commands[:, :, T_START:]).mean(axis=(0, 2, 3))
    scores = (np.mean(np.stack(disturbed_costs), axis=0)
              + 10.0 * np.mean(np.stack(tail_costs), axis=0)
              + 20.0 * false_alarm + 0.01 * effort)
    best = int(np.argmin(scores))
    gains = {key: value[best].copy() for key, value in (("kp", kp), ("ki", ki), ("kd", kd))}
    return gains, {
        "design_seed": int(seed), "candidate_count": int(n_candidates), "selected_candidate": best,
        "selected_design_score": float(scores[best]),
        "objective": "mean normalized IAE S1-S3 + 10*tail bias + 20*S4 false-command fraction + 0.01*control energy",
        "deadtime_in_tuning_ticks": int(delay_ticks),
        "design_scenarios": list(SCENARIOS),
    }


def _pid_from_gains(gains):
    return Regulators.PID(gains["kp"].copy(), gains["ki"].copy(), gains["kd"].copy())


def _run(profile_name, P, delay_ticks, scenario, seed, controller):
    disturbance = Sc.scenario(scenario, T=T_TOTAL)
    noise = np.random.default_rng(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    env = CL.simulate_batch(O.BASE_PRODUCT, disturbance, noise, CommandDelay(controller, delay_ticks), P=P)
    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
    metrics = Validator.metrics(result, disturbance, profile_name, P=P)
    checks = Validator.gate(scenario, metrics)
    responding = np.asarray(metrics["respond"], dtype=bool)
    active_ticks = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    onset = int(active_ticks[0]) if active_ticks.size else T_START
    error = 0.5 * np.tanh(env.Y_TRUE[0] / (2.0 * S_MIN))
    iae = float(np.abs(error[onset:, responding]).sum()) if responding.any() else 0.0
    applied_du = np.diff(np.concatenate((np.zeros((1, 1, N_PARAMS)), env.U), axis=1), axis=1)
    metrics["max_du"] = float(np.abs(applied_du).max())
    metrics["slew_limit_fraction"] = float((np.abs(applied_du) >= ACTUATOR_DU_LIMIT - 1e-12).mean())
    tail_channels = {
        f"x{index + 1}": {
            "signed_bias": float(np.mean(error[-TAIL:, index])),
            "mae": float(np.mean(np.abs(error[-TAIL:, index]))),
        }
        for index in range(N_PARAMS)
    }
    return {
        "profile": profile_name, "scenario": scenario, "seed": int(seed), "policy": None,
        "noise_sha256": __import__("hashlib").sha256(noise.tobytes()).hexdigest(),
        "metrics": {key: value for key, value in metrics.items() if key != "respond"},
        "iae_true_normalized": iae, "tail_channel_error": tail_channels,
        "gate_checks": [{"name": name, "value": value, "limit": limit, "passed": passed}
                        for name, value, limit, passed in checks],
        "gate_passed": bool(all(check[3] for check in checks)) if checks else None,
    }


def _paired_difference(candidate, reference):
    differences = np.asarray(candidate, dtype=float) - np.asarray(reference, dtype=float)
    if differences.size == 0:
        return {"n": 0, "mean_difference": None, "ci95": None}
    mean = float(differences.mean())
    if len(differences) < 2:
        interval = None
    else:
        half = float(student_t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1)
                     / np.sqrt(len(differences)))
        interval = [mean - half, mean + half]
    return {"n": int(len(differences)), "mean_difference": mean, "ci95": interval}


def _gain_shift(base, tuned):
    shifts = []
    for key in ("kp", "ki", "kd"):
        left, right = np.asarray(base[key]), np.asarray(tuned[key])
        valid = (left > 1e-10) & (right > 1e-10)
        if valid.any():
            shifts.extend(np.abs(np.log(right[valid] / left[valid])).tolist())
    return {"median_fold_change": float(np.exp(np.median(shifts))) if shifts else 1.0,
            "median_absolute_log_gain_shift": float(np.median(shifts)) if shifts else 0.0}


def _summarize(rows):
    result = []
    profile_names = list(dict.fromkeys(row["profile"] for row in rows))
    for profile in profile_names:
        for scenario in SCENARIOS:
            for policy in POLICIES:
                selected = [row for row in rows if row["profile"] == profile
                            and row["scenario"] == scenario and row["policy"] == policy]
                if not selected:
                    continue
                result.append({
                    "profile": profile, "scenario": scenario, "policy": policy, "runs": len(selected),
                    "gate_pass_rate": float(np.mean([row["gate_passed"] for row in selected
                                                      if row["gate_passed"] is not None]))
                    if any(row["gate_passed"] is not None for row in selected) else None,
                    "metrics_mean": {key: float(np.mean([row["metrics"][key] for row in selected]))
                                     for key in ("static", "Ts", "OS", "FA", "max_u", "max_du",
                                                 "slew_limit_fraction")},
                    "iae_true_normalized_mean": float(np.mean([row["iae_true_normalized"] for row in selected])),
                })
    return result


def run_benchmark(eval_seeds=None, candidates=128, design_seed=DEFAULT_DESIGN_SEED):
    eval_seeds = tuple(eval_seeds or range(DEFAULT_EVAL_SEED, DEFAULT_EVAL_SEED + 5))
    if not eval_seeds or candidates < 2:
        raise ValueError("at least one evaluation seed and two PID candidates are required")
    base_gains, base_source = _base_pid()
    rows, profile_reports = [], []
    for profile_index, (name, spec) in enumerate(hard_product_profiles().items()):
        P = spec["P"]
        delay_ticks = spec["actuator_delay_ticks"]
        started = time.perf_counter()
        tuned_gains, tuning = tune_pid_for_profile(
            P, delay_ticks, candidates, design_seed + profile_index * 1000)
        tuning_seconds = time.perf_counter() - started
        mpc = Regulators.MPC(O.BASE_PRODUCT, P=P)
        profile_rows = []
        for scenario_index, scenario in enumerate(SCENARIOS):
            for replicate, seed in enumerate(eval_seeds):
                for policy in POLICIES:
                    controller = {
                        "pid_shaft_fixed": _pid_from_gains(dict(zip(("kp", "ki", "kd"), base_gains))),
                        "pid_profile_retuned": _pid_from_gains(tuned_gains),
                        "mpc_exact_ode": mpc,
                    }[policy]
                    row = _run(name, P, delay_ticks, scenario, seed, controller)
                    row["policy"] = policy
                    profile_rows.append(row)
        rows.extend(profile_rows)

        comparisons = {}
        for scenario in SCENARIOS[:3]:
            group = [row for row in profile_rows if row["scenario"] == scenario]
            by_policy = {policy: [row for row in group if row["policy"] == policy] for policy in POLICIES}
            comparisons[scenario] = {
                "pid_base_minus_retuned_iae": _paired_difference(
                    [row["iae_true_normalized"] for row in by_policy["pid_shaft_fixed"]],
                    [row["iae_true_normalized"] for row in by_policy["pid_profile_retuned"]]),
                "pid_base_minus_mpc_iae": _paired_difference(
                    [row["iae_true_normalized"] for row in by_policy["pid_shaft_fixed"]],
                    [row["iae_true_normalized"] for row in by_policy["mpc_exact_ode"]]),
            }
        disturbed = [row for row in profile_rows if row["scenario"] in SCENARIOS[:3]]
        by_policy = {policy: [row for row in disturbed if row["policy"] == policy] for policy in POLICIES}
        base_iae = float(np.mean([row["iae_true_normalized"] for row in by_policy["pid_shaft_fixed"]]))
        tuned_iae = float(np.mean([row["iae_true_normalized"] for row in by_policy["pid_profile_retuned"]]))
        ratio = base_iae / max(tuned_iae, 1e-12)
        profile_reports.append({
            "name": name, "multipliers": spec["multipliers"], "actuator_delay_ticks": delay_ticks,
            "rationale": spec["rationale"], "synthetic_what_if_only": True,
            "pid_tuning": tuning, "pid_tuning_seconds": tuning_seconds,
            "base_pid_gain_source": base_source, "gain_shift": _gain_shift(
                dict(zip(("kp", "ki", "kd"), base_gains)), tuned_gains),
            "disturbed_iae_mean": {"pid_shaft_fixed": base_iae, "pid_profile_retuned": tuned_iae,
                                   "fixed_to_retuned_ratio": ratio},
            "challenge_evidence": {
                "predeclared_screen": "fixed PID disturbed IAE at least 1.5x profile-retuned PID on paired S1-S3 evaluation episodes",
                "fixed_pid_degrades_by_screen": bool(ratio >= 1.5),
                "this_is_descriptive_not_an_acceptance_gate": True,
            },
            "paired_iae_differences": comparisons,
        })

    _validate_pairing(rows, eval_seeds)
    return {
        "study": "paired fixed-shaft-PID transfer to predeclared synthetic hard digital products",
        "status": "DIAGNOSTIC_ONLY_NOT_ACCEPTANCE",
        "profiles": profile_reports, "evaluation_seeds": list(map(int, eval_seeds)),
        "pid_design_seed_start": int(design_seed), "pid_tuning_candidates": int(candidates),
        "scenarios": list(SCENARIOS), "policies": list(POLICIES),
        "controller_definitions": {
            "pid_shaft_fixed": "saved shaft PID gains held fixed; never retuned for stress profile",
            "pid_profile_retuned": "PID gains selected on separate design seeds with the known profile and command delay",
            "mpc_exact_ode": "MPC rebuilt from the exact profile ODE; physical command delay is applied equally but is not included in the current MPC prediction model",
        },
        "actuator_limits": {"abs_u": 1.0, "abs_du": ACTUATOR_DU_LIMIT,
                            "slew_limit_applied_before_delay": True},
        "pairing": {"verified": True, "same_profile_scenario_seed_and_sensor_noise_for_all_policies": True},
        "official_acceptance_thresholds_changed": False,
        "cnn_training_started": False, "production_checkpoint_modified": False,
        "results": rows, "summary": _summarize(rows),
        "limitations": [
            "All hard products are synthetic digital what-if profiles, not calibrated equipment specifications.",
            "MPC sees the exact ODE parameter profile but does not model the injected input delay; interpret as a delay-mismatch reference, not a fully delay-compensated MPC optimum.",
            "Small paired evaluation sample is exploratory; confidence intervals and repeated evaluation are needed before any inferential claim.",
        ],
    }


def _validate_pairing(rows, eval_seeds):
    expected = set(POLICIES)
    groups = {}
    for row in rows:
        key = (row["profile"], row["scenario"], row["seed"])
        group = groups.setdefault(key, {})
        if row["policy"] in group:
            raise ValueError(f"duplicate policy {row['policy']} in paired group {key}")
        group[row["policy"]] = row["noise_sha256"]
    if len(groups) != len(hard_product_profiles()) * len(SCENARIOS) * len(eval_seeds):
        raise ValueError("missing profile/scenario/seed groups")
    for key, group in groups.items():
        if set(group) != expected or len(set(group.values())) != 1:
            raise ValueError(f"unpaired policies or noise for {key}: {group}")


def _write_csv(path, rows):
    if not rows:
        return
    fields = ["profile", "scenario", "seed", "policy", "noise_sha256", "iae_true_normalized", "gate_passed"]
    fields.extend(key for key in rows[0]["metrics"])
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**{key: row.get(key) for key in fields[:7]},
                             **row["metrics"], "iae_true_normalized": row["iae_true_normalized"],
                             "gate_passed": row["gate_passed"]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(map(str, range(DEFAULT_EVAL_SEED, DEFAULT_EVAL_SEED + 5))))
    parser.add_argument("--candidates", type=int, default=128)
    parser.add_argument("--design-seed", type=int, default=DEFAULT_DESIGN_SEED)
    parser.add_argument("--output", default=DEFAULT_JSON)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    args = parser.parse_args(argv)
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    try:
        report = run_benchmark(seeds, args.candidates, args.design_seed)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    csv_path = os.path.abspath(args.csv)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    _write_csv(csv_path, report["results"])
    for profile in report["profiles"]:
        print(f"{profile['name']}: fixed/retuned IAE={profile['disturbed_iae_mean']['fixed_to_retuned_ratio']:.3f}; "
              f"median gain shift={profile['gain_shift']['median_fold_change']:.2f}x; "
              f"delay={profile['actuator_delay_ticks']} ticks; "
              f"challenge={profile['challenge_evidence']['fixed_pid_degrades_by_screen']}")
    print("\nPer-profile/scenario summary (means across paired evaluation seeds):")
    print("profile | scenario | policy | IAE | static | Ts | OS | FA | max_du | gate pass rate")
    for row in report["summary"]:
        metrics = row["metrics_mean"]
        print(f"{row['profile']} | {row['scenario']} | {row['policy']} | "
              f"{row['iae_true_normalized_mean']:.4f} | {metrics['static']:.4f} | "
              f"{metrics['Ts']:.2f} | {metrics['OS']:.4f} | {metrics['FA']:.4f} | "
              f"{metrics['max_du']:.3f} | "
              f"{row['gate_pass_rate']:.3f}")
    print(f"JSON: {output}\nCSV: {csv_path}")
    print("Diagnostic only: no acceptance thresholds, CNN weights, or training state were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
