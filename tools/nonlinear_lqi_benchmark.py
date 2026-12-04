"""Nonlinear output-feedback LQI benchmark against PID/MPC on paired cases.

This diagnostic uses the nonlinear ODE plant, noisy measured outputs, a
scheduled state observer/LQI controller, and the real actuator limits. It is
not a controller acceptance gate and never trains or replaces a CNN checkpoint.
"""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
from scipy.linalg import solve_discrete_are

import closed_loop as CL
import ode_regulators as R
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, IDLE_THRESHOLD, N_CONS, T_OBS, T_TOTAL
from config_rl import RL
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF
from plant_batch import NOISE_BAND, PlantBatch, S_MIN
from tools import servo_subspace_feasibility as SERVO
from tools import spc_shadow as SPC
from tools import stage3_feasibility as S3
from tools.validate_k import wilson_interval

DEFAULT_JSON = os.path.join(ROOT, "diagnostics", "nonlinear_lqi_benchmark.json")
DEFAULT_CSV = os.path.splitext(DEFAULT_JSON)[0] + ".csv"
DEFAULT_PRODUCTS = tuple(PRODUCT_OF.values())
DEFAULT_SCENARIOS = ("S1", "S2", "S3", "S4", *Sc.TESTS)
DEFAULT_ANCHORS = (40, 70, 85, 100)
SPC_LAMBDA = 0.30
SPC_PROVISIONAL_LIMIT = SPC.PROVISIONAL_DESIGN_LIMIT
TAIL_STATIC = 30
TAIL_FA = 60


def scenario_data(name):
    """Return a one-episode physical disturbance profile and its description."""
    if name in Sc.SCENARIOS:
        return Sc.scenario(name, T=T_TOTAL), Sc.SCENARIOS[name]
    if name in Sc.TESTS:
        description, disturbance = Sc.TESTS[name]
        return disturbance.copy(), description
    raise KeyError(f"unknown scenario: {name}")


def scenario_onset(disturbance):
    active_ticks = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    return int(active_ticks[0]) if active_ticks.size else 0


def bounded_increment_command(previous, raw_increment, du_limit, u_limit=1.0):
    """Apply the same increment and absolute actuator limits used by the LQI."""
    previous = np.asarray(previous, dtype=float)
    raw_increment = np.asarray(raw_increment, dtype=float)
    if previous.shape != raw_increment.shape or du_limit <= 0.0 or u_limit <= 0.0:
        raise ValueError("command vectors must have equal shape and positive limits")
    increment = np.clip(raw_increment, -du_limit, du_limit)
    command = np.clip(previous + increment, -u_limit, u_limit)
    return command, command - previous


def _anchor_for_tick(tick, anchors):
    return max(0, int(np.searchsorted(anchors, int(tick), side="right") - 1))


def transform_state_space_coordinates(A, B, C, E, local_scale, common_scale):
    """Express a scaled state-space model in one shared state coordinate system."""
    A, B, C, E = (np.asarray(value, dtype=float) for value in (A, B, C, E))
    local_scale = np.asarray(local_scale, dtype=float)
    common_scale = np.asarray(common_scale, dtype=float)
    state_dim = A.shape[0] if A.ndim == 2 else -1
    if (A.shape != (state_dim, state_dim) or B.ndim != 2 or B.shape[0] != state_dim
            or C.ndim != 2 or C.shape[1] != state_dim or E.ndim != 2 or E.shape[0] != state_dim
            or local_scale.shape != (state_dim,) or common_scale.shape != (state_dim,)
            or np.any(local_scale <= 0.0) or np.any(common_scale <= 0.0)
            or not all(np.isfinite(value).all() for value in (A, B, C, E, local_scale, common_scale))):
        raise ValueError("incompatible or non-finite state-space matrices/scales")
    ratio = local_scale / common_scale
    A_common = ratio[:, None] * A / ratio[None, :]
    B_common = ratio[:, None] * B
    C_common = C / ratio[None, :]
    E_common = ratio[:, None] * E
    return A_common, B_common, C_common, E_common


def build_lqi_schedule(product, anchors=DEFAULT_ANCHORS, constraint_weight=10.0):
    """Synthesize scheduled LQI and noise-aware output observers for one product.

    The gain is held between recipe knots. Each observer uses only the eight
    measured, tolerance-normalized outputs; the nonlinear plant state is never
    exposed to the controller.
    """
    anchors = tuple(sorted(set(int(tick) for tick in anchors)))
    if not anchors or anchors[0] < 0 or anchors[-1] >= T_TOTAL:
        raise ValueError("schedule anchors must be valid ticks")
    if not np.isfinite(constraint_weight) or constraint_weight < 0.0:
        raise ValueError("constraint_weight must be finite and non-negative")

    designs = []
    common_scale = None
    for tick in anchors:
        A, B, C, local_scale = S3.scaled_linearization(product, tick)
        _, _, _, E, _, _ = SERVO.disturbance_jacobian(product, tick)
        if common_scale is None:
            common_scale = local_scale.copy()
        A, B, C, E = transform_state_space_coordinates(A, B, C, E, local_scale, common_scale)
        modal = S3.modal_effort(A, B, C, horizon=T_TOTAL - 1, near_unit_radius=0.999)
        synthesis = S3.synthesize_lqi(
            A, B, C, modal["near_unit_modes"], horizon=T_TOTAL - 1, rho_limit=0.999,
            u_limit=1.0, du_limit=float(RL["HEAD"]["DU_MAX"]),
            integral_indices=SERVO.SIX_OUTPUT_INDICES,
            constraint_indices=SERVO.NONINTEGRATED_INDICES, constraint_weight=constraint_weight)
        candidate = synthesis["stages"]["1_unconstrained_output_radius"]["best_candidate"]
        if candidate is None:
            raise RuntimeError(f"no LQI design candidate for {product} at tick {tick}")
        A_aug, B_aug, gain = S3._lqi_matrices(
            A, B, C, candidate["integral_weight"], candidate["increment_weight"],
            SERVO.SIX_OUTPUT_INDICES, SERVO.NONINTEGRATED_INDICES, constraint_weight)

        process_map = E * Sc.AMP_NOM[None, :]
        process_covariance = process_map @ process_map.T + np.eye(A.shape[0]) * 1e-12
        measurement_covariance = np.eye(C.shape[0]) * NOISE_BAND ** 2
        covariance = solve_discrete_are(A.T, C.T, process_covariance, measurement_covariance)
        innovation_covariance = C @ covariance @ C.T + measurement_covariance
        observer_gain = np.linalg.solve(innovation_covariance.T, (covariance @ C.T).T).T

        designs.append({
            "tick": tick, "A": A, "B": B, "C": C, "observer_gain": observer_gain,
            "lqi_gain": gain, "augmented_A": A_aug, "augmented_B": B_aug,
            "state_scale": common_scale.copy(),
            "integral_weight": float(candidate["integral_weight"]),
            "increment_weight": float(candidate["increment_weight"]),
            "candidate_output_radius": float(candidate["output_visible_closed_loop_radius"]),
        })
    return designs


class ScheduledOutputFeedbackLQI:
    """Output-feedback LQI with a scheduled Kalman observer and constrained du/u."""

    def __init__(self, designs, du_limit=None, u_limit=1.0):
        self.designs = designs
        self.anchors = np.asarray([design["tick"] for design in designs], dtype=int)
        self.du_limit = float(RL["HEAD"]["DU_MAX"] if du_limit is None else du_limit)
        self.u_limit = float(u_limit)
        self.integral_indices = np.asarray(SERVO.SIX_OUTPUT_INDICES, dtype=int)
        self.n_state = designs[0]["A"].shape[0]
        self.n_output = designs[0]["C"].shape[0]
        self.n_input = designs[0]["B"].shape[1]
        self.n_integral = len(self.integral_indices)

    def reset(self, batch_size):
        self.xhat = np.zeros((batch_size, self.n_state))
        self.integral = np.zeros((batch_size, self.n_integral))
        self.u_prev = np.zeros((batch_size, self.n_input))
        self.last_tick = None

    def act(self, measured_y, tick):
        measured_y = np.asarray(measured_y, dtype=float)
        if measured_y.ndim == 1:
            measured_y = measured_y[None, :]
        if measured_y.shape != (self.xhat.shape[0], self.n_output):
            raise ValueError("measured_y must contain one eight-channel output vector per episode")
        index = _anchor_for_tick(tick, self.anchors)
        design = self.designs[index]

        if self.last_tick is not None:
            previous_design = self.designs[_anchor_for_tick(self.last_tick, self.anchors)]
            self.xhat = self.xhat @ previous_design["A"].T + self.u_prev @ previous_design["B"].T
        innovation = measured_y - self.xhat @ design["C"].T
        self.xhat += innovation @ design["observer_gain"].T

        augmented = np.concatenate((self.xhat, self.u_prev, self.integral), axis=1)
        raw_increment = -(augmented @ design["lqi_gain"].T)
        command, actual_increment = bounded_increment_command(
            self.u_prev, raw_increment, self.du_limit, self.u_limit)

        saturated = np.any(np.abs(self.u_prev + np.clip(raw_increment, -self.du_limit, self.du_limit))
                           > self.u_limit + 1e-12, axis=1)
        estimated_output = self.xhat @ design["C"][self.integral_indices].T
        self.integral += np.where(saturated[:, None], 0.0, estimated_output)
        self.u_prev = command
        self.last_tick = int(tick)
        return command


def _run_controller(product, disturbance, noise, controller, controller_kind):
    batch_size = noise.shape[0]
    P = O.product_params(product, batch_size)
    D = np.repeat(disturbance, batch_size, axis=0)
    env = PlantBatch(P, D, noise, np.ones(batch_size))
    controller.reset(batch_size) if controller is not None else None
    U = np.zeros((batch_size, T_TOTAL, O.N_X), dtype=float)

    for tick in range(T_TOTAL):
        if controller is None:
            command = np.zeros((batch_size, O.N_X), dtype=float)
        elif controller_kind == "lqi":
            command = controller.act(env.Y[:, tick], tick)
        else:
            command = controller.act(env.N[:, tick], tick)
        U[:, tick] = command
        env.step(command)

    return env, U


def _response_channels(no_control_y, onset):
    response = np.max(np.abs(no_control_y[onset:]), axis=0) >= 0.01
    if not response.any():
        return np.zeros(O.N_X, dtype=bool)
    return response


def episode_metrics(y_true, u, disturbance, active_channels, onset):
    """Descriptive nonlinear metrics; no acceptance PASS/FAIL is assigned."""
    end = min(T_TOTAL, onset + T_OBS)
    error = np.asarray(y_true[onset:end], dtype=float)
    command = np.asarray(u, dtype=float)
    active = np.asarray(active_channels, dtype=bool)
    quiet = ~active
    tail = error[-min(TAIL_STATIC, len(error)):]

    if active.any():
        active_tail = tail[:, active]
        static_bias = float(np.mean(np.abs(np.mean(active_tail, axis=0))))
        static_mae = float(np.mean(np.abs(active_tail)))
        active_error = np.abs(error[:, active])
        settled = active_error <= DELTA
        settling = None
        if len(settled) >= N_CONS:
            for index in range(len(settled) - N_CONS + 1):
                if settled[index:index + N_CONS].all():
                    settling = float(index)
                    break
        if settling is None:
            settling = float(len(error))
        overshoots = []
        for channel in np.flatnonzero(active):
            series = y_true[onset:end, channel]
            initial = float(np.mean(series[:min(5, len(series))]))
            if initial == 0.0 or len(series) <= int(RL["METRIC"]["OS_FROM"]):
                overshoots.append(0.0)
            else:
                overshoots.append(float(max(
                    0.0, np.max(-np.sign(initial) * series[int(RL["METRIC"]["OS_FROM"]):]))))
        overshoot = float(np.mean(overshoots))
        iae = float(np.sum(active_error))
    else:
        static_bias = None
        static_mae = None
        settling = None
        overshoot = None
        iae = None

    fa_start = max(0, T_TOTAL - TAIL_FA)
    quiet_u = np.abs(command[fa_start:, quiet])
    fa_rate = float(np.mean(quiet_u > IDLE_THRESHOLD)) if quiet.any() else 0.0
    fa_episode = bool(np.any(quiet_u > IDLE_THRESHOLD)) if quiet.any() else False
    d_scaled = np.asarray(disturbance[0, onset:], dtype=float) / Sc.AMP_NOM[None, :]
    y_norm = np.asarray(y_true[onset:], dtype=float)
    input_energy = float(np.linalg.norm(d_scaled))
    realized_l2_gain = float(np.linalg.norm(y_norm) / input_energy) if input_energy > 0.0 else None
    return {
        "static_bias_active_last_30": static_bias,
        "static_mae_active_last_30": static_mae,
        "ts_first_10_consecutive_in_delta": settling,
        "overshoot_active_mean": overshoot,
        "iae_active_true": iae,
        "false_alarm_command_fraction_quiet_channels_last_60": fa_rate,
        "false_alarm_episode_any_quiet_channel": fa_episode,
        "max_abs_u": float(np.max(np.abs(command))),
        "max_abs_du": float(np.max(np.abs(np.diff(np.vstack((np.zeros((1, O.N_X)), command)), axis=0)),
                                    initial=0.0)),
        "u_saturation_fraction": float(np.mean(np.abs(command) >= 1.0 - 1e-9)),
        "realized_full_sequence_l2_ratio": realized_l2_gain,
        "normalized_disturbance_l2": input_energy,
        "response_channels": [int(index + 1) for index in np.flatnonzero(active)],
    }


def calibrate_k_reference(product, episodes=64, seed=930000):
    """Estimate time-varying K mean/sigma from independent, quiet, no-control runs."""
    if episodes < 2:
        raise ValueError("at least two independent SPC-reference episodes are required")
    rng_rows = []
    blank = np.zeros((episodes, T_TOTAL, O.N_X), dtype=float)
    noise = np.stack([
        np.random.RandomState(seed + index).standard_normal((T_TOTAL, O.N_X)) for index in range(episodes)
    ])
    P = O.product_params(product, episodes)
    env = PlantBatch(P, blank, noise, np.ones(episodes))
    for _ in range(T_TOTAL):
        env.step(np.zeros((episodes, O.N_X), dtype=float))
    rng_rows.extend(weighted_k(env.N))
    samples = np.asarray(rng_rows, dtype=float)
    mean = samples.mean(axis=0)
    sigma = samples.std(axis=0, ddof=1)
    sigma = np.maximum(sigma, SPC.SIGMA_FLOOR)
    return {"mean": mean, "sigma": sigma, "episodes": int(episodes),
            "seed_start": int(seed), "source": "independent quiet S4, no-control measured K"}


def _scenario_rollout(product, scenario, disturbance, noise, controllers, designs, k_reference):
    onset = scenario_onset(disturbance)
    controller_specs = [("none", None, "none"), ("pid", controllers["pid"], "pid"),
                        ("mpc", controllers["mpc"], "mpc"), ("output_feedback_lqi", designs, "lqi")]
    outputs = {}
    no_control_y = None
    for label, controller, kind in controller_specs:
        instance = (ScheduledOutputFeedbackLQI(controller) if kind == "lqi" else controller)
        env, commands = _run_controller(product, disturbance, noise, instance, kind)
        y_true = env.Y_TRUE.copy()
        if label == "none":
            no_control_y = y_true
        outputs[label] = {"env": env, "commands": commands, "y_true": y_true}

    active = _response_channels(no_control_y[0], onset)
    # The reference sigma is already calculated from the weighted K trajectory
    # at each tick, so it already includes the time-varying AHP weights.
    sigma_k = np.maximum(k_reference["sigma"], SPC.SIGMA_FLOOR)

    episode_rows = []
    for label, result in outputs.items():
        env, commands, y_true = result["env"], result["commands"], result["y_true"]
        measured_k = weighted_k(env.N)
        true_n = 0.5 * (1.0 + np.tanh(y_true / (2.0 * S_MIN)))
        true_k = weighted_k(true_n)
        ewma = SPC.ewma_statistic(measured_k, k_reference["mean"], sigma_k, SPC_LAMBDA)
        alarms = SPC.episode_alarm_recovery(ewma, SPC_PROVISIONAL_LIMIT, onset, dwell=9)
        for row in range(len(noise)):
            metrics = episode_metrics(y_true[row], commands[row], disturbance, active, onset)
            raw_excursion = bool(np.any((measured_k[row] < G - DELTA) | (measured_k[row] > G + DELTA)))
            true_excursion = bool(np.any((true_k[row] < G - DELTA) | (true_k[row] > G + DELTA)))
            first_alarm = alarms["first_signal_tick"][row]
            recovery_tick = alarms["recovery_tick"][row]
            episode_rows.append({
                "product": product, "scenario": scenario, "controller": label, "replicate": row,
                "onset_tick": onset, **metrics,
                "raw_measured_k_mean": float(np.mean(measured_k[row])),
                "raw_measured_k_min": float(np.min(measured_k[row])),
                "raw_measured_k_max": float(np.max(measured_k[row])),
                "raw_measured_k_any_excursion": raw_excursion,
                "true_k_any_excursion": true_excursion,
                "ewma_lambda": SPC_LAMBDA,
                "ewma_provisional_limit": SPC_PROVISIONAL_LIMIT,
                "ewma_max_abs_standardized": float(np.max(np.abs(ewma[row]))),
                "ewma_provisional_signal_any": bool(first_alarm is not None),
                "ewma_first_signal_delay": None if first_alarm is None else int(first_alarm - onset),
                "ewma_recovery_delay": None if recovery_tick is None else int(recovery_tick - onset),
                "ewma_is_report_only": True,
            })
    return episode_rows


def _aggregate_episode_rows(rows):
    metric_names = (
        "static_bias_active_last_30", "static_mae_active_last_30", "ts_first_10_consecutive_in_delta",
        "overshoot_active_mean", "iae_active_true", "false_alarm_command_fraction_quiet_channels_last_60",
        "max_abs_u", "max_abs_du", "u_saturation_fraction", "realized_full_sequence_l2_ratio",
        "raw_measured_k_mean", "raw_measured_k_min", "raw_measured_k_max", "ewma_max_abs_standardized",
        "ewma_first_signal_delay", "ewma_recovery_delay",
    )
    grouped = {}
    for row in rows:
        key = (row["product"], row["scenario"], row["controller"])
        grouped.setdefault(key, []).append(row)
    table = []
    for (product, scenario, controller), group in grouped.items():
        aggregate = {"product": product, "scenario": scenario, "controller": controller,
                     "episodes": len(group)}
        for name in metric_names:
            values = [float(row[name]) for row in group if row[name] is not None and np.isfinite(row[name])]
            aggregate[name] = {"mean": float(np.mean(values)),
                               "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                               "n": len(values)} if values else {"mean": None, "sd": None, "n": 0}
        for name in ("false_alarm_episode_any_quiet_channel", "raw_measured_k_any_excursion",
                     "true_k_any_excursion", "ewma_provisional_signal_any"):
            events = sum(bool(row[name]) for row in group)
            aggregate[name] = {"events": events, "episodes": len(group),
                               "fraction": events / len(group),
                "wilson_ucb95": wilson_interval(events, len(group))[1]}
        aggregate["response_channels"] = group[0]["response_channels"]
        aggregate["onset_tick"] = group[0]["onset_tick"]
        table.append(aggregate)
    return table


def build_report(products=DEFAULT_PRODUCTS, scenarios=DEFAULT_SCENARIOS, episodes=5,
                 seed=120000, spc_reference_episodes=64):
    products, scenarios = tuple(products), tuple(scenarios)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not scenarios or any(scenario not in DEFAULT_SCENARIOS for scenario in scenarios):
        raise ValueError("scenarios must be S1-S4 and/or T1-T12")
    if episodes < 1 or spc_reference_episodes < 2:
        raise ValueError("episodes must be positive and SPC reference episodes at least two")

    all_rows = []
    design_summaries = {}
    for product_index, product in enumerate(products):
        product_seed = seed + product_index * 100000
        reference = calibrate_k_reference(product, spc_reference_episodes, product_seed + 700000)
        designs = build_lqi_schedule(product)
        baseline = CL.regulators(product)
        design_summaries[product] = {
            "schedule_ticks": [int(row["tick"]) for row in designs],
            "gain_candidates": [{"tick": int(row["tick"]),
                                 "integral_weight": row["integral_weight"],
                                 "increment_weight": row["increment_weight"],
                                 "frozen_candidate_output_radius": row["candidate_output_radius"]}
                                for row in designs],
            "spc_reference": {"episodes": reference["episodes"],
                              "seed_start": reference["seed_start"],
                              "source": reference["source"]},
        }
        for scenario_index, scenario in enumerate(scenarios):
            disturbance, description = scenario_data(scenario)
            scenario_seed = product_seed + 10000 + scenario_index * 1000
            noise = np.stack([
                np.random.RandomState(scenario_seed + replicate).standard_normal((T_TOTAL, O.N_X))
                for replicate in range(episodes)
            ])
            controllers = {"pid": baseline["pid"], "mpc": baseline["mpc"]}
            rows = _scenario_rollout(product, scenario, disturbance, noise, controllers, designs, reference)
            for row in rows:
                row["scenario_description"] = description
            all_rows.extend(rows)

    return {
        "study": "nonlinear output-feedback LQI feasibility benchmark",
        "status": "DIAGNOSTIC_ONLY_NOT_ACCEPTANCE",
        "products": list(products), "scenarios": list(scenarios),
        "episodes_per_product_scenario": int(episodes),
        "seed_start": int(seed), "spc_reference_episodes": int(spc_reference_episodes),
        "controllers": ["none", "pid", "mpc", "output_feedback_lqi"],
        "schedule_ticks": list(DEFAULT_ANCHORS),
        "schedule_policy": "piecewise-held gains; the tick-40 design initializes the episode and new designs are selected at ticks 70, 85, and 100",
        "observer": {
            "type": "scheduled steady-state Kalman observer",
            "measurements": "eight measured tolerance-normalized process outputs, including sensor noise",
            "state_access": False,
            "process_covariance": "E diag(AMP_NOM^2) E.T + 1e-12 I from frozen ODE disturbance Jacobian",
            "measurement_covariance": f"{NOISE_BAND:g}^2 I, the configured normalized sensor-noise variance",
            "limitations": "local observer covariances are held between recipe knots; no online covariance update",
        },
        "actuator_limits": {"abs_u": 1.0, "abs_du": float(RL["HEAD"]["DU_MAX"]),
                            "anti_windup": "freeze all six error integrators on any per-episode actuator saturation"},
        "metric_definitions": {
            "static": "mean absolute signed bias over the last 30 observed ticks and channels responding in the no-control run",
            "Ts": "first 10 consecutive ticks with all responding channels within the unchanged DELTA band; capped at observation window",
            "OS": "mean per-responding-channel reversal beyond the initial error sign, beginning at configured OS_FROM",
            "FA": "command samples above unchanged IDLE_THRESHOLD on channels not responding in no-control, during final 60 ticks",
            "realized_full_sequence_l2_ratio": "nonlinear true-output deviation L2 divided by the complete normalized disturbance-profile L2; scenario realization, not an induced-gain guarantee",
            "raw_K": "measured weighted K using time-varying Saaty weights; reports exits from unchanged G +/- DELTA without PASS labeling",
            "SPC_shadow": "time-varying standardized EWMA (lambda=0.30, provisional |z|=3 signal) using independent quiet no-control K mean/sigma; report-only, not the official raw-K gate",
        },
        "designs": design_summaries,
        "table": _aggregate_episode_rows(all_rows),
        "episodes": all_rows,
        "official_acceptance_thresholds_changed": False,
        "production_checkpoint_modified": False,
        "cnn_training_started": False,
        "interpretation": (
            "This run determines whether an output-feedback scheduled LQI is a useful nonlinear baseline. "
            "It does not establish a new acceptance PASS, approve SPC thresholds, validate global stability, "
            "or authorize CNN training. All controller comparisons share the same product, scenario and sensor-noise samples."
        ),
    }


def _write_csv(path, table):
    if not table:
        return
    fields = [key for key, value in table[0].items() if not isinstance(value, dict)]
    fields.extend(key for key, value in table[0].items() if isinstance(value, dict))
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in table:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                             for key, value in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default="all", help="all, or comma-separated product aliases/names")
    parser.add_argument("--scenarios", default=",".join(DEFAULT_SCENARIOS),
                        help="comma-separated S1-S4,T1-T12 scenario names")
    parser.add_argument("--episodes", type=int, default=5, help="paired evaluation replicates per product/scenario")
    parser.add_argument("--spc-reference-episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=120000)
    parser.add_argument("--output", default=DEFAULT_JSON)
    parser.add_argument("--csv", default=None, help="optional table CSV path; default beside JSON")
    args = parser.parse_args(argv)
    aliases = {**{key: value for key, value in PRODUCT_OF.items()}, "all": "all"}
    products = (list(O.PRODUCTS) if args.products.strip().lower() == "all" else
                [aliases.get(value.strip(), value.strip()) for value in args.products.split(",") if value.strip()])
    scenarios = [value.strip() for value in args.scenarios.split(",") if value.strip()]
    try:
        report = build_report(products, scenarios, args.episodes, args.seed, args.spc_reference_episodes)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    csv_path = os.path.abspath(args.csv or os.path.splitext(output)[0] + ".csv")
    _write_csv(csv_path, report["table"])
    print(f"Nonlinear benchmark: {len(report['table'])} product/scenario/controller rows; "
          f"{args.episodes} paired episodes per case")
    print(f"JSON: {output}\nCSV:  {csv_path}")
    print("Diagnostic only: no acceptance thresholds, CNN weights, or training state were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
