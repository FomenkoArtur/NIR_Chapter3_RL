"""Isolate the nonlinear S1 failure mechanisms of the scheduled LQI.

This diagnostic compares paired PID/LQI runs and controlled LQI ablations.
It is not an acceptance gate and does not train or modify a CNN checkpoint.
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
from scipy.stats import t as student_t

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import T_START, T_TOTAL
from plant_batch import PlantBatch
from tools import nonlinear_lqi_benchmark as BMARK
from tools import servo_subspace_feasibility as SERVO

DEFAULT_JSON = os.path.join(ROOT, "diagnostics", "lqi_failure_bisection.json")
DEFAULT_CSV = os.path.splitext(DEFAULT_JSON)[0] + ".csv"
DEFAULT_CHANNEL_CSV = os.path.splitext(DEFAULT_JSON)[0] + "_channels.csv"
METRICS = (
    "static_bias_active_last_30", "static_mae_active_last_30",
    "ts_first_10_consecutive_in_delta", "overshoot_active_mean", "iae_active_true",
    "false_alarm_command_fraction_quiet_channels_last_60", "max_abs_u", "max_abs_du",
    "u_saturation_fraction", "realized_full_sequence_l2_ratio",
)
LQI_VARIANTS = (
    "lqi_oracle_noiseless", "lqi_oracle_sensor_noise_ignored",
    "lqi_observer_noiseless", "lqi_observer_noisy",
    "lqi_single_gain_noisy", "lqi_per_tick_noisy",
    "lqi_constraint_weight_0", "lqi_constraint_weight_100",
)


class DiagnosticLQI:
    """Instrumented LQI with either exact scaled state or output feedback."""

    def __init__(self, designs, feedback="observer"):
        if feedback not in ("observer", "oracle"):
            raise ValueError("feedback must be 'observer' or 'oracle'")
        self.designs = designs
        self.anchors = np.asarray([design["tick"] for design in designs], dtype=int)
        self.feedback = feedback
        self.du_limit = BMARK.RL["HEAD"]["DU_MAX"]
        self.u_limit = 1.0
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
        self.diagnostics = []

    def act(self, measured_y, tick, true_state_scaled=None):
        measured_y = np.asarray(measured_y, dtype=float)
        if measured_y.ndim == 1:
            measured_y = measured_y[None, :]
        if measured_y.shape != (self.xhat.shape[0], self.n_output):
            raise ValueError("measured_y must contain one eight-channel output vector per episode")
        index = BMARK._anchor_for_tick(tick, self.anchors)
        design = self.designs[index]

        if self.feedback == "oracle":
            if true_state_scaled is None:
                raise ValueError("oracle feedback requires the scaled true state deviation")
            self.xhat = np.asarray(true_state_scaled, dtype=float).copy()
            innovation = np.zeros_like(measured_y)
        else:
            if self.last_tick is not None:
                previous = self.designs[BMARK._anchor_for_tick(self.last_tick, self.anchors)]
                self.xhat = self.xhat @ previous["A"].T + self.u_prev @ previous["B"].T
            innovation = measured_y - self.xhat @ design["C"].T
            self.xhat += innovation @ design["observer_gain"].T

        estimate_error = (np.zeros(self.xhat.shape[0]) if true_state_scaled is None else
                          np.linalg.norm(self.xhat - true_state_scaled, axis=1))
        augmented = np.concatenate((self.xhat, self.u_prev, self.integral), axis=1)
        raw_increment = -(augmented @ design["lqi_gain"].T)
        rate_limited_increment = np.clip(raw_increment, -self.du_limit, self.du_limit)
        requested_command = self.u_prev + rate_limited_increment
        saturated = np.any(np.abs(requested_command) > self.u_limit + 1e-12, axis=1)
        command, actual_increment = BMARK.bounded_increment_command(
            self.u_prev, raw_increment, self.du_limit, self.u_limit)

        integral_before = self.integral.copy()
        estimated_output = self.xhat @ design["C"][self.integral_indices].T
        self.integral += np.where(saturated[:, None], 0.0, estimated_output)
        self.diagnostics.append({
            "raw_increment": raw_increment.copy(), "actual_increment": actual_increment.copy(),
            "integral_before": integral_before, "integral_after": self.integral.copy(),
            "innovation_norm": np.linalg.norm(innovation, axis=1),
            "state_estimation_error_norm": estimate_error,
            "rate_limited": np.any(np.abs(raw_increment) > self.du_limit + 1e-12, axis=1),
            "absolute_saturated": saturated,
            "integrator_frozen": saturated.copy(),
        })
        self.u_prev = command
        self.last_tick = int(tick)
        return command


def _run_lqi(product, disturbance, noise, designs, measurement_mode, sensor_noise=True):
    batch_size = noise.shape[0]
    params = O.product_params(product, batch_size)
    disturbances = np.repeat(disturbance, batch_size, axis=0)
    sensor = noise if sensor_noise else np.zeros_like(noise)
    env = PlantBatch(params, disturbances, sensor, np.ones(batch_size))
    feedback = "oracle" if measurement_mode == "oracle" else "observer"
    controller = DiagnosticLQI(designs, feedback=feedback)
    controller.reset(batch_size)
    commands = np.zeros((batch_size, T_TOTAL, O.N_X), dtype=float)
    for tick in range(T_TOTAL):
        if measurement_mode == "true_output":
            measured = env.Y_TRUE[:, tick]
        else:
            measured = env.Y[:, tick]
        true_state = ((env.S - env.S_star[:, tick]) / designs[0]["state_scale"][None, :])
        command = controller.act(measured, tick, true_state)
        commands[:, tick] = command
        env.step(command)
    trace = _diagnostic_arrays(controller.diagnostics)
    return env, commands, trace


def _diagnostic_arrays(items):
    names = tuple(items[0]) if items else ()
    return {name: np.stack([item[name] for item in items], axis=1) for name in names}


def _run_baseline(product, disturbance, noise, controller):
    return BMARK._run_controller(product, disturbance, noise, controller, "pid")


def _channel_diagnostics(y_true):
    rows = {}
    for index in range(O.N_X):
        tail = y_true[-30:, index]
        rows[f"x{index + 1}"] = {
            "tail_signed_bias": float(np.mean(tail)),
            "tail_absolute_bias": float(abs(np.mean(tail))),
            "tail_mae": float(np.mean(np.abs(tail))),
            "peak_absolute_error": float(np.max(np.abs(y_true[:, index]))),
        }
    return rows


def _channel_tail_summary(episode_rows):
    """Aggregate signed and absolute tail residuals by channel and controller."""
    controllers = {}
    for row in episode_rows:
        channels = controllers.setdefault(row["controller"], {})
        for channel, metrics in row["channel_tail_residuals"].items():
            target = channels.setdefault(channel, {})
            for name, value in metrics.items():
                target.setdefault(name, []).append(value)
    return {
        controller: {
            channel: {metric: _summarize(values) for metric, values in metrics.items()}
            for channel, metrics in channels.items()
        }
        for controller, channels in controllers.items()
    }


def _summarize(values):
    valid = np.asarray([value for value in values if value is not None and np.isfinite(value)], dtype=float)
    if not valid.size:
        return {"mean": None, "sd": None, "n": 0}
    return {"mean": float(valid.mean()),
            "sd": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
            "n": int(len(valid))}


def _paired_difference(candidate, reference):
    paired = [(float(left), float(right)) for left, right in zip(candidate, reference)
              if left is not None and right is not None and np.isfinite(left) and np.isfinite(right)]
    if not paired:
        return {"mean_candidate_minus_pid": None, "sd": None, "ci95": None, "n": 0}
    differences = np.asarray([left - right for left, right in paired], dtype=float)
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
    half_width = (float(student_t.ppf(0.975, len(differences) - 1) * sd / np.sqrt(len(differences)))
                  if len(differences) > 1 else None)
    return {"mean_candidate_minus_pid": mean, "sd": sd,
            "ci95": None if half_width is None else [mean - half_width, mean + half_width],
            "n": int(len(differences))}


def _trace_payload(trace, y_true, commands, replicate):
    index = int(replicate)
    du = np.diff(np.vstack((np.zeros((1, O.N_X)), commands[index])), axis=0)
    result = {
        "replicate": index,
        "true_output_error": y_true[index].tolist(),
        "u": commands[index].tolist(),
        "du_actual": du.tolist(),
    }
    for key, values in trace.items():
        result[key] = values[index].tolist()
    return result


def _variant_specs(schedules):
    return {
        "lqi_oracle_noiseless": (schedules["scheduled"], "oracle", False, False),
        "lqi_oracle_sensor_noise_ignored": (schedules["scheduled"], "oracle", True, True),
        "lqi_observer_noiseless": (schedules["scheduled"], "true_output", False, False),
        "lqi_observer_noisy": (schedules["scheduled"], "measured_output", True, False),
        "lqi_single_gain_noisy": (schedules["single_gain"], "measured_output", True, False),
        "lqi_per_tick_noisy": (schedules["per_tick"], "measured_output", True, False),
        "lqi_constraint_weight_0": (schedules["constraint_0"], "measured_output", True, False),
        "lqi_constraint_weight_100": (schedules["constraint_100"], "measured_output", True, False),
    }


def _build_schedules(product):
    return {
        "scheduled": BMARK.build_lqi_schedule(product, BMARK.DEFAULT_ANCHORS, constraint_weight=10.0),
        "single_gain": BMARK.build_lqi_schedule(product, (40,), constraint_weight=10.0),
        "per_tick": BMARK.build_lqi_schedule(product, tuple(range(T_START, T_TOTAL)), constraint_weight=10.0),
        "constraint_0": BMARK.build_lqi_schedule(product, BMARK.DEFAULT_ANCHORS, constraint_weight=0.0),
        "constraint_100": BMARK.build_lqi_schedule(product, BMARK.DEFAULT_ANCHORS, constraint_weight=100.0),
    }


def analyze_case(product, scenario, episodes=5, seed=6120400, trace_replicate=0, schedules=None):
    disturbance, description = BMARK.scenario_data(scenario)
    onset = BMARK.scenario_onset(disturbance)
    noise = np.stack([
        np.random.RandomState(seed + replicate).standard_normal((T_TOTAL, O.N_X)) for replicate in range(episodes)
    ])
    designs = _build_schedules(product) if schedules is None else schedules

    baseline = CL.regulators(product)
    no_control_env, no_control_u = BMARK._run_controller(product, disturbance, noise, None, "none")
    active = BMARK._response_channels(no_control_env.Y_TRUE[0], onset)
    outputs = {"none": (no_control_env, no_control_u, {})}

    pid_env, pid_u = _run_baseline(product, disturbance, noise, baseline["pid"])
    outputs["pid_matched"] = (pid_env, pid_u, {})
    mpc_env, mpc_u = BMARK._run_controller(product, disturbance, noise, baseline["mpc"], "mpc")
    outputs["mpc_matched"] = (mpc_env, mpc_u, {})

    for label, (schedule, measurement_mode, sensor_noise, oracle_flag) in _variant_specs(designs).items():
        mode = "oracle" if oracle_flag else measurement_mode
        env, commands, trace = _run_lqi(product, disturbance, noise, schedule, mode, sensor_noise)
        outputs[label] = (env, commands, trace)

    episode_rows = []
    traces = {}
    for label, (env, commands, trace) in outputs.items():
        for replicate in range(episodes):
            y_true = env.Y_TRUE[replicate]
            metrics = BMARK.episode_metrics(y_true, commands[replicate], disturbance, active, onset)
            channel_tail = _channel_diagnostics(y_true)
            episode_rows.append({
                "product": product, "scenario": scenario, "scenario_description": description,
                "controller": label, "replicate": replicate, "seed": int(seed + replicate),
                "onset_tick": onset, **metrics, "channel_tail_residuals": channel_tail,
                "nonintegrated_vibration_channels": {key: channel_tail[key] for key in ("x3", "x6")},
                "diagnostic_only": True,
            })
            if label in LQI_VARIANTS and replicate == trace_replicate:
                traces[label] = _trace_payload(trace, env.Y_TRUE, commands, replicate)

    groups = {}
    for row in episode_rows:
        groups.setdefault(row["controller"], []).append(row)
    summary = {
        label: {metric: _summarize([row[metric] for row in rows]) for metric in METRICS}
        for label, rows in groups.items()
    }
    pid_rows = groups["pid_matched"]
    paired = {}
    for label, rows in groups.items():
        if label == "pid_matched":
            continue
        paired[label] = {
            metric: _paired_difference([row[metric] for row in rows], [row[metric] for row in pid_rows])
            for metric in METRICS
        }
    return {
        "product": product, "scenario": scenario, "scenario_description": description,
        "episodes": int(episodes), "seed_start": int(seed), "onset_tick": int(onset),
        "response_channels": [int(index + 1) for index in np.flatnonzero(active)],
        "schedule_definitions": {
            "scheduled": {"ticks": list(BMARK.DEFAULT_ANCHORS), "constraint_weight": 10.0},
            "single_gain": {"ticks": [40], "constraint_weight": 10.0},
            "per_tick": {"ticks": list(range(T_START, T_TOTAL)), "pre_event_design_tick": T_START,
                         "constraint_weight": 10.0},
            "constraint_0": {"ticks": list(BMARK.DEFAULT_ANCHORS), "constraint_weight": 0.0},
            "constraint_100": {"ticks": list(BMARK.DEFAULT_ANCHORS), "constraint_weight": 100.0},
        },
        "summary": summary, "channel_tail_summary": _channel_tail_summary(episode_rows),
        "paired_vs_matched_pid": paired,
        "episodes_detail": episode_rows, "time_series": traces,
        "oracle_noise_invariance_max_u_difference": float(np.max(np.abs(
            outputs["lqi_oracle_noiseless"][1] - outputs["lqi_oracle_sensor_noise_ignored"][1]))),
    }


def build_report(products=(O.BASE_PRODUCT,), scenarios=("S1", "S4"), episodes=5, seed=6120400,
                 trace_replicate=0):
    products, scenarios = tuple(products), tuple(scenarios)
    if not products or any(product not in O.PRODUCTS for product in products):
        raise ValueError("products must be selected from plant_equations.PRODUCTS")
    if not scenarios or any(scenario not in BMARK.DEFAULT_SCENARIOS for scenario in scenarios):
        raise ValueError("scenarios must be S1-S4 and/or T1-T12")
    if episodes < 1 or not 0 <= trace_replicate < episodes:
        raise ValueError("episodes must be positive and trace_replicate must identify a replicate")
    cases = []
    for product_index, product in enumerate(products):
        schedules = _build_schedules(product)
        for scenario_index, scenario in enumerate(scenarios):
            case_seed = seed + product_index * 100000 + scenario_index * 1000
            cases.append(analyze_case(product, scenario, episodes, case_seed, trace_replicate, schedules))
    return {
        "study": "paired nonlinear LQI failure bisection and PID/LQI baseline comparison",
        "status": "DIAGNOSTIC_ONLY_NOT_ACCEPTANCE",
        "products": list(products), "scenarios": list(scenarios),
        "episodes_per_product_scenario": int(episodes), "seed_start": int(seed),
        "metrics": list(METRICS), "cases": cases,
        "official_acceptance_thresholds_changed": False,
        "production_checkpoint_modified": False, "cnn_training_started": False,
        "realized_l2_is_stability_guarantee": False,
        "interpretation": (
            "Oracle full-state feedback is an unattainable diagnostic upper bound. The noiseless-output and noisy-output "
            "observer pair separates observer/model mismatch from sensor-noise effects. Schedule and x3/x6 penalty variants "
            "are paired ablations, not new acceptance criteria. The PID/LQI comparison selects the PID base only as a "
            "candidate for a future hybrid study; no CNN residual was trained or evaluated."
        ),
    }


def _write_csv(path, report):
    rows = []
    for case in report["cases"]:
        for controller, metrics in case["summary"].items():
            row = {"product": case["product"], "scenario": case["scenario"],
                   "controller": controller, "episodes": case["episodes"]}
            for metric, values in metrics.items():
                row[f"{metric}_mean"] = values["mean"]
                row[f"{metric}_sd"] = values["sd"]
                row[f"{metric}_n"] = values["n"]
            rows.append(row)
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_channel_csv(path, report):
    rows = []
    for case in report["cases"]:
        for controller, channels in case["channel_tail_summary"].items():
            for channel, metrics in channels.items():
                row = {"product": case["product"], "scenario": case["scenario"],
                       "controller": controller, "channel": channel, "episodes": case["episodes"]}
                for metric, values in metrics.items():
                    row[f"{metric}_mean"] = values["mean"]
                    row[f"{metric}_sd"] = values["sd"]
                    row[f"{metric}_n"] = values["n"]
                rows.append(row)
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _product_key(product):
    return next((key for key, name in BMARK.PRODUCT_OF.items() if name == product), "custom")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", default="shaft", help="comma-separated product aliases or names")
    parser.add_argument("--scenarios", default="S1,S4", help="comma-separated scenario names")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=6120400)
    parser.add_argument("--trace-replicate", type=int, default=0)
    parser.add_argument("--output", default=DEFAULT_JSON)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--channel-csv", default=DEFAULT_CHANNEL_CSV)
    args = parser.parse_args(argv)
    aliases = {**{key: value for key, value in BMARK.PRODUCT_OF.items()}, "all": "all"}
    products = (list(O.PRODUCTS) if args.products.strip().lower() == "all" else
                [aliases.get(value.strip(), value.strip()) for value in args.products.split(",") if value.strip()])
    scenarios = [value.strip() for value in args.scenarios.split(",") if value.strip()]
    try:
        report = build_report(products, scenarios, args.episodes, args.seed, args.trace_replicate)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))
    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    csv_path = os.path.abspath(args.csv)
    _write_csv(csv_path, report)
    channel_csv_path = os.path.abspath(args.channel_csv)
    _write_channel_csv(channel_csv_path, report)
    print(f"Diagnostic cases={len(report['cases'])}; paired episodes/case={args.episodes}")
    for case in report["cases"]:
        print(f"{_product_key(case['product'])} / {case['scenario']}")
        for label in ("pid_matched", "lqi_oracle_noiseless", "lqi_observer_noiseless",
                      "lqi_observer_noisy", "lqi_single_gain_noisy", "lqi_per_tick_noisy",
                      "lqi_constraint_weight_0", "lqi_constraint_weight_100"):
            row = case["summary"][label]
            print(f"  {label}: static={row['static_bias_active_last_30']['mean']}, "
                  f"Ts={row['ts_first_10_consecutive_in_delta']['mean']}, "
                  f"OS={row['overshoot_active_mean']['mean']}, "
                  f"FA={row['false_alarm_command_fraction_quiet_channels_last_60']['mean']}, "
                  f"max|u|={row['max_abs_u']['mean']}, "
                  f"max|du|={row['max_abs_du']['mean']}")
        print(f"  oracle noise-invariance max abs delta-u={case['oracle_noise_invariance_max_u_difference']:.3g}")
    if "S1" in scenarios:
        s1 = next(case for case in report["cases"] if case["scenario"] == "S1")
        print("S1 tail channel residuals (mean signed bias / tail MAE):")
        for label in ("pid_matched", "lqi_oracle_noiseless", "lqi_observer_noisy"):
            channels = s1["channel_tail_summary"].get(label, {})
            values = [f"{name}={item['tail_signed_bias']['mean']:+.3f}/{item['tail_mae']['mean']:.3f}"
                      for name, item in channels.items()]
            print(f"  {label}: " + ", ".join(values))
    print(f"JSON: {output}\nCSV: {csv_path}\nChannel CSV: {channel_csv_path}")
    print("No acceptance limits, production checkpoint, or CNN training state were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
