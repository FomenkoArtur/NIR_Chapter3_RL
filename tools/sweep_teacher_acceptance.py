"""Evaluate scaled teacher gains against the RL acceptance limits.

This diagnostic does not write or alter model checkpoints or tuned parameters.
It uses the same physical episodes, metric gates, and frozen-time pole test as
``tools.validate_graphs`` so teacher feasibility can be checked before training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config
import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
import teacher as T
from config_rl import RL
from plant_batch import PlantBatch
from tools.validate_graphs import frequency_report, gate, metrics


def _gain_scales(scale: float, channel: int | None, background_scale: float | None = None):
    if channel is None:
        return np.full(config.N_PARAMS, scale, dtype=float)
    factors = np.full(
        config.N_PARAMS, 1.0 if background_scale is None else background_scale,
        dtype=float,
    )
    factors[channel] = scale
    return factors


def run_teacher(scenario: str, scale: float, channel: int | None = None,
                deadzone: float | None = None, slow_window: int = 0,
                background_scale: float | None = None, seed: int = 11):
    disturbance = Sc.scenario(scenario, 1.0)
    noise = np.random.RandomState(seed).standard_normal(
        (1, config.T_TOTAL, config.N_PARAMS)
    )
    env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise)
    factors = _gain_scales(scale, channel, background_scale)[None, :]
    gains = {key: np.asarray(RL["TEACHER"][key], dtype=float) * factors
             for key in ("kp0", "kp1", "ki")}
    deadzone = RL["HEAD"]["DEADZONE_DU"] if deadzone is None else float(deadzone)

    for _ in range(config.T_TOTAL - 1):
        window = (env.window(config.WINDOW) - 0.5) * 2.0
        if slow_window:
            fast_t = window[:, :, -T.M_AVG:].mean(axis=2) * 0.5
            fast_prev = window[:, :, -T.M_AVG - 1:-1].mean(axis=2) * 0.5
            slow_error = window[:, :, -slow_window:].mean(axis=2) * 0.5
            magnitude = np.abs(fast_t)
            blend = np.clip((magnitude - T.Q1) / (T.Q2 - T.Q1), 0.0, 1.0)
            blend = blend * blend * (3.0 - 2.0 * blend)
            kp = gains["kp0"] + (gains["kp1"] - gains["kp0"]) * blend
            du = kp * (fast_t - fast_prev) + gains["ki"] * slow_error
            du = np.clip(du, -0.9 * RL["HEAD"]["DU_MAX"], 0.9 * RL["HEAD"]["DU_MAX"])
        else:
            du = T.teacher_du(window, gains, 0.9 * RL["HEAD"]["DU_MAX"])
        du = np.sign(du) * np.maximum(
            np.abs(du) - deadzone, 0.0
        )
        env.step(np.clip(env.u + du, -1.0, 1.0))

    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
    return metrics(result, disturbance, "shaft")


def teacher_fir(scale: float, channel: int | None = None, slow_window: int = 0,
                background_scale: float | None = None):
    """Linearized active-branch FIR of the smoothed incremental PI teacher."""
    kp0 = np.asarray(RL["TEACHER"]["kp0"], dtype=float)
    ki = np.asarray(RL["TEACHER"]["ki"], dtype=float)
    taps = np.zeros((config.N_PARAMS, config.WINDOW), dtype=float)
    factors = _gain_scales(scale, channel, background_scale)
    taps[:, -1] += factors * kp0 / (2.0 * T.M_AVG)
    taps[:, -1 - T.M_AVG] -= factors * kp0 / (2.0 * T.M_AVG)
    integral_window = slow_window or T.M_AVG
    taps[:, -integral_window:] += (
        factors[:, None] * ki[:, None] / (2.0 * integral_window)
    )
    return taps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scales", default="0.05,0.1,0.2,0.35,0.5,0.75,1.0",
        help="comma-separated multipliers applied to all teacher gains",
    )
    parser.add_argument(
        "--teacher-json", default=None,
        help="optional JSON file with kp0/kp1/ki arrays to evaluate",
    )
    parser.add_argument(
        "--channel", type=int, choices=range(config.N_PARAMS), default=None,
        help="apply the scale to one channel only (0-based); default scales every channel",
    )
    parser.add_argument(
        "--deadzone", type=float, default=None,
        help="teacher deadzone in du; defaults to the active RL config value",
    )
    parser.add_argument(
        "--slow-window", type=int, default=0,
        help="use this history length for the integral error low-pass; 0 keeps the current fast filter",
    )
    parser.add_argument(
        "--background-scale", type=float, default=None,
        help="scale all non-target channels by this factor during a single-channel sweep",
    )
    parser.add_argument(
        "--compare-baselines", action="store_true",
        help="also evaluate the tuned PID and MPC controllers on S1-S4",
    )
    args = parser.parse_args()
    if args.teacher_json:
        with open(args.teacher_json, encoding="utf-8") as source:
            gains = json.load(source)
        RL["TEACHER"] = {key: gains[key] for key in ("kp0", "kp1", "ki")}
    scales = [float(value) for value in args.scales.split(",")]

    for scale in scales:
        stability, _ = frequency_report(
            ["shaft"], teacher_fir(
                scale, args.channel, args.slow_window, args.background_scale
            )
        )
        row = max(stability, key=lambda item: item['radius'])
        channel = "all" if args.channel is None else str(args.channel + 1)
        deadzone = RL["HEAD"]["DEADZONE_DU"] if args.deadzone is None else args.deadzone
        print(f"\nTeacher scale={scale:g}, channel={channel}, "
              f"background={args.background_scale if args.background_scale is not None else 'default'}, "
              f"deadzone={deadzone:g}, "
              f"integral window={args.slow_window or T.M_AVG}; "
              f"worst active rho_out={row['radius']:.8f} ({row['stability']}) at t={row['tick']}")
        all_ok = all(item['ok'] for item in stability)
        for scenario in ("S1", "S2", "S3", "S4"):
            result = run_teacher(
                scenario, scale, args.channel, args.deadzone, args.slow_window,
                args.background_scale,
            )
            checks = gate(scenario, result)
            ok = all(check[3] for check in checks)
            all_ok &= ok
            limits = ", ".join(
                f"{name}={value:.4f}/{limit:g}"
                for name, value, limit, _ in checks
            )
            print(f"  {scenario}: {'PASS' if ok else 'FAIL'} ({limits})")
        print(f"  teacher acceptance: {'PASS' if all_ok else 'FAIL'}")

    if args.compare_baselines:
        print("\nTuned controller baselines:")
        for scenario in ("S1", "S2", "S3", "S4"):
            disturbance = Sc.scenario(scenario, 1.0)
            results = CL.run_all(O.BASE_PRODUCT, disturbance, None, seed=11)
            for name in ("pid", "mpc"):
                result = SimpleNamespace(
                    N=results[name].N,
                    u=results[name].u,
                    Y_TRUE=results[name].Y_TRUE,
                )
                checks = gate(scenario, metrics(result, disturbance, "shaft"))
                ok = all(check[3] for check in checks)
                limits = ", ".join(
                    f"{metric}={value:.4f}/{limit:g}"
                    for metric, value, limit, _ in checks
                )
                print(f"  {name.upper()} {scenario}: {'PASS' if ok else 'FAIL'} ({limits})")


if __name__ == "__main__":
    main()