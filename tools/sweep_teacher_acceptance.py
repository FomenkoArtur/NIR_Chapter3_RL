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
from gui.nomenclature import PRODUCT_OF
from config_rl import RL
from plant_batch import S_MIN, PlantBatch
from tools.validate_graphs import (TAIL_FA, TAIL_STATIC, frequency_report, gate, metrics,
                                   respond_mask)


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
                background_scale: float | None = None, seed: int = 11,
                error_deadband: float | None = None, error_window: int | None = None,
                persistence_window: int | None = None,
                release_persistence_window: int | None = None,
                release_deadband: float | None = None,
                fast_persistence_window: int | None = None,
                fast_error_threshold: float | None = None,
                fast_trend_window: int | None = None,
                fast_trend_threshold: float | None = None,
                channel_factors: np.ndarray | None = None,
                kp_factors: np.ndarray | None = None,
                ki_factors: np.ndarray | None = None,
                return_env: bool = False):
    disturbance = Sc.scenario(scenario, 1.0)
    noise = np.random.RandomState(seed).standard_normal(
        (1, config.T_TOTAL, config.N_PARAMS)
    )
    env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise)
    factors = _gain_scales(scale, channel, background_scale)
    if channel_factors is not None:
        factors = np.asarray(channel_factors, dtype=float)
        if factors.shape != (config.N_PARAMS,) or not np.isfinite(factors).all() or np.any(factors < 0.0):
            raise ValueError(f"channel_factors must contain {config.N_PARAMS} finite nonnegative values")
    factors = factors[None, :]
    gains = {key: np.asarray(RL["TEACHER"][key], dtype=float) * factors
             for key in ("kp0", "kp1", "ki")}
    if kp_factors is not None:
        kp_factors = np.asarray(kp_factors, dtype=float)
        if kp_factors.shape != (config.N_PARAMS,):
            raise ValueError(f"kp_factors must contain {config.N_PARAMS} values")
        gains["kp0"] *= kp_factors[None, :]
        gains["kp1"] *= kp_factors[None, :]
    if ki_factors is not None:
        ki_factors = np.asarray(ki_factors, dtype=float)
        if ki_factors.shape != (config.N_PARAMS,):
            raise ValueError(f"ki_factors must contain {config.N_PARAMS} values")
        gains["ki"] *= ki_factors[None, :]
    deadzone = RL["HEAD"]["DEADZONE_DU"] if deadzone is None else float(deadzone)
    error_deadband = RL["TEACHER"]["E_DEADBAND"] if error_deadband is None else float(error_deadband)
    error_window = RL["TEACHER"]["E_DEADBAND_WINDOW"] if error_window is None else int(error_window)
    persistence_window = (RL["TEACHER"]["PERSISTENCE_WINDOW"] if persistence_window is None
                          else int(persistence_window))
    release_persistence_window = (
        RL["TEACHER"]["RELEASE_PERSISTENCE_WINDOW"] if release_persistence_window is None
        else int(release_persistence_window)
    )
    release_deadband = (RL["TEACHER"]["RELEASE_DEADBAND"] if release_deadband is None
                        else float(release_deadband))
    fast_persistence_window = (
        RL["TEACHER"]["FAST_PERSISTENCE_WINDOW"] if fast_persistence_window is None
        else int(fast_persistence_window)
    )
    fast_error_threshold = (RL["TEACHER"]["FAST_ERROR_THRESHOLD"] if fast_error_threshold is None
                            else float(fast_error_threshold))
    fast_trend_window = (RL["TEACHER"]["FAST_TREND_WINDOW"] if fast_trend_window is None
                         else int(fast_trend_window))
    fast_trend_threshold = (RL["TEACHER"]["FAST_TREND_THRESHOLD"] if fast_trend_threshold is None
                            else float(fast_trend_threshold))
    if not 1 <= error_window <= config.WINDOW:
        raise ValueError(f"error_window must be between 1 and {config.WINDOW}")
    if not 1 <= persistence_window <= config.WINDOW:
        raise ValueError(f"persistence_window must be between 1 and {config.WINDOW}")
    if not 1 <= release_persistence_window <= config.WINDOW:
        raise ValueError(f"release_persistence_window must be between 1 and {config.WINDOW}")
    if not 1 <= fast_persistence_window <= config.WINDOW:
        raise ValueError(f"fast_persistence_window must be between 1 and {config.WINDOW}")
    if not 2 <= fast_trend_window <= config.WINDOW:
        raise ValueError(f"fast_trend_window must be between 2 and {config.WINDOW}")

    for _ in range(config.T_TOTAL - 1):
        window = (env.window(config.WINDOW) - 0.5) * 2.0
        if slow_window:
            fast_t = window[:, :, -T.M_AVG:].mean(axis=2) * 0.5
            fast_prev = window[:, :, -T.M_AVG - 1:-1].mean(axis=2) * 0.5
            slow_error = window[:, :, -slow_window:].mean(axis=2) * 0.5
            gate_error = window[:, :, -error_window:].mean(axis=2) * 0.5
            recent = window[:, :, -persistence_window:] * 0.5
            persistent = np.all(recent * gate_error[:, :, None] > 0.0, axis=2)
            gate_confident = (np.abs(gate_error) > error_deadband) & persistent
            magnitude = np.abs(fast_t)
            blend = np.clip((magnitude - T.Q1) / (T.Q2 - T.Q1), 0.0, 1.0)
            blend = blend * blend * (3.0 - 2.0 * blend)
            kp = gains["kp0"] + (gains["kp1"] - gains["kp0"]) * blend
            polarity = np.asarray(RL["TEACHER"]["POLARITY"], dtype=float)
            error_direction = np.asarray(RL["TEACHER"]["ERROR_DIRECTION"], dtype=float)
            channel_active = ((error_direction == 0.0)[None, :]
                              | (error_direction[None, :] * fast_t > 0.0))
            fast_recent = window[:, :, -fast_persistence_window:] * 0.5
            fast_persistent = np.all(fast_recent * fast_t[:, :, None] > 0.0, axis=2)
            trend = window[:, :, -1] - window[:, :, -fast_trend_window]
            trend_active = ((trend * fast_t > 0.0)
                            & (np.abs(trend) / (fast_trend_window - 1) > fast_trend_threshold))
            fast_confident = ((np.abs(fast_t) > fast_error_threshold)
                              & fast_persistent & trend_active
                              & np.asarray(RL["TEACHER"]["FAST_GATE_CHANNELS"], dtype=bool)[None, :])
            release_recent = window[:, :, -release_persistence_window:] * 0.5
            release_persistent = np.all(release_recent * fast_t[:, :, None] > 0.0, axis=2)
            release_confident = (np.abs(fast_t) > release_deadband) & release_persistent
            gate_confident = (((gate_confident | fast_confident) & channel_active)
                              | (release_confident & ~channel_active))
            integral_error = np.where(gate_confident, slow_error, 0.0)
            release_scale = np.asarray(RL["TEACHER"]["ERROR_RELEASE_SCALE"], dtype=float)
            release = np.where(channel_active, 1.0, release_scale[None, :])
            derivative_scale = np.asarray(RL["TEACHER"]["DERIVATIVE_SCALE"], dtype=float)
            du = (kp * (fast_t - fast_prev) * derivative_scale
                  + gains["ki"] * integral_error) * polarity * release
            fast_active = np.abs(fast_t) > T.DEFAULT_UNWIND_ERROR_MIN
            unwind_active = gate_confident & fast_active & (env.u * polarity * fast_t < 0.0)
            du = du - np.where(unwind_active, RL["TEACHER"]["UNWIND_GAIN"] * env.u, 0.0)
            du = np.where(gate_confident | unwind_active, du, 0.0)
            du = np.clip(du, -0.9 * RL["HEAD"]["DU_MAX"], 0.9 * RL["HEAD"]["DU_MAX"])
        else:
            du = T.teacher_du(window, gains, 0.9 * RL["HEAD"]["DU_MAX"],
                              error_deadband=error_deadband,
                              error_window=error_window, u_prev=env.u,
                              unwind_gain=RL["TEACHER"]["UNWIND_GAIN"],
                              unwind_error_min=RL["TEACHER"]["UNWIND_ERROR_MIN"],
                              polarity=RL["TEACHER"]["POLARITY"],
                              error_direction=RL["TEACHER"]["ERROR_DIRECTION"],
                              error_release_scale=RL["TEACHER"]["ERROR_RELEASE_SCALE"],
                              persistence_window=persistence_window,
                              derivative_scale=RL["TEACHER"]["DERIVATIVE_SCALE"],
                              release_persistence_window=release_persistence_window,
                              release_deadband=release_deadband,
                              fast_persistence_window=fast_persistence_window,
                              fast_error_threshold=fast_error_threshold,
                              fast_trend_window=fast_trend_window,
                              fast_trend_threshold=fast_trend_threshold,
                              fast_gate_channels=RL["TEACHER"]["FAST_GATE_CHANNELS"])
        du = np.sign(du) * np.maximum(
            np.abs(du) - deadzone, 0.0
        )
        env.step(np.clip(env.u + du, -1.0, 1.0))

    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
    values = metrics(result, disturbance, "shaft")
    return (values, env) if return_env else values


def teacher_fir(scale: float, channel: int | None = None, slow_window: int = 0,
                background_scale: float | None = None):
    """Linearized active-branch FIR of the smoothed incremental PI teacher."""
    factors = _gain_scales(scale, channel, background_scale)
    gains = {key: np.asarray(RL["TEACHER"][key], dtype=float) * factors
             for key in ("kp0", "kp1", "ki")}
    return T.teacher_fir(gains, config.WINDOW, integral_active=True,
                         integral_window=slow_window or T.M_AVG,
                         polarity=RL["TEACHER"]["POLARITY"],
                         error_direction=RL["TEACHER"]["ERROR_DIRECTION"],
                         error_release_scale=RL["TEACHER"]["ERROR_RELEASE_SCALE"],
                         derivative_scale=RL["TEACHER"]["DERIVATIVE_SCALE"],
                         active_error_direction=-1)


def constant_quench_response(commands):
    """Measure whether constant x8 commands can hold the S3 cooling-rate target."""
    disturbance = Sc.scenario("S3", 1.0)
    noise = np.zeros_like(disturbance)
    rows = []
    for command in commands:
        env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise)
        for tick in range(config.T_TOTAL - 1):
            u = np.zeros((1, config.N_PARAMS))
            if tick >= config.T_START:
                u[0, 7] = command
            env.step(u)
        y = 0.5 * np.tanh(env.Y_TRUE[0, :, 7] / (2.0 * S_MIN))
        result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
        acceptance = metrics(result, disturbance, "shaft")
        rows.append((float(command), float(y[-TAIL_STATIC:].mean()),
                     float(np.abs(y[-TAIL_STATIC:]).mean()), acceptance))
    return rows


def pulse_quench_sweep():
    """Evaluate short aggressive x8 corrections followed by steady compensation."""
    disturbance = Sc.scenario("S3", 1.0)
    noise = np.zeros_like(disturbance)
    rows = []
    for hold in (-0.67, -0.75, -0.8):
        for pulse in (-0.8, -0.9, -1.0):
            for duration in (1, 2, 3, 4, 6, 8):
                env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise)
                for tick in range(config.T_TOTAL - 1):
                    u = np.zeros((1, config.N_PARAMS))
                    if tick >= config.T_START:
                        u[0, 7] = pulse if tick < config.T_START + duration else hold
                    env.step(u)
                result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
                acceptance = metrics(result, disturbance, "shaft")
                passed = all(row[3] for row in gate("S3", acceptance))
                rows.append((passed, acceptance['Ts'], acceptance['OS'],
                             acceptance['static'], pulse, duration, hold))
    return sorted(rows, key=lambda row: (not row[0], row[1], row[2], row[3]))


def brake_quench_sweep():
    """Sweep pulse/hold/brake schedules with the actuator's per-tick slew limit."""
    disturbance = Sc.scenario("S3", 1.0)
    noise = np.zeros_like(disturbance)
    rows = []
    for hold in (-0.67, -0.75):
        for pulse_duration in (1, 2, 3, 4):
            for brake_start in (4, 6, 8, 10, 12):
                for brake_duration in (1, 2, 3):
                    for brake in (-0.2, 0.0, 0.2, 0.5):
                        env = PlantBatch(O.product_params(O.BASE_PRODUCT, 1), disturbance, noise)
                        previous = 0.0
                        for tick in range(config.T_TOTAL - 1):
                            u = np.zeros((1, config.N_PARAMS))
                            if tick >= config.T_START:
                                elapsed = tick - config.T_START
                                if elapsed < pulse_duration:
                                    target = -1.0
                                elif brake_start <= elapsed < brake_start + brake_duration:
                                    target = brake
                                else:
                                    target = hold
                                previous = float(np.clip(target, previous - 0.9, previous + 0.9))
                                u[0, 7] = previous
                            env.step(u)
                        result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
                        acceptance = metrics(result, disturbance, "shaft")
                        passed = all(row[3] for row in gate("S3", acceptance))
                        rows.append((passed, acceptance['Ts'], acceptance['OS'],
                                     acceptance['static'], hold, pulse_duration,
                                     brake_start, brake_duration, brake))
    return sorted(rows, key=lambda row: (not row[0], row[1], row[2], row[3]))


def optimize_s3_piecewise():
    """Batch-evaluate piecewise open-loop schedules against official S3 gates."""
    from config import DELTA, N_CONS, T_OBS, T_START
    from gui.ahp_weights import weighted_k

    disturbance = Sc.scenario("S3", 1.0)
    edges = np.asarray((1, 2, 3, 5, 7, 10, 13, 16, 20))
    n_stages = len(edges) + 1
    population_size = 64
    generations = 40
    rng = np.random.default_rng(20261203)
    response, _ = respond_mask(disturbance, "shaft")
    disturbance_batch = np.broadcast_to(
        disturbance, (population_size,) + disturbance.shape[1:]
    ).copy()
    noise_batch = np.zeros_like(disturbance_batch)
    parameters = O.product_params(O.BASE_PRODUCT, population_size)
    from gui.ahp_weights import weights_trajectory
    weights = weights_trajectory(config.T_TOTAL, config.N_PARAMS)
    tail = slice(config.T_TOTAL - TAIL_STATIC, config.T_TOTAL)

    def evaluate_population(commands):
        count = len(commands)
        if count == population_size:
            params, disturbances, noise = parameters, disturbance_batch, noise_batch
        else:
            params = O.product_params(O.BASE_PRODUCT, count)
            disturbances = np.broadcast_to(
                disturbance, (count,) + disturbance.shape[1:]
            ).copy()
            noise = np.zeros_like(disturbances)
        env = PlantBatch(params, disturbances, noise)
        previous = np.zeros(count)
        for tick in range(config.T_TOTAL - 1):
            u = np.zeros((count, config.N_PARAMS))
            if tick >= T_START:
                elapsed = tick - T_START
                stage = int(np.searchsorted(edges, elapsed, side="right"))
                previous = np.clip(commands[:, stage], previous - 0.9, previous + 0.9)
                u[:, 7] = previous
            env.step(u)
        error = 0.5 * np.tanh(env.Y_TRUE / (2.0 * S_MIN))
        k_error = np.einsum("bti,ti->bt", error, weights)
        static_k = np.abs(k_error[:, tail].mean(axis=1))
        static_ch = np.abs(error[:, tail][:, :, response].mean(axis=1)).max(axis=1)
        static = np.maximum(static_k, static_ch)
        segment = k_error[:, T_START:T_START + T_OBS]
        initial_sign = np.sign(segment[:, :5].mean(axis=1))
        peak = np.abs(segment[:, :max(5, min(T_OBS, 20))]).max(axis=1)
        peak = np.where(peak > 0.0, peak, 1.0)
        overshoot = np.where(
            initial_sign != 0.0,
            np.maximum((-initial_sign[:, None] * segment).max(axis=1), 0.0) / peak,
            0.0,
        )
        err = np.abs(error[:, T_START:T_START + T_OBS][:, :, response])
        in_band = (err <= DELTA).all(axis=2)
        windows = np.lib.stride_tricks.sliding_window_view(in_band, N_CONS, axis=1).all(axis=2)
        settling = np.where(windows.any(axis=1), windows.argmax(axis=1), T_OBS).astype(float)
        quiet = ~response
        fa = ((np.abs(env.U[:, config.T_TOTAL - TAIL_FA:, :][:, :, quiet])
               > config.IDLE_THRESHOLD).any(axis=2).mean(axis=1) if quiet.any()
              else np.zeros(count))
        max_u = np.abs(env.U[:, config.T_TOTAL - TAIL_FA:]).max(axis=(1, 2))
        results = {'static': static, 'static_K': static_k, 'static_ch': static_ch,
                   'Ts': settling, 'OS': overshoot, 'FA': fa, 'max_u': max_u}
        scores = (settling + 100.0 * overshoot + 1000.0 * static
                  + 100.0 * np.maximum(settling - 20.0, 0.0)
                  + 1000.0 * np.maximum(overshoot - 0.15, 0.0)
                  + 1000.0 * np.maximum(static - 0.01, 0.0))
        return scores, results

    population = rng.uniform(-1.0, 1.0, (population_size, n_stages))
    seed_schedules = np.array([
        [-1.0, -1.0, -1.0, -0.9, -0.8, -0.75, -0.7, -0.67, -0.67, -0.67],
        [-1.0, -0.9, -0.8, -0.75, -0.7, -0.67, -0.67, -0.67, -0.67, -0.67],
        [-0.9, -0.8, -0.75, -0.7, -0.67, -0.67, -0.67, -0.67, -0.67, -0.67],
        [-0.8, -0.8, -0.8, -0.8, -0.75, -0.7, -0.67, -0.67, -0.67, -0.67],
        [-1.0, -0.9, -0.8, -0.75, -0.6, -0.3, 0.0, -0.3, -0.67, -0.67],
        [-1.0, -0.8, -0.6, -0.3, 0.2, 0.4, 0.2, -0.4, -0.67, -0.67],
        [-1.0, -0.8, -0.6, -0.2, 0.5, 0.5, 0.0, -0.4, -0.67, -0.67],
    ])
    population[:len(seed_schedules)] = seed_schedules
    fitness, _ = evaluate_population(population)
    for generation in range(generations):
        trial = np.empty_like(population)
        indices = np.arange(population_size)
        for index in range(population_size):
            pool = np.delete(indices, index)
            a, b, c = rng.choice(pool, 3, replace=False)
            mutant = np.clip(population[a] + 0.7 * (population[b] - population[c]), -1.0, 1.0)
            crossover = rng.random(n_stages) < 0.8
            crossover[rng.integers(n_stages)] = True
            trial[index] = np.where(crossover, mutant, population[index])
        trial_fitness, _ = evaluate_population(trial)
        better = trial_fitness < fitness
        population[better], fitness[better] = trial[better], trial_fitness[better]
        if generation % 10 == 9:
            print(f"S3 schedule search generation {generation + 1}/{generations}: "
                  f"best score={fitness.min():.3f}", flush=True)
    best = int(fitness.argmin())
    commands = population[best]
    _, final = evaluate_population(commands[None, :])
    result = {key: float(value[0]) for key, value in final.items()}
    return commands, float(fitness[best]), result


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
        "--error-deadband", type=float, default=None,
        help="error-gate threshold in normalized process error; defaults to the active RL config value",
    )
    parser.add_argument(
        "--error-window", type=int, default=None,
        help="history length for the error gate; defaults to the active RL config value",
    )
    parser.add_argument(
        "--persistence-window", type=int, default=None,
        help="consecutive same-sign samples required by the error gate",
    )
    parser.add_argument("--release-persistence-window", type=int, default=None,
                        help="consecutive same-sign samples required to release a reversed command")
    parser.add_argument("--release-deadband", type=float, default=None,
                        help="minimum fast error required to activate the release branch")
    parser.add_argument("--fast-persistence-window", type=int, default=None,
                        help="consecutive same-sign samples for the large-error fast gate")
    parser.add_argument("--fast-error-threshold", type=float, default=None,
                        help="error magnitude that activates the large-error fast gate")
    parser.add_argument("--fast-trend-window", type=int, default=None,
                        help="samples used to confirm a monotonic error trend")
    parser.add_argument("--fast-trend-threshold", type=float, default=None,
                        help="minimum per-sample error slope for the fast trend gate")
    parser.add_argument("--fast-gate-channels", default=None,
                        help="comma-separated 0/1 flags selecting fast-gate channels")
    parser.add_argument("--channel-factors", default=None,
                        help="comma-separated gain multipliers for all eight channels")
    parser.add_argument("--derivative-factors", default=None,
                        help="comma-separated proportional/derivative fractions for all eight channels")
    parser.add_argument("--kp-factors", default=None,
                        help="comma-separated multiplier for kp0/kp1 on each channel")
    parser.add_argument("--ki-factors", default=None,
                        help="comma-separated multiplier for ki on each channel; diagnostic may exceed the gain-ratio bound")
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
    parser.add_argument(
        "--details", action="store_true",
        help="print tail error bias and maximum control by channel for the shaft",
    )
    parser.add_argument(
        "--quench-error-direction", type=int, choices=(-1, 0, 1), default=None,
        help="override x8 error branch: -1/1 acts on one error sign, 0 is bidirectional",
    )
    parser.add_argument(
        "--scenarios", default="S1,S2,S3,S4",
        help="comma-separated subset of S1-S4 to evaluate",
    )
    parser.add_argument("--quench-kp0", type=float, default=None,
                        help="override teacher kp0 only on x8")
    parser.add_argument("--quench-kp1", type=float, default=None,
                        help="override teacher kp1 only on x8")
    parser.add_argument("--quench-ki", type=float, default=None,
                        help="override teacher ki only on x8")
    parser.add_argument("--unwind-gain", type=float, default=None,
                        help="override command-unwind gain for a diagnostic run")
    parser.add_argument("--quench-release-scale", type=float, default=None,
                        help="override opposite-sign x8 gain fraction in [0,1]")
    parser.add_argument("--quench-derivative-scale", type=float, default=None,
                        help="override x8 error-derivative gain fraction in [0,1]")
    parser.add_argument("--moving-average", type=int, choices=(1, 2, 3), default=None,
                        help="override teacher short averaging length for this diagnostic process")
    parser.add_argument("--constant-x8", default=None,
                        help="comma-separated constant x8 commands for an S3 reachability sweep")
    parser.add_argument("--pulse-sweep", action="store_true",
                        help="search fixed S3 x8 pulse/hold schedules to assess transition reachability")
    parser.add_argument("--brake-sweep", action="store_true",
                        help="search pulse/hold/brake schedules under the actuator slew limit")
    parser.add_argument("--optimize-s3", action="store_true",
                        help="optimize an optimistic four-stage x8 schedule against official S3 gates")
    args = parser.parse_args()
    if args.moving_average is not None:
        T.M_AVG = args.moving_average
    if args.quench_error_direction is not None:
        RL["TEACHER"]["ERROR_DIRECTION"][-1] = float(args.quench_error_direction)
    for key, value in (("kp0", args.quench_kp0), ("kp1", args.quench_kp1), ("ki", args.quench_ki)):
        if value is not None:
            RL["TEACHER"][key][-1] = value
    if args.unwind_gain is not None:
        if args.unwind_gain < 0.0:
            parser.error("--unwind-gain must be nonnegative")
        RL["TEACHER"]["UNWIND_GAIN"] = args.unwind_gain
    if args.quench_release_scale is not None:
        if not 0.0 <= args.quench_release_scale <= 1.0:
            parser.error("--quench-release-scale must lie in [0,1]")
        RL["TEACHER"]["ERROR_RELEASE_SCALE"][-1] = args.quench_release_scale
    if args.quench_derivative_scale is not None:
        if not 0.0 <= args.quench_derivative_scale <= 1.0:
            parser.error("--quench-derivative-scale must lie in [0,1]")
        RL["TEACHER"]["DERIVATIVE_SCALE"][-1] = args.quench_derivative_scale
    if args.teacher_json:
        with open(args.teacher_json, encoding="utf-8") as source:
            gains = json.load(source)
        RL["TEACHER"].update({key: gains[key] for key in ("kp0", "kp1", "ki")})
    T.validate_gains(RL["TEACHER"], RL["TEACHER"]["KI_KP0_MAX_RATIO"])
    channel_factors = None
    if args.channel_factors is not None:
        try:
            channel_factors = np.asarray([float(value) for value in args.channel_factors.split(",")])
        except ValueError:
            parser.error("--channel-factors must be eight comma-separated numbers")
        if (channel_factors.shape != (config.N_PARAMS,) or not np.isfinite(channel_factors).all()
                or np.any(channel_factors < 0.0)):
            parser.error("--channel-factors must contain eight finite nonnegative values")
    if args.derivative_factors is not None:
        try:
            derivative_factors = np.asarray([float(value) for value in args.derivative_factors.split(",")])
        except ValueError:
            parser.error("--derivative-factors must be eight comma-separated numbers")
        if (derivative_factors.shape != (config.N_PARAMS,) or not np.isfinite(derivative_factors).all()
                or np.any((derivative_factors < 0.0) | (derivative_factors > 1.0))):
            parser.error("--derivative-factors must contain eight values in [0,1]")
        RL["TEACHER"]["DERIVATIVE_SCALE"] = derivative_factors.tolist()
    if args.fast_gate_channels is not None:
        try:
            fast_channels = np.asarray([int(value) for value in args.fast_gate_channels.split(",")])
        except ValueError:
            parser.error("--fast-gate-channels must be eight comma-separated 0/1 flags")
        if fast_channels.shape != (config.N_PARAMS,) or np.any(~np.isin(fast_channels, (0, 1))):
            parser.error("--fast-gate-channels must contain eight 0/1 flags")
        RL["TEACHER"]["FAST_GATE_CHANNELS"] = fast_channels.astype(bool).tolist()
    def parse_gain_factors(argument, option):
        if argument is None:
            return None
        try:
            values = np.asarray([float(value) for value in argument.split(",")])
        except ValueError:
            parser.error(f"{option} must be eight comma-separated numbers")
        if values.shape != (config.N_PARAMS,) or not np.isfinite(values).all() or np.any(values < 0.0):
            parser.error(f"{option} must contain eight finite nonnegative values")
        return values

    kp_factors = parse_gain_factors(args.kp_factors, "--kp-factors")
    ki_factors = parse_gain_factors(args.ki_factors, "--ki-factors")
    scenarios = [item.strip().upper() for item in args.scenarios.split(",") if item.strip()]
    if not scenarios or any(item not in {"S1", "S2", "S3", "S4"} for item in scenarios):
        parser.error("--scenarios must contain one or more of S1,S2,S3,S4")
    if args.constant_x8 is not None:
        commands = [float(value) for value in args.constant_x8.split(",")]
        if not commands or any(not -1.0 <= value <= 1.0 for value in commands):
            parser.error("--constant-x8 values must lie in [-1,1]")
        print("S3 constant x8 control: u8, signed bias, mean|tail error|, Ts, OS, static gate")
        for command, bias, absolute, acceptance in constant_quench_response(commands):
            print(f"  u8={command:+.3f}: bias={bias:+.5f}, mean|e|={absolute:.5f}, "
                  f"Ts={acceptance['Ts']:.1f}, OS={acceptance['OS']:.4f}, "
                  f"static={acceptance['static']:.5f}")
        return
    if args.pulse_sweep:
        print("S3 x8 pulse/hold sweep: status, Ts, OS, static, pulse, duration, hold")
        for passed, ts, os_, static, pulse, duration, hold in pulse_quench_sweep():
            print(f"  {'PASS' if passed else 'FAIL':4s} {ts:6.1f} {os_:7.4f} {static:8.5f} "
                  f"{pulse:+.2f} {duration:2d} {hold:+.2f}")
        return
    if args.brake_sweep:
        print("S3 x8 brake sweep: status, Ts, OS, static, hold, pulse duration, brake start, duration, level")
        for passed, ts, os_, static, hold, pulse_duration, start, duration, brake in brake_quench_sweep()[:30]:
            print(f"  {'PASS' if passed else 'FAIL':4s} {ts:6.1f} {os_:7.4f} {static:8.5f} "
                  f"{hold:+.2f} {pulse_duration:2d} {start:2d} {duration:2d} {brake:+.2f}")
        return
    if args.optimize_s3:
        commands, objective, acceptance = optimize_s3_piecewise()
        passed = all(row[3] for row in gate("S3", acceptance))
        print(f"S3 piecewise schedule by intervals [0,1,2,3,5,7,10,13,16,20,+]: "
              f"{commands.round(4).tolist()}, objective={objective:.4f}")
        print(f"  static={acceptance['static']:.5f}; Ts={acceptance['Ts']:.1f}; "
              f"OS={acceptance['OS']:.4f}; FA={acceptance['FA']:.4f}; "
              f"result={'PASS' if passed else 'FAIL'}")
        print(f"  static_K={acceptance['static_K']:.5f}; static_ch={acceptance['static_ch']:.5f}")
        return
    scales = [float(value) for value in args.scales.split(",")]

    for scale in scales:
        fir = teacher_fir(scale, args.channel, args.slow_window, args.background_scale)
        stability, _ = frequency_report(list(PRODUCT_OF), fir)
        unwind_gains = np.asarray(RL["TEACHER"]["UNWIND_GAIN"], dtype=float)
        if unwind_gains.ndim == 0:
            unwind_gains = np.full(config.N_PARAMS, float(unwind_gains))
        unwind_jac = -np.diag(unwind_gains)
        unwind_stability, _ = frequency_report(list(PRODUCT_OF), fir, u_prev_jac=unwind_jac)
        hold_stability, _ = frequency_report(list(PRODUCT_OF), np.zeros_like(fir))
        row = max(stability, key=lambda item: item['radius'])
        unwind_row = max(unwind_stability, key=lambda item: item['radius'])
        hold_row = max(hold_stability, key=lambda item: item['radius'])
        channel = "all" if args.channel is None else str(args.channel + 1)
        deadzone = RL["HEAD"]["DEADZONE_DU"] if args.deadzone is None else args.deadzone
        print(f"\nTeacher scale={scale:g}, channel={channel}, "
              f"background={args.background_scale if args.background_scale is not None else 'default'}, "
              f"deadzone={deadzone:g}, "
              f"integral window={args.slow_window or T.M_AVG}, "
              f"error gate window={args.error_window or RL['TEACHER']['E_DEADBAND_WINDOW']}; "
              f"worst active rho_out={row['radius']:.8f} ({row['stability']}) "
              f"for {row['key']} at t={row['tick']}; hold branch separately: "
              f"unwind rho_out={unwind_row['radius']:.8f} ({unwind_row['stability']}) "
              f"for {unwind_row['key']} at t={unwind_row['tick']}; "
              f"rho_out={hold_row['radius']:.8f} ({hold_row['stability']}) "
              f"for {hold_row['key']} at t={hold_row['tick']}")
        all_ok = all(item['ok'] for item in stability + unwind_stability)
        for scenario in scenarios:
            run = run_teacher(
                scenario, scale, args.channel, args.deadzone, args.slow_window,
                args.background_scale, error_deadband=args.error_deadband,
                error_window=args.error_window, return_env=args.details,
                persistence_window=args.persistence_window,
                release_persistence_window=args.release_persistence_window,
                release_deadband=args.release_deadband,
                fast_persistence_window=args.fast_persistence_window,
                fast_error_threshold=args.fast_error_threshold,
                fast_trend_window=args.fast_trend_window,
                fast_trend_threshold=args.fast_trend_threshold,
                channel_factors=channel_factors,
                kp_factors=kp_factors,
                ki_factors=ki_factors,
            )
            if args.details:
                result, env = run
                error = 0.5 * np.tanh(env.Y_TRUE[0] / (2.0 * S_MIN))
                bias = error[-TAIL_STATIC:].mean(axis=0)
                max_u = np.abs(env.U[0, config.T_TOTAL - TAIL_FA:]).max(axis=0)
                mean_u = env.U[0, -TAIL_STATIC:].mean(axis=0)
                print("    tail bias by channel:", np.round(bias, 4).tolist())
                print("    max |u| by channel:  ", np.round(max_u, 4).tolist())
                print("    tail mean u:         ", np.round(mean_u, 4).tolist())
                if scenario == "S3":
                    window = slice(config.T_START, min(config.T_START + 30, config.T_TOTAL))
                    print("    S3 x8 error:         ", np.round(env.Y_TRUE[0, window, 7], 4).tolist())
                    print("    S3 x8 command:       ", np.round(env.U[0, window, 7], 4).tolist())
                elif scenario == "S1":
                    window = slice(config.T_START, min(config.T_START + 30, config.T_TOTAL))
                    tail = slice(max(config.T_START, config.T_TOTAL - 20), config.T_TOTAL)
                    print("    S1 x1-x3 error:      ", np.round(env.Y_TRUE[0, window, :3], 4).tolist())
                    print("    S1 x1-x3 command:    ", np.round(env.U[0, window, :3], 4).tolist())
                    print("    S1 tail error:       ", np.round(env.Y_TRUE[0, tail, :3], 4).tolist())
                    print("    S1 tail command:     ", np.round(env.U[0, tail, :3], 4).tolist())
            else:
                result = run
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