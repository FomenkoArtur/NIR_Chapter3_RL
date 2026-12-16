"""Этап 5б: DAgger со сменой изделия и измерение восстановления."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from plants import PlantBatch
from step2_family import (DT, KINDS, SEED, SIM_STEPS, _simulate_pid,
                          sample_family)
from step3_data import STEPS, _load_train
from step4_rung0 import privileged_features
from step5_adapt import (ADAPT_STRIDE, MAX_U, WINDOW, HistoryEncoder,
                         _finetune_encoder, _infer_encoder, _load_encoder,
                         _load_policy, _pid_from_estimate,
                         _probe_rollouts, _r2, _simulate_adaptive,
                         _transform_windows, _window, _window_bank,
                         _kwargs_for_kind)


PROBE_U = 0.08
PROBE_TICKS = 6
IDENTIFICATION_TICKS = 300
SWITCH_HORIZON_MULTIPLIER = 2
SHORT_WINDOW = 64
DAGGER_EPISODES = 450
MIXED_SWITCH_FRACTION = 0.40
VALB_SELECTION_SIZE = 250
CMA_POPULATION = 10
CMA_ITERATIONS = 18
RESIDUAL_CONSECUTIVE = 2
RESIDUAL_CALIBRATION = 200
DETECTOR_THRESHOLD = 6.598075319006739
DETECTOR_SCORE_FLOOR = 0.005
INTEGRATOR_DECAY = 0.5
ACTION_ASSIST_TICKS = 200
ESTIMATE_CONVERGENCE_STREAK = 3
ESTIMATE_LOG_TOLERANCE = float(np.log(1.25))
ESTIMATE_ZETA_TOLERANCE = 0.03
DEVICE = torch.device("cpu")


def _candidate_gains(objects, indices, log_scales):
    """Map dimensionless log PID gains to physical coefficients."""
    indices = np.asarray(indices, dtype=np.int64)
    scales = np.exp(np.clip(log_scales, -4.5, 4.5))
    gain = np.abs(objects["K"][indices])
    sign = np.sign(objects["K"][indices])
    if str(objects["kind"][indices[0]]) == "oscillatory":
        omega = objects["omega_n"][indices]
        factors = np.column_stack((1.0 / gain, omega / gain, 1.0 / (gain * omega)))
    else:
        tau = objects["T"][indices]
        factors = np.column_stack((1.0 / gain, 1.0 / (gain * tau), tau / gain))
    return sign[:, None] * scales * factors


def _evaluate_cma_population(objects, indices, candidates):
    count, population = candidates.shape[:2]
    scores = np.full((count, population), 1.0e6, dtype=np.float64)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if not local.size:
            continue
        object_indices = indices[local]
        vectors = candidates[local]
        gains = _candidate_gains(
            objects, np.repeat(object_indices, population),
            vectors.reshape(-1, 3)).reshape(-1, population, 3)
        repeated = np.repeat(object_indices, population)
        settled, iae, _ = _simulate_pid(
            objects, repeated, gains.reshape(-1, 3), SIM_STEPS)
        settled = settled.reshape(-1, population)
        iae = iae.reshape(-1, population)
        scores[local] = (~settled).astype(float) + 1.0e-4 * np.log1p(iae)
    return scores


def _tune_val_cma(objects, indices, seed=SEED + 710):
    """Vectorized diagonal CMA-ES; every validation object has its own search."""
    rng = np.random.default_rng(seed)
    count, dimension = len(indices), 3
    population = CMA_POPULATION
    mu = population // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights /= weights.sum()
    mueff = 1.0 / np.sum(weights ** 2)
    cc = (4.0 + mueff / dimension) / (dimension + 4.0 + 2.0 * mueff / dimension)
    cs = (mueff + 2.0) / (dimension + mueff + 5.0)
    c1 = 2.0 / ((dimension + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff)
              / ((dimension + 2.0) ** 2 + mueff))
    damping = 1.0 + 2.0 * max(0.0, np.sqrt((mueff - 1.0) / (dimension + 1.0)) - 1.0) + cs
    chi_n = np.sqrt(dimension) * (1.0 - 1.0 / (4.0 * dimension)
                                  + 1.0 / (21.0 * dimension ** 2))

    mean = np.tile(np.log(np.array([1.4, 0.12, 0.05])), (count, 1))
    sigma = np.full(count, 0.8)
    covariance = np.ones((count, dimension))
    path_c = np.zeros((count, dimension))
    path_sigma = np.zeros((count, dimension))
    best_x = mean.copy()
    best_score = np.full(count, np.inf)
    for _ in range(CMA_ITERATIONS):
        normal = rng.standard_normal((count, population, dimension))
        candidates = mean[:, None, :] + sigma[:, None, None] * np.sqrt(
            covariance[:, None, :]) * normal
        candidates = np.clip(candidates, -4.5, 4.5)
        scores = _evaluate_cma_population(objects, indices, candidates)
        order = np.argsort(scores, axis=1)
        elite = np.take_along_axis(candidates, order[:, :mu, None], axis=1)
        elite_scores = np.take_along_axis(scores, order[:, :mu], axis=1)
        improved = elite_scores[:, 0] < best_score
        best_x[improved] = elite[improved, 0]
        best_score[improved] = elite_scores[improved, 0]

        old_mean = mean.copy()
        mean = np.einsum("m,nmd->nd", weights, elite)
        step = (mean - old_mean) / np.maximum(sigma[:, None], 1e-12)
        path_sigma = ((1.0 - cs) * path_sigma
                      + np.sqrt(cs * (2.0 - cs) * mueff)
                      * step / np.sqrt(np.maximum(covariance, 1e-9)))
        path_norm = np.linalg.norm(path_sigma, axis=1)
        sigma *= np.exp((cs / damping) * (path_norm / chi_n - 1.0))
        sigma = np.clip(sigma, 0.08, 2.0)
        hsig = (path_norm / np.sqrt(1.0 - (1.0 - cs) ** (2.0 * (_ + 1)))
                < (1.4 + 2.0 / (dimension + 1.0)) * chi_n)
        path_c = ((1.0 - cc) * path_c
                  + hsig[:, None] * np.sqrt(cc * (2.0 - cc) * mueff) * step)
        normalized_elite = (elite - old_mean[:, None, :]) / np.maximum(
            sigma[:, None, None], 1e-12)
        rank_mu = np.einsum("m,nmd->nd", weights, normalized_elite ** 2)
        covariance = ((1.0 - c1 - cmu) * covariance
                      + c1 * (path_c ** 2 + (1.0 - hsig[:, None]) * cc
                              * (2.0 - cc) * covariance)
                      + cmu * rank_mu)
        covariance = np.clip(covariance, 1e-4, 100.0)
    gains = np.zeros((count, 3), dtype=float)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if local.size:
            gains[local] = _candidate_gains(objects, indices[local], best_x[local])
    flags = np.zeros(count, dtype=bool)
    iae = np.full(count, np.inf)
    for kind in KINDS:
        local = np.flatnonzero(objects["kind"][indices] == kind)
        if local.size:
            flags[local], iae[local], _ = _simulate_pid(
                objects, indices[local], gains[local], SIM_STEPS)
    return gains, flags, iae


def _plant(objects, indices, kind):
    values = {name: data[indices] for name, data in objects.items() if name != "kind"}
    return PlantBatch(**_kwargs_for_kind(kind, values))


def _copy_plant_rows(source, target, rows):
    if not len(rows):
        return
    target.state[rows] = 0.0
    shared_order = min(source.order, target.order)
    target.state[rows, :shared_order] = source.state[rows, :shared_order]
    width = min(source._delay_width, target._delay_width)
    for lag in range(width):
        source_col = (source._write_index - lag) % source._delay_width
        target_col = (target._write_index - lag) % target._delay_width
        target._u_history[rows, target_col] = source._u_history[rows, source_col]


def _shadow_plants(z, y, previous_y, source_plant, target_plant, switched):
    result = []
    kind_ids = np.argmax(z[:, :3], axis=1)
    for kind_id, kind in enumerate(KINDS):
        local = np.flatnonzero(kind_ids == kind_id)
        if not local.size:
            continue
        gain = np.sign(z[local, 3]) * np.exp(np.clip(z[local, 4], -8.0, 8.0))
        delay = np.maximum(0, np.rint(z[local, 8] / DT)).astype(int)
        kwargs = {"kind": "unstable" if kind == "sign" else kind,
                  "K": gain, "dt": DT, "delay": delay}
        if kind in ("unstable", "sign"):
            kwargs["T"] = np.exp(np.clip(z[local, 5], -5.0, 5.0))
        else:
            kwargs["omega_n"] = np.exp(np.clip(z[local, 6], -4.0, 4.0))
            kwargs["zeta"] = np.clip(z[local, 7], 0.01, 0.95)
        try:
            shadow = PlantBatch(**kwargs)
            shadow.state[:, 0] = y[local]
            if shadow.order == 2:
                shadow.state[:, 1] = (y[local] - previous_y[local]) / DT
            for shadow_rows, active_rows, active_plant in (
                    (np.flatnonzero(~switched[local]), local[~switched[local]], source_plant),
                    (np.flatnonzero(switched[local]), local[switched[local]], target_plant)):
                width = min(shadow._delay_width, active_plant._delay_width)
                for lag in range(width):
                    shadow_col = (shadow._write_index - lag) % shadow._delay_width
                    active_col = (active_plant._write_index - lag) % active_plant._delay_width
                    shadow._u_history[shadow_rows, shadow_col] = \
                        active_plant._u_history[active_rows, active_col]
            result.append((local, shadow))
        except (ValueError, FloatingPointError):
            continue
    return result


def _window_with_switch(history_y, history_u, end, detect_tick, mode):
    result = np.zeros((len(history_y), 2, WINDOW), dtype=np.float32)
    for row in range(len(history_y)):
        detected = detect_tick[row] >= 0 and end > detect_tick[row]
        width = SHORT_WINDOW if mode == "dual" and detected else WINDOW
        start = max(0, end - width)
        length = end - start
        if length:
            result[row, 0, WINDOW - length:] = history_y[row, start:end]
            result[row, 1, WINDOW - length:] = history_u[row, start:end]
    return result


def _estimate_matches_truth(estimate, truth, kinds):
    predicted_kind = np.asarray(KINDS)[np.argmax(estimate[:, :3], axis=1)]
    matches = (predicted_kind == kinds) & (np.sign(estimate[:, 3]) == np.sign(truth[:, 3]))
    matches &= np.abs(estimate[:, 4] - truth[:, 4]) <= ESTIMATE_LOG_TOLERANCE
    oscillatory = kinds == "oscillatory"
    first_order = ~oscillatory
    matches[first_order] &= (
        np.abs(estimate[first_order, 5] - truth[first_order, 5])
        <= ESTIMATE_LOG_TOLERANCE)
    matches[oscillatory] &= (
        (np.abs(estimate[oscillatory, 6] - truth[oscillatory, 6])
         <= ESTIMATE_LOG_TOLERANCE)
        & (np.abs(estimate[oscillatory, 7] - truth[oscillatory, 7])
           <= ESTIMATE_ZETA_TOLERANCE))
    matches &= np.abs(estimate[:, 8] - truth[:, 8]) <= DT
    return matches


def _simulate_pair_group(objects, source_indices, target_indices, switch_ticks,
                         source_gains, target_gains, model, input_scales,
                         target_mean, target_scale, policy, *, integrator_decay=INTEGRATOR_DECAY,
                         detector_threshold=DETECTOR_THRESHOLD,
                         window_mode="long", probe_amplitude=PROBE_U,
                         probe_ticks=PROBE_TICKS,
                         action_model=None, action_scale=1.0,
                         return_traces=False, oracle_known_parameters=False,
                         oracle_reset_integrator=False, steps=STEPS,
                         recovery_ends=None,
                         record_detector_scores=False, oracle_zeta=False):
    if not 0.0 <= integrator_decay <= 1.0:
        raise ValueError("integrator_decay must be in [0, 1]")
    if not np.isfinite(detector_threshold):
        raise ValueError("detector_threshold must be finite")
    count = len(source_indices)
    if steps <= 0:
        raise ValueError("steps must be positive")
    if recovery_ends is None:
        recovery_ends = np.full(count, steps, dtype=np.int32)
    else:
        recovery_ends = np.asarray(recovery_ends, dtype=np.int32)
        if (recovery_ends.shape != (count,) or np.any(recovery_ends > steps)
                or np.any(recovery_ends < switch_ticks)):
            raise ValueError("recovery_ends must have one endpoint per episode within steps")
    source_kind = str(objects["kind"][source_indices[0]])
    target_kind = str(objects["kind"][target_indices[0]])
    source_plant = _plant(objects, source_indices, source_kind)
    target_plant = _plant(objects, target_indices, target_kind)
    reference_plant = _plant(objects, target_indices, target_kind)
    switched = np.zeros(count, dtype=bool)
    detected = np.zeros(count, dtype=bool)
    consecutive = np.zeros(count, dtype=np.int32)
    residual_baseline = np.zeros(count, dtype=float)
    residual_variance = np.zeros(count, dtype=float)
    residual_count = np.zeros(count, dtype=np.int32)
    detect_tick = np.full(count, -1, dtype=np.int32)
    estimate_convergence_tick = np.full(count, -1, dtype=np.int32)
    estimate_convergence_streak = np.zeros(count, dtype=np.int32)
    source_features = privileged_features(objects, source_indices)
    target_features = privileged_features(objects, target_indices)
    integral = np.zeros(count)
    previous_error = np.zeros(count)
    derivative = np.zeros(count)
    gains = source_gains.copy()
    actor_command = np.zeros(count)
    actor_initialized = np.zeros(count, dtype=bool)
    initialized = np.zeros(count, dtype=bool)
    previous_y = np.zeros(count)
    residual_shadow = []
    reference_integral = np.zeros(count)
    reference_previous_error = np.zeros(count)
    reference_derivative = np.zeros(count)
    expert_integral = np.zeros(count)
    expert_previous_error = np.zeros(count)
    expert_derivative = np.zeros(count)
    y_history = np.zeros((count, steps), dtype=np.float32)
    u_history = np.zeros_like(y_history)
    expert_history = np.zeros_like(y_history)
    actual_errors = np.zeros_like(y_history)
    reference_errors = np.zeros_like(y_history)
    detector_score_history = (np.full((count, steps), np.nan, dtype=np.float32)
                              if record_detector_scores else None)
    peaks = np.zeros(count)
    switch_cold_peak = np.zeros(count)

    for tick in range(steps):
        newly_switched = (~switched) & (tick >= switch_ticks)
        if np.any(newly_switched):
            rows = np.flatnonzero(newly_switched)
            _copy_plant_rows(source_plant, target_plant, rows)
            _copy_plant_rows(source_plant, reference_plant, rows)
            switched[rows] = True
            reference_integral[rows] = 0.0
            reference_derivative[rows] = 0.0
            reference_previous_error[rows] = 1.0 - source_plant.output()[rows]
            expert_integral[rows] = 0.0
            expert_derivative[rows] = 0.0
            expert_previous_error[rows] = 1.0 - source_plant.output()[rows]
            if oracle_known_parameters:
                gains[rows] = _pid_from_estimate(target_features[rows], policy)
                initialized[rows] = True
                if oracle_reset_integrator:
                    integral[rows] = 0.0
                    derivative[rows] = 0.0
                    previous_error[rows] = 1.0 - source_plant.output()[rows]

        source_y = source_plant.output()
        target_y = target_plant.output()
        y = np.where(switched, target_y, source_y)
        y_history[:, tick] = y
        error = 1.0 - y
        derivative = 0.9 * derivative + 0.1 * (error - previous_error) / DT
        previous_error = error.copy()
        active = (tick >= IDENTIFICATION_TICKS) or oracle_known_parameters
        integral += np.where(active, np.clip(error, -1e4, 1e4) * DT, 0.0)

        if tick % ADAPT_STRIDE == 0:
            window = _window_with_switch(y_history, u_history, tick, detect_tick,
                                         window_mode)
            estimated = _infer_encoder(model, window, input_scales,
                                       target_mean, target_scale)
            newly_observed = switched & (tick >= switch_ticks)
            if np.any(newly_observed):
                matches = _estimate_matches_truth(
                    estimated, target_features, objects["kind"][target_indices])
                still_unconverged = newly_observed & (estimate_convergence_tick < 0)
                estimate_convergence_streak = np.where(
                    still_unconverged & matches,
                    estimate_convergence_streak + 1,
                    np.where(still_unconverged, 0, estimate_convergence_streak))
                converged_now = (still_unconverged
                                 & (estimate_convergence_streak
                                    >= ESTIMATE_CONVERGENCE_STREAK))
                estimate_convergence_tick[converged_now] = tick
            control_estimate = estimated
            if oracle_known_parameters:
                control_estimate = np.where(
                    switched[:, None], target_features, source_features)
            elif oracle_zeta:
                oracle_zeta_rows = switched & (
                    objects["kind"][target_indices] == "oscillatory")
                if np.any(oracle_zeta_rows):
                    control_estimate = estimated.copy()
                    control_estimate[oracle_zeta_rows, 7] = \
                        target_features[oracle_zeta_rows, 7]
            estimated_gains = _pid_from_estimate(control_estimate, policy)
            fresh = active & ~initialized
            gains[fresh] = estimated_gains[fresh]
            initialized[fresh] = True
            update = active & initialized & ~fresh
            gains[update] = 0.85 * gains[update] + 0.15 * estimated_gains[update]
            detected_update = active & detected
            gains[detected_update] = estimated_gains[detected_update]
            actor_rows = np.flatnonzero(detected)
            if action_model is not None and actor_rows.size:
                actor_input = _transform_windows(window[actor_rows], input_scales)
                with torch.no_grad():
                    predicted_action = action_model(torch.from_numpy(actor_input)).cpu().numpy()
                actor_command[actor_rows] = np.clip(
                    predicted_action.reshape(-1) * action_scale, -MAX_U, MAX_U)
                actor_initialized[actor_rows] = True
            residual_shadow = _shadow_plants(
                estimated, y, previous_y, source_plant, target_plant, switched)

        command = np.clip(gains[:, 0] * error + gains[:, 1] * integral
                          + gains[:, 2] * derivative, -MAX_U, MAX_U)
        command = np.where(active, command, 0.0)
        actor_active = (detected & actor_initialized
                        & (tick - detect_tick <= ACTION_ASSIST_TICKS)
                        & (tick >= detect_tick))
        command = np.where(actor_active, 0.3 * command + 0.7 * actor_command, command)
        if tick < PROBE_TICKS:
            command[:] = probe_amplitude

        teacher_gains = np.where(switched[:, None], target_gains, source_gains)
        expert_error = 1.0 - y
        expert_integral += np.clip(expert_error, -1e4, 1e4) * DT
        expert_derivative = (0.9 * expert_derivative
                             + 0.1 * (expert_error - expert_previous_error) / DT)
        expert_previous_error = expert_error.copy()
        expert_action = np.clip(teacher_gains[:, 0] * expert_error
                                + teacher_gains[:, 1] * expert_integral
                                + teacher_gains[:, 2] * expert_derivative,
                                -MAX_U, MAX_U)
        reference_y = reference_plant.output()
        ref_error = 1.0 - reference_y
        reference_integral += np.where(switched,
                                       np.clip(ref_error, -1e4, 1e4) * DT, 0.0)
        reference_derivative = (0.9 * reference_derivative
                                + 0.1 * (ref_error - reference_previous_error) / DT)
        ref_command = np.clip(teacher_gains[:, 0] * ref_error
                              + teacher_gains[:, 1] * reference_integral
                              + teacher_gains[:, 2] * reference_derivative,
                              -MAX_U, MAX_U)
        ref_command = np.where(switched, ref_command, 0.0)
        reference_previous_error = ref_error.copy()
        expert_history[:, tick] = expert_action
        u_history[:, tick] = command

        source_next = source_plant.step(np.where(switched, 0.0, command))
        target_next = target_plant.step(np.where(switched, command, 0.0))
        reference_next = reference_plant.step(ref_command)
        next_y = np.where(switched, target_next, source_next)
        actual_errors[:, tick] = 1.0 - next_y
        reference_errors[:, tick] = 1.0 - reference_next
        peaks = np.maximum(peaks, np.abs(next_y))
        switch_cold_peak = np.where((~initialized) | (tick < IDENTIFICATION_TICKS),
                                    np.maximum(switch_cold_peak, np.abs(next_y)),
                                    switch_cold_peak)

        predicted_next = np.full(count, np.nan)
        for local, shadow in residual_shadow:
            predicted_next[local] = shadow.step(command[local])
        has_prediction = np.isfinite(predicted_next)
        residual = np.abs(next_y - np.nan_to_num(predicted_next, nan=next_y))
        eligible_detection = (~detected & (tick >= IDENTIFICATION_TICKS) & has_prediction
                              & (not oracle_known_parameters))
        calibrating = eligible_detection & (residual_count < RESIDUAL_CALIBRATION)
        calibration_delta = residual[calibrating] - residual_baseline[calibrating]
        residual_count[calibrating] += 1
        residual_baseline[calibrating] += calibration_delta / residual_count[calibrating]
        residual_variance[calibrating] += (
            calibration_delta * (residual[calibrating] - residual_baseline[calibrating])
            - residual_variance[calibrating]
        ) / residual_count[calibrating]
        armed = eligible_detection & (residual_count >= RESIDUAL_CALIBRATION)
        residual_scale = np.maximum(np.sqrt(np.maximum(residual_variance, 0.0)),
                                    DETECTOR_SCORE_FLOOR)
        detector_score = (residual - residual_baseline) / residual_scale
        if detector_score_history is not None:
            detector_score_history[:, tick] = np.where(armed, detector_score, np.nan)
        spike = armed & (detector_score > detector_threshold)
        consecutive = np.where(spike, consecutive + 1,
                               np.where(armed, 0, consecutive))
        baseline_update = armed & ~spike
        delta = residual[baseline_update] - residual_baseline[baseline_update]
        residual_baseline[baseline_update] += 0.01 * delta
        residual_variance[baseline_update] = (
            0.99 * residual_variance[baseline_update] + 0.01 * delta ** 2)
        trigger = armed & (consecutive >= RESIDUAL_CONSECUTIVE)
        if np.any(trigger):
            rows = np.flatnonzero(trigger)
            detected[rows] = True
            detect_tick[rows] = tick
            integral[rows] *= integrator_decay
            if window_mode == "clear":
                y_history[rows, :tick + 1] = 0.0
                u_history[rows, :tick + 1] = 0.0
        previous_y = next_y.copy()

    recovery = np.full(count, np.inf)
    reference_recovery = np.full(count, np.inf)
    for row in range(count):
        start = int(switch_ticks[row])
        end = int(recovery_ends[row])
        actual_tail = np.maximum.accumulate(
            np.abs(actual_errors[row, start:end][::-1]))[::-1]
        reference_tail = np.maximum.accumulate(
            np.abs(reference_errors[row, start:end][::-1]))[::-1]
        valid = np.flatnonzero(actual_tail <= 0.05)
        ref_valid = np.flatnonzero(reference_tail <= 0.05)
        if valid.size:
            recovery[row] = valid[0] * DT
        if ref_valid.size:
            reference_recovery[row] = ref_valid[0] * DT
    ratio_pass = (np.isfinite(recovery) & np.isfinite(reference_recovery)
                  & (recovery <= 2.0 * np.maximum(reference_recovery, DT)))
    recovered = np.isfinite(recovery)
    result = {"recovery": recovery, "reference_recovery": reference_recovery,
              "ratio_pass": ratio_pass, "recovered": recovered,
              "detected": detected, "detect_tick": detect_tick,
              "estimate_convergence_tick": estimate_convergence_tick,
              "detect_after_switch_seconds": np.where(
                  detected, (detect_tick - switch_ticks) * DT, np.nan),
              "estimate_convergence_seconds": np.where(
                  estimate_convergence_tick >= 0,
                  (estimate_convergence_tick - switch_ticks) * DT, np.nan),
              "peaks": peaks, "cold_peak": switch_cold_peak,
              "errors": actual_errors}
    if return_traces:
        result.update({"y": y_history, "u": u_history,
                       "teacher_action": expert_history})
    if detector_score_history is not None:
        result["detector_scores"] = detector_score_history
    return result


def _make_pairs(objects, count, rng, source_pool=None, target_pool=None):
    if source_pool is None:
        source_pool = np.arange(len(objects["kind"]))
    if target_pool is None:
        target_pool = source_pool
    sources, targets = [], []
    pair_number = 0
    for source_kind in KINDS:
        for target_kind in KINDS:
            n = count // 9 + int(pair_number < count % 9)
            pair_number += 1
            src_options = source_pool[objects["kind"][source_pool] == source_kind]
            dst_options = target_pool[objects["kind"][target_pool] == target_kind]
            if not len(src_options) or not len(dst_options):
                continue
            src = rng.choice(src_options, n, replace=n > len(src_options))
            dst = rng.choice(dst_options, n, replace=n > len(dst_options))
            same = src == dst
            while np.any(same):
                dst[same] = rng.choice(dst_options, int(same.sum()), replace=True)
                same = src == dst
            sources.extend(src.tolist())
            targets.extend(dst.tolist())
    sources = np.asarray(sources[:count], dtype=np.int64)
    targets = np.asarray(targets[:count], dtype=np.int64)
    permutation = rng.permutation(len(sources))
    return sources[permutation], targets[permutation]


def _run_pairs(objects, sources, targets, switch_ticks, gains_by_index, model,
               scales, target_mean, target_scale, policy, *, integrator_decay=INTEGRATOR_DECAY,
               detector_threshold=DETECTOR_THRESHOLD,
               window_mode="long", action_model=None, action_scale=1.0,
               return_traces=False, oracle_known_parameters=False,
               oracle_reset_integrator=False, record_detector_scores=False,
               oracle_zeta=False, steps=STEPS, recovery_ends=None):
    count = len(sources)
    result = {key: np.zeros(count, dtype=dtype) for key, dtype in (
        ("recovery", float), ("reference_recovery", float), ("ratio_pass", bool),
        ("recovered", bool), ("detected", bool), ("detect_tick", np.int32),
        ("estimate_convergence_tick", np.int32),
        ("detect_after_switch_seconds", float),
        ("estimate_convergence_seconds", float),
        ("peaks", float), ("cold_peak", float))}
    if not return_traces:
        result["recovery"].fill(np.inf)
        result["reference_recovery"].fill(np.inf)
        result["detect_after_switch_seconds"].fill(np.nan)
        result["estimate_convergence_seconds"].fill(np.nan)
    result["detect_tick"].fill(-1)
    result["estimate_convergence_tick"].fill(-1)
    if return_traces:
        result.update({"y": np.zeros((count, steps), np.float32),
                       "u": np.zeros((count, steps), np.float32),
                       "teacher_action": np.zeros((count, steps), np.float32)})
    if record_detector_scores:
        result["detector_scores"] = np.full((count, steps), np.nan, dtype=np.float32)
    pairs = defaultdict(list)
    for row, (source, target) in enumerate(zip(sources, targets)):
        pairs[(str(objects["kind"][source]), str(objects["kind"][target]))].append(row)
    for (source_kind, target_kind), row_list in pairs.items():
        rows = np.asarray(row_list, dtype=np.int64)
        src, dst = sources[rows], targets[rows]
        group_result = _simulate_pair_group(
            objects, src, dst, switch_ticks[rows], gains_by_index[src],
            gains_by_index[dst], model, scales, target_mean, target_scale,
            policy, integrator_decay=integrator_decay,
            detector_threshold=detector_threshold, window_mode=window_mode,
            action_model=action_model, action_scale=action_scale,
            return_traces=return_traces,
            oracle_known_parameters=oracle_known_parameters,
            oracle_reset_integrator=oracle_reset_integrator,
            steps=steps,
            recovery_ends=(None if recovery_ends is None else recovery_ends[rows]),
            record_detector_scores=record_detector_scores,
            oracle_zeta=oracle_zeta)
        for key in result:
            result[key][rows] = group_result[key]
    return result


def _build_dagger_set(objects, eligible, teacher_gains, model, scales,
                      target_mean, target_scale, policy, rng):
    source_pool = np.asarray(eligible, dtype=np.int64)
    sources, targets = _make_pairs(
        objects, DAGGER_EPISODES, rng, source_pool, source_pool)
    switch_ticks = rng.integers(int(0.38 * STEPS), int(0.62 * STEPS),
                                size=len(sources), dtype=np.int32)
    rollouts = _run_pairs(
        objects, sources, targets, switch_ticks, teacher_gains, model, scales,
        target_mean, target_scale, policy, window_mode="long", return_traces=True)

    windows, features, actions, identifiable, post_switch = [], [], [], [], []
    post_count = 0
    for row in range(len(sources)):
        switch = int(switch_ticks[row])
        endpoints = (max(1, switch - 64), min(STEPS, switch + 64),
                     min(STEPS, switch + 128), min(STEPS, switch + 256),
                     min(STEPS, switch + 512))
        for end in endpoints:
            if end <= 0:
                continue
            if end > switch:
                start = max(switch, end - WINDOW)
                length = end - start
                sample = np.zeros((2, WINDOW), dtype=np.float32)
                if length:
                    sample[0, WINDOW - length:] = rollouts["y"][row, start:end]
                    sample[1, WINDOW - length:] = rollouts["u"][row, start:end]
                target_index = targets[row]
                post_count += 1
            else:
                sample = _window(rollouts["y"][row:row + 1],
                                 rollouts["u"][row:row + 1], end)[0]
                target_index = sources[row]
            windows.append(sample)
            features.append(privileged_features(objects, np.array([target_index]))[0])
            actions.append(rollouts["teacher_action"][row, end - 1])
            identifiable.append(end <= switch or end - switch >= SHORT_WINDOW)
            post_switch.append(end > switch)
    windows = np.asarray(windows, dtype=np.float32)
    features = np.asarray(features, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    return (windows, features, actions, post_count / len(windows), sources, targets,
            switch_ticks, np.asarray(identifiable, dtype=bool),
            np.asarray(post_switch, dtype=bool))


def _assemble_mixed_replay(base_windows, base_features, switch_windows,
                           switch_features, identifiable, post_switch, rng):
    switch_indices = np.flatnonzero(identifiable & post_switch)
    if not switch_indices.size:
        raise ValueError("DAgger не сформировал идентифицируемых окон после смены")
    ordinary_count = int(round(len(switch_indices)
                               * (1.0 - MIXED_SWITCH_FRACTION)
                               / MIXED_SWITCH_FRACTION))
    ordinary_indices = rng.choice(len(base_windows), ordinary_count,
                                  replace=ordinary_count > len(base_windows))
    replay_windows = np.concatenate((base_windows[ordinary_indices],
                                     switch_windows[switch_indices]))
    replay_features = np.concatenate((base_features[ordinary_indices],
                                      switch_features[switch_indices]))
    is_switch = np.concatenate((np.zeros(ordinary_count, dtype=bool),
                                np.ones(len(switch_indices), dtype=bool)))
    is_post_switch = is_switch.copy()
    order = rng.permutation(len(replay_windows))
    replay_windows = replay_windows[order]
    replay_features = replay_features[order]
    is_switch = is_switch[order]
    is_post_switch = is_post_switch[order]
    return replay_windows, replay_features, is_switch, is_post_switch


def _train_action_head(windows, actions, scales, seed=SEED + 711):
    model = HistoryEncoder(1).to(DEVICE)
    x = torch.from_numpy(_transform_windows(windows, scales))
    action_scale = max(float(np.quantile(np.abs(actions), 0.9)), 0.1)
    y = torch.from_numpy(np.clip(actions / action_scale, -10.0, 10.0)[:, None].astype(np.float32))
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-5)
    model.train()
    for _ in range(35):
        for bx, by in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    return model, action_scale


def _feature_report(objects, indices, prediction):
    target = privileged_features(objects, indices)
    kinds = objects["kind"][indices]
    result = {}
    result["log_abs_K_R2"] = float(_r2(target[:, 4:5], prediction[:, 4:5])[0])
    first_order = np.isin(kinds, ("unstable", "sign"))
    oscillatory = kinds == "oscillatory"
    result["log_T_R2"] = float(_r2(target[first_order, 5:6], prediction[first_order, 5:6])[0])
    result["log_omega_n_R2"] = float(_r2(target[oscillatory, 6:7],
                                          prediction[oscillatory, 6:7])[0])
    result["zeta_R2"] = float(_r2(target[oscillatory, 7:8], prediction[oscillatory, 7:8])[0])
    result["theta_R2"] = float(_r2(target[:, 8:9], prediction[:, 8:9])[0])
    result["sign_accuracy"] = float(np.mean(np.sign(target[:, 3]) == np.sign(prediction[:, 3])))
    result["kind_accuracy"] = float(np.mean(np.argmax(target[:, :3], axis=1)
                                            == np.argmax(prediction[:, :3], axis=1)))
    result["delay_exact_accuracy"] = float(np.mean(
        np.rint(target[:, 8] / DT) == np.rint(prediction[:, 8] / DT)))
    return result


def _pair_table(objects, sources, targets, outcome):
    rows = []
    for source_kind in KINDS:
        for target_kind in KINDS:
            mask = ((objects["kind"][sources] == source_kind)
                    & (objects["kind"][targets] == target_kind))
            if not mask.any():
                continue
            recovery = outcome["recovery"][mask]
            ref = outcome["reference_recovery"][mask]
            finite_recovery = recovery[np.isfinite(recovery)]
            finite_reference = ref[np.isfinite(ref)]
            rows.append((source_kind, target_kind, int(mask.sum()),
                         float(outcome["recovered"][mask].mean()),
                         float(outcome["ratio_pass"][mask].mean()),
                         float(np.median(finite_recovery))
                         if finite_recovery.size else float("inf"),
                         float(np.quantile(finite_recovery, 0.90))
                         if finite_recovery.size else float("inf"),
                         float(np.median(finite_reference))
                         if finite_reference.size else float("inf"),
                         float(np.quantile(finite_reference, 0.90))
                         if finite_reference.size else float("inf")))
    return rows


def _print_pair_table(title, rows):
    print(f"\n{title}")
    print(f"{'из → в':<28} {'N':>5} {'вернулся':>10} {'≤2× PID':>10} "
          f"{'t50 CNN':>10} {'t90 CNN':>10} {'t50 PID':>10} {'t90 PID':>10}")
    for (source, target, count, recovered, passed, recovery, recovery_p90,
         reference, reference_p90) in rows:
        print(f"{source + ' → ' + target:<28} {count:>5d} {recovered:>9.1%} "
              f"{passed:>9.1%} {recovery:>10.3g} {recovery_p90:>10.3g} "
              f"{reference:>10.3g} {reference_p90:>10.3g}")


def _save_action_head(path, model, action_scale):
    payload = {f"weight_{key}": value.detach().cpu().numpy()
               for key, value in model.state_dict().items()}
    payload["action_scale"] = np.asarray(action_scale)
    np.savez_compressed(path, **payload)


def _load_action_head(path):
    if not path.exists():
        return None, 1.0
    with np.load(path, allow_pickle=False) as archive:
        state = {key[len("weight_"):]: torch.from_numpy(archive[key].copy())
                 for key in archive.files if key.startswith("weight_")}
        action_scale = float(archive["action_scale"])
    model = HistoryEncoder(1).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model, action_scale


def _load_or_create_val_b(data_dir):
    path = data_dir / "val-b.npz"
    if path.exists():
        return _load_train(path)
    split = sample_family(np.random.default_rng(SEED + 760), 500)
    np.savez_compressed(path, **split)
    return split


def _timing_statistics(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"n": 0, "p50_seconds": None, "p90_seconds": None}
    return {"n": int(finite.size),
            "p50_seconds": float(np.median(finite)),
            "p90_seconds": float(np.quantile(finite, 0.90))}


def _json_number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _save_episode_timeline(path, objects, sources, targets, switch_ticks,
                           network, oracle, oracle_reset,
                           source_stable_before_switch,
                           oracle_stable_before_switch,
                           relative_speed_pass=None):
    fields = ("source_index", "target_index", "source_kind", "target_kind",
              "switch_tick", "detection_after_switch_seconds",
              "estimate_convergence_seconds", "network_return_seconds",
              "oracle_return_seconds", "oracle_reset_return_seconds",
              "pid_reference_return_seconds",
              "network_recovered", "oracle_recovered", "network_within_2x_pid",
              "network_within_2x_oracle",
              "oracle_within_2x_pid", "oracle_reset_recovered",
              "oracle_reset_within_2x_pid", "source_stable_before_switch",
              "oracle_stable_before_switch")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row, (source, target) in enumerate(zip(sources, targets)):
            writer.writerow({
                "source_index": int(source),
                "target_index": int(target),
                "source_kind": str(objects["kind"][source]),
                "target_kind": str(objects["kind"][target]),
                "switch_tick": int(switch_ticks[row]),
                "detection_after_switch_seconds": network["detect_after_switch_seconds"][row],
                "estimate_convergence_seconds": network["estimate_convergence_seconds"][row],
                "network_return_seconds": network["recovery"][row],
                "oracle_return_seconds": oracle["recovery"][row],
                "oracle_reset_return_seconds": oracle_reset["recovery"][row],
                "pid_reference_return_seconds": network["reference_recovery"][row],
                "network_recovered": bool(network["recovered"][row]),
                "oracle_recovered": bool(oracle["recovered"][row]),
                "network_within_2x_pid": bool(network["ratio_pass"][row]),
                "network_within_2x_oracle": (
                    bool(relative_speed_pass[row]) if relative_speed_pass is not None
                    else False),
                "oracle_within_2x_pid": bool(oracle["ratio_pass"][row]),
                "oracle_reset_recovered": bool(oracle_reset["recovered"][row]),
                "oracle_reset_within_2x_pid": bool(oracle_reset["ratio_pass"][row]),
                "source_stable_before_switch": bool(source_stable_before_switch[row]),
                "oracle_stable_before_switch": bool(oracle_stable_before_switch[row]),
            })


def _preflight(data_dir, results_dir):
    val_b = _load_or_create_val_b(data_dir)
    indices = np.arange(len(val_b["kind"]))
    model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)
    cma_path = data_dir / "step5b_cma_valb.npz"
    if cma_path.exists():
        with np.load(cma_path, allow_pickle=False) as archive:
            gains_by_index, cma_ok = archive["gains"], archive["settled"]
        if gains_by_index.shape != (len(indices), 3):
            gains_by_index = None
    else:
        gains_by_index = None
    if gains_by_index is None:
        gains_by_index, cma_ok, cma_iae = _tune_val_cma(
            val_b, indices, seed=SEED + 761)
        np.savez_compressed(cma_path, gains=gains_by_index, settled=cma_ok,
                            iae=cma_iae, population=CMA_POPULATION,
                            iterations=CMA_ITERATIONS, seed=SEED + 761)
    action_model, action_scale = _load_action_head(data_dir / "step5b_action_head.npz")
    rng = np.random.default_rng(SEED + 762)
    sources, targets = _make_pairs(val_b, len(indices), rng)
    switch_ticks = rng.integers(int(0.38 * STEPS), int(0.62 * STEPS),
                                size=len(sources), dtype=np.int32)
    recovery_ends = np.minimum(
        switch_ticks + SWITCH_HORIZON_MULTIPLIER * (STEPS - switch_ticks),
        SWITCH_HORIZON_MULTIPLIER * STEPS).astype(np.int32)
    extended_steps = int(recovery_ends.max())

    print("Этап 5б preflight: потолок истинных параметров и таймлайн CNN (val-b)")
    print(f"CMA-ES PID reference val-b: {int(cma_ok.sum())}/{len(cma_ok)} "
          f"({cma_ok.mean():.1%})")
    oracle = _run_pairs(
        val_b, sources, targets, switch_ticks, gains_by_index, model, scales,
        target_mean, target_scale, policy, window_mode="long",
        oracle_known_parameters=True, return_traces=True, steps=extended_steps,
        recovery_ends=recovery_ends)
    oracle_reset = _run_pairs(
        val_b, sources, targets, switch_ticks, gains_by_index, model, scales,
        target_mean, target_scale, policy, window_mode="long",
        oracle_known_parameters=True, oracle_reset_integrator=True,
        steps=extended_steps, recovery_ends=recovery_ends)
    network = _run_pairs(
        val_b, sources, targets, switch_ticks, gains_by_index, model, scales,
        target_mean, target_scale, policy, integrator_decay=INTEGRATOR_DECAY,
        window_mode="long", action_model=action_model,
        action_scale=action_scale, return_traces=True, steps=extended_steps,
        recovery_ends=recovery_ends)
    oracle_recovered = oracle["recovered"]
    relative_speed_pass = (
        oracle_recovered & network["recovered"]
        & (network["recovery"] <= 2.0 * np.maximum(oracle["recovery"], DT)))
    relative_speed_fraction = (
        float(relative_speed_pass.sum() / oracle_recovered.sum())
        if oracle_recovered.any() else None)
    network_oracle_return_ratio = (
        float(network["recovered"].mean() / oracle_recovered.mean())
        if oracle_recovered.any() else None)
    oracle_rows = _pair_table(val_b, sources, targets, oracle)
    oracle_reset_rows = _pair_table(val_b, sources, targets, oracle_reset)
    network_rows = _pair_table(val_b, sources, targets, network)
    _print_pair_table("Oracle: истинные параметры, интегратор сохранён", oracle_rows)
    _print_pair_table("Oracle: истинные параметры, интегратор сброшен", oracle_reset_rows)
    _print_pair_table("Текущая CNN: распределение времени перехода", network_rows)

    timeline_path = results_dir / "step5b_episode_timeline_extended.csv"
    source_stable = np.zeros(len(sources), dtype=bool)
    oracle_source_stable = np.zeros(len(sources), dtype=bool)
    for row, switch_tick in enumerate(switch_ticks):
        start = max(0, int(switch_tick) - int(1.0 / DT))
        source_stable[row] = bool(np.all(
            np.abs(1.0 - network["y"][row, start:switch_tick]) <= 0.05))
        oracle_source_stable[row] = bool(np.all(
            np.abs(1.0 - oracle["y"][row, start:switch_tick]) <= 0.05))
    _save_episode_timeline(timeline_path, val_b, sources, targets, switch_ticks,
                           network, oracle, oracle_reset, source_stable,
                           oracle_source_stable, relative_speed_pass)
    true_detection = (network["detected"]
                      & (network["detect_tick"] >= switch_ticks))
    false_detection = (network["detected"]
                       & (network["detect_tick"] < switch_ticks))
    detection_times = np.where(true_detection,
                               network["detect_after_switch_seconds"], np.nan)
    detection = _timing_statistics(detection_times)
    convergence = _timing_statistics(network["estimate_convergence_seconds"])
    returned = _timing_statistics(network["recovery"])
    source_stable_fraction = float(source_stable.mean())
    oracle_recovered_if_source_stable = (
        float(oracle["recovered"][source_stable].mean())
        if source_stable.any() else None)
    network_recovered_if_source_stable = (
        float(network["recovered"][source_stable].mean())
        if source_stable.any() else None)
    metrics = {
        "validation_split": "val-b",
        "episodes": int(len(sources)),
        "episode_horizon_multiplier_after_switch": SWITCH_HORIZON_MULTIPLIER,
        "simulation_steps_max": extended_steps,
        "simulation_seconds_max": float(extended_steps * DT),
        "post_switch_horizon_seconds": _timing_statistics(
            (recovery_ends - switch_ticks) * DT),
        "detector_threshold": DETECTOR_THRESHOLD,
        "integrator_decay": INTEGRATOR_DECAY,
        "cma_pid_stability": float(cma_ok.mean()),
        "oracle_recovered_fraction": float(oracle["recovered"].mean()),
        "oracle_within_2x_pid_fraction": float(oracle["ratio_pass"].mean()),
        "oracle_return_time_seconds": _timing_statistics(oracle["recovery"]),
        "oracle_reset_recovered_fraction": float(oracle_reset["recovered"].mean()),
        "oracle_reset_within_2x_pid_fraction": float(oracle_reset["ratio_pass"].mean()),
        "oracle_reset_return_time_seconds": _timing_statistics(oracle_reset["recovery"]),
        "network_recovered_fraction": float(network["recovered"].mean()),
        "network_within_2x_pid_fraction": float(network["ratio_pass"].mean()),
        "network_within_2x_oracle_given_oracle_returns": relative_speed_fraction,
        "network_to_oracle_return_fraction_ratio": network_oracle_return_ratio,
        "network_meets_85pct_oracle_return_target": (
            bool(network_oracle_return_ratio >= 0.85)
            if network_oracle_return_ratio is not None else False),
        "network_true_detection_fraction": float(true_detection.mean()),
        "network_false_detection_before_switch_fraction": float(false_detection.mean()),
        "network_detection_after_switch": detection,
        "network_parameter_convergence": convergence,
        "network_return_time_seconds": returned,
        "source_stable_before_switch_fraction": source_stable_fraction,
        "oracle_source_stable_before_switch_fraction": float(oracle_source_stable.mean()),
        "oracle_recovered_given_source_stable": oracle_recovered_if_source_stable,
        "network_recovered_given_source_stable": network_recovered_if_source_stable,
        "oracle_recovered_given_oracle_stable": float(
            oracle["recovered"][oracle_source_stable].mean())
            if oracle_source_stable.any() else None,
        "oracle_within_2x_pid_given_oracle_stable": float(
            oracle["ratio_pass"][oracle_source_stable].mean())
            if oracle_source_stable.any() else None,
        "oracle_by_type_pair": [
            {"source": row[0], "target": row[1], "count": row[2],
             "recovered_fraction": row[3], "within_2x_pid_fraction": row[4],
             "return_p50_seconds": _json_number(row[5]),
             "return_p90_seconds": _json_number(row[6]),
             "pid_p50_seconds": _json_number(row[7]),
             "pid_p90_seconds": _json_number(row[8])}
            for row in oracle_rows],
        "oracle_reset_by_type_pair": [
            {"source": row[0], "target": row[1], "count": row[2],
             "recovered_fraction": row[3], "within_2x_pid_fraction": row[4],
             "return_p50_seconds": _json_number(row[5]),
             "return_p90_seconds": _json_number(row[6]),
             "pid_p50_seconds": _json_number(row[7]),
             "pid_p90_seconds": _json_number(row[8])}
            for row in oracle_reset_rows],
        "network_by_type_pair": [
            {"source": row[0], "target": row[1], "count": row[2],
             "recovered_fraction": row[3], "within_2x_pid_fraction": row[4],
             "return_p50_seconds": _json_number(row[5]),
             "return_p90_seconds": _json_number(row[6]),
             "pid_p50_seconds": _json_number(row[7]),
             "pid_p90_seconds": _json_number(row[8])}
            for row in network_rows],
        "episode_timeline_csv": str(timeline_path),
    }
    output = results_dir / "step5b_preflight_extended.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСроки после смены удвоены индивидуально: max={extended_steps * DT:.1f} с, "
          f"доступное окно p50/p90="
          f"{np.median((recovery_ends - switch_ticks) * DT):.1f}/"
          f"{np.quantile((recovery_ends - switch_ticks) * DT, 0.9):.1f} с.\n"
          f"Сроки CNN относительно смены (threshold={DETECTOR_THRESHOLD:.4f}, секунды):")
    for label, stats in (("обнаружение", detection),
                         ("сходимость параметров", convergence),
                         ("возврат в полосу", returned)):
        print(f"  {label}: n={stats['n']}/{len(sources)}, "
              f"p50={stats['p50_seconds']}, p90={stats['p90_seconds']}")
    print(f"Правильное обнаружение: {true_detection.mean():.1%}; "
          f"ложное до смены: {false_detection.mean():.1%}; "
          f"исходный объект был устойчив в последнюю секунду: "
          f"CNN {source_stable_fraction:.1%}, oracle "
          f"{oracle_source_stable.mean():.1%}; oracle возврат среди устойчивых "
          f"{_json_number(metrics['oracle_recovered_given_oracle_stable'])}")
    print(f"Итог: oracle вернулся {oracle['recovered'].mean():.1%}; "
          f"oracle reset {oracle_reset['recovered'].mean():.1%}; "
          f"CNN вернулся {network['recovered'].mean():.1%}; "
          f"≤2× PID: oracle {oracle['ratio_pass'].mean():.1%}, "
          f"oracle reset {oracle_reset['ratio_pass'].mean():.1%}, "
          f"CNN {network['ratio_pass'].mean():.1%}")
    print(f"Новый критерий: CNN ≤2× oracle среди oracle-возвратов="
          f"{relative_speed_fraction:.1%}; доля фактических возвратов CNN/oracle="
          f"{network_oracle_return_ratio:.1%} (цель ≥85%)")
    print(f"Таймлайн: {timeline_path}; JSON: {output}")


def _save_encoder(path, model, scales, target_mean, target_scale):
    payload = {f"weight_{key}": value.detach().cpu().numpy()
               for key, value in model.state_dict().items()}
    payload.update(input_scales=scales, target_mean=target_mean,
                   target_scale=target_scale)
    np.savez_compressed(path, **payload)


def _write_failure_report(path, objects, indices, settled, iae, prediction):
    fields = ("val_index", "kind", "K", "T", "omega_n", "zeta", "theta",
              "iae", "predicted_kind", "predicted_sign", "predicted_log_abs_K",
              "predicted_log_T", "predicted_log_omega_n", "predicted_zeta",
              "predicted_theta")
    failed = ~settled
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for local in np.flatnonzero(failed):
            object_index = int(indices[local])
            row = {"val_index": object_index,
                   "kind": str(objects["kind"][object_index]),
                   "K": float(objects["K"][object_index]),
                   "T": _json_number(objects["T"][object_index]),
                   "omega_n": _json_number(objects["omega_n"][object_index]),
                   "zeta": _json_number(objects["zeta"][object_index]),
                   "theta": float(objects["delay"][object_index] * DT),
                   "iae": _json_number(iae[local]),
                   "predicted_kind": KINDS[int(np.argmax(prediction[local, :3]))],
                   "predicted_sign": float(np.sign(prediction[local, 3])),
                   "predicted_log_abs_K": float(prediction[local, 4]),
                   "predicted_log_T": float(prediction[local, 5]),
                   "predicted_log_omega_n": float(prediction[local, 6]),
                   "predicted_zeta": float(prediction[local, 7]),
                   "predicted_theta": float(prediction[local, 8])}
            writer.writerow(row)
    return int(failed.sum())


def _failure_counts_by_kind(objects, settled):
    return {kind: {"failed": int(np.sum((objects["kind"] == kind) & ~settled)),
                   "total": int(np.sum(objects["kind"] == kind))}
            for kind in KINDS}


def _failure_diagnostics(objects, indices, settled, prediction):
    truth = privileged_features(objects, indices)
    kinds = objects["kind"][indices]
    failed = ~settled

    def summary(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            return None
        return {"p10": float(np.quantile(values, 0.10)),
                "median": float(np.median(values)),
                "p90": float(np.quantile(values, 0.90))}

    result = {"feature_metrics": _feature_report(objects, indices, prediction),
              "by_kind": {}}
    for kind in KINDS:
        local = (kinds == kind) & failed
        count = int(local.sum())
        total = int(np.sum(kinds == kind))
        if not count:
            result["by_kind"][kind] = {"failed": 0, "total": total}
            continue
        predicted_kind = np.asarray(KINDS)[np.argmax(prediction[local, :3], axis=1)]
        actual_abs_k = np.abs(objects["K"][indices[local]])
        delays = objects["delay"][indices[local]]
        item = {"failed": count, "total": total,
                "actual_abs_K_p10_median_p90": summary(actual_abs_k),
                "actual_theta_seconds_p10_median_p90": summary(delays * DT),
                "predicted_kind_counts": {
                    predicted: int(np.sum(predicted_kind == predicted))
                    for predicted in KINDS},
                "median_absolute_log_abs_K_error": float(np.median(
                    np.abs(prediction[local, 4] - truth[local, 4]))),
                "median_absolute_delay_error_ticks": float(np.median(
                    np.abs(np.rint(prediction[local, 8] / DT) - delays)))}
        if kind in ("unstable", "sign"):
            actual_t = objects["T"][indices[local]]
            item["actual_T_p10_median_p90"] = summary(actual_t)
            item["median_absolute_log_T_error"] = float(np.median(
                np.abs(prediction[local, 5] - truth[local, 5])))
        else:
            actual_omega = objects["omega_n"][indices[local]]
            actual_zeta = objects["zeta"][indices[local]]
            item["actual_omega_n_p10_median_p90"] = summary(actual_omega)
            item["actual_zeta_p10_median_p90"] = summary(actual_zeta)
            item["median_absolute_log_omega_n_error"] = float(np.median(
                np.abs(prediction[local, 6] - truth[local, 6])))
            item["median_absolute_zeta_error"] = float(np.median(
                np.abs(prediction[local, 7] - truth[local, 7])))
        result["by_kind"][kind] = item
    return result


def _train_balanced_checkpoint(data_dir, results_dir):
    started = time.perf_counter()
    train = _load_train(data_dir / "train.npz")
    val = _load_train(data_dir / "val.npz")
    val_b = _load_or_create_val_b(data_dir)
    teacher_data = _load_train(data_dir / "teacher_train.npz")
    indices = np.arange(len(val["kind"]))
    base_model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)

    teacher_indices = teacher_data["source_index"].astype(np.int64)
    train_teacher_gains = np.zeros((len(train["kind"]), 3), dtype=float)
    train_teacher_gains[teacher_indices] = teacher_data["teacher_pid"]
    rng = np.random.default_rng(SEED + 780)

    base_settled, base_iae, _, base_cold = _simulate_adaptive(
        val, indices, base_model, scales, target_mean, target_scale, policy,
        SEED + 781, do_switch=False, min_identification_ticks=IDENTIFICATION_TICKS,
        freeze_after_start=True, probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    train_probe = _probe_rollouts(train, teacher_indices,
                                  probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    base_windows, base_features = _window_bank(
        train_probe, train, teacher_indices, rng, samples_per_object=4)

    dagger = _build_dagger_set(
        train, teacher_indices, train_teacher_gains, base_model, scales,
        target_mean, target_scale, policy, rng)
    (dagger_windows, dagger_features, dagger_actions, dagger_post_fraction,
     dagger_sources, dagger_targets, dagger_switch_ticks, identifiable,
     post_switch) = dagger
    replay_windows, replay_features, is_switch, is_post_switch = _assemble_mixed_replay(
        base_windows, base_features, dagger_windows, dagger_features,
        identifiable, post_switch, rng)
    dataset_path = data_dir / "step5b_mixed_replay.npz"
    np.savez_compressed(
        dataset_path, windows=replay_windows, privileged=replay_features,
        is_switch_episode=is_switch, is_post_switch=is_post_switch,
        ordinary_fraction=np.asarray(1.0 - is_switch.mean()),
        switch_fraction=np.asarray(is_switch.mean()),
        post_switch_fraction=np.asarray(is_post_switch.mean()))

    candidate_model = HistoryEncoder(len(target_mean)).to(DEVICE)
    candidate_model.load_state_dict(base_model.state_dict())
    _finetune_encoder(candidate_model, replay_windows, replay_features, scales,
                      target_mean, target_scale, rng, epochs=3)
    action_model, action_scale = _train_action_head(
        dagger_windows, dagger_actions, scales, seed=SEED + 782)

    candidate_settled, candidate_iae, _, candidate_cold = _simulate_adaptive(
        val, indices, candidate_model, scales, target_mean, target_scale, policy,
        SEED + 783, do_switch=False, min_identification_ticks=IDENTIFICATION_TICKS,
        freeze_after_start=True, probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)

    cma_path = data_dir / "step5b_cma_valb.npz"
    if not cma_path.exists():
        all_val_b_indices = np.arange(len(val_b["kind"]))
        cma_gains, cma_ok, cma_iae = _tune_val_cma(
            val_b, all_val_b_indices, seed=SEED + 761)
        np.savez_compressed(cma_path, gains=cma_gains, settled=cma_ok,
                            iae=cma_iae, population=CMA_POPULATION,
                            iterations=CMA_ITERATIONS, seed=SEED + 761)
    with np.load(cma_path, allow_pickle=False) as archive:
        val_b_gains, val_b_cma_ok = archive["gains"], archive["settled"]
    if val_b_gains.shape != (len(val_b["kind"]), 3):
        raise ValueError("CMA-ES PID cache не соответствует val-b; запустите --preflight")

    selection_pool = np.arange(VALB_SELECTION_SIZE, len(val_b["kind"]))
    if len(selection_pool) < 9:
        raise ValueError("val-b недостаточен для отдельной selection-части")
    switch_rng = np.random.default_rng(SEED + 784)
    sources, targets = _make_pairs(
        val_b, VALB_SELECTION_SIZE, switch_rng, selection_pool, selection_pool)
    switch_ticks = switch_rng.integers(int(0.38 * STEPS), int(0.62 * STEPS),
                                       size=len(sources), dtype=np.int32)

    baseline_switch = _run_pairs(
        val_b, sources, targets, switch_ticks, val_b_gains, base_model, scales,
        target_mean, target_scale, policy, integrator_decay=INTEGRATOR_DECAY,
        action_model=action_model, action_scale=action_scale)
    candidate_switch = _run_pairs(
        val_b, sources, targets, switch_ticks, val_b_gains, candidate_model, scales,
        target_mean, target_scale, policy, integrator_decay=INTEGRATOR_DECAY,
        action_model=action_model, action_scale=action_scale)
    baseline_score = float(base_settled.mean() + baseline_switch["recovered"].mean())
    candidate_score = float(candidate_settled.mean()
                             + candidate_switch["recovered"].mean())
    candidate_meets_val_floor = candidate_settled.mean() >= 0.90
    if candidate_meets_val_floor and candidate_score > baseline_score:
        model = candidate_model
        no_switch, no_switch_iae, cold_peak = (
            candidate_settled, candidate_iae, candidate_cold)
        chosen_switch = candidate_switch
        model_selection = "balanced DAgger fine-tune"
    else:
        model = base_model
        no_switch, no_switch_iae, cold_peak = base_settled, base_iae, base_cold
        chosen_switch = baseline_switch
        model_selection = "baseline checkpoint"

    encoder_path = data_dir / "adapt_encoder_step5b.npz"
    _save_encoder(encoder_path, model, scales, target_mean, target_scale)
    _save_action_head(data_dir / "step5b_action_head.npz", action_model, action_scale)
    np.savez_compressed(data_dir / "step5b_dagger_labels.npz",
                        teacher_action=dagger_actions, privileged=dagger_features,
                        post_switch_fraction=np.asarray(dagger_post_fraction),
                        source_index=dagger_sources, target_index=dagger_targets,
                        switch_tick=dagger_switch_ticks, identifiable=identifiable,
                        post_switch=post_switch)

    val_probe = _probe_rollouts(val, indices, probe_amplitude=PROBE_U,
                               probe_ticks=PROBE_TICKS)
    val_windows = _window(val_probe["y"], val_probe["u"], WINDOW)
    base_prediction = _infer_encoder(base_model, val_windows, scales,
                                    target_mean, target_scale)
    candidate_prediction = _infer_encoder(candidate_model, val_windows, scales,
                                          target_mean, target_scale)
    val_prediction = (candidate_prediction if model_selection == "balanced DAgger fine-tune"
                      else base_prediction)
    feature_metrics = _feature_report(val, indices, val_prediction)
    failed_by_kind = _failure_counts_by_kind(val, no_switch)
    baseline_failed_by_kind = _failure_counts_by_kind(val, base_settled)
    candidate_failed_by_kind = _failure_counts_by_kind(val, candidate_settled)
    baseline_failure_path = results_dir / "step5b_val_baseline_failures.csv"
    candidate_failure_path = results_dir / "step5b_val_candidate_failures.csv"
    failure_path = results_dir / "step5b_val_failures.csv"
    baseline_failure_count = _write_failure_report(
        baseline_failure_path, val, indices, base_settled, base_iae, base_prediction)
    candidate_failure_count = _write_failure_report(
        candidate_failure_path, val, indices, candidate_settled,
        candidate_iae, candidate_prediction)
    failure_count = _write_failure_report(
        failure_path, val, indices, no_switch, no_switch_iae, val_prediction)
    metrics = {
        "selection_rule": "val_stability + val-b_switch_recovered_fraction",
        "model_selection": model_selection,
        "baseline": {"val_stability": float(base_settled.mean()),
                     "val-b_switch_recovered": float(baseline_switch["recovered"].mean()),
                     "combined_score": baseline_score},
        "candidate": {"val_stability": float(candidate_settled.mean()),
                      "val-b_switch_recovered": float(candidate_switch["recovered"].mean()),
                      "combined_score": candidate_score,
                      "meets_val_floor": bool(candidate_meets_val_floor)},
        "selected_val_stability": float(no_switch.mean()),
        "selected_val_switch_recovered": float(chosen_switch["recovered"].mean()),
        "selected_val_switch_within_2x_pid": float(chosen_switch["ratio_pass"].mean()),
        "dagger_episodes": int(len(dagger_sources)),
        "dagger_window_post_switch_fraction": float(dagger_post_fraction),
        "mixed_dataset_ordinary_fraction": float((~is_switch).mean()),
        "mixed_dataset_switch_fraction": float(is_switch.mean()),
        "mixed_dataset_post_switch_fraction": float(is_post_switch.mean()),
        "mixed_dataset_samples": int(len(replay_windows)),
        "teacher_cma_stability_valb": float(val_b_cma_ok.mean()),
        "feature_metrics": feature_metrics,
        "unstabilized_val_by_kind": failed_by_kind,
        "unstabilized_val_count": failure_count,
        "baseline_unstabilized_val_count": baseline_failure_count,
        "baseline_unstabilized_val_by_kind": baseline_failed_by_kind,
        "candidate_unstabilized_val_count": candidate_failure_count,
        "candidate_unstabilized_val_by_kind": candidate_failed_by_kind,
        "dataset_path": str(dataset_path),
        "encoder_path": str(encoder_path),
        "failure_report": str(failure_path),
        "baseline_failure_report": str(baseline_failure_path),
        "candidate_failure_report": str(candidate_failure_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "step5b_balanced_selection.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Этап 5б: сбалансированный DAgger и выбор модели")
    print(f"DAgger transitions={len(dagger_sources)}, post-switch windows="
          f"{dagger_post_fraction:.1%}; mixed dataset: ordinary="
          f"{(~is_switch).mean():.1%}, switch="
          f"{is_switch.mean():.1%}, immediate post-switch="
          f"{is_post_switch.mean():.1%} ({len(replay_windows)} windows)")
    print(f"{'Модель':<24} {'val стаб.':>12} {'switch вернулся':>17} "
          f"{'сумма':>10}")
    print(f"{'baseline':<24} {base_settled.mean():>11.1%} "
          f"{baseline_switch['recovered'].mean():>16.1%} {baseline_score:>10.4f}")
    print(f"{'balanced DAgger':<24} {candidate_settled.mean():>11.1%} "
          f"{candidate_switch['recovered'].mean():>16.1%} {candidate_score:>10.4f}")
    print(f"Выбран: {model_selection}; val unstabilized={failure_count}/{len(indices)}")
    print(f"Исходный checkpoint: {baseline_failure_count} нестабильных; "
          f"кандидат: {candidate_failure_count}")
    for kind, values in failed_by_kind.items():
        print(f"  {kind}: {values['failed']}/{values['total']}")
    print(f"Метрики: {output}; разбор провалов: {failure_path}")


def _window_max(scores, starts, ends):
    result = np.full(len(scores), np.nan, dtype=float)
    for row, (start, end) in enumerate(zip(starts, ends)):
        left = max(0, int(start))
        right = min(scores.shape[1], int(end))
        if right <= left:
            continue
        values = scores[row, left:right]
        values = values[np.isfinite(values)]
        if values.size:
            result[row] = float(np.max(values))
    return result


def _window_two_consecutive_max(scores, starts, ends):
    result = np.full(len(scores), np.nan, dtype=float)
    for row, (start, end) in enumerate(zip(starts, ends)):
        left = max(0, int(start))
        right = min(scores.shape[1], int(end))
        if right - left < RESIDUAL_CONSECUTIVE:
            continue
        values = scores[row, left:right]
        pair_valid = np.isfinite(values[:-1]) & np.isfinite(values[1:])
        if pair_valid.any():
            pair_scores = np.minimum(values[:-1], values[1:])[pair_valid]
            result[row] = float(np.max(pair_scores))
    return result


def _roc_curve(positive_scores, negative_scores, false_positive_limit=0.05):
    positive = np.asarray(positive_scores, dtype=float)
    negative = np.asarray(negative_scores, dtype=float)
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    if not positive.size or not negative.size:
        raise ValueError("ROC requires finite scores for both switch and no-switch episodes")
    all_scores = np.concatenate((positive, negative))
    quantiles = np.quantile(all_scores, np.linspace(0.0, 1.0, 250))
    thresholds = np.unique(np.concatenate(([np.inf], quantiles, [-np.inf])))
    true_positive_rate = np.asarray([(positive >= threshold).mean()
                                     for threshold in thresholds])
    false_positive_rate = np.asarray([(negative >= threshold).mean()
                                      for threshold in thresholds])
    order = np.argsort(false_positive_rate)
    auc = float(np.trapezoid(true_positive_rate[order],
                             false_positive_rate[order]))
    feasible = np.flatnonzero(false_positive_rate <= false_positive_limit)
    if not feasible.size:
        best = int(np.argmin(false_positive_rate))
    else:
        best_tpr = true_positive_rate[feasible].max()
        best = int(feasible[np.flatnonzero(
            true_positive_rate[feasible] == best_tpr)[-1]])
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = float(np.max(all_scores) + 1.0)
    return {"threshold": threshold, "auc": auc,
            "true_positive_rate": float(true_positive_rate[best]),
            "false_positive_rate": float(false_positive_rate[best]),
            "positive_count": int(positive.size),
            "negative_count": int(negative.size),
            "curve": [(float(thresholds[i]), float(false_positive_rate[i]),
                       float(true_positive_rate[i]))
                      for i in order if np.isfinite(thresholds[i])]}


def _switch_score_summary(outcome, oracle):
    oracle_recovered = oracle["recovered"]
    relative_pass = (oracle_recovered & outcome["recovered"]
                     & (outcome["recovery"]
                        <= 2.0 * np.maximum(oracle["recovery"], DT)))
    return {
        "recovered_fraction": float(outcome["recovered"].mean()),
        "within_2x_pid_fraction": float(outcome["ratio_pass"].mean()),
        "within_2x_oracle_all_fraction": float(relative_pass.mean()),
        "within_2x_oracle_given_oracle_returns": (
            float(relative_pass.sum() / oracle_recovered.sum())
            if oracle_recovered.any() else None),
        "oracle_recovered_fraction": float(oracle_recovered.mean()),
    }


def _robust(data_dir, results_dir):
    model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder_step5b.npz")
    policy = _load_policy(data_dir)
    action_model, action_scale = _load_action_head(
        data_dir / "step5b_action_head.npz")
    val = _load_train(data_dir / "val.npz")
    val_indices = np.arange(len(val["kind"]))
    val_settled, val_iae, _, _ = _simulate_adaptive(
        val, val_indices, model, scales, target_mean, target_scale, policy,
        SEED + 790, do_switch=False,
        min_identification_ticks=IDENTIFICATION_TICKS,
        freeze_after_start=True, probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    val_probe = _probe_rollouts(val, val_indices, probe_amplitude=PROBE_U,
                               probe_ticks=PROBE_TICKS)
    val_windows = _window(val_probe["y"], val_probe["u"], WINDOW)
    val_prediction = _infer_encoder(model, val_windows, scales,
                                    target_mean, target_scale)
    failure_diagnostics = _failure_diagnostics(
        val, val_indices, val_settled, val_prediction)
    failure_report_path = results_dir / "step5b_val_baseline_failures.csv"
    failure_diagnostics_path = results_dir / "step5b_val_failure_diagnostics.json"
    _write_failure_report(failure_report_path, val, val_indices, val_settled,
                          val_iae, val_prediction)
    failure_diagnostics_path.write_text(
        json.dumps(failure_diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")

    val_b = _load_or_create_val_b(data_dir)
    cache_path = data_dir / "step5b_cma_valb.npz"
    with np.load(cache_path, allow_pickle=False) as archive:
        gains_by_index, cma_ok = archive["gains"], archive["settled"]
    if gains_by_index.shape != (len(val_b["kind"]), 3):
        raise ValueError("val-b CMA cache отсутствует или имеет неверную форму")
    tune_pool = np.arange(min(VALB_SELECTION_SIZE, len(val_b["kind"])))
    holdout_pool = np.arange(len(tune_pool), len(val_b["kind"]))
    if len(holdout_pool) < 9:
        raise ValueError("Недостаточно val-b holdout объектов для ROC проверки")

    tune_rng = np.random.default_rng(SEED + 791)
    tune_sources, tune_targets = _make_pairs(
        val_b, len(tune_pool), tune_rng, tune_pool, tune_pool)
    tune_switch_ticks = tune_rng.integers(
        int(0.38 * STEPS), int(0.62 * STEPS), size=len(tune_sources), dtype=np.int32)
    score_only = _run_pairs(
        val_b, tune_sources, tune_targets, tune_switch_ticks, gains_by_index,
        model, scales, target_mean, target_scale, policy, integrator_decay=1.0,
        detector_threshold=1.0e6, action_model=action_model,
        action_scale=action_scale, record_detector_scores=True)
    no_switch_count = min(len(tune_pool), len(tune_sources))
    no_switch_indices = tune_rng.choice(tune_pool, no_switch_count, replace=False)
    no_switch = _run_pairs(
        val_b, no_switch_indices, no_switch_indices,
        np.full(no_switch_count, STEPS + 1, dtype=np.int32), gains_by_index,
        model, scales, target_mean, target_scale, policy, integrator_decay=1.0,
        detector_threshold=1.0e6, action_model=action_model,
        action_scale=action_scale, record_detector_scores=True)
    horizon = int(round(5.0 / DT))
    positive = _window_two_consecutive_max(
        score_only["detector_scores"], tune_switch_ticks,
        tune_switch_ticks + horizon)
    pre_switch_negative = _window_two_consecutive_max(
        score_only["detector_scores"], tune_switch_ticks - horizon,
        tune_switch_ticks)
    no_switch_negative = _window_two_consecutive_max(
        no_switch["detector_scores"], np.full(no_switch_count, IDENTIFICATION_TICKS
                                                 + RESIDUAL_CALIBRATION),
        np.full(no_switch_count, STEPS))
    roc = _roc_curve(positive, np.concatenate((pre_switch_negative,
                                               no_switch_negative)),
                     false_positive_limit=0.01)
    threshold = roc["threshold"]
    roc_path = results_dir / "step5b_detector_roc.csv"
    with roc_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("threshold", "false_positive_rate", "true_positive_rate"))
        writer.writerows(roc["curve"])

    oracle_tune = _run_pairs(
        val_b, tune_sources, tune_targets, tune_switch_ticks, gains_by_index,
        model, scales, target_mean, target_scale, policy,
        oracle_known_parameters=True)
    decay_results = []
    for decay in (0.25, 0.5, 0.75, 1.0):
        outcome = _run_pairs(
            val_b, tune_sources, tune_targets, tune_switch_ticks, gains_by_index,
            model, scales, target_mean, target_scale, policy,
            integrator_decay=decay, detector_threshold=threshold,
            action_model=action_model, action_scale=action_scale)
        summary = _switch_score_summary(outcome, oracle_tune)
        summary["integrator_decay"] = decay
        summary["tune_score"] = (summary["recovered_fraction"]
                                  + (summary["within_2x_oracle_given_oracle_returns"]
                                     or 0.0))
        decay_results.append((summary, outcome))
    soft_decay_results = [row for row in decay_results
                          if row[0]["integrator_decay"] < 1.0]
    chosen_decay, _ = max(soft_decay_results, key=lambda row: row[0]["tune_score"])
    chosen_decay = chosen_decay["integrator_decay"]

    holdout_rng = np.random.default_rng(SEED + 792)
    holdout_sources, holdout_targets = _make_pairs(
        val_b, len(holdout_pool), holdout_rng, holdout_pool, holdout_pool)
    holdout_switch_ticks = holdout_rng.integers(
        int(0.38 * STEPS), int(0.62 * STEPS),
        size=len(holdout_sources), dtype=np.int32)
    holdout = _run_pairs(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        gains_by_index, model, scales, target_mean, target_scale, policy,
        integrator_decay=chosen_decay, detector_threshold=threshold,
        action_model=action_model, action_scale=action_scale,
        return_traces=True)
    holdout_oracle = _run_pairs(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        gains_by_index, model, scales, target_mean, target_scale, policy,
        oracle_known_parameters=True)
    holdout_zeta = _run_pairs(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        gains_by_index, model, scales, target_mean, target_scale, policy,
        integrator_decay=chosen_decay, detector_threshold=threshold,
        action_model=action_model, action_scale=action_scale, oracle_zeta=True)
    holdout_no_action = _run_pairs(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        gains_by_index, model, scales, target_mean, target_scale, policy,
        integrator_decay=chosen_decay, detector_threshold=threshold)
    holdout_true_zeta_no_action = _run_pairs(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        gains_by_index, model, scales, target_mean, target_scale, policy,
        integrator_decay=chosen_decay, detector_threshold=threshold,
        oracle_zeta=True)
    holdout_no_switch_indices = holdout_pool.copy()
    holdout_no_switch = _run_pairs(
        val_b, holdout_no_switch_indices, holdout_no_switch_indices,
        np.full(len(holdout_no_switch_indices), STEPS + 1, dtype=np.int32),
        gains_by_index, model, scales, target_mean, target_scale, policy,
        integrator_decay=chosen_decay, detector_threshold=threshold,
        action_model=action_model, action_scale=action_scale)
    true_detection = (holdout["detected"]
                      & (holdout["detect_tick"] >= holdout_switch_ticks))
    false_before_switch = (holdout["detected"]
                           & (holdout["detect_tick"] < holdout_switch_ticks))
    true_detection_time = np.where(
        true_detection, holdout["detect_after_switch_seconds"], np.nan)
    false_alarm_fraction = float(
        (false_before_switch.sum() + holdout_no_switch["detected"].sum())
        / (len(false_before_switch) + len(holdout_no_switch["detected"])))
    holdout_summary = _switch_score_summary(holdout, holdout_oracle)
    zeta_summary = _switch_score_summary(holdout_zeta, holdout_oracle)
    oscillatory_target = val_b["kind"][holdout_targets] == "oscillatory"
    zeta_target_summary = {
        "count": int(oscillatory_target.sum()),
        "estimated_zeta_recovered_fraction": float(
            holdout["recovered"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "true_zeta_recovered_fraction": float(
            holdout_zeta["recovered"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "estimated_zeta_within_2x_oracle_pid": float(
            holdout["ratio_pass"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "true_zeta_within_2x_oracle_pid": float(
            holdout_zeta["ratio_pass"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
    }
    zeta_no_action_summary = {
        "estimated_zeta_recovered_fraction": float(
            holdout_no_action["recovered"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "true_zeta_recovered_fraction": float(
            holdout_true_zeta_no_action["recovered"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "estimated_zeta_within_2x_pid": float(
            holdout_no_action["ratio_pass"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
        "true_zeta_within_2x_pid": float(
            holdout_true_zeta_no_action["ratio_pass"][oscillatory_target].mean())
            if oscillatory_target.any() else None,
    }
    false_alarm_by_kind = {}
    for kind in KINDS:
        no_switch_kind = val_b["kind"][holdout_no_switch_indices] == kind
        switch_source_kind = val_b["kind"][holdout_sources] == kind
        false_alarm_by_kind[kind] = {
            "no_switch_count": int(no_switch_kind.sum()),
            "no_switch_false_alarm_fraction": float(
                holdout_no_switch["detected"][no_switch_kind].mean())
                if no_switch_kind.any() else None,
            "switch_source_count": int(switch_source_kind.sum()),
            "false_detection_before_switch_fraction": float(
                false_before_switch[switch_source_kind].mean())
                if switch_source_kind.any() else None,
        }
    timeline_path = results_dir / "step5b_robust_holdout_timeline.csv"
    with timeline_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source_kind", "target_kind", "switch_tick",
                         "detect_after_switch_s", "estimate_converged_s",
                         "return_s", "eventually_returned", "oracle_return_s",
                         "within_2x_pid", "within_2x_oracle"))
        relative_pass = (holdout_oracle["recovered"] & holdout["recovered"]
                         & (holdout["recovery"]
                            <= 2.0 * np.maximum(holdout_oracle["recovery"], DT)))
        for row, (source, target) in enumerate(zip(holdout_sources, holdout_targets)):
            writer.writerow((str(val_b["kind"][source]), str(val_b["kind"][target]),
                             int(holdout_switch_ticks[row]),
                             holdout["detect_after_switch_seconds"][row],
                             holdout["estimate_convergence_seconds"][row],
                             holdout["recovery"][row], bool(holdout["recovered"][row]),
                             holdout_oracle["recovery"][row],
                             bool(holdout["ratio_pass"][row]),
                             bool(relative_pass[row])))

    metrics = {
        "split": "val-b: first half detector/decay tuning; second half holdout",
        "roc_auc": roc["auc"],
        "roc_threshold": threshold,
        "roc_tpr_at_selected_threshold": roc["true_positive_rate"],
        "roc_fpr_at_selected_threshold": roc["false_positive_rate"],
        "roc_tuning_fpr_limit": 0.01,
        "roc_positive_episodes": roc["positive_count"],
        "roc_negative_episodes": roc["negative_count"],
        "roc_curve_csv": str(roc_path),
        "integrator_decay_tuning": [row[0] for row in decay_results],
        "selected_integrator_decay": chosen_decay,
        "val_stability": float(val_settled.mean()),
        "val_median_iae_stabilized": float(np.median(val_iae[val_settled]))
        if val_settled.any() else None,
        "val_feature_metrics": failure_diagnostics["feature_metrics"],
        "val_failures_by_kind": failure_diagnostics["by_kind"],
        "val_failure_diagnostics_json": str(failure_diagnostics_path),
        "val_failure_rows_csv": str(failure_report_path),
        "holdout_switch": holdout_summary,
        "holdout_true_detection_fraction": float(true_detection.mean()),
        "holdout_false_pre_switch_fraction": float(false_before_switch.mean()),
        "holdout_no_switch_false_alarm_fraction": float(
            holdout_no_switch["detected"].mean()),
        "holdout_false_alarm_fraction_combined": false_alarm_fraction,
        "holdout_false_alarm_by_source_kind": false_alarm_by_kind,
        "holdout_detection_delay_seconds": _timing_statistics(true_detection_time),
        "true_zeta_effect": {
            "all_targets": {"estimated": holdout_summary,
                            "true_zeta": zeta_summary},
            "oscillatory_targets": zeta_target_summary},
        "true_zeta_without_action_head_oscillatory_targets": zeta_no_action_summary,
        "holdout_timeline_csv": str(timeline_path),
        "cma_pid_stability_valb": float(cma_ok.mean()),
    }
    output = results_dir / "step5b_robust.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Этап 5б: ROC, мягкий интегратор и истинное ζ")
    print(f"ROC AUC={roc['auc']:.4f}; threshold={threshold:.5g}; "
          f"TPR={roc['true_positive_rate']:.1%}; "
          f"FPR={roc['false_positive_rate']:.1%} (limit 5%)")
    print("Мягкое уменьшение интегратора на tune-val-b:")
    for summary, _ in decay_results:
        print(f"  factor={summary['integrator_decay']:.2f}: "
              f"вернулся={summary['recovered_fraction']:.1%}, "
              f"≤2× oracle={summary['within_2x_oracle_given_oracle_returns']:.1%}, "
              f"score={summary['tune_score']:.4f}")
    print(f"Holdout val-b: вернулся={holdout_summary['recovered_fraction']:.1%}; "
          f"≤2× PID={holdout_summary['within_2x_pid_fraction']:.1%}; "
          f"≤2× oracle среди oracle-return="
          f"{holdout_summary['within_2x_oracle_given_oracle_returns']:.1%}" 
          f"; "
          f"правильное обнаружение={true_detection.mean():.1%}; "
          f"ложное до смены={false_before_switch.mean():.1%}; "
          f"ложная тревога без смены={holdout_no_switch['detected'].mean():.1%}")
    print(f"Истинное ζ на осциллирующих объектах ({zeta_target_summary['count']}): "
          f"возврат {zeta_target_summary['estimated_zeta_recovered_fraction']:.1%} → "
          f"{zeta_target_summary['true_zeta_recovered_fraction']:.1%}"
          if zeta_target_summary["count"] else "Истинное ζ: oscillator targets отсутствуют")
    print(f"JSON: {output}; ROC: {roc_path}; timeline: {timeline_path}")


def _smoke(data_dir):
    objects = _load_train(data_dir / "train.npz")
    selected = np.array([np.flatnonzero(objects["kind"] == kind)[0]
                         for kind in KINDS])
    candidate_checks = []
    for kind in KINDS:
        local = selected[objects["kind"][selected] == kind]
        values = _candidate_gains(objects, local, np.zeros((len(local), 3)))
        candidate_checks.append(values.shape == (len(local), 3)
                                and np.isfinite(values).all())
    smoke_gains, smoke_stable, smoke_iae = _tune_val_cma(
        objects, selected, seed=SEED + 716)
    cma_check = (smoke_gains.shape == (len(selected), 3)
                 and smoke_stable.shape == (len(selected),)
                 and not np.isnan(smoke_iae).any())
    sources, targets = _make_pairs(objects, 9, np.random.default_rng(SEED + 715))
    pair_check = (len(sources) == 9 and len(set(zip(
        objects["kind"][sources], objects["kind"][targets]))) == 9)

    source = _plant(objects, selected[:1], str(objects["kind"][selected[0]]))
    target_kind = str(objects["kind"][selected[1]])
    target = _plant(objects, selected[1:2], target_kind)
    source.state[0, 0] = 0.25
    source.step(np.array([0.1]))
    state_before = source.output()[0]
    _copy_plant_rows(source, target, np.array([0]))
    state_check = np.isclose(target.output()[0], state_before)

    history = np.arange(3 * 100, dtype=np.float32).reshape(3, 100)
    windows = _window_with_switch(history, history, 80,
                                  np.array([-1, 20, 40]), "dual")
    window_check = (windows.shape == (3, 2, WINDOW)
                    and not windows[0, 0, :WINDOW - 80].any()
                    and not windows[1, 0, :WINDOW - SHORT_WINDOW].any())
    mix_windows, mix_features, mix_switch, mix_post = _assemble_mixed_replay(
        np.zeros((20, 2, WINDOW), dtype=np.float32),
        np.zeros((20, 9), dtype=np.float32),
        np.zeros((20, 2, WINDOW), dtype=np.float32),
        np.zeros((20, 9), dtype=np.float32), np.ones(20, dtype=bool),
        np.array([False] * 10 + [True] * 10), np.random.default_rng(SEED + 717))
    mixed_check = (mix_windows.shape[0] == mix_features.shape[0]
                   and np.isclose(mix_switch.mean(), MIXED_SWITCH_FRACTION)
                   and np.isclose(mix_post.mean(), MIXED_SWITCH_FRACTION))

    val = _load_train(data_dir / "val.npz")
    model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)
    source_indices = np.flatnonzero(val["kind"] == "unstable")[:4]
    target_indices = np.flatnonzero(val["kind"] == "oscillatory")[:4]
    source_gains = _candidate_gains(
        val, source_indices, np.tile(np.log([[1.4, 0.12, 0.05]]), (4, 1)))
    target_gains = _candidate_gains(
        val, target_indices, np.tile(np.log([[1.4, 0.12, 0.05]]), (4, 1)))
    transition = _simulate_pair_group(
        val, source_indices, target_indices,
        np.array([900, 1100, 1200, 1400]), source_gains, target_gains, model, scales,
        target_mean, target_scale, policy)
    simulation_check = (transition["detected"].shape == (4,)
                        and transition["recovery"].shape == (4,))
    probe = _probe_rollouts(val, np.arange(len(val["kind"])),
                            probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    unstable = val["kind"] == "unstable"
    cold = np.max(np.abs(probe["y"][unstable, :IDENTIFICATION_TICKS]), axis=1)
    cold_check = np.quantile(cold, 0.95) <= 3.0 and np.max(cold) <= 5.0
    checks = (all(candidate_checks), cma_check, pair_check, state_check,
              window_check, mixed_check, simulation_check, cold_check)
    print("Этап 5б smoke")
    print(f"{'Проверка':<32} {'Результат':>12} {'Итог':>8}")
    for label, passed in zip(("CMA gain maps", "CMA-ES short cohort",
                              "9 переходов типов", "перенос состояния", "short/long окно",
                              "смесь 60/40", "полная симуляция смены",
                              "холодный пик ≤3/≤5"), checks):
        print(f"{label:<32} {'OK' if passed else 'FAIL':>12} "
              f"{'PASS' if passed else 'FAIL':>8}")
    if not all(checks):
        raise SystemExit(1)


def _diagnose(data_dir):
    val = _load_train(data_dir / "val.npz")
    rng = np.random.default_rng(SEED + 731)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(val["kind"] == kind),
                   min(60, np.sum(val["kind"] == kind)), replace=False)
        for kind in KINDS
    ])
    policy = _load_policy(data_dir)
    cases = (
        ("исходный, старт 200", "adapt_encoder.npz", 200, True, False),
        ("исходный, старт 260", "adapt_encoder.npz", 260, True, False),
        ("исходный, старт 300", "adapt_encoder.npz", 300, True, False),
        ("исходный, старт 380", "adapt_encoder.npz", 380, True, False),
        ("DAgger, старт 380", "adapt_encoder_step5b.npz", 380, True, False),
        ("oracle, старт 300", "adapt_encoder.npz", 300, True, True),
    )
    print("Диагностика controller-vs-encoder на одной val-выборке")
    print(f"{'Сценарий':<26} {'общая':>9} {'unstable':>10} "
          f"{'oscillatory':>12} {'sign':>9} {'cold p95/max':>16}")
    for row, (label, filename, start_tick, freeze, oracle) in enumerate(cases):
        model, scales, target_mean, target_scale = _load_encoder(data_dir / filename)
        settled, iae, _, cold = _simulate_adaptive(
            val, indices, model, scales, target_mean, target_scale, policy,
            SEED + 730 + row, use_oracle=oracle,
            min_identification_ticks=start_tick, freeze_after_start=freeze,
            probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS,
            adaptation_rate=0.1)
        selected_kinds = val["kind"][indices]
        by_kind = [float(settled[selected_kinds == kind].mean()) for kind in KINDS]
        cold_p95 = float(np.quantile(cold, 0.95)) if cold.size else float("nan")
        cold_max = float(np.max(cold)) if cold.size else float("nan")
        print(f"{label:<26} {settled.mean():>8.1%} {by_kind[0]:>9.1%} "
              f"{by_kind[1]:>11.1%} {by_kind[2]:>8.1%} "
              f"{cold_p95:>7.3g}/{cold_max:<7.3g}")


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    data_dir = Path(__file__).resolve().parent / "data"
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        _smoke(data_dir)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--diagnose":
        _diagnose(data_dir)
        return
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "--preflight":
        _preflight(data_dir, results_dir)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--balanced":
        _train_balanced_checkpoint(data_dir, results_dir)
        return
    if len(sys.argv) > 1 and sys.argv[1] == "--robust":
        _robust(data_dir, results_dir)
        return
    train = _load_train(data_dir / "train.npz")
    val = _load_train(data_dir / "val.npz")
    teacher_data = _load_train(data_dir / "teacher_train.npz")
    indices = np.arange(len(val["kind"]))
    policy = _load_policy(data_dir)
    model, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")

    print("Этап 5б — CMA-ES PID-эталон")
    cma_path = data_dir / "step5b_cma_val.npz"
    if cma_path.exists():
        with np.load(cma_path, allow_pickle=False) as archive:
            cma_gains, cma_ok, cma_iae = (archive["gains"], archive["settled"],
                                          archive["iae"])
        if cma_gains.shape != (len(indices), 3):
            cma_gains, cma_ok, cma_iae = _tune_val_cma(val, indices)
            np.savez_compressed(cma_path, gains=cma_gains, settled=cma_ok,
                                iae=cma_iae, population=CMA_POPULATION,
                                iterations=CMA_ITERATIONS, seed=SEED + 710)
        else:
            print("Используется сохранённый CMA-ES PID для этой val-выборки")
    else:
        cma_gains, cma_ok, cma_iae = _tune_val_cma(val, indices)
        np.savez_compressed(cma_path, gains=cma_gains, settled=cma_ok,
                            iae=cma_iae, population=CMA_POPULATION,
                            iterations=CMA_ITERATIONS, seed=SEED + 710)
    print(f"Индивидуальный CMA-ES PID val: {cma_ok.sum()}/{len(indices)} "
          f"({cma_ok.mean():.1%}); медиана IAE только стабилизированных="
          f"{np.median(cma_iae[cma_ok]) if cma_ok.any() else float('nan'):.5g}")

    # A stable gain map indexed by object number is needed for randomized pairs.
    val_teacher_gains = np.zeros((len(indices), 3), dtype=float)
    val_teacher_gains[:] = cma_gains
    teacher_indices = teacher_data["source_index"].astype(np.int64)
    train_teacher_gains = np.zeros((len(train["kind"]), 3), dtype=float)
    train_teacher_gains[teacher_indices] = teacher_data["teacher_pid"]

    dagger_rng = np.random.default_rng(SEED + 712)
    baseline_no_switch, baseline_iae, _, baseline_cold = _simulate_adaptive(
        val, indices, model, scales, target_mean, target_scale, policy,
        SEED + 713, do_switch=False, min_identification_ticks=IDENTIFICATION_TICKS,
        freeze_after_start=True, probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    base_probe = _probe_rollouts(train, teacher_indices, probe_amplitude=PROBE_U,
                                 probe_ticks=PROBE_TICKS)
    base_windows, base_features = _window_bank(
        base_probe, train, teacher_indices, dagger_rng, samples_per_object=4)
    val_probe = _probe_rollouts(val, indices, probe_amplitude=PROBE_U,
                                probe_ticks=PROBE_TICKS)
    val_windows = _window(val_probe["y"], val_probe["u"], WINDOW)
    val_target = privileged_features(val, indices)
    print(f"Baseline encoder val={baseline_no_switch.mean():.1%}; "
          f"replay windows={len(base_windows)}, probe={PROBE_U:g}×{PROBE_TICKS}")

    dagger = _build_dagger_set(
        train, teacher_indices, train_teacher_gains, model, scales,
        target_mean, target_scale, policy, dagger_rng)
    dagger_windows, dagger_features, dagger_actions, post_fraction = dagger[:4]
    identifiable = dagger[7]
    replay_windows = np.concatenate((
        base_windows, np.tile(dagger_windows[identifiable], (6, 1, 1))))
    replay_features = np.concatenate((
        base_features, np.tile(dagger_features[identifiable], (6, 1))))
    candidate_model = HistoryEncoder(len(target_mean)).to(DEVICE)
    candidate_model.load_state_dict(model.state_dict())
    _finetune_encoder(candidate_model, replay_windows, replay_features, scales,
                      target_mean, target_scale, dagger_rng, epochs=3)
    action_model, action_scale = _train_action_head(
        dagger_windows, dagger_actions, scales)
    np.savez_compressed(data_dir / "step5b_dagger_labels.npz",
                        teacher_action=dagger_actions,
                        privileged=dagger_features,
                        post_switch_fraction=np.asarray(post_fraction))
    _save_action_head(data_dir / "step5b_action_head.npz", action_model, action_scale)

    candidate_no_switch, candidate_iae, _, candidate_cold = _simulate_adaptive(
        val, indices, candidate_model, scales, target_mean, target_scale, policy,
        SEED + 717, do_switch=False, min_identification_ticks=IDENTIFICATION_TICKS,
        freeze_after_start=True, probe_amplitude=PROBE_U, probe_ticks=PROBE_TICKS)
    if candidate_no_switch.mean() >= 0.90:
        model = candidate_model
        no_switch, no_switch_iae, cold_peak = (
            candidate_no_switch, candidate_iae, candidate_cold)
        model_selection = "DAgger fine-tune"
    else:
        no_switch, no_switch_iae, cold_peak = (
            baseline_no_switch, baseline_iae, baseline_cold)
        model_selection = "original checkpoint (DAgger candidate regressed)"
    print(f"Candidate val={candidate_no_switch.mean():.1%}; "
          f"selected={model_selection}")
    val_prediction = _infer_encoder(model, val_windows, scales, target_mean, target_scale)
    feature_metrics = _feature_report(val, indices, val_prediction)
    np.savez_compressed(data_dir / "adapt_encoder_step5b.npz",
                        **{f"weight_{key}": value.detach().cpu().numpy()
                           for key, value in model.state_dict().items()},
                        input_scales=scales, target_mean=target_mean,
                        target_scale=target_scale)

    rng = np.random.default_rng(SEED + 714)
    sources, targets = _make_pairs(val, len(indices), rng)
    switch_ticks = rng.integers(int(0.38 * STEPS), int(0.62 * STEPS),
                                size=len(sources), dtype=np.int32)
    options = (
        ("без уменьшения интегратора", 1.0, "long"),
        ("мягкое уменьшение ×0.5", INTEGRATOR_DECAY, "long"),
        ("очистка окна", 1.0, "clear"),
        ("окно 64/640", 1.0, "dual"),
        ("мягкое уменьшение + очистка", INTEGRATOR_DECAY, "clear"),
        ("мягкое уменьшение + dual", INTEGRATOR_DECAY, "dual"),
    )
    outcomes = {}
    for label, decay, mode in options:
        outcome = _run_pairs(
            val, sources, targets, switch_ticks, val_teacher_gains, model,
            scales, target_mean, target_scale, policy,
            integrator_decay=decay, window_mode=mode,
            action_model=action_model, action_scale=action_scale)
        outcomes[label] = outcome
        true_detection = (outcome["detected"]
                          & (outcome["detect_tick"] >= switch_ticks))
        premature_detection = (outcome["detected"]
                               & (outcome["detect_tick"] < switch_ticks))
        print(f"Смена, {label}: восстановились {outcome['recovered'].mean():.1%}; "
              f"≤2× перенастроенного CMA-ES PID: {outcome['ratio_pass'].mean():.1%}; "
              f"обнаружение смены={true_detection.mean():.1%}, "
              f"ложное до смены={premature_detection.mean():.1%}")

    chosen_label = max(outcomes, key=lambda label: outcomes[label]["ratio_pass"].mean())
    chosen = outcomes[chosen_label]
    pair_rows = _pair_table(val, sources, targets, chosen)
    _print_pair_table(f"Переходы по типам, вариант: {chosen_label}", pair_rows)

    # False alarms: same object before/through a rollout, no product change.
    same = np.arange(min(150, len(indices)))
    no_switch_pairs = _run_pairs(
        val, same, same, np.full(len(same), STEPS + 1), val_teacher_gains,
        model, scales, target_mean, target_scale, policy,
        integrator_decay=INTEGRATOR_DECAY, window_mode="long",
        action_model=action_model, action_scale=action_scale)
    false_alarm_rate = float(no_switch_pairs["detected"].mean())

    # Failures are reported by current/source kind, not hidden in the aggregate.
    failed_by_kind = {}
    for kind in KINDS:
        mask = val["kind"] == kind
        failed_by_kind[kind] = int((~no_switch[mask]).sum())
    model_type = np.argmax(val_prediction[:, :3], axis=1)
    type_acc = float(np.mean(model_type == np.argmax(val_target[:, :3], axis=1)))
    cold_peak = np.asarray(cold_peak)
    cold_p95 = float(np.quantile(cold_peak, 0.95)) if cold_peak.size else float("nan")
    cold_max = float(np.max(cold_peak)) if cold_peak.size else float("nan")
    metrics = {
        "cma_pid_stability": float(cma_ok.mean()),
        "val_stability": float(no_switch.mean()),
        "baseline_encoder_val_stability": float(baseline_no_switch.mean()),
        "dagger_candidate_val_stability": float(candidate_no_switch.mean()),
        "selected_encoder": model_selection,
        "val_median_iae_stabilized": float(np.median(no_switch_iae[no_switch]))
        if no_switch.any() else None,
        "switch_recovery_ratio_pass": float(chosen["ratio_pass"].mean()),
        "switch_recovery_fraction": float(chosen["recovered"].mean()),
        "switch_strategy": chosen_label,
        "false_alarm_rate": false_alarm_rate,
        "dagger_post_switch_fraction": float(post_fraction),
        "cold_peak_p95": cold_p95,
        "cold_peak_max": cold_max,
        "identification": feature_metrics,
        "unstabilized_by_kind": failed_by_kind,
        "pair_table": [dict(
            source=src, target=dst, count=n, recovered=recovered,
            within_2x_pid=passed, median_cnn_seconds=_json_number(cnn),
            p90_cnn_seconds=_json_number(cnn_p90),
            median_pid_seconds=_json_number(pid),
            p90_pid_seconds=_json_number(pid_p90))
            for src, dst, n, recovered, passed, cnn, cnn_p90, pid, pid_p90
            in pair_rows],
        "elapsed_seconds": time.perf_counter() - started,
    }
    (results_dir / "step5b.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nИдентификация на val")
    print(f"{'Параметр':<25} {'Метрика':>14} {'Значение':>12}")
    for name, value in feature_metrics.items():
        print(f"{name:<25} {'R²/accuracy':>14} {value:>11.4f}")
    print("\nНестабилизированные без смены:")
    for kind, failed in failed_by_kind.items():
        total = int(np.sum(val["kind"] == kind))
        print(f"  {kind}: {failed}/{total}")

    rows = (
        ("DAgger окон с меткой учителя после смены", post_fraction, "≥ 30%", post_fraction >= 0.30),
        ("CMA-ES PID стабилизирует val", float(cma_ok.mean()), "≥ 95%", cma_ok.mean() >= 0.95),
        ("CNN стабилизирует val без смены", float(no_switch.mean()), "≥ 90%", no_switch.mean() >= 0.90),
        ("смена проходит ≤2× CMA-ES PID", float(chosen["ratio_pass"].mean()), "≥ 85%",
         chosen["ratio_pass"].mean() >= 0.85),
        ("холодный старт, пик p95", cold_p95, "≤ 3", cold_p95 <= 3.0),
        ("холодный старт, пик max", cold_max, "≤ 5", cold_max <= 5.0),
        ("ложный детектор без смены", false_alarm_rate, "0%", false_alarm_rate == 0.0),
        ("R² log|K|", feature_metrics["log_abs_K_R2"], "> 0.90",
         feature_metrics["log_abs_K_R2"] > 0.90),
        ("R² log T", feature_metrics["log_T_R2"], "> 0.90",
         feature_metrics["log_T_R2"] > 0.90),
        ("точность типа звена", type_acc, "≥ 90%", type_acc >= 0.90),
    )
    print("\nЭтап 5б — сводная таблица")
    print(f"{'Критерий':<47} {'Значение':>14} {'Требование':>12} {'Итог':>8}")
    for name, value, requirement, passed in rows:
        formatted_value = f"{value:.1%}" if "%" in requirement else f"{value:.5g}"
        print(f"{name:<47} {formatted_value:>14} {requirement:>12} "
              f"{'PASS' if passed else 'FAIL':>8}")
    print(f"{'вариант обработки смены':<47} {chosen_label:>14} {'—':>12} {'INFO':>8}")
    print(f"{'результаты JSON':<47} {str(results_dir / 'step5b.json'):>14} "
          f"{'saved':>12} {'PASS':>8}")
    print(f"{'время запуска':<47} {metrics['elapsed_seconds']:>13.2f} s {'—':>12} {'INFO':>8}")
    if not all(row[3] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()