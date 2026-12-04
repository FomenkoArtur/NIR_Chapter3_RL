"""Report-only EWMA utilities for a time-varying weighted process K statistic."""

import numpy as np


LAMBDA_GRID = (0.05, 0.10, 0.20, 0.30)
PROVISIONAL_DESIGN_LIMIT = 3.0
TARGET_FALSE_EPISODE_RATE = 0.05
CONFIDENCE_LEVEL = 0.95
SIGMA_FLOOR = 1e-6


def ewma_statistic(values, mean, sigma, lam, sigma_floor=SIGMA_FLOOR):
    """Return variance-standardized two-sided EWMA for arrays ending in time."""
    values = np.asarray(values, dtype=float)
    mean = np.asarray(mean, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    lam, sigma_floor = float(lam), float(sigma_floor)
    if (values.ndim < 1 or values.shape[-1] == 0 or not np.isfinite(values).all()
            or mean.shape != (values.shape[-1],) or sigma.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(sigma).all()
            or np.any(sigma < 0.0) or not 0.0 < lam <= 1.0 or sigma_floor <= 0.0):
        raise ValueError("EWMA expects finite (..., T) values, finite tick baselines and 0 < lambda <= 1")

    residual = (values - mean) / np.maximum(sigma, sigma_floor)
    ewma = np.empty_like(residual)
    previous = np.zeros(values.shape[:-1], dtype=float)
    decay = 1.0 - lam
    variance = 0.0
    for tick in range(values.shape[-1]):
        previous = lam * residual[..., tick] + decay * previous
        variance = lam * lam + decay * decay * variance
        ewma[..., tick] = previous / np.sqrt(max(variance, np.finfo(float).tiny))
    return ewma


def select_lambda(design_values, mean, sigma, onsets, candidates=LAMBDA_GRID,
                  provisional_limit=PROVISIONAL_DESIGN_LIMIT):
    """Choose lambda by S1-S3 design-set mean detection delay at a fixed provisional limit."""
    design_values = np.asarray(design_values, dtype=float)
    onsets = np.asarray(onsets, dtype=int)
    candidates = tuple(float(value) for value in candidates)
    if (design_values.ndim != 3 or design_values.shape[0] != onsets.size
            or design_values.shape[1] == 0 or not candidates
            or np.any(onsets < 0) or np.any(onsets >= design_values.shape[2])):
        raise ValueError("design_values must have shape (scenarios, episodes, ticks) with valid onsets")
    if any(not 0.0 < value <= 1.0 for value in candidates):
        raise ValueError("all candidate lambdas must be in (0, 1]")
    scored = []
    for lam in candidates:
        stat = ewma_statistic(design_values, mean, sigma, lam)
        delays = []
        by_scenario = []
        for scenario_index, onset in enumerate(onsets):
            alarm = np.abs(stat[scenario_index, :, onset:]) > provisional_limit
            detected = alarm.any(axis=1)
            first = np.where(detected, alarm.argmax(axis=1), alarm.shape[1])
            scenario_delays = first.astype(float)
            by_scenario.append(float(scenario_delays.mean()))
            delays.extend(scenario_delays.tolist())
        scored.append({"lambda": lam, "mean_detection_delay": float(np.mean(delays)),
                       "scenario_mean_detection_delay": by_scenario})
    selected = min(scored, key=lambda row: (row["mean_detection_delay"], row["lambda"]))
    return selected["lambda"], scored


def calibrate_limit(maximum_statistics, max_episode_rate=TARGET_FALSE_EPISODE_RATE,
                    wilson_upper=None):
    """Find the smallest empirical threshold meeting a one-sided Wilson calibration bound."""
    maxima = np.asarray(maximum_statistics, dtype=float).reshape(-1)
    if (maxima.size == 0 or not np.isfinite(maxima).all()
            or not 0.0 < float(max_episode_rate) < 1.0):
        raise ValueError("calibration maxima must be finite and target rate must lie in (0, 1)")
    if wilson_upper is None:
        from tools.validate_k import wilson_interval

        wilson_upper = lambda events, n: wilson_interval(events, n)[1]

    allowed_events = [events for events in range(maxima.size + 1)
                      if wilson_upper(events, maxima.size) <= max_episode_rate]
    if not allowed_events:
        raise ValueError("not enough calibration episodes to meet the requested Wilson bound")
    max_events = max(allowed_events)
    descending = np.sort(maxima)[::-1]
    threshold = float(np.nextafter(descending[max_events], np.inf))
    events = int(np.count_nonzero(maxima > threshold))
    return threshold, {
        "episodes": int(maxima.size), "events": events,
        "event_fraction": float(events / maxima.size),
        "wilson_ucb95": float(wilson_upper(events, maxima.size)),
        "target_event_fraction": float(max_episode_rate),
        "threshold": threshold,
        "calibration_max_statistic_p95": float(np.quantile(maxima, 0.95)),
        "calibration_max_statistic_max": float(maxima.max()),
    }


def episode_alarm_recovery(statistics, limit, onset, dwell=9):
    """Summarize first post-onset signal and sustained in-control recovery per episode."""
    statistics = np.asarray(statistics, dtype=float)
    if statistics.ndim == 1:
        statistics = statistics[None, :]
    onset, dwell = int(onset), int(dwell)
    if (statistics.ndim != 2 or statistics.shape[1] == 0 or not np.isfinite(statistics).all()
            or not 0 <= onset < statistics.shape[1] or dwell < 1):
        raise ValueError("statistics must be finite (episodes, ticks), with valid onset and positive dwell")
    inside = np.abs(statistics) <= float(limit)
    alarm_tick, recovery_tick = [], []
    for row, in_control in zip(statistics, inside):
        alarms = np.flatnonzero(~in_control[onset:])
        first_alarm = int(onset + alarms[0]) if alarms.size else None
        alarm_tick.append(first_alarm)
        recovered = None
        if first_alarm is not None:
            for tick in range(first_alarm, len(row) - dwell + 1):
                if in_control[tick:tick + dwell].all() and in_control[tick:].all():
                    recovered = tick
                    break
        recovery_tick.append(recovered)
    detected = np.asarray([tick is not None for tick in alarm_tick], dtype=bool)
    recovered = np.asarray([tick is not None for tick in recovery_tick], dtype=bool)
    delays = [tick - onset for tick in alarm_tick if tick is not None]
    recovery_delays = [tick - onset for tick in recovery_tick if tick is not None]
    return {
        "episodes": int(statistics.shape[0]),
        "signal_episodes": int(detected.sum()),
        "signal_fraction": float(detected.mean()),
        "first_signal_tick": alarm_tick,
        "mean_detection_delay_ticks": float(np.mean(delays)) if delays else None,
        "recovered_and_stayed_in_control": int(recovered.sum()),
        "recovery_fraction": float(recovered.mean()),
        "recovery_tick": recovery_tick,
        "mean_recovery_delay_ticks": float(np.mean(recovery_delays)) if recovery_delays else None,
        "dwell_ticks": dwell,
    }
