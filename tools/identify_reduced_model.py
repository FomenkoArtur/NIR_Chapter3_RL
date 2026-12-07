"""Identify a stable two-lag approximation from frozen full-ODE step responses.

This is a declared model reduction, not physical identification from factory data.
The fit grid and excitation are constants in this module and are included in
its output so values cannot be silently changed after inspecting a fit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import plant_equations as O


OUTPUTS = 8
PRODUCTS = tuple(O.PRODUCTS)
OPERATING_TICKS = (40, 70, 85, 100)
STEP_AMPLITUDE = 0.05
VALIDATION_STEP_AMPLITUDE = 0.025
RESPONSE_TICKS = 80
MAX_DELAY_TICKS = 12.0
DELAY_GRID_TICKS = 0.25
TIME_CONSTANT_BOUNDS = (0.25, 120.0)
MAX_COUPLING_ROW_SUM = 0.30
ROBUST_RANGE_EXPANSION = 1.5
FIT_LOSS = "soft_l1"
FIT_F_SCALE = 1.0


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _step_response(ticks, gain, t1, t2, theta):
    """Continuous two-first-order-lag step response sampled at integer ticks."""
    elapsed = np.maximum(np.asarray(ticks, dtype=float) - theta, 0.0)
    active = np.asarray(ticks, dtype=float) >= theta
    if abs(t1 - t2) <= 1e-7 * max(t1, t2):
        response = 1.0 - (1.0 + elapsed / ((t1 + t2) * 0.5)) * np.exp(
            -elapsed / ((t1 + t2) * 0.5))
    else:
        response = 1.0 - (t1 * np.exp(-elapsed / t1) - t2 * np.exp(-elapsed / t2)) / (t1 - t2)
    return gain * response * active


def fit_two_lag_step(ticks, response):
    """Fit signed DC gain, two positive time constants and a grid-searched delay."""
    ticks = np.asarray(ticks, dtype=float)
    response = np.asarray(response, dtype=float)
    if ticks.ndim != 1 or response.shape != ticks.shape or ticks.size < 8:
        raise ValueError("step response must be paired one-dimensional arrays with at least 8 samples")
    if not np.isfinite(ticks).all() or not np.isfinite(response).all() or np.any(np.diff(ticks) <= 0.0):
        raise ValueError("step response samples must be finite and time must increase")

    low_tau, high_tau = TIME_CONSTANT_BOUNDS
    log_low, log_high = np.log(low_tau), np.log(high_tau)
    response_scale = max(float(np.std(response)), float(np.max(np.abs(response))) * 1e-3, 1e-7)
    initial_gain = float(np.clip(response[-1], -1e4, 1e4))
    best = None
    for theta in np.arange(0.0, MAX_DELAY_TICKS + DELAY_GRID_TICKS * 0.5, DELAY_GRID_TICKS):
        def residual(parameters):
            gain, log_t1, log_t2 = parameters
            predicted = _step_response(ticks, gain, np.exp(log_t1), np.exp(log_t2), theta)
            return (predicted - response) / response_scale

        fit = least_squares(
            residual,
            x0=np.array([initial_gain, np.log(2.0), np.log(8.0)]),
            bounds=(np.array([-1e4, log_low, log_low]), np.array([1e4, log_high, log_high])),
            loss=FIT_LOSS,
            f_scale=FIT_F_SCALE,
            max_nfev=300,
        )
        score = float(np.dot(fit.fun, fit.fun))
        if best is None or score < best[0]:
            gain, log_t1, log_t2 = fit.x
            t1, t2 = sorted((float(np.exp(log_t1)), float(np.exp(log_t2))))
            prediction = _step_response(ticks, float(gain), t1, t2, float(theta))
            errors = prediction - response
            rmse = float(np.sqrt(np.mean(errors ** 2)))
            variance = float(np.sum((response - response.mean()) ** 2))
            r2 = 1.0 - float(np.sum(errors ** 2)) / variance if variance > 1e-14 else None
            nrmse = rmse / max(float(np.ptp(response)), float(np.max(np.abs(response))) * 1e-6, 1e-8)
            best = (score, {
                "K": float(gain), "T1": t1, "T2": t2, "theta": float(theta),
                "fit_rmse": rmse, "fit_nrmse": float(nrmse), "fit_r2": r2,
                "delay_at_grid_boundary": bool(theta in (0.0, MAX_DELAY_TICKS)),
                "time_constant_at_boundary": bool(
                    np.isclose(t1, low_tau) or np.isclose(t2, low_tau)
                    or np.isclose(t1, high_tau) or np.isclose(t2, high_tau)),
            })
    return best[1]


def _broadcast_params(params, batch):
    return {key: np.broadcast_to(value, (batch,) + value.shape[1:]).copy()
            for key, value in params.items()}


def _step_response_matrix(product, operating_tick, step_amplitude=STEP_AMPLITUDE):
    """Finite-difference all 8 command-to-output step responses about one ODE regime."""
    horizon = RESPONSE_TICKS
    trajectory_length = operating_tick + horizon + 1
    base = O.product_params(product, 1)
    nominal, states = O.nominal_program(base, trajectory_length, states=True)
    bands = O.band(nominal)

    batch = OUTPUTS * 2
    params = _broadcast_params(O.product_params(product, batch), batch)
    state = np.broadcast_to(states[0, operating_tick], (batch, O.N_S)).copy()
    commands = np.zeros((batch, OUTPUTS), dtype=float)
    for input_channel in range(OUTPUTS):
        commands[2 * input_channel, input_channel] = step_amplitude
        commands[2 * input_channel + 1, input_channel] = -step_amplitude

    responses = np.zeros((horizon + 1, OUTPUTS, OUTPUTS), dtype=float)
    zero_disturbance = np.zeros((batch, OUTPUTS), dtype=float)
    for offset in range(horizon + 1):
        tick = operating_tick + offset
        measured = O.outputs(state, commands, zero_disturbance, float(tick), params)
        baseline = nominal[0, tick]
        width = bands[0, tick]
        normalized = (measured - baseline[None, :]) / width[None, :]
        for input_channel in range(OUTPUTS):
            responses[offset, :, input_channel] = (
                normalized[2 * input_channel] - normalized[2 * input_channel + 1]
            ) / (2.0 * step_amplitude)
        if offset < horizon:
            state = O.advance(state, commands, zero_disturbance, float(tick), params)
    return np.arange(horizon + 1, dtype=float), responses


def identify_product_regime(product, operating_tick):
    """Fit one product/regime and preserve raw and diagonally-dominant coupling."""
    ticks, response_matrix = _step_response_matrix(product, operating_tick)
    channel_fits = []
    for channel in range(OUTPUTS):
        channel_fits.append(fit_two_lag_step(ticks, response_matrix[:, channel, channel]))

    gain_matrix = np.zeros((OUTPUTS, OUTPUTS), dtype=float)
    for input_channel, fit in enumerate(channel_fits):
        basis = _step_response(ticks, 1.0, fit["T1"], fit["T2"], fit["theta"])
        denominator = float(np.dot(basis, basis))
        if denominator <= 1e-14:
            continue
        for output_channel in range(OUTPUTS):
            gain_matrix[output_channel, input_channel] = float(
                np.dot(basis, response_matrix[:, output_channel, input_channel]) / denominator)

    diagonal = np.diag(gain_matrix)
    polarity = np.where(np.abs(diagonal) > 1e-10, -np.sign(diagonal), 1.0)
    gains = np.maximum(np.abs(diagonal), 1e-8)
    raw_coupling = -gain_matrix / (gains[:, None] * polarity[None, :])
    np.fill_diagonal(raw_coupling, 1.0)
    raw_offdiag = raw_coupling.copy()
    np.fill_diagonal(raw_offdiag, 0.0)
    row_sums = np.abs(raw_offdiag).sum(axis=1)
    row_scale = np.minimum(1.0, MAX_COUPLING_ROW_SUM / np.maximum(row_sums, 1e-15))
    projected = raw_offdiag * row_scale[:, None]
    np.fill_diagonal(projected, 1.0)

    validation_ticks, validation_response = _step_response_matrix(
        product, operating_tick, VALIDATION_STEP_AMPLITUDE)
    predicted_validation = np.zeros_like(validation_response)
    for output_channel, fit in enumerate(channel_fits):
        unit_response = _step_response(validation_ticks, 1.0, fit["T1"], fit["T2"], fit["theta"])
        for input_channel in range(OUTPUTS):
            effective_gain = -gains[output_channel] * projected[output_channel, input_channel] * polarity[input_channel]
            predicted_validation[:, output_channel, input_channel] = effective_gain * unit_response
    validation_rows = []
    for output_channel in range(OUTPUTS):
        actual = validation_response[:, output_channel, :].reshape(-1)
        predicted = predicted_validation[:, output_channel, :].reshape(-1)
        errors = predicted - actual
        variance = float(np.sum((actual - actual.mean()) ** 2))
        validation_rows.append({
            "channel": output_channel,
            "rmse": float(np.sqrt(np.mean(errors ** 2))),
            "nrmse": float(np.sqrt(np.mean(errors ** 2)) / max(float(np.ptp(actual)), 1e-8)),
            "r2": 1.0 - float(np.sum(errors ** 2)) / variance if variance > 1e-14 else None,
        })
    all_actual = validation_response.reshape(-1)
    all_predicted = predicted_validation.reshape(-1)
    all_error = all_predicted - all_actual
    all_variance = float(np.sum((all_actual - all_actual.mean()) ** 2))
    validation_fit = {
        "step_amplitude": VALIDATION_STEP_AMPLITUDE,
        "rmse": float(np.sqrt(np.mean(all_error ** 2))),
        "nrmse": float(np.sqrt(np.mean(all_error ** 2)) / max(float(np.ptp(all_actual)), 1e-8)),
        "r2": 1.0 - float(np.sum(all_error ** 2)) / all_variance if all_variance > 1e-14 else None,
        "per_output": validation_rows,
    }

    return {
        "operating_tick": int(operating_tick),
        "response_window_ticks": RESPONSE_TICKS,
        "step_amplitude": STEP_AMPLITUDE,
        "validation_step_amplitude": VALIDATION_STEP_AMPLITUDE,
        "channels": channel_fits,
        "command_to_output_gain_matrix_raw": gain_matrix.tolist(),
        "control_polarity": polarity.tolist(),
        "coupling_raw": raw_coupling.tolist(),
        "coupling_projected": projected.tolist(),
        "coupling_raw_offdiag_row_sums": row_sums.tolist(),
        "coupling_projection_row_scales": row_scale.tolist(),
        "coupling_projected_offdiag_row_sums": np.abs(
            projected - np.eye(OUTPUTS)).sum(axis=1).tolist(),
        "coupling_projection_required": bool(np.any(row_scale < 1.0 - 1e-12)),
        "heldout_amplitude_response_fit": validation_fit,
    }


def _positive_range(values, expansion):
    values = np.asarray(values, dtype=float)
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        return None
    low, high = float(positive.min()), float(positive.max())
    return [max(low / expansion, 1e-4), high * expansion]


def _theta_range(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    return [max(0.0, low - 0.5 * span),
            min(MAX_DELAY_TICKS, high + 0.5 * span + DELAY_GRID_TICKS)]


def identify_model(products=PRODUCTS, operating_ticks=OPERATING_TICKS):
    identified = {}
    all_channels = []
    for product in products:
        regimes = {}
        for tick in operating_ticks:
            result = identify_product_regime(product, int(tick))
            regimes[str(int(tick))] = result
            all_channels.extend(result["channels"])
        identified[product] = {"regimes": regimes}

    channel_ranges = []
    for channel in range(OUTPUTS):
        rows = [regime["channels"][channel]
                for product in identified.values() for regime in product["regimes"].values()]
        channel_ranges.append({
            "channel": channel,
            "K_abs_observed": [float(abs(row["K"])) for row in rows],
            "K_expanded_range": _positive_range([abs(row["K"]) for row in rows], ROBUST_RANGE_EXPANSION),
            "T1_observed_range": [float(min(row["T1"] for row in rows)),
                                  float(max(row["T1"] for row in rows))],
            "T1_expanded_range": _positive_range([row["T1"] for row in rows], ROBUST_RANGE_EXPANSION),
            "T2_observed_range": [float(min(row["T2"] for row in rows)),
                                  float(max(row["T2"] for row in rows))],
            "T2_expanded_range": _positive_range([row["T2"] for row in rows], ROBUST_RANGE_EXPANSION),
            "theta_observed_range": [float(min(row["theta"] for row in rows)),
                                     float(max(row["theta"] for row in rows))],
            "theta_expanded_range": _theta_range([row["theta"] for row in rows]),
            "theta_boundary_fit_count": sum(row["delay_at_grid_boundary"] for row in rows),
            "theta_identification_status": (
                "weak_boundary" if any(row["delay_at_grid_boundary"] for row in rows) else "interior_fit"),
            "control_polarity_values": sorted(set(float(np.sign(row["K"])) for row in rows)),
            "fit_nrmse_median": float(np.median([row["fit_nrmse"] for row in rows])),
            "fit_r2_median": (float(np.median([row["fit_r2"] for row in rows if row["fit_r2"] is not None]))
                              if any(row["fit_r2"] is not None for row in rows) else None),
        })

    regimes = [regime for product in identified.values() for regime in product["regimes"].values()]
    validation_channel_summary = []
    for channel in range(OUTPUTS):
        rows = [regime["heldout_amplitude_response_fit"]["per_output"][channel]
                for regime in regimes]
        validation_channel_summary.append({
            "channel": channel,
            "heldout_nrmse_median": float(np.median([row["nrmse"] for row in rows])),
            "heldout_nrmse_max": float(np.max([row["nrmse"] for row in rows])),
            "heldout_r2_median": (float(np.median([row["r2"] for row in rows if row["r2"] is not None]))
                                  if any(row["r2"] is not None for row in rows) else None),
        })
    validation_overall = [regime["heldout_amplitude_response_fit"] for regime in regimes]

    return {
        "schema": "b3-full-ode-two-lag-identification-v2",
        "scope": "synthetic full-ODE step-response approximation; not real-equipment identification",
        "fit_config": {
            "products": list(products),
            "operating_ticks": [int(tick) for tick in operating_ticks],
            "step_amplitude_command": STEP_AMPLITUDE,
            "heldout_validation_step_amplitude_command": VALIDATION_STEP_AMPLITUDE,
            "response_window_ticks": RESPONSE_TICKS,
            "two_lag_step_response": "continuous two-pole cascade sampled at integer ticks",
            "T1_T2_bounds_ticks": list(TIME_CONSTANT_BOUNDS),
            "theta_bounds_ticks": [0.0, MAX_DELAY_TICKS],
            "theta_grid_ticks": DELAY_GRID_TICKS,
            "theta_semantics": "effective command-to-output response delay; not a separately identified sensor delay",
            "fit_loss": FIT_LOSS,
            "fit_f_scale_in_response_std": FIT_F_SCALE,
            "coupling_projection_max_offdiag_l1_per_output": MAX_COUPLING_ROW_SUM,
            "robust_range_expansion_factor": ROBUST_RANGE_EXPANSION,
            "normalization": "full-ODE output perturbation divided by its time-varying nominal allowance",
        },
        "source_hashes": {
            "plant_equations.py": _hash_file(Path(O.__file__)),
            "identify_reduced_model.py": _hash_file(__file__),
        },
        "products": identified,
        "channel_summary": channel_ranges,
        "heldout_validation_summary": {
            "regime_count": len(regimes),
            "overall_nrmse_median": float(np.median([row["nrmse"] for row in validation_overall])),
            "overall_r2_median": float(np.median([row["r2"] for row in validation_overall
                                                   if row["r2"] is not None])),
            "per_output": validation_channel_summary,
        },
        "all_identified_gains_are_signed": True,
        "warnings": [
            "The detailed twin contains integrator-like or drifting modes; a stable two-lag fit is an approximation over the fixed horizon.",
            "The detailed twin has no independent measurement-delay state; theta is an effective response-delay proxy, not a sensor-delay measurement.",
            "A theta fit at a search boundary is censored and weakly identified; robust ranges are clipped to the model's supported delay interval.",
            "Raw fitted cross-couplings are retained. The reduced Level-1 coupling is explicitly projected to the registered diagonal-dominance bound.",
        ],
    }


def _write_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite an existing identification report: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="diagnostics/h4_b3_reduced_model_identification_20261207.json")
    args = parser.parse_args(argv)
    result = identify_model()
    path = _write_atomic(args.output, result)
    summary = result["channel_summary"]
    print(f"identified {len(result['products'])} products x {len(OPERATING_TICKS)} regimes; "
          f"response window={RESPONSE_TICKS} ticks")
    print("channel median fit NRMSE:", [round(row["fit_nrmse_median"], 4) for row in summary])
    print("channel theta ranges:", [row["theta_observed_range"] for row in summary])
    print("report:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
