"""Design-only source-response fits for the B4 heterogeneous reduced family.

This command fits only deterministic full-ODE step responses. It does not sample
learner, validation, control, or final profiles and cannot run a controller.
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
import plant_reduced_b4 as B4
from tools.identify_reduced_model import (
    FIT_F_SCALE,
    FIT_LOSS,
    RESPONSE_TICKS,
    STEP_AMPLITUDE,
    TIME_CONSTANT_BOUNDS,
    VALIDATION_STEP_AMPLITUDE,
    _step_response_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_2.md"
PROTOCOL_SHA256 = "03FCA5B7C1B9931A6156EB32E0021A3BF27679BB377E8305654630F24647CE8F"
PRODUCTS = tuple(O.PRODUCTS)
OPERATING_TICKS = (40, 70, 85, 100)
RESPONSE_WINDOW = 80
DELAY_STEP = 0.25
DELAY_MAX = 18.0
TIME_CONSTANT_BOUNDS_B4 = TIME_CONSTANT_BOUNDS
CLASS_CHANNELS = {"A_lag": (6, 7), "B_delay": (0, 3), "C_two_lag": (1, 4), "D_oscillatory": (2, 5)}
OSCILLATION_OVERSHOOT_FRACTION = 0.02
OSCILLATION_DERIVATIVE_RELATIVE_FLOOR = 1e-3


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _first_order_step(ticks, gain, tau, theta):
    ticks = np.asarray(ticks, dtype=float)
    elapsed = np.maximum(ticks - theta, 0.0)
    return gain * (1.0 - np.exp(-elapsed / tau)) * (ticks >= theta)


def fit_first_order_step(ticks, response):
    """Robustly fit signed gain, one positive time constant, and grid delay."""
    ticks = np.asarray(ticks, dtype=float)
    response = np.asarray(response, dtype=float)
    _validate_step_data(ticks, response)
    peak_to_peak = float(np.ptp(response))
    if peak_to_peak < 1e-8:
        return {"status": "UNIDENTIFIABLE", "reason": "step_response_ptp_below_1e-8"}
    low_tau, high_tau = TIME_CONSTANT_BOUNDS_B4
    log_low, log_high = np.log(low_tau), np.log(high_tau)
    response_scale = max(float(np.std(response)), peak_to_peak * 1e-3, 1e-7)
    initial_gain = float(np.clip(response[-1], -1e4, 1e4))
    best = None
    grid = np.arange(0.0, DELAY_MAX + DELAY_STEP * 0.5, DELAY_STEP)
    for theta in grid:
        def residual(parameters):
            gain, log_tau = parameters
            prediction = _first_order_step(ticks, gain, np.exp(log_tau), float(theta))
            return (prediction - response) / response_scale

        fit = least_squares(
            residual,
            x0=np.array([initial_gain, np.log(4.0)]),
            bounds=(np.array([-1e4, log_low]), np.array([1e4, log_high])),
            loss=FIT_LOSS,
            f_scale=FIT_F_SCALE,
            max_nfev=300,
        )
        score = float(np.dot(fit.fun, fit.fun))
        if best is None or score < best[0]:
            gain, log_tau = fit.x
            tau = float(np.exp(log_tau))
            prediction = _first_order_step(ticks, float(gain), tau, float(theta))
            best = (score, _fit_metrics(response, prediction) | {
                "status": "FIT",
                "K_signed": float(gain),
                "K_abs": abs(float(gain)),
                "T": tau,
                "theta": float(theta),
                "delay_at_grid_boundary": bool(theta in (0.0, DELAY_MAX)),
                "time_constant_at_boundary": bool(
                    np.isclose(tau, low_tau) or np.isclose(tau, high_tau)),
            })
    return best[1]


def _two_lag_step(ticks, gain, t1, t2, theta):
    ticks = np.asarray(ticks, dtype=float)
    elapsed = np.maximum(ticks - theta, 0.0)
    active = ticks >= theta
    if abs(t1 - t2) <= 1e-7 * max(t1, t2):
        mean_tau = 0.5 * (t1 + t2)
        response = 1.0 - (1.0 + elapsed / mean_tau) * np.exp(-elapsed / mean_tau)
    else:
        response = 1.0 - (t1 * np.exp(-elapsed / t1) - t2 * np.exp(-elapsed / t2)) / (t1 - t2)
    return gain * response * active


def fit_two_lag_step_b4(ticks, response):
    """B3-compatible robust two-lag estimator using B4's frozen 0..18 delay grid."""
    ticks = np.asarray(ticks, dtype=float)
    response = np.asarray(response, dtype=float)
    _validate_step_data(ticks, response)
    peak_to_peak = float(np.ptp(response))
    if peak_to_peak < 1e-8:
        return {"status": "UNIDENTIFIABLE", "reason": "step_response_ptp_below_1e-8"}
    low_tau, high_tau = TIME_CONSTANT_BOUNDS_B4
    log_low, log_high = np.log(low_tau), np.log(high_tau)
    response_scale = max(float(np.std(response)), peak_to_peak * 1e-3, 1e-7)
    initial_gain = float(np.clip(response[-1], -1e4, 1e4))
    best = None
    grid = np.arange(0.0, DELAY_MAX + DELAY_STEP * 0.5, DELAY_STEP)
    for theta in grid:
        def residual(parameters):
            gain, log_t1, log_t2 = parameters
            prediction = _two_lag_step(ticks, gain, np.exp(log_t1), np.exp(log_t2), float(theta))
            return (prediction - response) / response_scale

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
            prediction = _two_lag_step(ticks, float(gain), t1, t2, float(theta))
            best = (score, _fit_metrics(response, prediction) | {
                "status": "FIT",
                "K_signed": float(gain),
                "K_abs": abs(float(gain)),
                "T1": t1,
                "T2": t2,
                "theta": float(theta),
                "delay_at_grid_boundary": bool(theta in (0.0, DELAY_MAX)),
                "time_constant_at_boundary": bool(
                    np.isclose(t1, low_tau) or np.isclose(t2, low_tau)
                    or np.isclose(t1, high_tau) or np.isclose(t2, high_tau)),
            })
    return best[1]


def _second_order_step(ticks, gain, wn, zeta, theta):
    ticks = np.asarray(ticks, dtype=float)
    elapsed = np.maximum(ticks - theta, 0.0)
    wd = wn * np.sqrt(1.0 - zeta ** 2)
    transient = np.exp(-zeta * wn * elapsed) * (
        np.cos(wd * elapsed) + zeta / np.sqrt(1.0 - zeta ** 2) * np.sin(wd * elapsed))
    return gain * (1.0 - transient) * (ticks >= theta)


def oscillation_signature(ticks, response):
    """Apply the frozen overshoot and derivative-reversal source criterion."""
    ticks = np.asarray(ticks, dtype=float)
    response = np.asarray(response, dtype=float)
    _validate_step_data(ticks, response)
    final = float(np.mean(response[-10:]))
    if abs(final) < 1e-8:
        return {"qualifies": False, "reason": "final_response_below_1e-8", "overshoot_fraction": None,
                "derivative_sign_reversals": 0}
    orientation = np.sign(final)
    oriented = orientation * (response - response[0])
    oriented_final = orientation * final
    overshoot = max(float(np.max(oriented) - oriented_final),
                    float(oriented_final - np.min(oriented)), 0.0) / abs(oriented_final)
    increments = np.diff(oriented)
    floor = OSCILLATION_DERIVATIVE_RELATIVE_FLOOR * max(float(np.max(np.abs(increments))), 1e-12)
    signs = np.sign(np.where(np.abs(increments) >= floor, increments, 0.0))
    nonzero = signs[signs != 0.0]
    reversals = int(np.sum(nonzero[1:] != nonzero[:-1])) if nonzero.size > 1 else 0
    qualifies = overshoot >= OSCILLATION_OVERSHOOT_FRACTION and reversals >= 2
    return {"qualifies": bool(qualifies), "reason": "oscillatory_signature" if qualifies else "no_registered_oscillatory_signature",
            "overshoot_fraction": float(overshoot), "derivative_sign_reversals": reversals}


def fit_damped_step(ticks, response):
    """Fit the registered stable underdamped second-order family."""
    ticks = np.asarray(ticks, dtype=float)
    response = np.asarray(response, dtype=float)
    _validate_step_data(ticks, response)
    if float(np.ptp(response)) < 1e-8:
        return {"status": "UNIDENTIFIABLE", "reason": "step_response_ptp_below_1e-8"}
    response_scale = max(float(np.std(response)), float(np.ptp(response)) * 1e-3, 1e-7)
    initial_gain = float(np.clip(response[-1], -1e4, 1e4))
    best = None
    grid = np.arange(0.0, DELAY_MAX + DELAY_STEP * 0.5, DELAY_STEP)
    for theta in grid:
        def residual(parameters):
            gain, log_wn, zeta = parameters
            return (_second_order_step(ticks, gain, np.exp(log_wn), zeta, float(theta)) - response) / response_scale

        fit = least_squares(
            residual,
            x0=np.array([initial_gain, np.log(0.4), 0.35]),
            bounds=(np.array([-1e4, np.log(0.2), 0.15]),
                    np.array([1e4, np.log(0.8), 0.6])),
            loss=FIT_LOSS,
            f_scale=FIT_F_SCALE,
            max_nfev=300,
        )
        score = float(np.dot(fit.fun, fit.fun))
        if best is None or score < best[0]:
            gain, log_wn, zeta = fit.x
            wn = float(np.exp(log_wn))
            prediction = _second_order_step(ticks, float(gain), wn, float(zeta), float(theta))
            best = (score, _fit_metrics(response, prediction) | {
                "status": "FIT",
                "K_signed": float(gain),
                "K_abs": abs(float(gain)),
                "wn": wn,
                "zeta": float(zeta),
                "theta": float(theta),
                "delay_at_grid_boundary": bool(theta in (0.0, DELAY_MAX)),
                "wn_at_boundary": bool(np.isclose(wn, 0.2) or np.isclose(wn, 0.8)),
                "zeta_at_boundary": bool(np.isclose(zeta, 0.15) or np.isclose(zeta, 0.6)),
            })
    return best[1]


def _validate_step_data(ticks, response):
    if ticks.ndim != 1 or response.shape != ticks.shape or ticks.size < 8:
        raise ValueError("step response must be paired one-dimensional arrays with at least 8 samples")
    if not np.isfinite(ticks).all() or not np.isfinite(response).all() or np.any(np.diff(ticks) <= 0.0):
        raise ValueError("step response samples must be finite and time must increase")


def _fit_metrics(actual, predicted):
    error = predicted - actual
    rmse = float(np.sqrt(np.mean(error ** 2)))
    variance = float(np.sum((actual - np.mean(actual)) ** 2))
    return {
        "fit_rmse": rmse,
        "fit_nrmse": rmse / max(float(np.ptp(actual)), float(np.max(np.abs(actual))) * 1e-6, 1e-8),
        "fit_r2": 1.0 - float(np.sum(error ** 2)) / variance if variance > 1e-14 else None,
    }


def _collect_fit(product, tick, amplitude):
    ticks, response_matrix = _step_response_matrix(product, tick, step_amplitude=amplitude)
    fits = {}
    raw = {}
    for class_name, channels in CLASS_CHANNELS.items():
        channel_rows = []
        for channel in channels:
            response = response_matrix[:, channel, channel]
            if class_name == "A_lag" or class_name == "B_delay":
                fit = fit_first_order_step(ticks, response)
            elif class_name == "C_two_lag":
                fit = fit_two_lag_step_b4(ticks, response)
            else:
                fit = fit_damped_step(ticks, response)
                fit["oscillation_signature"] = oscillation_signature(ticks, response)
                fit["source_range_eligible"] = bool(fit.get("status") == "FIT" and
                                                       fit["oscillation_signature"]["qualifies"])
            channel_rows.append({"channel": int(channel), "fit": fit})
        fits[class_name] = channel_rows
    raw["response_matrix"] = response_matrix.tolist()
    raw["ticks"] = ticks.tolist()
    return {"product": product, "operating_tick": int(tick), "step_amplitude": amplitude,
            "class_fits": fits, **raw}


def _eligible_rows(results, class_name):
    rows = []
    for result in results:
        for row in result["class_fits"][class_name]:
            fit = row["fit"]
            if fit.get("status") == "FIT" and fit.get("source_range_eligible", True):
                rows.append({**fit, "channel": row["channel"], "product": result["product"],
                             "operating_tick": result["operating_tick"]})
    return rows


def _finite_range(rows, key):
    values = [float(row[key]) for row in rows if key in row and np.isfinite(row[key])]
    return [min(values), max(values)] if values else None


def _range_summary(results):
    summaries = {}
    for class_name in CLASS_CHANNELS:
        rows = _eligible_rows(results, class_name)
        total_rows = sum(len(result["class_fits"][class_name]) for result in results)
        summary = {
            "status": ("FIT_COMPLETE" if len(rows) == total_rows else
                       "PARTIAL_FIT" if rows else "UNIDENTIFIABLE"),
            "fit_rows": len(rows),
            "expected_rows": total_rows,
            "source_K_abs_range": _finite_range(rows, "K_abs"),
            "source_theta_range": _finite_range(rows, "theta"),
            "fit_nrmse_median": float(np.median([row["fit_nrmse"] for row in rows])) if rows else None,
            "fit_nrmse_max": float(np.max([row["fit_nrmse"] for row in rows])) if rows else None,
            "boundary_fit_count": int(sum(bool(row.get("delay_at_grid_boundary")) for row in rows)),
        }
        if class_name in ("A_lag", "B_delay"):
            summary["source_T_range"] = _finite_range(rows, "T")
        elif class_name == "C_two_lag":
            summary["source_T1_range"] = _finite_range(rows, "T1")
            summary["source_T2_range"] = _finite_range(rows, "T2")
            ratios = [row["T2"] / row["T1"] for row in rows if row.get("T1", 0.0) > 0.0]
            summary["source_T2_over_T1_range"] = [min(ratios), max(ratios)] if ratios else None
        else:
            channel_coverage = {str(channel): any(row["channel"] == channel for row in rows)
                                for channel in CLASS_CHANNELS[class_name]}
            summary["oscillatory_channel_coverage"] = channel_coverage
            summary["status"] = "SOURCE_OSCILLATORY" if rows and all(channel_coverage.values()) else "SYNTHETIC_EXTENSION"
            if summary["status"] == "SYNTHETIC_EXTENSION":
                summary["range_source"] = "B4 preregistered synthetic prior; full ODE does not qualify both vibration channels"
                summary["design_prior"] = {key: list(value) for key, value in B4.DESIGN_RANGES[3].items()}
                summary["source_K_abs_range"] = list(B4.DESIGN_RANGES[3]["K"])
                summary["source_theta_range"] = list(B4.DESIGN_RANGES[3]["theta"])
            else:
                summary["source_wn_range"] = _finite_range(rows, "wn")
                summary["source_zeta_range"] = _finite_range(rows, "zeta")
        k_range = summary["source_K_abs_range"]
        theta_range = summary["source_theta_range"]
        if k_range is not None and theta_range is not None:
            theta_low = max(0.25, theta_range[0])
            theta_high = max(theta_low, theta_range[1])
            summary["expanded_K_range"] = [k_range[0] / 3.0, k_range[1] * 3.0]
            summary["expanded_theta_range"] = [max(0.25, theta_low / 3.0), min(18.0, theta_high * 3.0)]
        summaries[class_name] = summary
    return summaries


def identify_source_ranges(output_path, products=PRODUCTS, operating_ticks=OPERATING_TICKS):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite source-fit report: {output_path}")
    if sha256_file(PROTOCOL_PATH) != PROTOCOL_SHA256:
        raise RuntimeError("B4 Amendment 2 SHA-256 does not match the pre-run protocol hash")
    if RESPONSE_TICKS != RESPONSE_WINDOW:
        raise RuntimeError("existing paired-response helper no longer matches the frozen B4 80-tick window")
    if not products or not operating_ticks:
        raise ValueError("products and operating_ticks must be nonempty")
    results = []
    for product in products:
        if product not in O.PRODUCTS:
            raise ValueError(f"unknown full-ODE product: {product}")
        for tick in operating_ticks:
            if int(tick) != tick or tick < 0:
                raise ValueError("operating ticks must be nonnegative integers")
            results.append(_collect_fit(product, int(tick), STEP_AMPLITUDE))
    validation = []
    for product in products:
        for tick in operating_ticks:
            validation.append(_collect_fit(product, int(tick), VALIDATION_STEP_AMPLITUDE))
    report = {
        "schema": "h4-b4-full-ode-source-ranges-v1",
        "study": "B4 design-only source fit; not plant validation or family qualification",
        "status": "DESIGN_FIT_ONLY",
        "protocol_sha256": PROTOCOL_SHA256,
        "fit_configuration": {
            "products": list(products),
            "operating_ticks": [int(tick) for tick in operating_ticks],
            "response_window_ticks": RESPONSE_WINDOW,
            "fit_step_amplitude": STEP_AMPLITUDE,
            "heldout_amplitude": VALIDATION_STEP_AMPLITUDE,
            "delay_grid": [0.0, DELAY_MAX, DELAY_STEP],
            "time_constant_bounds": list(TIME_CONSTANT_BOUNDS_B4),
            "loss": FIT_LOSS,
            "f_scale": FIT_F_SCALE,
            "oscillation_overshoot_fraction": OSCILLATION_OVERSHOOT_FRACTION,
            "oscillation_derivative_relative_floor": OSCILLATION_DERIVATIVE_RELATIVE_FLOOR,
            "class_channel_map": {key: list(value) for key, value in CLASS_CHANNELS.items()},
        },
        "source_hashes": {
            "plant_equations.py": sha256_file(O.__file__),
            "tools/identify_reduced_model.py": sha256_file(ROOT / "tools" / "identify_reduced_model.py"),
            "tools/identify_b4_source_ranges.py": sha256_file(Path(__file__)),
            "plant_reduced_b4.py": sha256_file(ROOT / "plant_reduced_b4.py"),
        },
        "fit_results": results,
        "heldout_amplitude_diagnostics": validation,
        "source_ranges": _range_summary(results),
        "warnings": [
            "These are fits to a synthetic full-ODE digital twin, not measurements from equipment.",
            "Effective theta is a command-to-output response-delay proxy, not independently measured sensor latency.",
            "Class D is not treated as ODE-derived unless both x3 and x6 satisfy the frozen oscillatory signature.",
            "Expanded intervals are candidates only; they require a separate pre-qualification freeze amendment.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_source_ranges_design_20261209.json")
    args = parser.parse_args(argv)
    report = identify_source_ranges(args.output)
    print("B4 full-ODE source identification (design-only)")
    for class_name, summary in report["source_ranges"].items():
        print(f"{class_name}: {summary['status']}; K={summary['source_K_abs_range']}; "
              f"theta={summary['source_theta_range']}; fits={summary['fit_rows']}/{summary['expected_rows']}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())