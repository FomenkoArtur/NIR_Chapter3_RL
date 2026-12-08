"""Analytically screen fixed incremental-PI pole reserve over a B3 family."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import plant_reduced as R
from h4_experts import reduced_simc_incremental_gains
from tools.qualify_b3_reduced_family import (
    BASE_PRODUCT,
    DESIGN_K_EXPANSION_FACTOR,
    DESIGN_TAU_EXPANSION_FACTOR,
    DESIGN_THETA_EXPANSION_FACTOR,
    DELAY_GRID_TICKS,
    sample_identified_profiles,
)

DEFAULT_IDENTIFICATION = Path("diagnostics/h4_b3_reduced_model_identification_20261207_run4.json")
RESERVE_RADIUS = 0.99
FINITE_HORIZON_TICKS = 100


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def incremental_pi_closed_loop_matrix(K, T1, T2, theta, kp, ki, sample_time=1.0):
    """Return exact per-channel linear state matrix for the unsaturated PI loop.

    State order is process lag states, output-delay history, previous command,
    and previous measured error. The environment's clipping/slew limits and
    sensor noise are intentionally omitted: this is a small-signal analytic
    reserve screen, not a nonlinear stability certificate.
    """
    values = np.asarray([K, T1, T2, theta, kp, ki, sample_time], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("linear stability parameters must be finite")
    if K <= 0.0 or T1 <= 0.0 or T2 <= 0.0 or theta < 0.0 or theta > R.MAX_DELAY:
        raise ValueError("invalid B3 process parameters")
    if kp < 0.0 or ki < 0.0 or sample_time <= 0.0:
        raise ValueError("PI gains must be non-negative and sample time positive")

    state_size = 2 + R.N_HISTORY + 2
    lower = int(np.floor(theta))
    upper = min(lower + 1, R.N_HISTORY)
    fraction = theta - lower
    a1, a2 = np.exp(-1.0 / T1), np.exp(-1.0 / T2)
    previous_command_index = 2 + R.N_HISTORY
    previous_error_index = previous_command_index + 1

    def transition(state):
        x1, x2 = state[0], state[1]
        history = state[2:2 + R.N_HISTORY]
        candidates = np.concatenate(([x2], history))
        measured_error = ((1.0 - fraction) * candidates[lower]
                          + fraction * candidates[upper])
        previous_command = state[previous_command_index]
        previous_error = state[previous_error_index]
        delta = (kp * (measured_error - previous_error)
                 + ki * sample_time * measured_error)
        requested = previous_command + delta

        next_x1 = a1 * x1 + (1.0 - a1) * (-K * requested)
        next_x2 = a2 * x2 + (1.0 - a2) * next_x1
        next_history = np.concatenate(([x2], history[:-1]))
        return np.concatenate(([next_x1, next_x2], next_history,
                               [requested, measured_error]))

    basis = np.eye(state_size, dtype=float)
    return np.column_stack([transition(basis[:, index]) for index in range(state_size)])


def _wilson_interval(successes, trials, z=1.959963984540054):
    if trials <= 0:
        raise ValueError("trials must be positive")
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half = z * np.sqrt(proportion * (1.0 - proportion) / trials
                       + z * z / (4.0 * trials * trials)) / denominator
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _profile_radius(params, fixed_kp, fixed_ki, channel):
    matrix = incremental_pi_closed_loop_matrix(
        params["K"][channel], params["T1"][channel], params["T2"][channel],
        params["theta"][channel], fixed_kp[channel], fixed_ki[channel])
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def _screen_block(radii, threshold=RESERVE_RADIUS):
    radii = np.asarray(radii, dtype=float)
    if radii.ndim != 2 or not np.isfinite(radii).all():
        raise ValueError("radii must be a finite (profiles, channels) matrix")
    profile_max = radii.max(axis=1)
    outside = profile_max >= threshold
    unstable = profile_max >= 1.0
    return {
        "profile_count": int(len(profile_max)),
        "outside_reserve_profiles": int(outside.sum()),
        "outside_reserve_fraction": float(outside.mean()),
        "outside_reserve_wilson_95": _wilson_interval(int(outside.sum()), len(outside)),
        "linearly_unstable_profiles": int(unstable.sum()),
        "linearly_unstable_fraction": float(unstable.mean()),
        "max_radius_quantiles": {
            "q50": float(np.quantile(profile_max, 0.50)),
            "q90": float(np.quantile(profile_max, 0.90)),
            "q95": float(np.quantile(profile_max, 0.95)),
            "q99": float(np.quantile(profile_max, 0.99)),
        },
        "per_channel_outside_reserve_fraction": [
            float(np.mean(radii[:, channel] >= threshold))
            for channel in range(radii.shape[1])
        ],
    }


def _screen_new_crossings(radii, baseline_radii, threshold=RESERVE_RADIUS):
    radii = np.asarray(radii, dtype=float)
    baseline_radii = np.asarray(baseline_radii, dtype=float)
    if (radii.ndim != 2 or radii.shape != baseline_radii.shape
            or not np.isfinite(radii).all() or not np.isfinite(baseline_radii).all()):
        raise ValueError("radii and baseline_radii must be finite matching matrices")
    stable_at_baseline = baseline_radii < threshold
    newly_outside = stable_at_baseline & (radii >= threshold)
    profile_has_eligible_channel = stable_at_baseline.any(axis=1)
    profile_baseline_outside = (baseline_radii >= threshold).any(axis=1)
    profile_newly_outside = newly_outside.any(axis=1)
    conditional = profile_newly_outside[profile_has_eligible_channel]
    return {
        "profile_count": int(len(radii)),
        "baseline_profiles_with_any_channel_outside_reserve": int(profile_baseline_outside.sum()),
        "profiles_with_at_least_one_baseline_stable_channel": int(profile_has_eligible_channel.sum()),
        "profiles_newly_crossing_reserve": int(profile_newly_outside.sum()),
        "new_crossing_fraction_all_profiles": float(profile_newly_outside.mean()),
        "new_crossing_wilson_95_all_profiles": _wilson_interval(
            int(profile_newly_outside.sum()), len(profile_newly_outside)),
        "new_crossing_fraction_conditional": float(conditional.mean()) if len(conditional) else None,
        "new_crossing_wilson_95_conditional": (
            _wilson_interval(int(conditional.sum()), len(conditional)) if len(conditional) else None),
        "eligible_baseline_stable_channel_fraction": float(stable_at_baseline.mean()),
        "eligible_channel_crossing_fraction": float(newly_outside.sum() / stable_at_baseline.sum())
        if stable_at_baseline.any() else None,
    }


def analyze(report, profiles=2000, seed=64_900_000, reserve_radius=RESERVE_RADIUS,
            k_expansion=DESIGN_K_EXPANSION_FACTOR,
            tau_expansion=DESIGN_TAU_EXPANSION_FACTOR,
            theta_expansion=DESIGN_THETA_EXPANSION_FACTOR,
            theta_zero_floor_ticks=DELAY_GRID_TICKS):
    if int(profiles) != profiles or profiles < 100:
        raise ValueError("analytic design screen requires at least 100 sampled profiles")
    if not 0.0 < reserve_radius < 1.0:
        raise ValueError("reserve_radius must be strictly between zero and one")

    params, provenance, bounds = sample_identified_profiles(
        report, count=int(profiles), seed=seed, level=0, expansion_factor=None,
        k_expansion_factor=k_expansion, tau_expansion_factor=tau_expansion,
        theta_expansion_factor=theta_expansion, range_mode="source_relative",
        theta_zero_floor_ticks=theta_zero_floor_ticks)
    base = R.product_params(BASE_PRODUCT, B=1, level=0, identification=report, regime_tick=70)
    fixed_kp, fixed_ki = reduced_simc_incremental_gains(base)
    fixed_kp, fixed_ki = fixed_kp[0], fixed_ki[0]
    base_process = {key: np.asarray(base[key])[0] for key in ("K", "T1", "T2", "theta")}
    base_radii = [
        _profile_radius(base_process, fixed_kp, fixed_ki, channel)
        for channel in range(R.N_X)
    ]

    blocks = {name: np.empty((int(profiles), R.N_X), dtype=float)
              for name in ("K_only", "theta_only", "K_theta", "full_family")}
    baseline_blocks = np.empty((int(profiles), R.N_X), dtype=float)
    for profile_index, item in enumerate(provenance):
        profile_base = R.product_params(
            item["source_product"], B=1, level=0, identification=report,
            regime_tick=item["source_operating_tick"])
        fixed_process = {
            "K": np.asarray(profile_base["K"])[0],
            "T1": np.asarray(profile_base["T1"])[0],
            "T2": np.asarray(profile_base["T2"])[0],
            "theta": np.asarray(profile_base["theta"])[0],
        }
        for channel in range(R.N_X):
            baseline_blocks[profile_index, channel] = _profile_radius(
                fixed_process, fixed_kp, fixed_ki, channel)
        cases = {
            "K_only": {**fixed_process, "K": params["K"][profile_index]},
            "theta_only": {**fixed_process, "theta": params["theta"][profile_index]},
            "K_theta": {**fixed_process, "K": params["K"][profile_index],
                        "theta": params["theta"][profile_index]},
            "full_family": {key: params[key][profile_index]
                            for key in ("K", "T1", "T2", "theta")},
        }
        for case_name, case in cases.items():
            for channel in range(R.N_X):
                blocks[case_name][profile_index, channel] = _profile_radius(
                    case, fixed_kp, fixed_ki, channel)

    return {
        "schema": "b3-fixed-pi-analytic-stability-screen-v1",
        "scope": "design-only analytic discrete-time pole calculation; no process rollout",
        "seed": int(seed),
        "profiles": int(profiles),
        "family_expansion_factors": {"K": float(k_expansion), "T1_T2": float(tau_expansion),
                                     "theta": float(theta_expansion),
                                     "theta_zero_boundary_floor_ticks": float(theta_zero_floor_ticks),
                                     "theta_zero_boundary_floor_is_synthetic": True},
        "family_range_mode": "source_relative",
        "fixed_pi_reference": {"product": BASE_PRODUCT, "regime_tick": 70,
                                "kp": fixed_kp.tolist(), "ki": fixed_ki.tolist()},
        "nominal_reference_channel_radii": base_radii,
        "nominal_reference_profile_max_rho": float(max(base_radii)),
        "reserve_definition": {
            "outside_if_profile_max_rho_greater_than_or_equal": float(reserve_radius),
            "horizon_ticks": FINITE_HORIZON_TICKS,
            "retained_amplitude_at_threshold": float(reserve_radius ** FINITE_HORIZON_TICKS),
            "interpretation": "design diagnostic only; not an official controller acceptance threshold",
        },
        "profile_level_rule": "outside if any of the 8 independent level-0 channel radii reaches the reserve threshold",
        "incremental_exit_rule": (
            "new exit if a channel that was below the reserve in its source product/regime's unexpanded identified fit "
            "reaches the reserve after the candidate range expansion; pre-existing baseline violations are reported separately"),
        "incremental_reserve_exit_by_case": {
            name: _screen_new_crossings(radii, baseline_blocks, reserve_radius)
            for name, radii in blocks.items()
        },
        "cases": {name: _screen_block(radii, reserve_radius) for name, radii in blocks.items()},
        "parameter_bounds": {key: value.tolist() for key, value in bounds.items()},
        "source_profile_count": len(provenance),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identification", default=str(DEFAULT_IDENTIFICATION))
    parser.add_argument("--output", required=True)
    parser.add_argument("--profiles", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=64_900_000)
    parser.add_argument("--reserve-radius", type=float, default=RESERVE_RADIUS)
    parser.add_argument("--k-expansion", type=float, default=DESIGN_K_EXPANSION_FACTOR)
    parser.add_argument("--tau-expansion", type=float, default=DESIGN_TAU_EXPANSION_FACTOR)
    parser.add_argument("--theta-expansion", type=float, default=DESIGN_THETA_EXPANSION_FACTOR)
    parser.add_argument("--theta-zero-floor-ticks", type=float, default=DELAY_GRID_TICKS)
    args = parser.parse_args(argv)

    identification_path = Path(args.identification)
    report = json.loads(identification_path.read_text(encoding="utf-8"))
    result = analyze(report, args.profiles, args.seed, args.reserve_radius,
                     args.k_expansion, args.tau_expansion, args.theta_expansion,
                     args.theta_zero_floor_ticks)
    result["identification_sha256"] = _sha256(identification_path)
    result["analyzer_sha256"] = _sha256(Path(__file__))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing report: {output}")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    for name, metrics in result["cases"].items():
        print(f"{name}: outside={metrics['outside_reserve_fraction']:.3%}; "
              f"rho>=1={metrics['linearly_unstable_fraction']:.3%}; "
              f"rho q95={metrics['max_radius_quantiles']['q95']:.6f}")
    print(f"Saved analytic design screen: {output}")


if __name__ == "__main__":
    main()