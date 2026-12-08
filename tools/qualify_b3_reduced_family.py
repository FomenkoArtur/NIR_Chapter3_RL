"""Baseline-only qualification of a B3 reduced family derived from the full ODE."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from h4_experts import IncrementalReducedSIMCPIExpert, reduced_simc_incremental_gains
from h4_b3_experts import expert_registry_sha256
import plant_reduced as R

BASE_PRODUCT = "Вал Ø32, сталь 45"
SCENARIOS = ("S1", "S2", "S3")
HORIZON = 140
PROFILE_COUNT = 20
NOISE_REPLICATES = 4
BOOTSTRAP_RESAMPLES = 10_000
QUALIFICATION_RATIO = 1.5
U_MAX = 1.0
DU_MAX = 0.25
SENSOR_AR = 0.35
SENSOR_STD = 0.01
FAMILY_EXPANSION_FACTOR = 2.0
DESIGN_K_EXPANSION_FACTOR = 3.0
DESIGN_TAU_EXPANSION_FACTOR = 1.5
DESIGN_THETA_EXPANSION_FACTOR = 3.0
FROZEN_FAMILY_K_EXPANSION_FACTOR = 3.0
FROZEN_FAMILY_TAU_EXPANSION_FACTOR = 1.0
FROZEN_FAMILY_THETA_EXPANSION_FACTOR = 3.0
MAX_IDENTIFIED_DELAY = 12.0
DELAY_GRID_TICKS = 0.25


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _profile_sha256(params, index):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key][index])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _fit_source_rows(report):
    rows = []
    for product, entry in report["products"].items():
        for tick_text, regime in entry["regimes"].items():
            rows.append((product, int(tick_text), regime))
    rows.sort(key=lambda row: (row[0], row[1]))
    if not rows:
        raise ValueError("identification report has no product/regime fit rows")
    return rows


def _global_bounds(report, expansion_factor=FAMILY_EXPANSION_FACTOR, *,
                   k_expansion_factor=None, tau_expansion_factor=None,
                   theta_expansion_factor=None,
                   theta_zero_floor_ticks=DELAY_GRID_TICKS):
    factors = (k_expansion_factor, tau_expansion_factor, theta_expansion_factor)
    separated_ranges = any(value is not None for value in factors)
    legacy_factor = FAMILY_EXPANSION_FACTOR if expansion_factor is None else float(expansion_factor)
    k_factor = legacy_factor if k_expansion_factor is None else float(k_expansion_factor)
    tau_factor = legacy_factor if tau_expansion_factor is None else float(tau_expansion_factor)
    theta_factor = legacy_factor if theta_expansion_factor is None else float(theta_expansion_factor)
    if any(not np.isfinite(value) or value < 1.0
           for value in (k_factor, tau_factor, theta_factor)):
        raise ValueError("family expansion factors must be finite and >= 1")
    theta_zero_floor_ticks = float(theta_zero_floor_ticks)
    if not np.isfinite(theta_zero_floor_ticks) or theta_zero_floor_ticks < 0.0:
        raise ValueError("theta zero-boundary floor must be finite and non-negative")
    summary = report.get("channel_summary")
    if not isinstance(summary, list) or len(summary) != R.N_X:
        raise ValueError("identification report must contain eight channel summaries")
    bounds = {}
    for key, range_key in (("T1", "T1_observed_range"), ("T2", "T2_observed_range")):
        values = np.asarray([row[range_key] for row in summary], dtype=float)
        if values.shape != (R.N_X, 2) or not np.isfinite(values).all():
            raise ValueError(f"invalid expanded range for {key}")
        if np.any(values <= 0.0):
            raise ValueError(f"{key} expanded ranges must be positive")
        if np.any(values[:, 1] < values[:, 0]):
            raise ValueError(f"reversed expanded range for {key}")
        bounds[key] = np.column_stack((values[:, 0] / tau_factor,
                                       values[:, 1] * tau_factor))

    gain_samples = [np.asarray(row["K_abs_observed"], dtype=float) for row in summary]
    if any(values.ndim != 1 or values.size == 0 or not np.isfinite(values).all()
           or np.any(values <= 0.0) for values in gain_samples):
        raise ValueError("invalid observed absolute gain samples")
    gain_ranges = np.asarray([(values.min(), values.max()) for values in gain_samples])
    bounds["K"] = np.column_stack((gain_ranges[:, 0] / k_factor,
                                    gain_ranges[:, 1] * k_factor))

    delay_ranges = np.asarray([row["theta_observed_range"] for row in summary], dtype=float)
    if delay_ranges.shape != (R.N_X, 2) or not np.isfinite(delay_ranges).all():
        raise ValueError("invalid observed delay ranges")
    if np.any(delay_ranges < 0.0) or np.any(delay_ranges[:, 1] < delay_ranges[:, 0]):
        raise ValueError("observed delay ranges must be non-negative and ordered")
    if separated_ranges:
        theta_high = delay_ranges[:, 1] * theta_factor
        boundary_zero = delay_ranges[:, 1] == 0.0
        theta_high = np.where(boundary_zero, theta_zero_floor_ticks * theta_factor, theta_high)
        bounds["theta"] = np.column_stack((
            np.maximum(0.0, delay_ranges[:, 0] / theta_factor),
            np.minimum(MAX_IDENTIFIED_DELAY, theta_high),
        ))
    else:
        # Preserve the historical additive-grid expansion for old B3 result reproduction.
        delay_margin = DELAY_GRID_TICKS * legacy_factor
        bounds["theta"] = np.column_stack((
            np.maximum(0.0, delay_ranges[:, 0] - delay_margin),
            np.minimum(MAX_IDENTIFIED_DELAY, delay_ranges[:, 1] + delay_margin),
        ))
    return bounds


def _source_relative_bounds(report, product, tick, level, k_factor, tau_factor, theta_factor,
                            theta_zero_floor_ticks=DELAY_GRID_TICKS):
    base = R.product_params(product, B=1, level=level,
                            identification=report, regime_tick=tick)
    bounds = {}
    for key, factor in (("K", k_factor), ("T1", tau_factor), ("T2", tau_factor)):
        center = np.asarray(base[key], dtype=float)[0]
        bounds[key] = np.column_stack((center / factor, center * factor))

    center_theta = np.asarray(base["theta"], dtype=float)[0]
    zero_boundary = center_theta == 0.0
    theta_low = np.where(zero_boundary, 0.0, center_theta / theta_factor)
    theta_high = np.where(zero_boundary, theta_zero_floor_ticks * theta_factor,
                          np.minimum(MAX_IDENTIFIED_DELAY, center_theta * theta_factor))
    bounds["theta"] = np.column_stack((theta_low, theta_high))
    return bounds


def sample_identified_profiles(report, count=PROFILE_COUNT, seed=64_700_000, level=0,
                               expansion_factor=FAMILY_EXPANSION_FACTOR, *,
                               k_expansion_factor=None, tau_expansion_factor=None,
                               theta_expansion_factor=None,
                               range_mode="legacy_pooled",
                               theta_zero_floor_ticks=DELAY_GRID_TICKS):
    """Draw independent profiles within fit-derived, predeclared expanded bounds."""
    if int(count) != count or count < 1:
        raise ValueError("count must be a positive integer")
    if level not in (0, 1):
        raise ValueError("reduced family level must be 0 or 1")
    if range_mode not in ("legacy_pooled", "source_relative"):
        raise ValueError("range_mode must be legacy_pooled or source_relative")
    theta_zero_floor_ticks = float(theta_zero_floor_ticks)
    if not np.isfinite(theta_zero_floor_ticks) or theta_zero_floor_ticks < 0.0:
        raise ValueError("theta zero-boundary floor must be finite and non-negative")
    rng = np.random.default_rng(seed)
    source_rows = _fit_source_rows(report)
    if range_mode == "legacy_pooled":
        bounds = _global_bounds(
            report, expansion_factor, k_expansion_factor=k_expansion_factor,
            tau_expansion_factor=tau_expansion_factor,
            theta_expansion_factor=theta_expansion_factor,
            theta_zero_floor_ticks=theta_zero_floor_ticks)
    else:
        legacy_factor = FAMILY_EXPANSION_FACTOR if expansion_factor is None else float(expansion_factor)
        k_factor = legacy_factor if k_expansion_factor is None else float(k_expansion_factor)
        tau_factor = legacy_factor if tau_expansion_factor is None else float(tau_expansion_factor)
        theta_factor = legacy_factor if theta_expansion_factor is None else float(theta_expansion_factor)
        if any(not np.isfinite(value) or value < 1.0
               for value in (k_factor, tau_factor, theta_factor)):
            raise ValueError("family expansion factors must be finite and >= 1")
        if not np.isfinite(theta_zero_floor_ticks) or theta_zero_floor_ticks < 0.0:
            raise ValueError("theta zero-boundary floor must be finite and non-negative")
        bounds = {key: np.column_stack((np.full(R.N_X, np.inf), np.full(R.N_X, -np.inf)))
                  for key in ("K", "T1", "T2", "theta")}
    output = {key: [] for key in ("K", "T1", "T2", "theta", "control_polarity", "coupling",
                                    "sensor_std", "sensor_ar", "sensor_bias", "sensor_quantization")}
    provenance = []
    for index in range(int(count)):
        product, tick, regime = source_rows[index % len(source_rows)]
        base = R.product_params(product, B=1, level=level, identification=report, regime_tick=tick)
        profile_bounds = (bounds if range_mode == "legacy_pooled" else
                          _source_relative_bounds(report, product, tick, level,
                                                  k_factor, tau_factor, theta_factor,
                                                  theta_zero_floor_ticks))
        sampled = {}
        for key in ("K", "T1", "T2"):
            low, high = profile_bounds[key][:, 0], profile_bounds[key][:, 1]
            sampled[key] = np.exp(rng.uniform(np.log(low), np.log(high)))[None, :]
        low, high = profile_bounds["theta"][:, 0], profile_bounds["theta"][:, 1]
        sampled["theta"] = rng.uniform(low, high)[None, :]
        sampled["control_polarity"] = np.asarray(regime["control_polarity"], dtype=float)[None, :]
        sampled["coupling"] = (np.asarray(regime["coupling_projected"], dtype=float)[None, :, :]
                                if level == 1 else np.eye(R.N_X, dtype=float)[None, :, :])
        sampled["sensor_std"] = np.full((1, R.N_X), SENSOR_STD)
        sampled["sensor_ar"] = np.full((1, R.N_X), SENSOR_AR)
        sampled["sensor_bias"] = np.zeros((1, R.N_X))
        sampled["sensor_quantization"] = np.zeros((1, R.N_X))
        R.validate_params(sampled)
        for key in output:
            output[key].append(sampled[key][0])
        provenance.append({"profile_index": index, "source_product": product,
                           "source_operating_tick": tick,
                           "parameter_bounds": {key: value.tolist()
                                                for key, value in profile_bounds.items()}})
        if range_mode == "source_relative":
            for key, value in profile_bounds.items():
                bounds[key][:, 0] = np.minimum(bounds[key][:, 0], value[:, 0])
                bounds[key][:, 1] = np.maximum(bounds[key][:, 1], value[:, 1])
    batched = {key: np.stack(values) for key, values in output.items()}
    R.validate_params(batched)
    return batched, provenance, bounds


def simc_incremental_gains(params):
    """Rule-based SIMC PI gains for a two-lag process, with no optimizer."""
    return reduced_simc_incremental_gains(params)


def _fixed_gains(report, level=0):
    base = R.product_params(BASE_PRODUCT, B=1, level=level, identification=report, regime_tick=70)
    kp, ki = simc_incremental_gains(base)
    return {"kp": kp, "ki": ki}


def _noise(rng, batch, horizon):
    white = rng.standard_normal((batch, horizon, R.N_X))
    colored = np.empty_like(white)
    colored[:, 0] = white[:, 0]
    scale = np.sqrt(1.0 - SENSOR_AR ** 2)
    for tick in range(1, horizon):
        colored[:, tick] = SENSOR_AR * colored[:, tick - 1] + scale * white[:, tick]
    return SENSOR_STD * colored


def _simulate(params, gains, scenario, sensor_seed, horizon=HORIZON):
    batch = params["K"].shape[0]
    rng = np.random.default_rng(sensor_seed)
    noise = _noise(rng, batch, horizon)
    disturbance = np.stack([R.scenario_profile(scenario, horizon, t0=40) for _ in range(batch)])
    state = R.initial_state(params)
    applied = np.zeros((batch, R.N_X), dtype=float)
    level = int(np.any(np.abs(params["coupling"] - np.eye(R.N_X)[None, :, :]) > 1e-12))
    expert = IncrementalReducedSIMCPIExpert(params, level, fixed_gains=gains)
    expert.reset(batch)
    true_history = np.zeros((batch, horizon, R.N_X), dtype=float)
    applied_history = np.zeros_like(true_history)
    diverged = np.zeros(batch, dtype=bool)
    for tick in range(horizon):
        reference = R.schedule(float(tick), params)
        truth = R.outputs(state, applied, disturbance[:, tick], float(tick), params) - reference
        measured = truth + noise[:, tick]
        requested = expert.act(measured, tick, previous_command=applied)
        bounded = R.apply_actuator(requested, applied, u_max=U_MAX, du_max=DU_MAX)
        true_history[:, tick] = truth
        applied_history[:, tick] = bounded
        diverged |= (~np.isfinite(truth).all(axis=1)
                     | (np.max(np.abs(truth), axis=1) > 1e6)
                     | (~np.isfinite(bounded).all(axis=1)))
        if tick + 1 < horizon:
            state = R.advance(state, bounded, disturbance[:, tick], float(tick), params)
            applied = bounded
    start = 40
    iae = np.abs(true_history[:, start:]).sum(axis=(1, 2))
    return iae, diverged, true_history, applied_history


def _clustered_interval(rows, seed, resamples=BOOTSTRAP_RESAMPLES):
    groups = {name: [row for row in rows if row["scenario"] == name] for name in SCENARIOS}
    if any(not values for values in groups.values()):
        return None
    rng = np.random.default_rng(seed)
    ratios = np.empty(resamples, dtype=float)
    gaps = np.empty(resamples, dtype=float)
    for index in range(resamples):
        selected = [group[i] for group in groups.values()
                    for i in rng.integers(0, len(group), size=len(group))]
        fixed = np.mean([row["IAE_fixed"] for row in selected])
        expert = np.mean([row["IAE_expert"] for row in selected])
        ratios[index] = fixed / expert if expert > 1e-12 else np.nan
        gaps[index] = fixed - expert
    finite = ratios[np.isfinite(ratios)]
    return {
        "ratio_ci95": [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))],
        "ratio_lower_95_one_sided": float(np.quantile(finite, 0.05)),
        "gap_ci95": [float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))],
        "bootstrap_resamples": int(resamples),
        "bootstrap_unit": "profile clusters stratified by scenario; paired sensor-noise seeds averaged within profile",
    }


def _passes_family_qualification(interval, expert_divergent_profiles):
    return bool(interval["ratio_lower_95_one_sided"] >= QUALIFICATION_RATIO
                and expert_divergent_profiles == 0)


def qualify(report, profiles_per_scenario=PROFILE_COUNT, noise_replicates=NOISE_REPLICATES,
            seed=64_700_000, level=0, bootstrap_resamples=BOOTSTRAP_RESAMPLES,
            expansion_factor=FAMILY_EXPANSION_FACTOR, *,
            k_expansion_factor=None, tau_expansion_factor=None,
            theta_expansion_factor=None, range_mode="legacy_pooled",
            theta_zero_floor_ticks=DELAY_GRID_TICKS):
    if profiles_per_scenario < 8 or noise_replicates < 2 or bootstrap_resamples < 1000:
        raise ValueError("qualification requires >=8 profiles/scenario, >=2 noise replicates, >=1000 bootstrap draws")
    expansion_factor = FAMILY_EXPANSION_FACTOR if expansion_factor is None else float(expansion_factor)
    fixed_gains = _fixed_gains(report, level)
    rows = []
    divergent_expert_profiles = set()
    divergent_fixed_profiles = set()
    for scenario_index, scenario in enumerate(SCENARIOS):
        params, provenance, _ = sample_identified_profiles(
            report, profiles_per_scenario, seed + 10_000 + scenario_index, level, expansion_factor,
            k_expansion_factor=k_expansion_factor,
            tau_expansion_factor=tau_expansion_factor,
            theta_expansion_factor=theta_expansion_factor,
            range_mode=range_mode,
            theta_zero_floor_ticks=theta_zero_floor_ticks)
        expert_kp, expert_ki = simc_incremental_gains(params)
        expert_gains = {"kp": expert_kp, "ki": expert_ki}
        fixed_batch_gains = {key: np.broadcast_to(value, (profiles_per_scenario, R.N_X)).copy()
                             for key, value in fixed_gains.items()}
        grouped = {"fixed": [[] for _ in range(profiles_per_scenario)],
                   "expert": [[] for _ in range(profiles_per_scenario)]}
        for replicate in range(noise_replicates):
            sensor_seed = seed + 20_000 + scenario_index * 100 + replicate
            for name, gains in (("fixed", fixed_batch_gains), ("expert", expert_gains)):
                iae, diverged, _, _ = _simulate(params, gains, scenario, sensor_seed)
                for index in range(profiles_per_scenario):
                    grouped[name][index].append(float(iae[index]))
                    if diverged[index]:
                        (divergent_fixed_profiles if name == "fixed" else divergent_expert_profiles).add(
                            provenance[index]["profile_index"] + scenario_index * profiles_per_scenario)
        for index, info in enumerate(provenance):
            rows.append({
                "profile_id": f"{scenario}-{info['profile_index']:03d}",
                "profile_sha256": _profile_sha256(params, index),
                "scenario": scenario,
                "source_product": info["source_product"],
                "source_operating_tick": info["source_operating_tick"],
                "K": params["K"][index].tolist(),
                "T1": params["T1"][index].tolist(),
                "T2": params["T2"][index].tolist(),
                "theta": params["theta"][index].tolist(),
                "IAE_fixed": float(np.mean(grouped["fixed"][index])),
                "IAE_expert": float(np.mean(grouped["expert"][index])),
                "fixed_diverged": index + scenario_index * profiles_per_scenario in divergent_fixed_profiles,
                "expert_diverged": index + scenario_index * profiles_per_scenario in divergent_expert_profiles,
                "noise_replicates": int(noise_replicates),
            })
    interval = _clustered_interval(rows, seed + 90_001, bootstrap_resamples)
    fixed_mean = float(np.mean([row["IAE_fixed"] for row in rows]))
    expert_mean = float(np.mean([row["IAE_expert"] for row in rows]))
    qualified = _passes_family_qualification(interval, len(divergent_expert_profiles))
    return {
        "schema": "b3-reduced-family-qualification-v1",
        "level": int(level),
        "expert_registry_sha256": expert_registry_sha256(report),
        "status": "PASS" if qualified else "FAIL",
        "defined": True,
        "network_loaded": False,
        "cnn_outcomes_evaluated": False,
        "qualification_rule": {
            "ratio_fixed_over_expert_lower_one_sided_95_min": QUALIFICATION_RATIO,
            "expert_divergent_profiles_max": 0,
            "absolute_gap_interval_is_descriptive_only": True,
        },
        "family_definition": (
            ("per-channel log-uniform K/T1/T2 within pooled fit-derived expanded ranges; "
             "theta is sampled uniformly within the pooled fit-derived expanded range"
             if range_mode == "legacy_pooled" else
             "per-profile K/T1/T2 bounds are multiplicative around that profile's identified source product/regime; "
             f"theta is multiplicative around its source fit, except a zero-boundary fit uses the "
             f"{theta_zero_floor_ticks:g}-tick synthetic grid floor; source product/regime is cycled across profiles")),
        "family_range_mode": range_mode,
        "family_expansion_factor": (None if expansion_factor is None else float(expansion_factor)),
        "family_expansion_factors": {
            "K": float(expansion_factor if k_expansion_factor is None else k_expansion_factor),
            "T1_T2": float(expansion_factor if tau_expansion_factor is None else tau_expansion_factor),
            "theta": float(expansion_factor if theta_expansion_factor is None else theta_expansion_factor),
            "theta_expansion_semantics": (
                "multiplicative around each identified source fit; zero-boundary source uses grid floor"
                if range_mode == "source_relative" else
                "multiplicative observed extrema when separated factors are supplied; legacy additive grid padding otherwise"),
            "theta_zero_boundary_floor_ticks": (
                float(theta_zero_floor_ticks) if range_mode == "source_relative" else None),
        },
        "family_level": int(level),
        "profiles_per_scenario": int(profiles_per_scenario),
        "scenario_count": len(SCENARIOS),
        "noise_replicates": int(noise_replicates),
        "seed": int(seed),
        "fixed_reference": {"product": BASE_PRODUCT, "operating_tick": 70,
                            "gains": {key: value[0].tolist() for key, value in fixed_gains.items()}},
        "fixed_PI_mean_IAE": fixed_mean,
        "expert_mean_IAE": expert_mean,
        "ratio_fixed_over_expert": fixed_mean / expert_mean if expert_mean > 1e-12 else None,
        "uncertainty": interval,
        "fixed_divergent_profiles": len(divergent_fixed_profiles),
        "expert_divergent_profiles": len(divergent_expert_profiles),
        "per_profile": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identification", default="diagnostics/h4_b3_reduced_model_identification_20261207_run4.json")
    parser.add_argument("--output", default="diagnostics/h4_b3_reduced_family_qualification_20261207.json")
    parser.add_argument("--profiles-per-scenario", type=int, default=PROFILE_COUNT)
    parser.add_argument("--noise-replicates", type=int, default=NOISE_REPLICATES)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=64_700_000)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--expansion-factor", type=float, default=FAMILY_EXPANSION_FACTOR)
    parser.add_argument("--k-expansion-factor", type=float)
    parser.add_argument("--tau-expansion-factor", type=float)
    parser.add_argument("--theta-expansion-factor", type=float)
    parser.add_argument("--theta-zero-floor-ticks", type=float, default=DELAY_GRID_TICKS)
    parser.add_argument("--range-mode", choices=("legacy_pooled", "source_relative"), default="legacy_pooled")
    args = parser.parse_args(argv)
    identification_path = Path(args.identification)
    report = json.loads(identification_path.read_text(encoding="utf-8"))
    result = qualify(report, args.profiles_per_scenario, args.noise_replicates,
                     args.seed, args.level, args.bootstrap_resamples, args.expansion_factor,
                     k_expansion_factor=args.k_expansion_factor,
                     tau_expansion_factor=args.tau_expansion_factor,
                     theta_expansion_factor=args.theta_expansion_factor,
                     theta_zero_floor_ticks=args.theta_zero_floor_ticks,
                     range_mode=args.range_mode)
    result["identification_sha256"] = _sha256(identification_path)
    result["qualifier_sha256"] = _sha256(Path(__file__))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite an existing report: {output}")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"B3 reduced family qualification: {result['status']}")
    print(f"fixed PI IAE={result['fixed_PI_mean_IAE']:.6g}; expert IAE={result['expert_mean_IAE']:.6g}; "
          f"ratio={result['ratio_fixed_over_expert']:.4f}; "
          f"lower95={result['uncertainty']['ratio_lower_95_one_sided']:.4f}")
    print(f"fixed/expert divergence={result['fixed_divergent_profiles']}/{result['expert_divergent_profiles']}")
    print(f"report: {output}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())