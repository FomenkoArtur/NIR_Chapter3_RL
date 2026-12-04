"""Build a report-only, seed-separated EWMA protocol for dynamic weighted K."""

import argparse
import hashlib
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, N_CONS, N_PARAMS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF
from plant_batch import S_MIN
from tools.spc_shadow import (CONFIDENCE_LEVEL, LAMBDA_GRID, PROVISIONAL_DESIGN_LIMIT,
                              SIGMA_FLOOR, TARGET_FALSE_EPISODE_RATE, calibrate_limit,
                              episode_alarm_recovery, ewma_statistic, select_lambda)
from tools.validate_k import episode_k_statistics, wilson_interval

DEFAULT_SEED_BASE = 1000000
SEED_BLOCK = 100000
SEED_OFFSETS = {"calibration": 0, "design_S1": 20000, "design_S2": 30000,
                "design_S3": 40000, "evaluation_S4": 50000, "evaluation_S1": 60000,
                "evaluation_S2": 70000, "evaluation_S3": 80000}
DEFAULT_OUTPUT = os.path.join(ROOT, "diagnostics", "spc_shadow.json")


def _sha256(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _noise(seeds, noise_scale):
    return np.stack([np.random.default_rng(int(seed)).standard_normal((T_TOTAL, N_PARAMS))
                     for seed in seeds]) * float(noise_scale)


def _run(product, noise, scenario=None, regulator=None):
    batch = noise.shape[0]
    disturbance = (np.zeros((batch, T_TOTAL, N_PARAMS)) if scenario is None else
                   np.repeat(Sc.scenario(scenario), batch, axis=0))
    env = CL.simulate_batch(product, disturbance, noise, regulator,
                            P=O.product_params(product, batch))
    true_n = 0.5 * (1.0 + np.tanh(env.Y_TRUE / (2.0 * S_MIN)))
    return {"measured_k": weighted_k(env.N), "true_k": weighted_k(true_n),
            "commands": env.U, "y_true": env.Y_TRUE}


def _first_disturbance_tick(name):
    disturbance = Sc.scenario(name)
    indices = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    return int(indices[0]) if indices.size else T_START


def _seed_range(seed_base, product_index, offset, episodes):
    if not 1 <= int(episodes) < SEED_BLOCK // 10:
        raise ValueError(f"episode count must be between 1 and {SEED_BLOCK // 10 - 1}")
    start = int(seed_base) + product_index * SEED_BLOCK + offset
    return np.arange(start, start + int(episodes), dtype=np.int64)


def _controller_set(names, product, weights):
    controllers = {"none": None}
    requested = set(names)
    unknown = requested - {"none", "pid", "mpc", "cnn"}
    if unknown:
        raise ValueError(f"unknown controller names: {sorted(unknown)}")
    if {"pid", "mpc"} & requested:
        baselines = CL.regulators(product)
        if "pid" in requested:
            controllers["pid"] = baselines["pid"]
        if "mpc" in requested:
            controllers["mpc"] = baselines["mpc"]
    if "cnn" in requested:
        if not weights:
            raise ValueError("controller 'cnn' requires --weights")
        from rl_control import load_controller

        controllers["cnn"] = load_controller(weights).regulator()
    return controllers


def _episode_alarm_summary(stat, limit, onset=0):
    alarms = np.abs(stat) > limit
    events = alarms.any(axis=1)
    ci = wilson_interval(int(events.sum()), len(events))
    return {"episodes": int(len(events)), "signal_episodes": int(events.sum()),
            "signal_fraction": float(events.mean()), "wilson_95_one_sided": {
                "lower": ci[0], "upper": ci[1]},
            "alarm_tick": [int(onset + row[onset:].argmax()) if row[onset:].any() else None
                           for row in alarms],
            "ticks_with_signal_fraction": float(alarms.mean())}


def _measurements_report(values):
    stats = episode_k_statistics(values)
    return stats


def build_report(keys=("shaft",), episodes=1000, design_episodes=96, noise_scale=1.0,
                 seed_base=DEFAULT_SEED_BASE, controllers=("none", "pid", "mpc"), weights=None,
                 calibration_target=0.03):
    """Calibrate/design/evaluate shadow EWMA while preserving the official raw-K gate."""
    keys, controllers = tuple(keys), tuple(controllers)
    if not keys or any(key not in PRODUCT_OF for key in keys):
        raise ValueError("keys must be selected from gui.nomenclature.PRODUCT_OF")
    if (episodes < 2 or design_episodes < 1 or not np.isfinite(noise_scale) or noise_scale < 0.0
            or not np.isfinite(calibration_target) or not 0.0 < calibration_target < TARGET_FALSE_EPISODE_RATE):
        raise ValueError("episodes >= 2, design_episodes >= 1 and finite noise_scale >= 0 are required")
    if wilson_interval(0, episodes)[1] > calibration_target:
        raise ValueError("too few calibration episodes for the requested calibration Wilson upper bound")
    if weights and "cnn" not in controllers:
        raise ValueError("--weights is only meaningful when 'cnn' is included in --controllers")

    archive = {}
    product_reports = []
    seed_manifest = {}
    for product_index, key in enumerate(keys):
        product = PRODUCT_OF[key]
        control_map = _controller_set(controllers, product, weights)

        cal_seeds = _seed_range(seed_base, product_index, SEED_OFFSETS["calibration"], episodes)
        cal_noise = _noise(cal_seeds, noise_scale)
        calibration = _run(product, cal_noise)
        baseline_mean = calibration["measured_k"].mean(axis=0)
        baseline_sigma = calibration["measured_k"].std(axis=0, ddof=1)
        baseline_sigma = np.maximum(baseline_sigma, SIGMA_FLOOR)
        archive[f"{key}_calibration_seeds"] = cal_seeds
        archive[f"{key}_calibration_k_raw"] = calibration["measured_k"]
        archive[f"{key}_calibration_k_true"] = calibration["true_k"]
        archive[f"{key}_baseline_mu_k"] = baseline_mean
        archive[f"{key}_baseline_sigma_k"] = baseline_sigma
        seed_manifest[f"{key}_calibration"] = {
            "seed_start": int(cal_seeds[0]), "seed_end_exclusive": int(cal_seeds[-1] + 1),
            "episodes": int(episodes), "noise_sha256": _sha256(cal_noise)}

        design_rows, design_seeds_report = [], {}
        design_archive_seeds = []
        design_onsets = []
        for scenario_index, scenario in enumerate(("S1", "S2", "S3")):
            scenario_seeds = _seed_range(seed_base, product_index,
                                         SEED_OFFSETS[f"design_{scenario}"], design_episodes)
            design_noise = _noise(scenario_seeds, noise_scale)
            design_run = _run(product, design_noise, scenario)
            design_rows.append(design_run["measured_k"])
            design_onsets.append(_first_disturbance_tick(scenario))
            design_archive_seeds.append(scenario_seeds)
            design_seeds_report[scenario] = {
                "seed_start": int(scenario_seeds[0]),
                "seed_end_exclusive": int(scenario_seeds[-1] + 1),
                "episodes": int(design_episodes), "noise_sha256": _sha256(design_noise)}
            archive[f"{key}_design_{scenario}_k_raw"] = design_run["measured_k"]
        design_seed_matrix = np.stack(design_archive_seeds)
        design_values = np.stack(design_rows)
        archive[f"{key}_design_seeds"] = design_seed_matrix
        selected_lambda, lambda_scores = select_lambda(
            design_values, baseline_mean, baseline_sigma, design_onsets)

        calibration_ewma = ewma_statistic(calibration["measured_k"], baseline_mean,
                                          baseline_sigma, selected_lambda)
        limit, calibration_limit_report = calibrate_limit(
            np.max(np.abs(calibration_ewma), axis=1), max_episode_rate=calibration_target)
        calibration_alarm = np.abs(calibration_ewma) > limit
        archive[f"{key}_calibration_ewma"] = calibration_ewma
        archive[f"{key}_calibration_alarm"] = calibration_alarm
        seed_manifest[f"{key}_design"] = design_seeds_report

        evaluation_runs = {}
        s4_seeds = _seed_range(seed_base, product_index, SEED_OFFSETS["evaluation_S4"], episodes)
        s4_noise = _noise(s4_seeds, noise_scale)
        s4_alarm_reports = {}
        for mode, regulator in control_map.items():
            run = _run(product, s4_noise, regulator=regulator)
            stat = ewma_statistic(run["measured_k"], baseline_mean, baseline_sigma, selected_lambda)
            alarm_summary = _episode_alarm_summary(stat, limit)
            raw_stats = _measurements_report(run["measured_k"])
            true_stats = _measurements_report(run["true_k"])
            true_stats.pop("passes_5_percent_gate", None)
            alarm_summary.update({"raw_official_gate_reported_unchanged": raw_stats,
                                  "true_k_diagnostic": true_stats,
                                  "ewma_is_official_gate": False})
            s4_alarm_reports[mode] = alarm_summary
            evaluation_runs[(mode, "S4")] = run
            archive[f"{key}_eval_{mode}_S4_k_raw"] = run["measured_k"]
            archive[f"{key}_eval_{mode}_S4_k_true"] = run["true_k"]
            archive[f"{key}_eval_{mode}_S4_ewma"] = stat
            archive[f"{key}_eval_{mode}_S4_alarm"] = np.abs(stat) > limit

        none_events = np.abs(ewma_statistic(evaluation_runs[("none", "S4")]["measured_k"],
                                            baseline_mean, baseline_sigma, selected_lambda)) > limit
        for mode in control_map:
            if mode == "none":
                continue
            mode_events = np.abs(ewma_statistic(evaluation_runs[(mode, "S4")]["measured_k"],
                                                baseline_mean, baseline_sigma, selected_lambda)) > limit
            none_episode = none_events.any(axis=1)
            mode_episode = mode_events.any(axis=1)
            s4_alarm_reports[mode]["paired_comparison_to_none"] = {
                "shared_evaluation_seeds": True,
                "added_alarm_fraction_when_none_did_not_alarm": float((mode_episode & ~none_episode).mean()),
                "alarm_suppressed_fraction_when_none_alarm": float((~mode_episode & none_episode).mean()),
                "net_episode_alarm_fraction_difference": float(mode_episode.mean() - none_episode.mean()),
                "report_only_not_a_gate": True,
            }

        scenario_reports = {}
        for scenario_index, scenario in enumerate(("S1", "S2", "S3")):
            scenario_seeds = _seed_range(seed_base, product_index,
                                         SEED_OFFSETS[f"evaluation_{scenario}"], episodes)
            scenario_noise = _noise(scenario_seeds, noise_scale)
            onset = _first_disturbance_tick(scenario)
            by_mode = {}
            for mode, regulator in control_map.items():
                run = _run(product, scenario_noise, scenario, regulator)
                stat = ewma_statistic(run["measured_k"], baseline_mean,
                                      baseline_sigma, selected_lambda)
                recovery = episode_alarm_recovery(stat, limit, onset, N_CONS)
                recovery.update({
                    "raw_measured_K_official_gate_reported_unchanged": _measurements_report(run["measured_k"]),
                    "true_K_diagnostic": _measurements_report(run["true_k"]),
                    "mean_absolute_true_channel_error_last_20_ticks": float(
                        np.abs(run["y_true"][:, -20:, :]).mean()),
                    "mean_absolute_command": float(np.abs(run["commands"]).mean()),
                    "ewma_is_official_gate": False,
                })
                by_mode[mode] = recovery
                evaluation_runs[(mode, scenario)] = run
                archive[f"{key}_eval_{mode}_{scenario}_k_raw"] = run["measured_k"]
                archive[f"{key}_eval_{mode}_{scenario}_k_true"] = run["true_k"]
                archive[f"{key}_eval_{mode}_{scenario}_ewma"] = stat
                archive[f"{key}_eval_{mode}_{scenario}_alarm"] = np.abs(stat) > limit
            scenario_reports[scenario] = {
                "onset_tick": onset,
                "evaluation_seed_start": int(scenario_seeds[0]),
                "evaluation_noise_sha256": _sha256(scenario_noise),
                "controllers": by_mode,
            }

        archive[f"{key}_evaluation_S4_seeds"] = s4_seeds
        for scenario in ("S1", "S2", "S3"):
            archive[f"{key}_evaluation_{scenario}_seeds"] = _seed_range(
                seed_base, product_index, SEED_OFFSETS[f"evaluation_{scenario}"], episodes)
        seed_manifest[f"{key}_evaluation_S4"] = {
            "seed_start": int(s4_seeds[0]), "seed_end_exclusive": int(s4_seeds[-1] + 1),
            "episodes": int(episodes), "noise_sha256": _sha256(s4_noise)}

        product_reports.append({
            "product_key": key, "product": product,
            "baseline_mean_k_by_tick": baseline_mean.tolist(),
            "baseline_sigma_k_by_tick": baseline_sigma.tolist(),
            "sigma_floor": SIGMA_FLOOR,
            "selected_lambda": selected_lambda,
            "lambda_grid_design_scores": lambda_scores,
            "lambda_selection_method": (
                "minimum mean detection delay across design-only S1-S3 episodes at fixed provisional |EWMA|>3; "
                "the provisional limit is only for lambda selection and is not the final control limit"),
            "calibrated_limit_L": limit,
            "calibration_limit": calibration_limit_report,
            "s4_evaluation": s4_alarm_reports,
            "s1_s3_evaluation": scenario_reports,
        })

    if weights and os.path.isfile(weights):
        with open(weights, "rb") as stream:
            weights_sha256 = hashlib.sha256(stream.read()).hexdigest()
    else:
        weights_sha256 = None
    return {
        "study": "dynamic-K EWMA shadow assessment; report-only",
        "date": "2026-12-04",
        "protocol_version": "spc-ewma-shadow-v1",
        "official_gate_changed": False,
        "official_gate": {
            "name": "raw measured weighted K episode-excursion gate",
            "band": [G - DELTA, G + DELTA],
            "max_episode_exit_fraction": TARGET_FALSE_EPISODE_RATE,
            "confidence": CONFIDENCE_LEVEL,
            "interval": "one-sided Wilson upper confidence bound",
            "event": "at least one raw measured K sample outside the unchanged band in an episode",
        },
        "candidate_ewma_protocol_for_supervisor_review": {
            "status": "PROPOSED_NOT_APPROVED_REPORT_ONLY",
            "sidedness": "two-sided",
            "statistic": "time-varying baseline standardized residual followed by EWMA and finite-run variance standardization",
            "lambda_candidates": list(LAMBDA_GRID),
            "lambda_selection": "design S1-S3 only; minimize average detection delay at a fixed provisional 3-sigma limit",
            "L_selection": (
                "S4 calibration only; empirical max-absolute-EWMA threshold whose one-sided Wilson UCB is <= "
                f"{calibration_target:.1%}, providing margin below the independent-evaluation objective"),
            "calibration_wilson_ucb_target": float(calibration_target),
            "target_false_s4_episode_rate": TARGET_FALSE_EPISODE_RATE,
            "recovery_dwell_ticks": N_CONS,
            "comparison": "paired controller-versus-none false-alarm differences are report-only",
            "ar_l0_orientation": {
                "horizon_ticks_after_start": int(T_TOTAL - T_START),
                "approximate_ar_l0_ticks_if_independent": float(
                    (T_TOTAL - T_START) / (-np.log(1.0 - TARGET_FALSE_EPISODE_RATE))),
                "warning": "orientation only; threshold is calibrated on whole correlated episode maxima, not independent ticks",
            },
            "evaluation_seed_policy": "disjoint fixed seed blocks; evaluation never selects lambda, mean, sigma or L",
            "raw_and_true_k": "both retained in JSON summaries and NPZ arrays; EWMA never substitutes for raw K",
            "independent_s1_s3_metrics": "raw-K report, true channel error and commands remain alongside EWMA detection/recovery",
        },
        "seed_ranges": seed_manifest,
        "noise_scale": float(noise_scale),
        "episodes_per_calibration_and_evaluation_set": int(episodes),
        "design_episodes_per_scenario": int(design_episodes),
        "controllers": list(control_map),
        "cnn_weights": {"path": os.path.abspath(weights) if weights else None,
                         "sha256": weights_sha256},
        "products": product_reports,
        "evaluation_data_archive": "separate compressed NPZ; raw/true K, EWMA, alarms and seeds retained",
        "overall_status": "REPORT_ONLY_NOT_ACCEPTANCE",
        "stage3_stage4_started": False,
    }, archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", default="shaft", help="product keys, comma-separated")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="S4 calibration and independent evaluation episodes")
    parser.add_argument("--design-episodes", type=int, default=96,
                        help="independent design episodes per S1/S2/S3 scenario")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE)
    parser.add_argument("--calibration-target", type=float, default=0.03,
                        help="calibration-set one-sided Wilson UCB target; must be below the 5% evaluation objective")
    parser.add_argument("--controllers", default="none,pid,mpc",
                        help="report modes: none,pid,mpc,cnn; CNN requires --weights")
    parser.add_argument("--weights", default=None, help="optional frozen CNN/RL checkpoint; never modified")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="JSON report path")
    args = parser.parse_args(argv)
    keys = [value.strip() for value in args.keys.split(",") if value.strip()]
    modes = [value.strip().lower() for value in args.controllers.split(",") if value.strip()]
    try:
        report, archive = build_report(keys, args.episodes, args.design_episodes, args.noise_scale,
                                       args.seed_base, modes, args.weights, args.calibration_target)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    base, _ = os.path.splitext(os.path.abspath(args.output))
    archive_path = base + ".npz"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(archive_path, **archive)
    with open(archive_path, "rb") as stream:
        report["evaluation_data_archive"] = {
            "path": os.path.relpath(archive_path, ROOT),
            "sha256": hashlib.sha256(stream.read()).hexdigest(),
            "arrays": len(archive),
        }
    report["environment"] = {"python": platform.python_version(), "numpy": np.__version__}
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print("SPC EWMA: REPORT-ONLY; официальный raw-K gate не изменён.")
    for product in report["products"]:
        print(f"{product['product_key']}: lambda={product['selected_lambda']:.3f}, "
              f"L={product['calibrated_limit_L']:.4f}, "
              f"calibration UCB95={product['calibration_limit']['wilson_ucb95']:.3%}")
        for mode, result in product["s4_evaluation"].items():
            print(f"  S4 {mode}: EWMA alarm={result['signal_fraction']:.3%} "
                  f"(UCB95={result['wilson_95_one_sided']['upper']:.3%}); "
                  f"raw-K exits={result['raw_official_gate_reported_unchanged']['episode_exit_fraction']:.3%}")
    print(f"Report: {os.path.abspath(args.output)}")
    print(f"Arrays: {os.path.abspath(archive_path)}")
    print("EWMA does not replace acceptance. Stage 3/4: NOT STARTED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
