"""Describe B4 Path-2 baselines on their already-used design profiles only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_reduced_b4 as B4
from h4_b4_experts import IncrementalB4PID, frozen_nominal_params, incremental_pid_gains
from h4_b4_rollouts import HORIZON, SCENARIOS, B4RolloutEnvironment, expand_profile_scenarios, _profile_hash
from h4_b4_structural_design import sample_structural_profiles

from h4_b4_structural_fallback import ROBUST_DESIGN_PROFILE_COUNT, ROBUST_SENSOR_SEED_START

DEFAULT_TUNING = ROOT / "diagnostics" / "h4_b4_structural_robust_pid_tuning_20261209.json"
DEFAULT_OUTPUT = ROOT / "diagnostics" / "h4_b4_path2_design_sensitivity_20261209.json"
PROFILE_SEED_START = 88_600_000
PROFILE_SEEDS_PER_CLASS = ROBUST_DESIGN_PROFILE_COUNT // len(B4.CLASS_NAMES)
SCENARIO_ORDER = list(SCENARIOS)
SCALES = (1.5, 3.0, 6.0, 10.0)
CONTROLLERS = ("fixed_pid", "unified_robust_pid", "retuned_expert")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def robust_design_profiles():
    """Reconstruct the exact 24 mixed profiles used to tune the common PID."""
    pieces = []
    for class_id in range(len(B4.CLASS_NAMES)):
        pieces.append(sample_structural_profiles(
            PROFILE_SEED_START + class_id * 100, PROFILE_SEEDS_PER_CLASS, iteration=3))
    return {key: np.concatenate([piece[key] for piece in pieces], axis=0)
            for key in pieces[0]}


def scale_profile_params(params, axis, factor):
    """Return a copied design profile with one dimensionless sensitivity applied."""
    if axis not in ("K", "theta", "time_scale"):
        raise ValueError("axis must be K, theta, or time_scale")
    if not np.isfinite(factor) or factor <= 0.0:
        raise ValueError("factor must be finite and positive")
    scaled = {key: np.asarray(value).copy() for key, value in params.items()}
    classes = scaled["class_id"]
    if axis == "K":
        scaled["K"] *= factor
    elif axis == "theta":
        scaled["theta"] *= factor
    else:
        for class_id in (0, 1):
            mask = classes == class_id
            scaled["T"][mask] *= factor
        mask = classes == 2
        scaled["T1"][mask] *= factor
        scaled["T2"][mask] *= factor
        mask = classes == 3
        scaled["wn"][mask] /= factor

    delay_max = float(np.max(scaled["theta"]))
    if delay_max > B4.MAX_DELAY + 1e-12:
        raise ValueError(f"scaled theta max {delay_max:g} exceeds model history limit {B4.MAX_DELAY:g}")
    B4.validate_params(scaled)
    return scaled


def _run_controller(params, sensor_seed_start, gains, name):
    expanded, scenarios, sensor_seeds, base_indices = expand_profile_scenarios(
        params, SCENARIOS, sensor_seed_start)
    env = B4RolloutEnvironment(expanded, scenarios, sensor_seeds, horizon=HORIZON,
                               split="design", candidate_frozen=False)
    controller_gains = gains(expanded) if callable(gains) else gains
    controller = IncrementalB4PID(controller_gains, name=name)
    controller.reset(env.batch_size)
    for tick in range(HORIZON - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))

    absolute_error = np.abs(env.error_history)
    profile_count = int(np.max(base_indices)) + 1
    profile_total = np.zeros(profile_count, dtype=float)
    profile_class = np.zeros((profile_count, len(B4.CLASS_NAMES)), dtype=float)
    profile_scenario_counts = np.zeros(profile_count, dtype=np.int64)
    diverged = np.zeros(profile_count, dtype=bool)
    episode_class_iae = np.stack([
        np.where((expanded["class_id"] == class_id)[:, None, :], absolute_error, 0.0).sum(axis=(1, 2))
        for class_id in range(len(B4.CLASS_NAMES))
    ], axis=1)
    episode_total_iae = absolute_error.sum(axis=(1, 2))
    for episode, profile_index in enumerate(base_indices):
        profile_total[profile_index] += episode_total_iae[episode]
        profile_class[profile_index] += episode_class_iae[episode]
        profile_scenario_counts[profile_index] += 1
        diverged[profile_index] |= bool(env.diverged[episode])
    if np.any(profile_scenario_counts != len(SCENARIOS)):
        raise RuntimeError("design profile/scenario pairing is inconsistent")
    profile_total /= profile_scenario_counts
    profile_class /= profile_scenario_counts[:, None]
    return {"total_IAE": profile_total, "class_IAE": profile_class,
            "diverged": diverged}


def _ratio_distribution(controller_values, expert_values, diverged):
    controller_values = np.asarray(controller_values, dtype=float)
    expert_values = np.asarray(expert_values, dtype=float)
    if (controller_values.shape != expert_values.shape or controller_values.ndim != 1
            or not np.isfinite(controller_values).all() or not np.isfinite(expert_values).all()
            or expert_values.mean() <= 1e-12):
        return {"status": "UNDEFINED"}
    profile_ratios = np.divide(controller_values, expert_values,
                               out=np.full_like(controller_values, np.nan), where=expert_values > 1e-12)
    finite = np.isfinite(profile_ratios)
    if not finite.all():
        return {"status": "UNDEFINED", "reason": "nonpositive_expert_profile_IAE"}
    return {
        "status": "DESCRIPTIVE_ONLY",
        "ratio_of_means": float(controller_values.mean() / expert_values.mean()),
        "mean_profile_ratio": float(profile_ratios.mean()),
        "median_profile_ratio": float(np.median(profile_ratios)),
        "q05_profile_ratio": float(np.quantile(profile_ratios, 0.05)),
        "q25_profile_ratio": float(np.quantile(profile_ratios, 0.25)),
        "q75_profile_ratio": float(np.quantile(profile_ratios, 0.75)),
        "q95_profile_ratio": float(np.quantile(profile_ratios, 0.95)),
        "fraction_profile_ratio_gt_1_5": float(np.mean(profile_ratios > 1.5)),
        "profile_ratio_values": profile_ratios.tolist(),
        "controller_mean_IAE": float(controller_values.mean()),
        "expert_mean_IAE": float(expert_values.mean()),
        "controller_divergent_profiles": int(np.asarray(diverged, dtype=bool).sum()),
        "n_profiles": int(len(controller_values)),
        "uncertainty": "No inferential interval: robust gains were selected on these same profiles.",
    }


def _evaluate_set(params, tuning, sensor_seed_start):
    fixed_params = frozen_nominal_params()
    fixed = dict(zip(("kp", "ki", "kd"), incremental_pid_gains(fixed_params)))
    robust = tuning["gains"]
    expert = lambda batch: dict(zip(("kp", "ki", "kd"), incremental_pid_gains(batch)))
    gains_by_controller = {"fixed_pid": fixed, "unified_robust_pid": robust,
                           "retuned_expert": expert}
    results = {name: _run_controller(params, sensor_seed_start, gains, f"b5_design_{name}")
               for name, gains in gains_by_controller.items()}
    summary = {"all_channels": {}, "by_class": {}}
    expert_result = results["retuned_expert"]
    for name in CONTROLLERS[:-1]:
        summary["all_channels"][name] = _ratio_distribution(
            results[name]["total_IAE"], expert_result["total_IAE"], results[name]["diverged"])
        summary["by_class"][name] = {}
        for class_id, class_name in enumerate(B4.CLASS_NAMES):
            summary["by_class"][name][class_name] = _ratio_distribution(
                results[name]["class_IAE"][:, class_id], expert_result["class_IAE"][:, class_id],
                results[name]["diverged"])
    summary["divergence_counts"] = {
        name: int(result["diverged"].sum()) for name, result in results.items()}
    summary["per_profile_IAE"] = {
        name: {"total": result["total_IAE"].tolist(),
               "by_class": {class_name: result["class_IAE"][:, class_id].tolist()
                            for class_id, class_name in enumerate(B4.CLASS_NAMES)}}
        for name, result in results.items()}
    return summary


def run_sensitivity(tuning_path=DEFAULT_TUNING):
    tuning_path = Path(tuning_path)
    tuning_bytes = tuning_path.read_bytes()
    tuning = json.loads(tuning_bytes)
    if tuning.get("status") != "DEVELOPMENT_ONLY" or tuning.get("class_family_iteration") != 3:
        raise ValueError("unexpected robust-PID tuning artifact")
    expected_gains = {"kp", "ki", "kd"}
    if set(tuning.get("gains", {})) != expected_gains:
        raise ValueError("robust PID must contain one common kp/ki/kd triplet")

    params = robust_design_profiles()
    actual_fingerprints = [_profile_hash(params, index) for index in range(ROBUST_DESIGN_PROFILE_COUNT)]
    if actual_fingerprints != tuning["design"]["profile_ids"]:
        raise RuntimeError("reconstructed profiles differ from the robust-PID tuning fingerprints")
    if int(tuning["design"]["sensor_seed_start"]) != ROBUST_SENSOR_SEED_START:
        raise RuntimeError("design sensor seed start differs from the tuning artifact")

    baseline = _evaluate_set(params, tuning, ROBUST_SENSOR_SEED_START)
    sensitivity = {}
    for axis in ("K", "theta", "time_scale"):
        sensitivity[axis] = {}
        for factor in SCALES:
            key = f"x{factor:g}"
            try:
                scaled = scale_profile_params(params, axis, factor)
            except ValueError as exc:
                sensitivity[axis][key] = {
                    "status": "NOT_REPRESENTABLE_BY_CURRENT_MODEL",
                    "reason": str(exc),
                    "profile_count": ROBUST_DESIGN_PROFILE_COUNT,
                    "simulations_run": False,
                }
                continue
            sensitivity[axis][key] = _evaluate_set(scaled, tuning, ROBUST_SENSOR_SEED_START)
            sensitivity[axis][key]["status"] = "DESIGN_ONLY_SENSITIVITY"
            sensitivity[axis][key]["factor"] = factor

    return {
        "schema": "h4-b4-path2-design-sensitivity-v1",
        "status": "DESIGN_ONLY_DESCRIPTIVE_IN_SAMPLE",
        "qualification_reused": False,
        "new_seed_blocks_created": False,
        "seed_provenance": {
            "profile_blocks": [f"{PROFILE_SEED_START + i * 100}..{PROFILE_SEED_START + i * 100 + PROFILE_SEEDS_PER_CLASS - 1}"
                               for i in range(len(B4.CLASS_NAMES))],
            "sensor_seed_start": ROBUST_SENSOR_SEED_START,
            "profile_count": ROBUST_DESIGN_PROFILE_COUNT,
            "scenarios": SCENARIO_ORDER,
            "note": "These profiles and sensor seeds were used to select the robust PID; all sensitivity estimates are in-sample and optimistic, not independent evidence.",
        },
        "tuning_artifact": tuning_path.as_posix(),
        "tuning_artifact_sha256": hashlib.sha256(tuning_bytes).hexdigest(),
        "robust_pid_is_common_scalar_triplet": True,
        "robust_pid_gains": {key: float(value) for key, value in tuning["gains"].items()},
        "fixed_pid_gains_by_channel": {
            key: np.asarray(value).reshape(-1).tolist()
            for key, value in zip(("kp", "ki", "kd"), incremental_pid_gains(frozen_nominal_params()))
        },
        "baseline_design_distribution": baseline,
        "sensitivity": sensitivity,
        "interpretation": [
            "The qualification artifact retains aggregate means and bounds but not its per-profile family IAE vectors; the distribution here is recomputed only on the already-used 24-profile tuning design set.",
            "Ratios use profile-level mean IAE over paired S1-S5 scenarios, with two channels per class. These are descriptive statistics only; no new family qualification or inferential claim is made.",
            "K and theta scale all channels; time_scale multiplies T for A/B, T1/T2 for C, and divides wn for D, preserving the intended characteristic-time scaling convention.",
            f"The current delay-history buffer supports theta up to {B4.MAX_DELAY:g} ticks. A requested delay multiplier exceeding this bound is not simulated or clipped.",
        ],
        "access": {"learner": False, "control": False, "final": False,
                   "level_1_or_2": False, "n300": False},
        "source_hashes": {
            path: sha256_file(ROOT / path) for path in (
                "h4_b4_structural_fallback.py", "h4_b4_structural_design.py",
                "h4_b4_rollouts.py", "h4_b4_experts.py", "plant_reduced_b4.py")
        },
    }


def render_markdown(result):
    gains = result["robust_pid_gains"]
    lines = [
        "# B4 Path-2 design-only sensitivity audit",
        "",
        "**Status:** descriptive in-sample analysis only. No new qualification, learner, or holdout data were used.",
        "",
        f"Robust-PID tuning artifact SHA-256: `{result['tuning_artifact_sha256']}`",
        f"Unified robust PID gains (one scalar triplet for all 8 channels): `kp={gains['kp']:.6g}`, `ki={gains['ki']:.6g}`, `kd={gains['kd']:.6g}`.",
        "",
        "The 24 profiles and sensor seeds are the same design data used to choose this PID. The values below are selection-biased and cannot qualify a family.",
        "",
        "## Baseline distribution on robust-PID design profiles",
        "",
        "Ratios are profile-level mean IAE over paired S1–S5 scenarios, summarized as ratio-of-means plus descriptive quantiles of per-profile ratios; no confidence interval is claimed.",
        "",
        "| Controller | Scope | Ratio of means | Median profile ratio | Q05–Q95 | Share >1.5 | Diverged profiles |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for controller in ("fixed_pid", "unified_robust_pid"):
        rows = [("all channels", result["baseline_design_distribution"]["all_channels"][controller])]
        rows.extend((name, result["baseline_design_distribution"]["by_class"][controller][name])
                    for name in B4.CLASS_NAMES)
        for scope, item in rows:
            lines.append(f"| {controller} | {scope} | {item['ratio_of_means']:.3f} | {item['median_profile_ratio']:.3f} | {item['q05_profile_ratio']:.3f}–{item['q95_profile_ratio']:.3f} | {item['fraction_profile_ratio_gt_1_5']:.1%} | {item['controller_divergent_profiles']} |")
    lines.extend(["", "## Multiplicative sensitivity around the same design profiles", "",
                  "Each cell reports `fixed PID / retuned expert` and `unified robust PID / retuned expert` ratio-of-means. The retuned expert is recomputed from each modified profile. These are not new family samples and must not be used to select a qualification range.",
                  "", "| Axis | Scale | Fixed/expert | Robust/expert | Status |", "|---|---:|---:|---:|---|"])
    for axis, points in result["sensitivity"].items():
        for key, item in points.items():
            if item.get("status") == "NOT_REPRESENTABLE_BY_CURRENT_MODEL":
                lines.append(f"| {axis} | {key[1:]} | — | — | NOT REPRESENTABLE: {item['reason']} |")
            else:
                fixed = item["all_channels"]["fixed_pid"]["ratio_of_means"]
                robust = item["all_channels"]["unified_robust_pid"]["ratio_of_means"]
                lines.append(f"| {axis} | {key[1:]} | {fixed:.3f} | {robust:.3f} | DESIGN ONLY |")
    lines.extend(["", "## Limits", "",
                  "- The selected common PID is one scalar `(kp,ki,kd)` shared by all channels, not channel-specific gains.",
                  "- The robust gains were optimized on these same 24 profiles, so their distribution is optimistically biased. The one-use qualification's aggregate result remains the independent historical result: robust/expert ratio-of-means `0.8161`, one-sided lower bound `0.7763`, qualification `FAIL`.",
                  "- Delay multipliers that exceed the model's finite `MAX_DELAY` history are marked unrepresentable; they are not clipped and no rollout is run for those points.",
                  "- All 4×/6×/10× sensitivity results are diagnostic transformations, not physical product envelopes and not authorization for a new qualification.",
                  "- No CNN, Level 1/2, control/final, N=300, or production checkpoint was accessed.", ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    parser.add_argument("--json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path,
                        default=ROOT / "docs" / "H4_B4_PATH2_DESIGN_SENSITIVITY.md")
    args = parser.parse_args(argv)
    if args.json.exists() or args.markdown.exists():
        raise FileExistsError("refusing to overwrite an existing B4 design sensitivity result")
    result = run_sensitivity(args.tuning)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    args.markdown.write_text(render_markdown(result), encoding="utf-8", newline="\n")
    print("B4 design-only sensitivity complete; no qualification or holdout used")
    print(f"report: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
