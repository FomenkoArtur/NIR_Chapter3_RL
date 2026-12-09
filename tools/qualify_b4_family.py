"""One-use baseline-only qualification for the preregistered B4 family."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import plant_reduced_b4 as B4
from h4_b4_experts import (
    b4_expert_factory,
    validate_expert_registry,
    validate_expert_registry_sources,
)
from h4_b4_rollouts import (
    HORIZON,
    SCENARIOS,
    B4RolloutEnvironment,
    expand_profile_scenarios,
    sample_b4_profiles,
)

ROOT = Path(__file__).resolve().parents[1]
AMENDMENT_4_PATH = ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_4.md"
AMENDMENT_4_SHA256 = "e18f48ffd42921012a88eae1588389171082c17f818f94ea338eb2ebd41e87da"
AMENDMENT_5_PATH = ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_5.md"
AMENDMENT_5_SHA256 = "29e8106783e336a9297b087a3f251b99d2a84539922f505c77d2fbadbec2cbfc"
FAMILY_PROFILE_SEED = 81_000_000
FAMILY_PROFILE_COUNT = 60
FAMILY_SENSOR_SEED_START = 81_200_000
CROSS_PROFILE_SEED_START = 81_100_000
CROSS_SENSOR_SEED_START = 81_300_000
CROSS_PROFILE_COUNT = 40
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 81_400_001
FAMILY_RATIO_LOWER_LIMIT = 1.5


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite one-use B4 qualification report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return path


def _load_registry(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"frozen baseline expert registry is missing: {path}")
    registry = json.loads(path.read_text(encoding="utf-8"))
    validate_expert_registry(registry)
    validate_expert_registry_sources(registry)
    if registry.get("robust_family_pid", {}).get("gains") is None:
        raise ValueError("registry does not contain frozen CMA-ES family PID gains")
    if sha256_file(AMENDMENT_4_PATH) != AMENDMENT_4_SHA256:
        raise RuntimeError("B4 Amendment 4 SHA-256 does not match the pre-run protocol hash")
    if sha256_file(AMENDMENT_5_PATH) != AMENDMENT_5_SHA256:
        raise RuntimeError("B4 Amendment 5 SHA-256 does not match the pre-run protocol hash")
    return registry


def _run_controller(params, scenarios, sensor_seeds, registry, kind,
                    robust_gains=None, target_class=None):
    env = B4RolloutEnvironment(params, scenarios, sensor_seeds, horizon=HORIZON,
                               split="qualification", candidate_frozen=False)
    controller = b4_expert_factory(kind, params, registry, robust_gains)
    controller.reset(env.batch_size)
    target_mask = None
    if target_class is not None:
        target_mask = params["class_id"] == int(target_class)
        if not np.all(target_mask.sum(axis=1) == 2):
            raise RuntimeError("cross-tuning profile must contain exactly two target-class channels")
    for tick in range(HORIZON - 1):
        requested = controller.act(env.error, env.previous_applied, tick)
        if target_mask is not None:
            requested = np.where(target_mask, requested, env.previous_applied)
        env.step(requested)
    return env, target_mask


def _profile_metrics(env, base_profile_indices, target_mask=None):
    if len(base_profile_indices) != env.batch_size:
        raise ValueError("base profile index length does not match the rollout batch")
    error = np.abs(env.error_history)
    if target_mask is not None:
        error = error * target_mask[:, None, :]
    episode_iae = error.sum(axis=(1, 2))
    profile_count = int(np.max(base_profile_indices)) + 1 if len(base_profile_indices) else 0
    profile_iae = np.zeros(profile_count, dtype=float)
    profile_scenario_counts = np.zeros(profile_count, dtype=np.int64)
    profile_diverged = np.zeros(profile_count, dtype=bool)
    profile_fa_numerator = np.zeros(profile_count, dtype=np.int64)
    profile_fa_denominator = np.zeros(profile_count, dtype=np.int64)
    profile_iae_by_class = np.zeros((profile_count, 4), dtype=float)
    episode_rows = env.episode_rows(masked_channels=target_mask)
    for episode, profile_index in enumerate(base_profile_indices):
        profile_iae[profile_index] += episode_iae[episode]
        profile_scenario_counts[profile_index] += 1
        profile_diverged[profile_index] |= env.diverged[episode]
        class_ids = env.params["class_id"][episode]
        for class_id in range(4):
            class_mask = class_ids == class_id
            if target_mask is not None:
                class_mask &= target_mask[episode]
            profile_iae_by_class[profile_index, class_id] += float(
                (np.abs(env.error_history[episode]) * class_mask[None, :]).sum())
        row = episode_rows[episode]
        profile_fa_numerator[profile_index] += row["FA_numerator"]
        profile_fa_denominator[profile_index] += row["FA_denominator"]
    if np.any(profile_scenario_counts == 0):
        raise RuntimeError("empty profile cluster in qualification batch")
    profile_iae /= profile_scenario_counts
    profile_iae_by_class /= profile_scenario_counts[:, None]
    profile_fa = np.divide(profile_fa_numerator, profile_fa_denominator,
                           out=np.full(profile_count, np.nan, dtype=float),
                           where=profile_fa_denominator > 0)
    return {
        "profile_ids": list(dict.fromkeys(env.profile_ids)),
        "profile_IAE": profile_iae,
        "profile_diverged": profile_diverged,
        "profile_FA": profile_fa,
        "profile_IAE_by_class": profile_iae_by_class,
        "episode_rows": episode_rows,
    }


def _ratio_bootstrap(numerator, denominator, seed, replicates=BOOTSTRAP_REPLICATES):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if numerator.shape != denominator.shape or numerator.ndim != 1 or numerator.size < 2:
        return {"status": "UNDEFINED", "reason": "paired_profile_vectors_missing_or_too_small"}
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all():
        return {"status": "UNDEFINED", "reason": "non_finite_profile_metric"}
    mean_denominator = float(denominator.mean())
    if mean_denominator <= 1e-12:
        return {"status": "UNDEFINED", "reason": "nonpositive_expert_mean_IAE"}
    point = float(numerator.mean() / mean_denominator)
    rng = np.random.default_rng(int(seed))
    lower = np.empty(int(replicates), dtype=float)
    n_profiles = len(numerator)
    for start in range(0, int(replicates), 256):
        count = min(256, int(replicates) - start)
        indices = rng.integers(0, n_profiles, size=(count, n_profiles))
        boot_num = numerator[indices].mean(axis=1)
        boot_den = denominator[indices].mean(axis=1)
        lower[start:start + count] = np.divide(
            boot_num, boot_den, out=np.full(count, np.inf), where=boot_den > 1e-12)
    return {
        "status": "ESTIMATED",
        "mean_ratio": point,
        "lower_one_sided_95": float(np.quantile(lower, 0.05, method="linear")),
        "bootstrap_replicates": int(replicates),
        "profiles": int(n_profiles),
        "bootstrap_seed": int(seed),
        "formula": "ratio of paired profile-cluster mean IAE values; not mean of profile ratios",
    }


def _compact_profile_metrics(metrics):
    return {
        "profiles": int(len(metrics["profile_IAE"])),
        "mean_IAE": float(metrics["profile_IAE"].mean()),
        "median_IAE": float(np.median(metrics["profile_IAE"])),
        "diverged_profiles": int(metrics["profile_diverged"].sum()),
        "mean_FA": float(np.nanmean(metrics["profile_FA"])) if np.isfinite(metrics["profile_FA"]).any() else None,
        "profile_IAE_mean_by_class": metrics["profile_IAE_by_class"].mean(axis=0).tolist(),
        "profile_IAE": metrics["profile_IAE"].tolist(),
        "profile_IAE_by_class": metrics["profile_IAE_by_class"].tolist(),
        "profile_FA": [None if not np.isfinite(value) else float(value) for value in metrics["profile_FA"]],
        "episode_rows": metrics["episode_rows"],
    }


def _family_qualification(registry, profile_count=FAMILY_PROFILE_COUNT):
    profiles = sample_b4_profiles(FAMILY_PROFILE_SEED, profile_count, level=0)
    params, scenarios, sensor_seeds, base_indices = expand_profile_scenarios(
        profiles, SCENARIOS, FAMILY_SENSOR_SEED_START)
    robust_gains = registry["robust_family_pid"]["gains"]
    controller_kinds = ("fixed_nominal_pid", "retuned_expert", "robust_family_pid", "rls_pid")
    metrics = {}
    for kind in controller_kinds:
        env, mask = _run_controller(params, scenarios, sensor_seeds, registry, kind, robust_gains)
        metrics[kind] = _profile_metrics(env, base_indices, mask)
    fixed = metrics["fixed_nominal_pid"]["profile_IAE"]
    expert = metrics["retuned_expert"]["profile_IAE"]
    ratio = _ratio_bootstrap(fixed, expert, BOOTSTRAP_SEED)
    no_b_fixed = metrics["fixed_nominal_pid"]["profile_IAE_by_class"][:, [0, 2, 3]].sum(axis=1)
    no_b_expert = metrics["retuned_expert"]["profile_IAE_by_class"][:, [0, 2, 3]].sum(axis=1)
    no_b_ratio = _ratio_bootstrap(no_b_fixed, no_b_expert, BOOTSTRAP_SEED + 1)
    return profiles, params, scenarios, sensor_seeds, base_indices, metrics, ratio, no_b_ratio


def _cross_tuning_matrix(registry):
    matrix = {}
    robust_gains = registry["robust_family_pid"]["gains"]
    for target_class in range(4):
        profile_seed = CROSS_PROFILE_SEED_START + target_class * CROSS_PROFILE_COUNT
        sensor_seed = CROSS_SENSOR_SEED_START + target_class * CROSS_PROFILE_COUNT * len(SCENARIOS)
        profiles = sample_b4_profiles(profile_seed, CROSS_PROFILE_COUNT, level=0)
        params, scenarios, sensor_seeds, base_indices = expand_profile_scenarios(
            profiles, SCENARIOS, sensor_seed)
        target_mask = params["class_id"] == target_class
        expert_env, _ = _run_controller(params, scenarios, sensor_seeds, registry,
                                        "retuned_expert", robust_gains, target_class)
        expert_metrics = _profile_metrics(expert_env, base_indices, target_mask)
        row = {}
        for source_class in range(4):
            kind = f"class_specialist:{B4.CLASS_NAMES[source_class]}"
            crossed_env, _ = _run_controller(params, scenarios, sensor_seeds, registry,
                                             kind, robust_gains, target_class)
            crossed_metrics = _profile_metrics(crossed_env, base_indices, target_mask)
            stats = _ratio_bootstrap(crossed_metrics["profile_IAE"],
                                     expert_metrics["profile_IAE"],
                                     BOOTSTRAP_SEED + 10 + target_class * 4 + source_class)
            diagonal = source_class == target_class
            if diagonal:
                cell_status = "DIAGONAL_REFERENCE_ONLY"
            elif stats.get("status") != "ESTIMATED":
                cell_status = "UNDEFINED"
            else:
                cell_status = ("PASS" if stats["lower_one_sided_95"] >= FAMILY_RATIO_LOWER_LIMIT
                               and crossed_metrics["profile_diverged"].sum() == 0 else "FAIL")
            row[B4.CLASS_NAMES[source_class]] = {
                **stats,
                "source_class": B4.CLASS_NAMES[source_class],
                "target_class": B4.CLASS_NAMES[target_class],
                "diagonal_reference_only": diagonal,
                "cross_tuning_status": cell_status,
                "cross_tuning_pass": (None if diagonal or cell_status == "UNDEFINED"
                                      else cell_status == "PASS"),
                "diverged_profiles": int(crossed_metrics["profile_diverged"].sum()),
                "target_expert_diverged_profiles": int(expert_metrics["profile_diverged"].sum()),
                "cross_profile_ids": crossed_metrics["profile_ids"],
                "cross_profile_IAE": crossed_metrics["profile_IAE"].tolist(),
                "matched_expert_profile_IAE": expert_metrics["profile_IAE"].tolist(),
            }
        matrix[B4.CLASS_NAMES[target_class]] = row
    return matrix


def qualify_family(registry_path, output_path):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite B4 qualification result: {output_path}")
    if sha256_file(AMENDMENT_4_PATH) != AMENDMENT_4_SHA256:
        raise RuntimeError("B4 Amendment 4 SHA-256 does not match the pre-run protocol hash")
    if sha256_file(AMENDMENT_5_PATH) != AMENDMENT_5_SHA256:
        raise RuntimeError("B4 Amendment 5 SHA-256 does not match the pre-run protocol hash")
    registry_path = Path(registry_path)
    registry = _load_registry(registry_path)
    profiles, params, scenarios, sensor_seeds, base_indices, metrics, family_ratio, no_b_ratio = (
        _family_qualification(registry))
    cross = _cross_tuning_matrix(registry)
    cross_cells = [cell for target, row in cross.items() for source, cell in row.items()
                   if not cell["diagonal_reference_only"]]
    cross_failures = [cell for cell in cross_cells if cell.get("cross_tuning_status") == "FAIL"]
    b_class_id = 1
    b_cross_failures = [cell for target, row in cross.items() for source, cell in row.items()
                        if not cell["diagonal_reference_only"]
                        and (target == B4.CLASS_NAMES[b_class_id] or source == B4.CLASS_NAMES[b_class_id])
                        and cell.get("cross_tuning_status") == "FAIL"]
    cross_undefined = [cell for cell in cross_cells if cell.get("cross_tuning_status") == "UNDEFINED"]
    expert_divergences = int(metrics["retuned_expert"]["profile_diverged"].sum())
    cross_expert_divergences = sum(
        next(iter(row.values()))["target_expert_diverged_profiles"] for row in cross.values())
    family_pass = (family_ratio.get("status") == "ESTIMATED"
                   and family_ratio["lower_one_sided_95"] >= FAMILY_RATIO_LOWER_LIMIT
                   and expert_divergences == 0 and cross_expert_divergences == 0
                   and not cross_failures and not cross_undefined)
    b_disposition = ("EXCLUDED_BY_REGISTERED_BASELINE_RULE" if b_cross_failures else "INCLUDED_PENDING_FAMILY_GATE")
    b_cross_undefined = any(
        cell.get("cross_tuning_status") == "UNDEFINED"
        for target, row in cross.items() for source, cell in row.items()
        if not cell["diagonal_reference_only"]
        and (target == B4.CLASS_NAMES[b_class_id] or source == B4.CLASS_NAMES[b_class_id]))
    if b_cross_undefined and not b_cross_failures:
        b_disposition = "UNDEFINED"
    if b_cross_failures:
        family_pass = False
    defined_failure = (
        (family_ratio.get("status") == "ESTIMATED"
         and family_ratio["lower_one_sided_95"] < FAMILY_RATIO_LOWER_LIMIT)
        or expert_divergences > 0 or cross_expert_divergences > 0 or bool(cross_failures)
    )
    if defined_failure:
        family_status = "FAIL"
    elif family_ratio.get("status") != "ESTIMATED" or cross_undefined:
        family_status = "UNDEFINED"
    else:
        family_status = "PASS"
    report = {
        "schema": "h4-b4-family-baseline-qualification-v1",
        "status": family_status,
        "scope": "baseline-only; no CNN/student, control/final, Level-2 transfer, or N=300 accessed",
        "protocol_sha256": AMENDMENT_4_SHA256,
        "expert_registry_sha256": registry["registry_sha256"],
        "expert_registry_file_sha256": sha256_file(registry_path),
        "seed_allocation": {
            "family_profile_seed_start": FAMILY_PROFILE_SEED,
            "family_profile_count": len(profiles["K"]),
            "family_sensor_seed_start": FAMILY_SENSOR_SEED_START,
            "cross_profile_seed_start": CROSS_PROFILE_SEED_START,
            "cross_profiles_per_target_class": CROSS_PROFILE_COUNT,
            "cross_sensor_seed_start": CROSS_SENSOR_SEED_START,
            "scenario_order": list(SCENARIOS),
            "profile_cluster_unit": "base 8-channel profile; scenarios are paired repeats",
        },
        "baseline_metrics": {
            key: _compact_profile_metrics(value) for key, value in metrics.items()
        },
        "fixed_over_expert_ratio_of_means": family_ratio,
        "fixed_over_expert_without_B_channels_diagnostic": no_b_ratio,
        "matched_expert_diverged_profiles": expert_divergences,
        "cross_matched_expert_diverged_profiles": cross_expert_divergences,
        "class_cross_tuning": cross,
        "cross_tuning_failed_cells": [
            {"target_class": target, "source_class": source}
            for target, row in cross.items() for source, cell in row.items()
            if not cell["diagonal_reference_only"] and cell.get("cross_tuning_status") == "FAIL"
        ],
        "cross_tuning_undefined_cells": [
            {"target_class": target, "source_class": source}
            for target, row in cross.items() for source, cell in row.items()
            if not cell["diagonal_reference_only"] and cell.get("cross_tuning_status") == "UNDEFINED"
        ],
        "cross_tuning_undefined_cells": [
            {"target_class": target, "source_class": source}
            for target, row in cross.items() for source, cell in row.items()
            if not cell["diagonal_reference_only"] and cell.get("cross_tuning_status") == "UNDEFINED"
        ],
        "B_class_disposition": b_disposition,
        "qualification_rule": {
            "family_fixed_over_expert_lcb95_min": FAMILY_RATIO_LOWER_LIMIT,
            "zero_retuned_expert_divergence": True,
            "all_12_off_diagonal_cross_tuning_lcb95_min": FAMILY_RATIO_LOWER_LIMIT,
            "cluster_bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "guardrails": {
            "learner_training": False,
            "sanity": False,
            "control_final_accessed": False,
            "level_2_transfer": False,
            "n300": False,
            "production_weights_modified": False,
        },
    }
    _atomic_json(output_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_expert_registry.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diagnostics" / "h4_b4_family_qualification_B4_20261209_run1.json")
    args = parser.parse_args(argv)
    result = qualify_family(args.registry, args.output)
    print(f"B4 baseline family qualification: {result['status']}")
    print(f"fixed/expert LCB95={result['fixed_over_expert_ratio_of_means'].get('lower_one_sided_95')}")
    print(f"expert diverged profiles={result['matched_expert_diverged_profiles']}")
    print(f"cross-tuning failed cells={len(result['cross_tuning_failed_cells'])}/12")
    print(f"B disposition={result['B_class_disposition']}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())