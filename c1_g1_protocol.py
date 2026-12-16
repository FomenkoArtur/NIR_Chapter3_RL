"""Frozen train-only seed allocations and gates for C1 G1 sanity."""

from __future__ import annotations

import numpy as np

import c1_g0 as G0
from c1_rollouts import SCENARIOS

PROFILE_COUNT = 40
SELECTED_HARD_PROFILES = 8
PROFILE_SEED_START = 152_000_000
INITIAL_TUNING_NOISE_START = 161_000_000
SWITCH_TUNING_NOISE_START = 161_000_200
SCREEN_EVALUATION_NOISE_START = 161_000_400
RUN1_OVERFIT_DEMO_NOISE_START = 161_002_000
OVERFIT_DEMO_NOISE_START = 161_006_100
SUPERSEDED_OVERFIT_EVALUATION_START = 161_002_020
REVISION4_OVERFIT_EVALUATION_START = 171_000_000
REVISION6_OVERFIT_EVALUATION_START = 172_000_000
OVERFIT_EVALUATION_NOISE_START = 173_000_000
FAMILY_DEMO_NOISE_START = 161_001_200
SUPERSEDED_FAMILY_EVALUATION_START = 161_003_000
REVISION4_FAMILY_EVALUATION_START = 171_001_000
REVISION6_FAMILY_EVALUATION_START = 172_001_000
FAMILY_EVALUATION_NOISE_START = 173_001_000
DAGGER_ROLLOUT_NOISE_START = 161_004_000
SUPERSEDED_DAGGER_EVALUATION_START = 161_005_000
REVISION4_DAGGER_EVALUATION_START = 171_002_000
REVISION6_DAGGER_EVALUATION_START = 172_002_000
DAGGER_EVALUATION_NOISE_START = 173_002_000
SUPERSEDED_PARITY_NOISE_START = 161_006_000
REVISION3_PARITY_NOISE_START = 171_003_000
PARITY_NOISE_START = 171_004_000
PROFILE_TUNING_OPTIMIZER_START = 165_002_000
RUN1_SANITY_INITIALIZATION_SEED = 165_003_000
SANITY_INITIALIZATION_SEED = 165_003_001
SCREEN_RATIO_MINIMUM = 1.15
OVERFIT_CLOSURE_MINIMUM = 0.90
FAMILY_CLOSURE_MINIMUM = 0.70
DAGGER_RETENTION_MINIMUM = 0.90
NOISE_REPEATS = 4

SEED_BLOCKS = {
    "g0_qualification_profiles_consumed": [151_000_000, 151_000_199],
    "g0_tuning_noise_consumed": [167_000_000, 167_000_999],
    "g0_evaluation_noise_consumed": [168_000_000, 168_003_999],
    "g0_bootstrap_seed_consumed": [166_000_000, 166_000_999],
    "train_profile_screen": [PROFILE_SEED_START, PROFILE_SEED_START + PROFILE_COUNT - 1],
    "initial_pid_tuning_noise": [INITIAL_TUNING_NOISE_START,
                                 INITIAL_TUNING_NOISE_START + PROFILE_COUNT * 5 - 1],
    "switch_pid_tuning_noise": [SWITCH_TUNING_NOISE_START,
                                SWITCH_TUNING_NOISE_START + PROFILE_COUNT * 5 - 1],
    "train_profile_screen_eval": [SCREEN_EVALUATION_NOISE_START,
                                   SCREEN_EVALUATION_NOISE_START + PROFILE_COUNT * 20 - 1],
    "family_demonstration_noise": [FAMILY_DEMO_NOISE_START,
                                   FAMILY_DEMO_NOISE_START + SELECTED_HARD_PROFILES * 20 - 1],
    "run1_overfit_demonstration_noise_consumed": [RUN1_OVERFIT_DEMO_NOISE_START,
                                                  RUN1_OVERFIT_DEMO_NOISE_START + 19],
    "overfit_demonstration_noise": [OVERFIT_DEMO_NOISE_START,
                                    OVERFIT_DEMO_NOISE_START + 19],
    "superseded_overfit_eval_closed_without_metrics": [SUPERSEDED_OVERFIT_EVALUATION_START,
                                                        SUPERSEDED_OVERFIT_EVALUATION_START + 19],
    "revision4_overfit_eval_closed_without_metrics": [REVISION4_OVERFIT_EVALUATION_START,
                                                       REVISION4_OVERFIT_EVALUATION_START + 19],
    "revision6_overfit_eval_closed_without_metrics": [REVISION6_OVERFIT_EVALUATION_START,
                                                       REVISION6_OVERFIT_EVALUATION_START + 19],
    "overfit_evaluation_noise": [OVERFIT_EVALUATION_NOISE_START,
                                 OVERFIT_EVALUATION_NOISE_START + 19],
    "superseded_family_eval_closed_without_metrics": [SUPERSEDED_FAMILY_EVALUATION_START,
                                                       SUPERSEDED_FAMILY_EVALUATION_START
                                                       + SELECTED_HARD_PROFILES * 20 - 1],
    "revision4_family_eval_closed_without_metrics": [REVISION4_FAMILY_EVALUATION_START,
                                                      REVISION4_FAMILY_EVALUATION_START
                                                      + SELECTED_HARD_PROFILES * 20 - 1],
    "revision6_family_eval_closed_without_metrics": [REVISION6_FAMILY_EVALUATION_START,
                                                      REVISION6_FAMILY_EVALUATION_START
                                                      + SELECTED_HARD_PROFILES * 20 - 1],
    "family_evaluation_noise": [FAMILY_EVALUATION_NOISE_START,
                                FAMILY_EVALUATION_NOISE_START + SELECTED_HARD_PROFILES * 20 - 1],
    "dagger_rollout_noise": [DAGGER_ROLLOUT_NOISE_START,
                             DAGGER_ROLLOUT_NOISE_START + 3 * SELECTED_HARD_PROFILES * 20 - 1],
    "dagger_evaluation_noise": [DAGGER_EVALUATION_NOISE_START,
                                DAGGER_EVALUATION_NOISE_START + SELECTED_HARD_PROFILES * 20 - 1],
    "superseded_dagger_eval_closed_without_metrics": [SUPERSEDED_DAGGER_EVALUATION_START,
                                                      SUPERSEDED_DAGGER_EVALUATION_START
                                                      + SELECTED_HARD_PROFILES * 20 - 1],
    "revision4_dagger_eval_closed_without_metrics": [REVISION4_DAGGER_EVALUATION_START,
                                                     REVISION4_DAGGER_EVALUATION_START
                                                     + SELECTED_HARD_PROFILES * 20 - 1],
    "revision6_dagger_eval_closed_without_metrics": [REVISION6_DAGGER_EVALUATION_START,
                                                     REVISION6_DAGGER_EVALUATION_START
                                                     + SELECTED_HARD_PROFILES * 20 - 1],
    "superseded_interface_parity_noise": [SUPERSEDED_PARITY_NOISE_START,
                                          SUPERSEDED_PARITY_NOISE_START + 4],
    "revision3_interface_parity_noise": [REVISION3_PARITY_NOISE_START,
                                          REVISION3_PARITY_NOISE_START + 4],
    "interface_parity_noise": [PARITY_NOISE_START, PARITY_NOISE_START + 4],
    "profile_tuning_optimizer": [PROFILE_TUNING_OPTIMIZER_START,
                                 PROFILE_TUNING_OPTIMIZER_START + 2 * PROFILE_COUNT - 1],
    "run1_sanity_initialization_consumed": [RUN1_SANITY_INITIALIZATION_SEED,
                                            RUN1_SANITY_INITIALIZATION_SEED],
    "sanity_initialization": [SANITY_INITIALIZATION_SEED, SANITY_INITIALIZATION_SEED],
    "main_training_run_seeds": [165_003_002, 165_003_002],
    "validation_profiles_sealed": [153_000_000, 153_000_099],
    "independent_test_profiles_sealed": [154_000_000, 154_000_299],
    "validation_initial_tuning": [162_000_000, 162_000_499],
    "validation_switch_tuning": [162_000_500, 162_000_999],
    "validation_evaluation": [162_001_000, 162_002_999],
    "validation_optimizer": [165_004_000, 165_004_199],
    "validation_bootstrap": [170_000_000, 170_000_999],
    "independent_test_evaluation_sealed": [163_000_000, 163_029_999],
    "independent_test_tuning_sealed": [169_000_000, 169_001_499],
    "independent_test_optimizer_sealed": [165_005_000, 165_005_599],
}


def validate_seed_blocks():
    items = list(SEED_BLOCKS.items())
    for name, bounds in items:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid C1 G1 seed block: {name}")
    for index, (left_name, left) in enumerate(items):
        for right_name, right in items[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"C1 G1 seed blocks overlap: {left_name}, {right_name}")
    return True


def profile_seed(index):
    if int(index) != index or not 0 <= index < PROFILE_COUNT:
        raise ValueError("C1 G1 profile index outside screen block")
    return PROFILE_SEED_START + int(index)


def _noise_matrix(seed_start, profile_count, repeats=NOISE_REPEATS):
    if int(profile_count) != profile_count or profile_count < 1:
        raise ValueError("profile_count must be positive")
    if int(repeats) != repeats or repeats < 1:
        raise ValueError("repeats must be positive")
    rows = int(profile_count)
    return (seed_start + np.arange(rows * len(SCENARIOS) * int(repeats), dtype=np.int64)
            .reshape(rows, len(SCENARIOS), int(repeats)))


def screen_noise_matrix(profile_count=PROFILE_COUNT):
    return _noise_matrix(SCREEN_EVALUATION_NOISE_START, profile_count)


def overfit_evaluation_noise():
    return _noise_matrix(OVERFIT_EVALUATION_NOISE_START, 1)[0]


def family_evaluation_noise():
    return _noise_matrix(FAMILY_EVALUATION_NOISE_START, SELECTED_HARD_PROFILES)


def dagger_evaluation_noise():
    return _noise_matrix(DAGGER_EVALUATION_NOISE_START, SELECTED_HARD_PROFILES)


def parity_noise():
    return np.arange(PARITY_NOISE_START, PARITY_NOISE_START + len(SCENARIOS), dtype=np.int64)[None, :]


def validate_g0_pass(result):
    if result.get("status") != "PASS":
        raise RuntimeError("C1 G1 requires a completed G0 baseline PASS")
    comparison = result.get("g0_comparison", {})
    if (comparison.get("status") != "PASS"
            or comparison.get("profile_tuned_divergence_count") != 0
            or comparison.get("profile_cluster_bootstrap_one_sided_95_lcb", 0.0)
            < G0.MINIMUM_GAP_RATIO):
        raise RuntimeError("C1 G0 result does not satisfy the registered baseline-need gate")
    return True


def profile_needs_retuning(fixed_iae, matched_iae, matched_divergence):
    if (fixed_iae is None or matched_iae is None or matched_iae <= 0.0
            or matched_divergence):
        return False
    ratio = float(fixed_iae) / float(matched_iae)
    return bool(np.isfinite(ratio) and ratio >= SCREEN_RATIO_MINIMUM
                and float(fixed_iae) - float(matched_iae) > 0.0)


def baseline_gap_is_defined(fixed_rows, matched_rows):
    if len(fixed_rows) != len(matched_rows) or not fixed_rows:
        return False
    fixed = np.asarray([row["primary_iae"] for row in fixed_rows], dtype=object)
    matched = np.asarray([row["primary_iae"] for row in matched_rows], dtype=object)
    try:
        fixed, matched = np.asarray(fixed, dtype=float), np.asarray(matched, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(fixed).all() and np.isfinite(matched).all()
                and np.all(matched > 0.0) and float(fixed.mean() - matched.mean()) > 0.0
                and not any(row["divergence"] for row in matched_rows))
