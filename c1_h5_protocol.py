"""Frozen seed/budget protocol for the single C1 H5 DAgger-rescue run."""

from __future__ import annotations

import numpy as np

import c1_g1_protocol as G1
from c1_rollouts import SCENARIOS

RUN_ID = 3
RUN_SEED = 165_003_002
DAGGER_UPDATE_SEED_START = 178_000_000
DAGGER_RECOVERY_SEED = 178_000_004
DAGGER_ROUNDS = 3
UPDATES_PER_ROUND = 1_000
BATCH_SIZE = 128
ROLLOUT_NOISE_START = 175_000_000
EVALUATION_NOISE_START = 176_000_000
BOOTSTRAP_SEED = 177_000_000
BOOTSTRAP_REPLICATES = 10_000
OVERFIT_CLOSURE_MINIMUM = G1.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = G1.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = 0.02
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = 0.0

PROFILE_COUNT = G1.SELECTED_HARD_PROFILES
SCENARIO_COUNT = len(SCENARIOS)
REPEATS = G1.NOISE_REPEATS
DAGGER_ROLLOUT_SEEDS = (ROLLOUT_NOISE_START,
                        ROLLOUT_NOISE_START + DAGGER_ROUNDS * PROFILE_COUNT * SCENARIO_COUNT * REPEATS - 1)
EVALUATION_SEEDS = (EVALUATION_NOISE_START,
                    EVALUATION_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * REPEATS - 1)
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED, BOOTSTRAP_SEED + BOOTSTRAP_REPLICATES - 1)
DAGGER_UPDATE_SEEDS = (DAGGER_UPDATE_SEED_START,
                       DAGGER_UPDATE_SEED_START + DAGGER_ROUNDS - 1)
RUN_ID_SEED = (RUN_SEED, RUN_SEED)

SEED_BLOCKS = {
    "g1_g0_profiles_history": [151_000_000, 151_000_199],
    "g1_train_profiles": [152_000_000, 152_000_039],
    "g1_validation_profiles_sealed": [153_000_000, 153_000_099],
    "g1_independent_test_profiles_sealed": [154_000_000, 154_000_299],
    "g1_screen_and_teacher_tuning_noise_history": [161_000_000, 161_001_999],
    "g1_overfit_and_family_noise_history": [161_002_000, 161_003_159],
    "g1_dagger_noise_history": [161_004_000, 161_005_159],
    "g1_parity_noise_history": [161_006_000, 161_006_004],
    "g1_run1_run2_training_seeds_history": [165_003_000, 165_003_001],
    "g1_run3_reserved_identifier": list(RUN_ID_SEED),
    "g1_validation_noise_sealed": [162_000_000, 162_002_999],
    "g1_independent_test_noise_sealed": [163_000_000, 163_029_999],
    "h5_dagger_rollout_noise": list(DAGGER_ROLLOUT_SEEDS),
    "h5_paired_evaluation_noise": list(EVALUATION_SEEDS),
    "h5_bootstrap": list(BOOTSTRAP_SEEDS),
    "h5_dagger_update_seeds": list(DAGGER_UPDATE_SEEDS),
    "h6_run4_recovery_seed_consumed": [178_000_003, 178_000_003],
    "h5_run5_recovery_seed": [DAGGER_RECOVERY_SEED, DAGGER_RECOVERY_SEED],
}


def validate_seed_blocks():
    items = list(SEED_BLOCKS.items())
    for name, bounds in items:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H5 seed block: {name}")
    for index, (left_name, left) in enumerate(items):
        for right_name, right in items[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H5 seed blocks overlap: {left_name}, {right_name}")
    return True


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, DAgger rounds)")
    start = ROLLOUT_NOISE_START + int(round_index) * PROFILE_COUNT * SCENARIO_COUNT * REPEATS
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, REPEATS))


def paired_iae_improvement(run2_rows, dagger_rows, *, seed=BOOTSTRAP_SEED):
    if len(run2_rows) != len(dagger_rows) or len(run2_rows) != PROFILE_COUNT:
        raise ValueError(f"paired H5 comparison requires {PROFILE_COUNT} profile clusters")
    run2 = np.asarray([row["primary_iae"] for row in run2_rows], dtype=float)
    dagger = np.asarray([row["primary_iae"] for row in dagger_rows], dtype=float)
    if (not np.isfinite(run2).all() or not np.isfinite(dagger).all()
            or np.any(run2 <= 0.0) or np.any(dagger <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = run2 - dagger
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, PROFILE_COUNT, size=(BOOTSTRAP_REPLICATES, PROFILE_COUNT))
    bootstrap_means = differences[indices].mean(axis=1)
    return {
        "status": "DEFINED",
        "mean_improvement": float(differences.mean()),
        "lcb95": float(np.quantile(bootstrap_means, 0.05)),
        "profile_differences": differences.tolist(),
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "profile_cluster_count": PROFILE_COUNT,
    }


def h5_gate_status(overfit_closure, family_closure, divergence,
                   maximum_s4_false_action, improvement):
    closure_statuses = (overfit_closure.get("status"), family_closure.get("status"))
    if "UNDEFINED" in closure_statuses or improvement.get("status") != "DEFINED":
        return "UNDEFINED"
    if divergence:
        return "FAIL"
    if (maximum_s4_false_action is None
            or not np.isfinite(float(maximum_s4_false_action))):
        return "UNDEFINED"
    passed = (
        overfit_closure["closure_ratio_of_means"] >= OVERFIT_CLOSURE_MINIMUM
        and family_closure["closure_ratio_of_means"] >= FAMILY_CLOSURE_MINIMUM
        and maximum_s4_false_action <= S4_FALSE_ACTION_MAXIMUM
        and improvement["lcb95"] > PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM
    )
    return "PASS" if passed else "FAIL"
