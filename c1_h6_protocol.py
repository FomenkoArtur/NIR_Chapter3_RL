"""Frozen train-only seed allocations and gates for C1 H6 family-BC+DAgger."""

from __future__ import annotations

import numpy as np

import c1_g1_protocol as G1
from c1_rollouts import SCENARIOS

RUN_ID = 6
RUN_SEED = 182_000_000
BC_UPDATES = 8_000
DAGGER_ROUNDS = 3
DAGGER_UPDATES_PER_ROUND = 1_000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
BC_DEMO_NOISE_START = 181_000_000
DAGGER_ROLLOUT_NOISE_START = 181_001_000
EVALUATION_NOISE_START = 181_002_000
BOOTSTRAP_SEED = 183_000_000
BOOTSTRAP_REPLICATES = 10_000

PROFILE_COUNT = G1.SELECTED_HARD_PROFILES
SCENARIO_COUNT = len(SCENARIOS)
NOISE_REPEATS = G1.NOISE_REPEATS
OVERFIT_CLOSURE_MINIMUM = G1.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = G1.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = 0.02
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = 0.0
TOTAL_UPDATES = BC_UPDATES + DAGGER_ROUNDS * DAGGER_UPDATES_PER_ROUND

BC_DEMO_SEEDS = (BC_DEMO_NOISE_START,
                 BC_DEMO_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
DAGGER_ROLLOUT_SEEDS = (DAGGER_ROLLOUT_NOISE_START,
                        DAGGER_ROLLOUT_NOISE_START
                        + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS * DAGGER_ROUNDS - 1)
EVALUATION_SEEDS = (EVALUATION_NOISE_START,
                    EVALUATION_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED, BOOTSTRAP_SEED + BOOTSTRAP_REPLICATES - 1)
RUN_SEEDS = (RUN_SEED, RUN_SEED + DAGGER_ROUNDS)
DAGGER_UPDATE_SEEDS = tuple(RUN_SEED + offset for offset in range(1, DAGGER_ROUNDS + 1))

SEED_BLOCKS = {
    "c1_g0_profiles_history": [151_000_000, 151_000_199],
    "c1_hard_train_profiles_history": [152_000_000, 152_000_007],
    "c1_validation_profiles_sealed": [153_000_000, 153_000_099],
    "c1_independent_test_profiles_sealed": [154_000_000, 154_000_299],
    "c1_previous_training_runs_history": [165_003_000, 165_003_002],
    "c1_g1_screen_and_tuning_noise_history": [161_000_000, 161_001_999],
    "c1_g1_overfit_and_family_noise_history": [161_002_000, 161_003_159],
    "c1_g1_dagger_noise_history": [161_004_000, 161_005_159],
    "c1_g1_parity_noise_history": [161_006_000, 161_006_004],
    "c1_g0_tuning_noise_history": [167_000_000, 167_000_999],
    "c1_g0_evaluation_noise_history": [168_000_000, 168_003_999],
    "c1_g0_bootstrap_history": [166_000_000, 166_000_999],
    "c1_validation_noise_sealed": [162_000_000, 162_002_999],
    "c1_independent_test_noise_sealed": [163_000_000, 163_029_999],
    "h6_family_bc_demonstration_noise": list(BC_DEMO_SEEDS),
    "h6_dagger_rollout_noise": list(DAGGER_ROLLOUT_SEEDS),
    "h6_train_only_evaluation_noise": list(EVALUATION_SEEDS),
    "h6_profile_cluster_bootstrap": list(BOOTSTRAP_SEEDS),
    "h6_run_and_optimizer_seeds": list(RUN_SEEDS),
}


def validate_seed_blocks():
    items = list(SEED_BLOCKS.items())
    for name, bounds in items:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H6 seed block: {name}")
    for index, (left_name, left) in enumerate(items):
        for right_name, right in items[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H6 seed blocks overlap: {left_name}, {right_name}")
    return True


def family_bc_noise():
    return (BC_DEMO_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, H6 DAgger rounds)")
    start = DAGGER_ROLLOUT_NOISE_START + int(round_index) * PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def paired_iae_improvement(run2_rows, h6_rows):
    if len(run2_rows) != len(h6_rows) or len(run2_rows) != PROFILE_COUNT:
        raise ValueError(f"H6 paired comparison requires {PROFILE_COUNT} profile clusters")
    run2 = np.asarray([row["primary_iae"] for row in run2_rows], dtype=float)
    h6 = np.asarray([row["primary_iae"] for row in h6_rows], dtype=float)
    if (not np.isfinite(run2).all() or not np.isfinite(h6).all()
            or np.any(run2 <= 0.0) or np.any(h6 <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = run2 - h6
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, PROFILE_COUNT, size=(BOOTSTRAP_REPLICATES, PROFILE_COUNT))
    means = differences[indices].mean(axis=1)
    return {"status": "DEFINED", "mean_improvement": float(differences.mean()),
            "lcb95": float(np.quantile(means, 0.05)),
            "profile_differences": differences.tolist(),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "profile_cluster_count": PROFILE_COUNT}


def h6_gate_status(overfit, family, divergence, max_s4_fa, paired_improvement):
    if overfit.get("status") != "DEFINED" or family.get("status") != "DEFINED" \
            or paired_improvement.get("status") != "DEFINED":
        return "UNDEFINED"
    if divergence:
        return "FAIL"
    if max_s4_fa is None or not np.isfinite(float(max_s4_fa)):
        return "UNDEFINED"
    passed = (
        overfit["closure_ratio_of_means"] >= OVERFIT_CLOSURE_MINIMUM
        and family["closure_ratio_of_means"] >= FAMILY_CLOSURE_MINIMUM
        and float(max_s4_fa) <= S4_FALSE_ACTION_MAXIMUM
        and paired_improvement["lcb95"] > PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM
    )
    return "PASS" if passed else "FAIL"
