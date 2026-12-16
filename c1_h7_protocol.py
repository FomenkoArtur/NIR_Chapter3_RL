"""Frozen C1 H7 family-BC/balanced-DAgger seed blocks and acceptance gates."""

from __future__ import annotations

import numpy as np

import c1_h6_protocol as H6
from c1_rollouts import SCENARIOS

RUN_ID = 7
RUN_SEED = 188_000_000
BC_UPDATES = 8_000
DAGGER_ROUNDS = 3
DAGGER_UPDATES_PER_ROUND = 1_000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PROFILE_COUNT = H6.PROFILE_COUNT
SCENARIO_COUNT = len(SCENARIOS)
NOISE_REPEATS = H6.NOISE_REPEATS

BC_DEMO_NOISE_START = 185_000_000
ORIGINAL_DAGGER_ROUND1_RETIRED = (185_001_000, 185_001_159)
DAGGER_ROLLOUT_STARTS = (186_000_000, 185_001_160, 185_001_320)
EVALUATION_NOISE_START = 185_002_000
BALANCED_SAMPLER_SEED_START = 185_003_000
BOOTSTRAP_SEED_START = 185_004_000
BOOTSTRAP_REPLICATES = 10_000

OVERFIT_CLOSURE_MINIMUM = H6.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = H6.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = H6.S4_FALSE_ACTION_MAXIMUM
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = 0.0
TOTAL_UPDATES = BC_UPDATES + DAGGER_ROUNDS * DAGGER_UPDATES_PER_ROUND

RUN_SEEDS = (RUN_SEED, RUN_SEED + DAGGER_ROUNDS)
DAGGER_UPDATE_SEEDS = tuple(RUN_SEED + offset for offset in range(1, DAGGER_ROUNDS + 1))
BC_DEMO_SEEDS = (BC_DEMO_NOISE_START,
                 BC_DEMO_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
DAGGER_ROLLOUT_BLOCKS = tuple(
    (start, start + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
    for start in DAGGER_ROLLOUT_STARTS)
EVALUATION_SEEDS = (EVALUATION_NOISE_START,
                    EVALUATION_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
BALANCED_SAMPLER_SEEDS = (BALANCED_SAMPLER_SEED_START,
                          BALANCED_SAMPLER_SEED_START + DAGGER_ROUNDS - 1)
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED_START, BOOTSTRAP_SEED_START + BOOTSTRAP_REPLICATES - 1)

SEED_BLOCKS = {
    **H6.SEED_BLOCKS,
    "h7_family_bc_demo_noise": list(BC_DEMO_SEEDS),
    "h7_dagger_round1_original_retired": list(ORIGINAL_DAGGER_ROUND1_RETIRED),
    "h7_dagger_round1_recovery_noise": list(DAGGER_ROLLOUT_BLOCKS[0]),
    "h7_dagger_round2_noise": list(DAGGER_ROLLOUT_BLOCKS[1]),
    "h7_dagger_round3_noise": list(DAGGER_ROLLOUT_BLOCKS[2]),
    "h7_train_only_evaluation_noise": list(EVALUATION_SEEDS),
    "h7_balanced_sampler_seeds": list(BALANCED_SAMPLER_SEEDS),
    "h7_bootstrap": list(BOOTSTRAP_SEEDS),
    "h7_run_optimizer_seeds": list(RUN_SEEDS),
}


def validate_seed_blocks():
    blocks = list(SEED_BLOCKS.items())
    for name, bounds in blocks:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H7 seed block: {name}")
    for index, (left_name, left) in enumerate(blocks):
        for right_name, right in blocks[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H7 seed blocks overlap: {left_name}, {right_name}")
    return True


def family_bc_noise():
    return (BC_DEMO_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, H7 DAgger rounds)")
    start = DAGGER_ROLLOUT_STARTS[int(round_index)]
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def paired_iae_improvement(reference_rows, candidate_rows):
    if len(reference_rows) != len(candidate_rows) or len(reference_rows) != PROFILE_COUNT:
        raise ValueError(f"paired H7 comparison requires {PROFILE_COUNT} profile clusters")
    reference = np.asarray([row["primary_iae"] for row in reference_rows], dtype=float)
    candidate = np.asarray([row["primary_iae"] for row in candidate_rows], dtype=float)
    if (not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or np.any(reference <= 0.0) or np.any(candidate <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = reference - candidate
    rng = np.random.default_rng(BOOTSTRAP_SEED_START)
    indices = rng.integers(0, PROFILE_COUNT, size=(BOOTSTRAP_REPLICATES, PROFILE_COUNT))
    means = differences[indices].mean(axis=1)
    return {"status": "DEFINED", "mean_improvement": float(differences.mean()),
            "lcb95": float(np.quantile(means, 0.05)),
            "profile_differences": differences.tolist(),
            "bootstrap_seed": BOOTSTRAP_SEED_START,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "profile_cluster_count": PROFILE_COUNT}
