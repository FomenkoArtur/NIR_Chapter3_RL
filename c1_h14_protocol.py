"""Frozen C1 H14 corrected gain-supervision seed blocks and acceptance gates."""

from __future__ import annotations

import numpy as np

import c1_h13_protocol as H13
from c1_rollouts import SCENARIOS

RUN_ID = 14
RUN_SEED = 206_000_000
BC_UPDATES = H13.BC_UPDATES
DAGGER_ROUNDS = H13.DAGGER_ROUNDS
DAGGER_UPDATES_PER_ROUND = H13.DAGGER_UPDATES_PER_ROUND
BATCH_SIZE = H13.BATCH_SIZE
BC_LEARNING_RATE = H13.BC_LEARNING_RATE
DAGGER_LEARNING_RATE = H13.DAGGER_LEARNING_RATE
GAIN_LOSS_WEIGHT = H13.GAIN_LOSS_WEIGHT
PROFILE_COUNT = H13.PROFILE_COUNT
SCENARIO_COUNT = len(SCENARIOS)
NOISE_REPEATS = H13.NOISE_REPEATS

DESIGN_SMOKE_SEEDS = (204_500_000, 204_500_039)
BC_DEMO_NOISE_START = 205_000_000
DAGGER_ROLLOUT_NOISE_START = 205_001_000
EVALUATION_NOISE_START = 205_002_000
BALANCED_SAMPLER_SEED_START = 205_003_000
BOOTSTRAP_SEED_START = 205_004_000
BOOTSTRAP_REPLICATES = 10_000

OVERFIT_CLOSURE_MINIMUM = H13.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = H13.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = H13.S4_FALSE_ACTION_MAXIMUM
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = H13.PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM
TOTAL_UPDATES = BC_UPDATES + DAGGER_ROUNDS * DAGGER_UPDATES_PER_ROUND

RUN_SEEDS = (RUN_SEED, RUN_SEED + DAGGER_ROUNDS)
DAGGER_UPDATE_SEEDS = tuple(RUN_SEED + offset for offset in range(1, DAGGER_ROUNDS + 1))
BC_DEMO_SEEDS = (BC_DEMO_NOISE_START,
                 BC_DEMO_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
DAGGER_ROLLOUT_SEEDS = (DAGGER_ROLLOUT_NOISE_START,
                        DAGGER_ROLLOUT_NOISE_START
                        + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS * DAGGER_ROUNDS - 1)
EVALUATION_SEEDS = (EVALUATION_NOISE_START,
                    EVALUATION_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
BALANCED_SAMPLER_SEED_BLOCK = (BALANCED_SAMPLER_SEED_START,
                               BALANCED_SAMPLER_SEED_START + DAGGER_ROUNDS - 1)
BALANCED_SAMPLER_SEEDS = tuple(BALANCED_SAMPLER_SEED_START + offset
                               for offset in range(DAGGER_ROUNDS))
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED_START, BOOTSTRAP_SEED_START + BOOTSTRAP_REPLICATES - 1)

SEED_BLOCKS = {
    **H13.SEED_BLOCKS,
    "h14_design_smoke": list(DESIGN_SMOKE_SEEDS),
    "h14_family_bc_demo_noise": list(BC_DEMO_SEEDS),
    "h14_dagger_rollout_noise": list(DAGGER_ROLLOUT_SEEDS),
    "h14_train_only_evaluation_noise": list(EVALUATION_SEEDS),
    "h14_balanced_sampler_seeds": list(BALANCED_SAMPLER_SEED_BLOCK),
    "h14_bootstrap": list(BOOTSTRAP_SEEDS),
    "h14_run_optimizer_seeds": list(RUN_SEEDS),
}


def validate_seed_blocks():
    blocks = list(SEED_BLOCKS.items())
    for name, bounds in blocks:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H14 seed block: {name}")
    for index, (left_name, left) in enumerate(blocks):
        for right_name, right in blocks[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H14 seed blocks overlap: {left_name}, {right_name}")
    return True


def family_bc_noise():
    return (BC_DEMO_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, H14 DAgger rounds)")
    start = DAGGER_ROLLOUT_NOISE_START + int(round_index) * PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def paired_iae_improvement(reference_rows, candidate_rows):
    if len(reference_rows) != len(candidate_rows) or len(reference_rows) != PROFILE_COUNT:
        raise ValueError(f"paired H14 bootstrap requires {PROFILE_COUNT} profile clusters")
    reference = np.asarray([row["primary_iae"] for row in reference_rows], dtype=float)
    candidate = np.asarray([row["primary_iae"] for row in candidate_rows], dtype=float)
    if (not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or np.any(reference <= 0.0) or np.any(candidate <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = reference - candidate
    rng = np.random.default_rng(BOOTSTRAP_SEED_START)
    draws = rng.integers(0, PROFILE_COUNT, size=(BOOTSTRAP_REPLICATES, PROFILE_COUNT))
    means = differences[draws].mean(axis=1)
    return {"status": "DEFINED", "mean_improvement": float(differences.mean()),
            "lcb95": float(np.quantile(means, 0.05)),
            "profile_differences": differences.tolist(),
            "bootstrap_seed": BOOTSTRAP_SEED_START,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "profile_cluster_count": PROFILE_COUNT}