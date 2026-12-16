"""Frozen C1 H11 structured-PID seed blocks, bounds and train-only gates."""

from __future__ import annotations

import numpy as np

import c1_h10_protocol as H10
from c1_rollouts import SCENARIOS

RUN_ID = 11
RUN_SEED = 198_000_000
BC_UPDATES = 8_000
DAGGER_ROUNDS = 3
DAGGER_UPDATES_PER_ROUND = 1_000
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
PROFILE_COUNT = H10.PROFILE_COUNT
SCENARIO_COUNT = len(SCENARIOS)
NOISE_REPEATS = H10.NOISE_REPEATS

GAIN_ENVELOPE_EXPERT_MULTIPLIER = 1.5
GAIN_ENVELOPE_BASE_MULTIPLIER = 1.25
GAIN_FLOOR = 1e-6
GAIN_RESIDUAL_MODE = "bounded additive tanh around fixed robust PID gains"
FREEZE_IDENTIFICATION_HEADS_AFTER_BC = True

BC_DEMO_NOISE_START = 197_000_000
DAGGER_ROLLOUT_NOISE_START = 197_001_000
EVALUATION_NOISE_START = 197_002_000
BALANCED_SAMPLER_SEED_START = 197_003_000
BOOTSTRAP_SEED_START = 197_004_000
BOOTSTRAP_REPLICATES = 10_000

OVERFIT_CLOSURE_MINIMUM = H10.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = H10.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = H10.S4_FALSE_ACTION_MAXIMUM
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = H10.PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM
TOTAL_UPDATES = BC_UPDATES + DAGGER_ROUNDS * DAGGER_UPDATES_PER_ROUND

RUN_SEEDS = (RUN_SEED, RUN_SEED + DAGGER_ROUNDS)
DAGGER_UPDATE_SEEDS = tuple(RUN_SEED + i for i in range(1, DAGGER_ROUNDS + 1))
BC_DEMO_SEEDS = (BC_DEMO_NOISE_START,
                 BC_DEMO_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
DAGGER_ROLLOUT_SEEDS = (DAGGER_ROLLOUT_NOISE_START,
                        DAGGER_ROLLOUT_NOISE_START
                        + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS * DAGGER_ROUNDS - 1)
EVALUATION_SEEDS = (EVALUATION_NOISE_START,
                    EVALUATION_NOISE_START + PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS - 1)
BALANCED_SAMPLER_SEED_BLOCK = (BALANCED_SAMPLER_SEED_START,
                               BALANCED_SAMPLER_SEED_START + DAGGER_ROUNDS - 1)
BALANCED_SAMPLER_SEEDS = tuple(BALANCED_SAMPLER_SEED_START + i for i in range(DAGGER_ROUNDS))
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED_START, BOOTSTRAP_SEED_START + BOOTSTRAP_REPLICATES - 1)

SEED_BLOCKS = {
    **H10.SEED_BLOCKS,
    "h11_family_bc_demo_noise": list(BC_DEMO_SEEDS),
    "h11_dagger_rollout_noise": list(DAGGER_ROLLOUT_SEEDS),
    "h11_train_only_evaluation_noise": list(EVALUATION_SEEDS),
    "h11_balanced_sampler_seeds": list(BALANCED_SAMPLER_SEED_BLOCK),
    "h11_bootstrap": list(BOOTSTRAP_SEEDS),
    "h11_run_optimizer_seeds": list(RUN_SEEDS),
}


def validate_seed_blocks():
    blocks = list(SEED_BLOCKS.items())
    for name, bounds in blocks:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H11 seed block: {name}")
    for index, (left_name, left) in enumerate(blocks):
        for right_name, right in blocks[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H11 seed blocks overlap: {left_name}, {right_name}")
    return True


def family_bc_noise():
    return (BC_DEMO_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, H11 DAgger rounds)")
    start = DAGGER_ROLLOUT_NOISE_START + int(round_index) * PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))
