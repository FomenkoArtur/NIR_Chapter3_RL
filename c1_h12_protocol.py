"""Frozen C1 H12 adapter-DAgger seed blocks, optimizer schedule and gates."""

from __future__ import annotations

import numpy as np

import c1_h11_protocol as H11
from c1_rollouts import SCENARIOS

RUN_ID = 12
RUN_SEED = 200_000_000
BC_UPDATES = 8_000
DAGGER_ROUNDS = 3
DAGGER_UPDATES_PER_ROUND = 1_000
BATCH_SIZE = 128
BC_LEARNING_RATE = 1e-3
DAGGER_LEARNING_RATE = 2e-4
PROFILE_COUNT = H11.PROFILE_COUNT
SCENARIO_COUNT = len(SCENARIOS)
NOISE_REPEATS = H11.NOISE_REPEATS

ADAPTER_BOTTLENECK = 4
ADAPTER_FINAL_PROJECTION_ZERO_INIT = True
FREEZE_BASE_ENCODER_DURING_DAGGER = True
TRAIN_CLASS_PARAMETER_HEADS_DURING_DAGGER = True
GAIN_ENVELOPE_EXPERT_MULTIPLIER = H11.GAIN_ENVELOPE_EXPERT_MULTIPLIER
GAIN_ENVELOPE_BASE_MULTIPLIER = H11.GAIN_ENVELOPE_BASE_MULTIPLIER
GAIN_FLOOR = H11.GAIN_FLOOR

BC_DEMO_NOISE_START = 199_000_000
DAGGER_ROLLOUT_NOISE_START = 199_001_000
EVALUATION_NOISE_START = 199_002_000
BALANCED_SAMPLER_SEED_START = 199_003_000
BOOTSTRAP_SEED_START = 199_004_000
BOOTSTRAP_REPLICATES = 10_000

OVERFIT_CLOSURE_MINIMUM = H11.OVERFIT_CLOSURE_MINIMUM
FAMILY_CLOSURE_MINIMUM = H11.FAMILY_CLOSURE_MINIMUM
S4_FALSE_ACTION_MAXIMUM = H11.S4_FALSE_ACTION_MAXIMUM
PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM = H11.PAIRWISE_IAE_IMPROVEMENT_LCB_MINIMUM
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
    **H11.SEED_BLOCKS,
    "h12_family_bc_demo_noise": list(BC_DEMO_SEEDS),
    "h12_dagger_rollout_noise": list(DAGGER_ROLLOUT_SEEDS),
    "h12_train_only_evaluation_noise": list(EVALUATION_SEEDS),
    "h12_balanced_sampler_seeds": list(BALANCED_SAMPLER_SEED_BLOCK),
    "h12_bootstrap": list(BOOTSTRAP_SEEDS),
    "h12_run_optimizer_seeds": list(RUN_SEEDS),
}


def validate_seed_blocks():
    blocks = list(SEED_BLOCKS.items())
    for name, bounds in blocks:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H12 seed block: {name}")
    for index, (left_name, left) in enumerate(blocks):
        for right_name, right in blocks[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H12 seed blocks overlap: {left_name}, {right_name}")
    return True


def family_bc_noise():
    return (BC_DEMO_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def dagger_noise(round_index):
    if int(round_index) != round_index or not 0 <= round_index < DAGGER_ROUNDS:
        raise ValueError("round_index must be in [0, H12 DAgger rounds)")
    start = DAGGER_ROLLOUT_NOISE_START + int(round_index) * PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS
    return (start + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))


def evaluation_noise():
    return (EVALUATION_NOISE_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * NOISE_REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, NOISE_REPEATS))