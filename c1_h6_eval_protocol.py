"""Fresh evaluation-only seed block and profile-cluster statistics for H6."""

from __future__ import annotations

import numpy as np

import c1_h6_protocol as H6
from c1_rollouts import SCENARIOS

PROFILE_COUNT = H6.PROFILE_COUNT
SCENARIO_COUNT = len(SCENARIOS)
REPEATS = H6.NOISE_REPEATS
EVALUATION_SEED_START = 184_000_000
BOOTSTRAP_SEED_START = 184_001_000
BOOTSTRAP_REPLICATES = 10_000
EVALUATION_SEEDS = (EVALUATION_SEED_START,
                    EVALUATION_SEED_START + PROFILE_COUNT * SCENARIO_COUNT * REPEATS - 1)
BOOTSTRAP_SEEDS = (BOOTSTRAP_SEED_START,
                   BOOTSTRAP_SEED_START + BOOTSTRAP_REPLICATES - 1)

SEED_BLOCKS = {
    **H6.SEED_BLOCKS,
    "h6_eval_recovery_train_only_noise": list(EVALUATION_SEEDS),
    "h6_eval_recovery_bootstrap": list(BOOTSTRAP_SEEDS),
}


def validate_seed_blocks():
    items = list(SEED_BLOCKS.items())
    for name, bounds in items:
        if len(bounds) != 2 or bounds[0] < 0 or bounds[1] < bounds[0]:
            raise ValueError(f"invalid H6 evaluation seed block: {name}")
    for index, (left_name, left) in enumerate(items):
        for right_name, right in items[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"H6 evaluation seed blocks overlap: {left_name}, {right_name}")
    return True


def evaluation_noise():
    return (EVALUATION_SEED_START
            + np.arange(PROFILE_COUNT * SCENARIO_COUNT * REPEATS, dtype=np.int64)
            .reshape(PROFILE_COUNT, SCENARIO_COUNT, REPEATS))


def paired_iae_improvement(reference_rows, candidate_rows):
    if len(reference_rows) != len(candidate_rows) or len(reference_rows) != PROFILE_COUNT:
        raise ValueError(f"paired H6 evaluation requires {PROFILE_COUNT} profile clusters")
    reference = np.asarray([row["primary_iae"] for row in reference_rows], dtype=float)
    candidate = np.asarray([row["primary_iae"] for row in candidate_rows], dtype=float)
    if (not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or np.any(reference <= 0.0) or np.any(candidate <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = reference - candidate
    rng = np.random.default_rng(BOOTSTRAP_SEED_START)
    sampled = rng.integers(0, PROFILE_COUNT, size=(BOOTSTRAP_REPLICATES, PROFILE_COUNT))
    means = differences[sampled].mean(axis=1)
    return {"status": "DEFINED", "mean_improvement": float(differences.mean()),
            "lcb95": float(np.quantile(means, 0.05)),
            "profile_differences": differences.tolist(),
            "bootstrap_seed": BOOTSTRAP_SEED_START,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "profile_cluster_count": PROFILE_COUNT}
