"""Scenario-aware balanced replay sampling for the post-H7 C1 H8 study."""

from __future__ import annotations

import numpy as np

import c1_training as Training
from c1_rollouts import SCENARIOS

SCENARIO_INDEX = {name: index for index, name in enumerate(SCENARIOS)}
S4_SCENARIO_ID = SCENARIO_INDEX["S4"]
DATASET_FIELDS = ("history", "action_target", "parameter_target", "parameter_mask",
                  "class_target", "quiet_mask", "profile_index", "scenario_id")


def _sample_scenario_strata(dataset, rows_per_source, rng, source_name):
    dataset.validate()
    if dataset.scenario_id is None:
        raise ValueError(f"{source_name} replay needs per-window scenario_id labels")
    scenario_id = np.asarray(dataset.scenario_id, dtype=np.int64)
    s4 = np.flatnonzero(scenario_id == S4_SCENARIO_ID)
    other = np.flatnonzero(scenario_id != S4_SCENARIO_ID)
    if not len(s4) or not len(other):
        raise ValueError(f"{source_name} source requires both S4 and non-S4 scenario rows")
    n_s4 = rows_per_source // 2
    n_other = rows_per_source - n_s4
    idx_s4 = rng.choice(s4, size=n_s4, replace=len(s4) < n_s4)
    idx_other = rng.choice(other, size=n_other, replace=len(other) < n_other)
    selected = np.concatenate((idx_s4, idx_other))
    rng.shuffle(selected)
    sample = Training.C1SequenceDataset(**{
        name: np.asarray(getattr(dataset, name))[selected].copy() for name in DATASET_FIELDS})
    sample.validate()
    quiet_mask = np.asarray(sample.quiet_mask, dtype=bool)
    return sample, {
        "source_name": source_name,
        "source_rows": int(len(dataset)),
        "source_s4_rows": int(len(s4)),
        "source_non_s4_rows": int(len(other)),
        "sample_rows": int(len(sample)),
        "sample_s4_rows": int(n_s4),
        "sample_non_s4_rows": int(n_other),
        "s4_fraction": float(n_s4 / rows_per_source),
        "all_channel_quiet_rows": int(quiet_mask.all(axis=1).sum()),
        "per_channel_quiet_rows": quiet_mask.sum(axis=0).astype(int).tolist(),
        "sampled_with_replacement": bool(len(s4) < n_s4 or len(other) < n_other),
    }


def scenario_balanced_replay(expert_dataset, dagger_dataset, *, seed, rows_per_source=None):
    """Equal expert/DAgger replay, stratified by scenario identity rather than output quietness."""
    expert_dataset.validate()
    dagger_dataset.validate()
    if expert_dataset.scenario_id is None or dagger_dataset.scenario_id is None:
        raise ValueError("H8 scenario-aware replay requires explicit scenario_id labels")
    target_rows = len(expert_dataset) if rows_per_source is None else int(rows_per_source)
    if target_rows < 2:
        raise ValueError("rows_per_source must be at least two")
    rng = np.random.default_rng(int(seed))
    expert, expert_stats = _sample_scenario_strata(expert_dataset, target_rows, rng, "expert")
    dagger, dagger_stats = _sample_scenario_strata(dagger_dataset, target_rows, rng, "dagger")
    combined = Training.concatenate_datasets(expert, dagger)
    combined.validate()
    return combined, {
        "seed": int(seed),
        "expert": expert_stats,
        "dagger": dagger_stats,
        "combined_rows": int(len(combined)),
        "expert_fraction": float(len(expert) / len(combined)),
        "scenario_labels_present": True,
    }
