"""Deterministic balanced replay sampling for the post-H6 C1 H7 study."""

from __future__ import annotations

import numpy as np

import c1_training as Training

_DATASET_FIELDS = ("history", "action_target", "parameter_target", "parameter_mask",
                   "class_target", "quiet_mask", "profile_index")


def _balanced_source(dataset, target_rows, rng):
    dataset.validate()
    quiet_mask = np.asarray(dataset.quiet_mask, dtype=bool).all(axis=1)
    quiet = np.flatnonzero(quiet_mask)
    other = np.flatnonzero(~quiet_mask)
    if not len(quiet) or not len(other):
        raise ValueError("balanced replay requires both fully-quiet and other windows")
    n_quiet = target_rows // 2
    n_other = target_rows - n_quiet
    quiet_indices = rng.choice(quiet, size=n_quiet, replace=len(quiet) < n_quiet)
    other_indices = rng.choice(other, size=n_other, replace=len(other) < n_other)
    indices = np.concatenate((quiet_indices, other_indices))
    rng.shuffle(indices)
    balanced = Training.C1SequenceDataset(**{
        name: np.asarray(getattr(dataset, name))[indices].copy()
        for name in _DATASET_FIELDS})
    balanced.validate()
    return balanced, {
        "source_rows": int(len(dataset)),
        "source_quiet_rows": int(len(quiet)),
        "source_other_rows": int(len(other)),
        "sampled_rows": int(len(indices)),
        "sampled_quiet_rows": int(n_quiet),
        "sampled_other_rows": int(n_other),
        "quiet_sample_fraction": float(n_quiet / target_rows),
        "sampled_with_replacement": bool(len(quiet) < n_quiet or len(other) < n_other),
    }


def balanced_replay_dataset(expert_dataset, dagger_dataset, *, seed):
    """Return equal-size BC/DAgger replay, with half fully-quiet windows per source."""
    target_rows = len(expert_dataset)
    if target_rows < 2 or not len(dagger_dataset):
        raise ValueError("balanced replay requires non-empty expert and DAgger datasets")
    rng = np.random.default_rng(int(seed))
    expert, expert_stats = _balanced_source(expert_dataset, target_rows, rng)
    dagger, dagger_stats = _balanced_source(dagger_dataset, target_rows, rng)
    combined = Training.concatenate_datasets(expert, dagger)
    combined.validate()
    stats = {
        "seed": int(seed),
        "expert_source": expert_stats,
        "dagger_source": dagger_stats,
        "combined_rows": int(len(combined)),
        "expert_fraction": float(len(expert) / len(combined)),
        "overall_quiet_fraction": float(np.asarray(combined.quiet_mask, dtype=bool)
                                         .all(axis=1).mean()),
    }
    return combined, stats
