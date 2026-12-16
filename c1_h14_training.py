"""H14 per-repeat rollout adapter for the H13 supervised-gain collector."""

from __future__ import annotations

import numpy as np

import c1_h13_training as H13Training
import c1_h14_protocol as H14


def _validate_noise_grid(profiles, noise_grid):
    noise = np.asarray(noise_grid)
    expected = (profiles, H14.SCENARIO_COUNT, H14.NOISE_REPEATS)
    if noise.shape != expected or not np.isfinite(noise).all():
        raise ValueError(f"H14 noise grid must be finite with shape {expected}")
    if not np.issubdtype(noise.dtype, np.integer):
        if np.any(noise != np.floor(noise)):
            raise ValueError("H14 noise seed grid must contain integer seed IDs")
    return noise.astype(np.int64, copy=False)


def collect_expert_repeatwise(profiles, switch_profiles, gains, switch_gains, noise_grid,
                              *, stride=4):
    noise = _validate_noise_grid(profiles["K"].shape[0], noise_grid)
    samples = [H13Training.collect_expert_sequences(
        profiles, switch_profiles, gains, noise[:, :, repeat],
        switch_gains=switch_gains, stride=stride)
        for repeat in range(H14.NOISE_REPEATS)]
    combined, gain_targets = H13Training.concatenate_gain_datasets(*samples)
    return combined, gain_targets, {
        "repeat_count": H14.NOISE_REPEATS,
        "per_repeat_seed_bounds": [[int(noise[:, :, repeat].min()),
                                     int(noise[:, :, repeat].max())]
                                    for repeat in range(H14.NOISE_REPEATS)],
        "sequence_count": len(combined),
        "gain_target_shape": list(gain_targets.shape),
    }


def collect_dagger_repeatwise(profiles, switch_profiles, gains, switch_gains,
                              noise_grid, policy, *, stride=4):
    noise = _validate_noise_grid(profiles["K"].shape[0], noise_grid)
    samples = [H13Training.collect_dagger_sequences(
        profiles, switch_profiles, gains, switch_gains, noise[:, :, repeat], policy,
        stride=stride) for repeat in range(H14.NOISE_REPEATS)]
    combined, gain_targets = H13Training.concatenate_gain_datasets(*samples)
    return combined, gain_targets, {
        "repeat_count": H14.NOISE_REPEATS,
        "per_repeat_seed_bounds": [[int(noise[:, :, repeat].min()),
                                     int(noise[:, :, repeat].max())]
                                    for repeat in range(H14.NOISE_REPEATS)],
        "sequence_count": len(combined),
        "gain_target_shape": list(gain_targets.shape),
    }


scenario_balanced_replay = H13Training.scenario_balanced_replay
train_h14_updates = H13Training.train_h13_updates
validate_gain_targets = H13Training.validate_gain_targets
gain_target_hash = H13Training.gain_target_hash


def combined_dataset_sha256(dataset, gain_targets):
    return H13Training._combined_dataset_hash(dataset, gain_targets)