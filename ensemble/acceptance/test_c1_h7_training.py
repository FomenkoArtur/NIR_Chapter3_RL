import numpy as np
import pytest

import c1_training as Training
import plant_c1 as Plant
from c1_h7_training import balanced_replay_dataset


def _dataset(quiet_count, other_count, label):
    size = quiet_count + other_count
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    quiet_mask[:quiet_count] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, Training.INPUT_CHANNELS, Training.HISTORY), dtype=np.float32),
        action_target=np.full((size, Plant.N_X), label, dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, Training.AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, Training.AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask,
        profile_index=np.zeros(size, dtype=np.int64))


def test_h7_balanced_replay_fixes_source_and_quiet_fractions():
    expert = _dataset(32, 96, 0.1)
    dagger = _dataset(256, 256, 0.2)
    expert_before, dagger_before = expert.history.copy(), dagger.history.copy()
    balanced, stats = balanced_replay_dataset(expert, dagger, seed=185_003_001)
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["overall_quiet_fraction"] == pytest.approx(0.5)
    assert stats["expert_source"]["sampled_quiet_rows"] == len(expert) // 2
    assert stats["dagger_source"]["sampled_quiet_rows"] == len(expert) // 2
    np.testing.assert_array_equal(expert.history, expert_before)
    np.testing.assert_array_equal(dagger.history, dagger_before)


def test_h7_balanced_replay_is_reproducible_and_rejects_missing_strata():
    expert = _dataset(16, 16, 0.1)
    dagger = _dataset(32, 32, 0.2)
    first, first_stats = balanced_replay_dataset(expert, dagger, seed=185_003_002)
    second, second_stats = balanced_replay_dataset(expert, dagger, seed=185_003_002)
    assert first_stats == second_stats
    np.testing.assert_array_equal(first.action_target, second.action_target)
    with pytest.raises(ValueError, match="fully-quiet and other"):
        balanced_replay_dataset(_dataset(32, 0, 0.1), dagger, seed=185_003_002)