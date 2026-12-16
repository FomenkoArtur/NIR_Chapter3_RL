import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h14_training as H14Training
import c1_h17_protocol as H17
import c1_h17_training as H17Training
import c1_training as C1Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS


def _dataset(rows=2):
    return C1Training.C1SequenceDataset(
        history=np.zeros((rows, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((rows, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((rows, Plant.N_X), dtype=np.int64),
        quiet_mask=np.zeros((rows, Plant.N_X), dtype=np.float32),
        profile_index=np.zeros(rows, dtype=np.int64),
        scenario_id=np.zeros(rows, dtype=np.int64))


def test_h17_seed_blocks_are_fresh_after_h16():
    assert H17.validate_seed_blocks()
    assert H17.BC_DEMO_SEEDS == (213_000_000, 213_000_159)
    assert H17.DAGGER_ROLLOUT_SEEDS == (213_001_000, 213_001_479)
    assert H17.EVALUATION_SEEDS == (213_002_000, 213_002_159)
    assert H17.RUN_SEEDS == (214_000_000, 214_000_003)


def test_h17_collector_captures_dataset_gain_and_stats(monkeypatch):
    dataset, gains = _dataset(), np.ones((2, Plant.N_X, 3), dtype=np.float32)
    expected_stats = {"repeat_count": 4, "sequence_count": 2}
    def fake(*args, **kwargs):
        return dataset, gains, expected_stats
    monkeypatch.setattr(H14Training, "collect_dagger_repeatwise", fake)
    noise = np.zeros((1, 2, 4), dtype=np.int64)
    actual_dataset, actual_gains, actual_stats = H17Training.collect_dagger_round(
        {}, {}, None, None, noise, policy=object())
    assert actual_dataset is dataset
    np.testing.assert_array_equal(actual_gains, gains)
    assert actual_stats == expected_stats


def test_h17_collector_wrapper_rejects_missing_stats_tuple(monkeypatch):
    def broken(*args, **kwargs):
        return _dataset(), np.zeros((2, Plant.N_X, 3), dtype=np.float32)
    monkeypatch.setattr(H14Training, "collect_dagger_repeatwise", broken)
    with pytest.raises(ValueError):
        H17Training.collect_dagger_round({}, {}, None, None,
                                         np.zeros((1, 2, 4), dtype=np.int64), policy=object())


def test_h17_freeze_and_runner_help_are_read_only():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h17.py", "tools/run_c1_h17.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()