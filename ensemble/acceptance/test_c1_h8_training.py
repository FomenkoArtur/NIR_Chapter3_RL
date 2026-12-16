import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_training as Training
import c1_h8_training as H8Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(s4_rows, other_rows, *, quiet_s4=False, scenario_labels=True):
    size = s4_rows + other_rows
    scenario_id = np.asarray([SCENARIOS.index("S4")] * s4_rows
                             + [SCENARIOS.index("S1")] * other_rows, dtype=np.int64)
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    if quiet_s4:
        quiet_mask[:s4_rows] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((size, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=bool),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask,
        profile_index=np.zeros(size, dtype=np.int64),
        scenario_id=scenario_id if scenario_labels else None)


def test_scenario_balanced_sampler_uses_s4_id_even_when_quiet_mask_is_empty():
    expert = _dataset(8, 24, quiet_s4=True)
    dagger = _dataset(8, 24, quiet_s4=False)
    balanced, stats = H8Training.scenario_balanced_replay(expert, dagger, seed=191_003_000)
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["all_channel_quiet_rows"] == 0
    assert np.count_nonzero(balanced.scenario_id == SCENARIOS.index("S4")) == len(balanced) // 2


def test_scenario_balanced_sampler_is_reproducible_and_requires_scenario_ids():
    expert = _dataset(8, 24)
    dagger = _dataset(8, 24)
    first, first_stats = H8Training.scenario_balanced_replay(expert, dagger, seed=191_003_001)
    second, second_stats = H8Training.scenario_balanced_replay(expert, dagger, seed=191_003_001)
    assert first_stats == second_stats
    np.testing.assert_array_equal(first.scenario_id, second.scenario_id)
    with pytest.raises(ValueError, match="scenario_id"):
        H8Training.scenario_balanced_replay(
            _dataset(8, 24, scenario_labels=False), dagger, seed=191_003_001)


def test_scenario_balanced_sampler_rejects_source_without_s4_or_non_s4():
    expert = _dataset(32, 0)
    dagger = _dataset(8, 24)
    with pytest.raises(ValueError, match="both S4 and non-S4"):
        H8Training.scenario_balanced_replay(expert, dagger, seed=191_003_002)


def test_h8_resume_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h8_resume.py", "tools/run_c1_h8_resume.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()


def test_h8_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h8.py", "tools/run_c1_h8.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()