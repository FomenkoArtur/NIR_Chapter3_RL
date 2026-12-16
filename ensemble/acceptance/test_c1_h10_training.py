import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_training as Training
import c1_h8_training as H8Training
import c1_h10_protocol as H10
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(s4_rows, other_rows, *, quiet_s4=False):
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
        quiet_mask=quiet_mask, profile_index=np.zeros(size, dtype=np.int64),
        scenario_id=scenario_id)


def test_h10_sampler_is_scenario_balanced_and_keeps_quiet_mask_semantics():
    expert = _dataset(8, 24, quiet_s4=True)
    dagger = _dataset(8, 24, quiet_s4=False)
    balanced, stats = H8Training.scenario_balanced_replay(
        expert, dagger, seed=H10.BALANCED_SAMPLER_SEEDS[0])
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["all_channel_quiet_rows"] == 0
    assert np.count_nonzero(balanced.scenario_id == SCENARIOS.index("S4")) == len(balanced) // 2
    assert np.count_nonzero(balanced.quiet_mask.all(axis=1)) > 0


def test_h10_sampler_rejects_missing_scenario_metadata():
    data = _dataset(4, 4)
    data.scenario_id = None
    with pytest.raises(ValueError, match="scenario_id"):
        H8Training.scenario_balanced_replay(data, _dataset(4, 4), seed=H10.BALANCED_SAMPLER_SEEDS[0])


def test_h10_seed_ledger_has_exact_one_run_budget():
    assert H10.validate_seed_blocks()
    assert H10.TOTAL_UPDATES == 11_000
    assert H10.DAGGER_UPDATE_SEEDS == (196_000_001, 196_000_002, 196_000_003)


def test_h10_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h10.py", "tools/run_c1_h10.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()