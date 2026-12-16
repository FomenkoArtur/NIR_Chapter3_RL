import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h8_training as H8Training
import c1_h11_protocol as H11
import c1_training as Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(s4_rows, other_rows):
    size = s4_rows + other_rows
    scenario_id = np.asarray([SCENARIOS.index("S4")] * s4_rows
                             + [SCENARIOS.index("S1")] * other_rows, dtype=np.int64)
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    quiet_mask[:s4_rows] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((size, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=bool),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask, profile_index=np.zeros(size, dtype=np.int64),
        scenario_id=scenario_id)


def test_h11_seed_blocks_are_disjoint_from_all_prior_c1_blocks():
    assert H11.validate_seed_blocks()
    assert H11.RUN_SEEDS == (198_000_000, 198_000_003)
    assert H11.BC_DEMO_SEEDS == (197_000_000, 197_000_159)
    assert H11.DAGGER_ROLLOUT_SEEDS == (197_001_000, 197_001_479)
    assert H11.EVALUATION_SEEDS == (197_002_000, 197_002_159)
    assert H11.BALANCED_SAMPLER_SEEDS == (197_003_000, 197_003_001, 197_003_002)
    assert H11.BOOTSTRAP_SEEDS == (197_004_000, 197_013_999)


def test_h11_scenario_balanced_sampler_has_explicit_s4_and_quiet_mask_strata():
    expert = _dataset(8, 24)
    dagger = _dataset(8, 24)
    balanced, stats = H8Training.scenario_balanced_replay(
        expert, dagger, seed=H11.BALANCED_SAMPLER_SEEDS[0])
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)


def test_h11_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h11.py", "tools/run_c1_h11.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()