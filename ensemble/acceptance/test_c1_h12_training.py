import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h8_training as H8Training
import c1_h12_protocol as H12
import c1_training as Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(quiet_rows, other_rows):
    size = quiet_rows + other_rows
    labels = np.asarray([SCENARIOS.index("S4")] * quiet_rows
                        + [SCENARIOS.index("S1")] * other_rows, dtype=np.int64)
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    quiet_mask[:quiet_rows] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((size, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=bool),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask, profile_index=np.zeros(size, dtype=np.int64), scenario_id=labels)


def test_h12_fresh_seed_ledger_is_disjoint_and_one_run():
    assert H12.validate_seed_blocks()
    assert H12.RUN_SEEDS == (200_000_000, 200_000_003)
    assert H12.BC_DEMO_SEEDS == (199_000_000, 199_000_159)
    assert H12.DAGGER_ROLLOUT_SEEDS == (199_001_000, 199_001_479)
    assert H12.EVALUATION_SEEDS == (199_002_000, 199_002_159)
    assert H12.BALANCED_SAMPLER_SEEDS == (199_003_000, 199_003_001, 199_003_002)
    assert H12.BOOTSTRAP_SEEDS == (199_004_000, 199_013_999)
    assert H12.TOTAL_UPDATES == 11_000


def test_h12_balanced_replay_retains_s4_source_even_if_quiet_mask_is_false():
    expert = _dataset(8, 24)
    dagger = _dataset(8, 24)
    dagger.quiet_mask[:] = False
    balanced, stats = H8Training.scenario_balanced_replay(
        expert, dagger, seed=H12.BALANCED_SAMPLER_SEEDS[0])
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["all_channel_quiet_rows"] == 0
    assert int((balanced.scenario_id == SCENARIOS.index("S4")).sum()) == len(balanced) // 2


def test_h12_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h12.py", "tools/run_c1_h12.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()