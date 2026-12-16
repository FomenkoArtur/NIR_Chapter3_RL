import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import c1_training as Training
import c1_h8_training as H8Training
import c1_h9_protocol as H9
import plant_c1 as Plant
from c1_h9_policy import C1H9CNN
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(s4_rows, other_rows, *, s4_in_band=False):
    size = s4_rows + other_rows
    scenario_id = np.asarray([SCENARIOS.index("S4")] * s4_rows
                             + [SCENARIOS.index("S1")] * other_rows, dtype=np.int64)
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    if s4_in_band:
        quiet_mask[:s4_rows] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((size, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, AUX_PARAMETER_DIM), dtype=bool),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask, profile_index=np.zeros(size, dtype=np.int64),
        scenario_id=scenario_id)


def test_h9_fresh_seed_ledger_has_no_old_h5_h6_h7_h8_overlap():
    assert H9.validate_seed_blocks()
    assert H9.RUN_SEEDS == (194_000_000, 194_000_003)
    assert H9.BC_DEMO_SEEDS == (193_000_000, 193_000_159)
    assert H9.DAGGER_ROLLOUT_SEEDS == (193_001_000, 193_001_479)
    assert H9.EVALUATION_SEEDS == (193_002_000, 193_002_159)
    assert H9.BALANCED_SAMPLER_SEEDS == (193_003_000, 193_003_001, 193_003_002)
    assert H9.BOOTSTRAP_SEEDS == (193_004_000, 193_013_999)


def test_h9_class_conditioning_uses_its_own_prediction_and_zero_starts():
    model = C1H9CNN()
    history = torch.zeros((2, INPUT_CHANNELS, HISTORY))
    action, parameter_prediction, class_logits = model.forward_all(history)
    assert torch.count_nonzero(action) == 0
    assert parameter_prediction.shape == (2, Plant.N_X, AUX_PARAMETER_DIM)
    assert class_logits.shape == (2, Plant.N_X, 4)
    assert model.action_head.in_features == 16 + Plant.N_X * 4
    with torch.no_grad():
        model.action_head.weight.normal_(0.0, 0.1)
    model.zero_grad(set_to_none=True)
    model(history).square().mean().backward()
    assert model.class_head.weight.grad is not None
    assert torch.isfinite(model.class_head.weight.grad).all()


def test_h9_scenario_sampler_balances_s4_even_when_dagger_has_no_in_band_mask():
    expert = _dataset(8, 24, s4_in_band=True)
    dagger = _dataset(8, 24, s4_in_band=False)
    balanced, stats = H8Training.scenario_balanced_replay(expert, dagger, seed=193_003_000)
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["all_channel_quiet_rows"] == 0
    assert int((balanced.scenario_id == SCENARIOS.index("S4")).sum()) == len(balanced) // 2


def test_h9_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h9.py", "tools/run_c1_h9.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()