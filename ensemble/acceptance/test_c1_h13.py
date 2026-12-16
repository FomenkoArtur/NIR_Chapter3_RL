import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import c1_h13_protocol as H13
import c1_h13_training as H13Training
import c1_training as C1Training
import plant_c1 as Plant
from c1_h13_policy import C1H13GainPolicy
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS


def _dataset(rows=8):
    scenario_id = np.asarray([SCENARIOS.index("S4"), SCENARIOS.index("S1")]
                             * (rows // 2), dtype=np.int64)
    quiet_mask = np.zeros((rows, Plant.N_X), dtype=np.float32)
    quiet_mask[scenario_id == SCENARIOS.index("S4")] = 1.0
    return C1Training.C1SequenceDataset(
        history=np.zeros((rows, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((rows, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((rows, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask, profile_index=np.zeros(rows, dtype=np.int64),
        scenario_id=scenario_id)


def test_h13_seed_blocks_are_disjoint_and_budget_is_one_run():
    assert H13.validate_seed_blocks()
    assert H13.RUN_SEEDS == (204_000_000, 204_000_003)
    assert H13.BC_DEMO_SEEDS == (203_000_000, 203_000_159)
    assert H13.DAGGER_ROLLOUT_SEEDS == (203_001_000, 203_001_479)
    assert H13.EVALUATION_SEEDS == (203_002_000, 203_002_159)
    assert H13.BALANCED_SAMPLER_SEEDS == (203_003_000, 203_003_001, 203_003_002)
    assert H13.BOOTSTRAP_SEEDS == (203_004_000, 203_013_999)
    assert H13.TOTAL_UPDATES == 11_000


def test_h13_gain_head_initialization_matches_fixed_pid_and_bounds_gains():
    base = np.full((Plant.N_X, 3), 0.1, dtype=np.float32)
    upper = np.full((Plant.N_X, 3), 0.4, dtype=np.float32)
    model = C1H13GainPolicy(base, upper)
    history = torch.randn((4, INPUT_CHANNELS, HISTORY))
    action, parameters, classes, gains = model.forward_all(history)
    assert torch.allclose(gains, torch.as_tensor(base).expand_as(gains), atol=1e-7)
    assert parameters.shape == (4, Plant.N_X, AUX_PARAMETER_DIM)
    assert classes.shape == (4, Plant.N_X, 4)
    assert torch.isfinite(action).all()
    with torch.no_grad():
        model.action_head.weight.normal_(0.0, 10.0)
        model.action_head.bias.normal_(0.0, 10.0)
    _, _, _, varied = model.forward_all(history)
    assert torch.all(varied >= 0.0)
    assert torch.all(varied <= torch.as_tensor(upper) + 1e-7)


def test_h13_gain_target_loss_provides_supervision_to_gain_head():
    dataset = _dataset()
    base = np.full((Plant.N_X, 3), 0.1, dtype=np.float32)
    upper = np.full((Plant.N_X, 3), 0.4, dtype=np.float32)
    model = C1H13GainPolicy(base, upper)
    history = torch.randn((len(dataset), INPUT_CHANNELS, HISTORY))
    batch = C1Training._batch_tensors(dataset, np.arange(len(dataset)), torch.device("cpu"))
    gain_target = torch.full((len(dataset), Plant.N_X, 3), 0.2)
    loss, parts = H13Training.h13_multitask_loss(model, batch, gain_target)
    loss.backward()
    assert parts["gain"].item() > 0
    assert model.action_head.weight.grad is not None
    assert torch.isfinite(model.action_head.weight.grad).all()


def test_h13_scenario_balancer_keeps_gain_labels_aligned():
    expert = _dataset(8)
    dagger = _dataset(8)
    expert_gains = np.full((len(expert), Plant.N_X, 3), 0.1, dtype=np.float32)
    dagger_gains = np.full((len(dagger), Plant.N_X, 3), 0.2, dtype=np.float32)
    balanced, gains, stats = H13Training.scenario_balanced_replay(
        expert, expert_gains, dagger, dagger_gains, seed=H13.BALANCED_SAMPLER_SEEDS[0])
    assert gains.shape == (len(balanced), Plant.N_X, 3)
    assert np.isfinite(gains).all()
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert np.count_nonzero(balanced.scenario_id == SCENARIOS.index("S4")) == len(balanced) // 2
    assert np.all(np.isclose(gains, 0.1) | np.isclose(gains, 0.2))


def test_h13_training_smoke_saves_gain_telemetry_and_checkpoint(tmp_path):
    dataset = _dataset()
    gains = np.full((len(dataset), Plant.N_X, 3), 0.15, dtype=np.float32)
    base = np.full((Plant.N_X, 3), 0.1, dtype=np.float32)
    upper = np.full((Plant.N_X, 3), 0.4, dtype=np.float32)
    model = C1H13GainPolicy(base, upper)
    result = H13Training.train_h13_updates(
        model, dataset, gains, updates=2, seed=204_000_000,
        run_directory=tmp_path, stage="h13_smoke", batch_size=4, checkpoint_every=1)
    assert result["final_update"] == 2
    assert result["gain_target_sha256"]
    assert (tmp_path / "h13_smoke_latest.pt").is_file()
    with (tmp_path / "h13_smoke_updates" / "update_000002.json").open(encoding="utf-8") as stream:
        record = json.load(stream)
    assert np.isfinite(record["gain_loss"])


def test_h13_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h13.py", "tools/run_c1_h13.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()