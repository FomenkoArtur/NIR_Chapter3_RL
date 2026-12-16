import json

import numpy as np
import torch

import c1_h16_training as H16Training
import plant_c1 as Plant
import c1_training as C1Training
from c1_h16_policy import C1H16ActivityPIDPolicy
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS


def _dataset(rows=8):
    quiet_mask = np.zeros((rows, Plant.N_X), dtype=np.float32)
    quiet_mask[:rows // 2] = 1.0
    return C1Training.C1SequenceDataset(
        history=np.zeros((rows, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((rows, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.ones((rows, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((rows, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask, profile_index=np.zeros(rows, dtype=np.int64),
        scenario_id=np.zeros(rows, dtype=np.int64))


def test_h16_activity_bce_is_computed_and_backpropagates():
    dataset = _dataset()
    base = np.full((Plant.N_X, 3), 0.1, dtype=np.float32)
    upper = np.full((Plant.N_X, 3), 0.3, dtype=np.float32)
    model = C1H16ActivityPIDPolicy(base, upper)
    batch = C1Training._batch_tensors(dataset, np.arange(len(dataset)), torch.device("cpu"))
    gain_target = torch.full((len(dataset), Plant.N_X, 3), 0.15)
    loss, parts = H16Training.h16_multitask_loss(model, batch, gain_target)
    loss.backward()
    assert torch.isfinite(loss)
    assert parts["activity"].item() > 0.0
    assert model.quiet_head.weight.grad is not None
    assert torch.isfinite(model.quiet_head.weight.grad).all()


def test_h16_training_smoke_logs_activity_loss_and_checkpoint(tmp_path):
    dataset = _dataset()
    gains = np.full((len(dataset), Plant.N_X, 3), 0.15, dtype=np.float32)
    model = C1H16ActivityPIDPolicy(
        np.full((Plant.N_X, 3), 0.1, dtype=np.float32),
        np.full((Plant.N_X, 3), 0.3, dtype=np.float32))
    result = H16Training.train_h16_updates(
        model, dataset, gains, updates=2, seed=210_000_000,
        run_directory=tmp_path, stage="h16_smoke", batch_size=4, checkpoint_every=1)
    assert result["final_update"] == 2
    assert (tmp_path / "h16_smoke_latest.pt").is_file()
    with (tmp_path / "h16_smoke_updates" / "update_000002.json").open(encoding="utf-8") as stream:
        record = json.load(stream)
    assert np.isfinite(record["activity_loss"])