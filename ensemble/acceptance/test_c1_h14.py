import numpy as np
import pytest

import c1_h13_training as H13Training
import c1_h14_protocol as H14
import c1_h14_training as H14Training
import c1_training as C1Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS


def _sample_dataset():
    n = 2
    return C1Training.C1SequenceDataset(
        history=np.zeros((n, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((n, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((n, Plant.N_X), dtype=np.int64),
        quiet_mask=np.ones((n, Plant.N_X), dtype=np.float32),
        profile_index=np.zeros(n, dtype=np.int64),
        scenario_id=np.zeros(n, dtype=np.int64))


def test_h14_seed_ledger_and_design_smoke_are_disjoint():
    assert H14.validate_seed_blocks()
    assert H14.DESIGN_SMOKE_SEEDS == (204_500_000, 204_500_039)
    assert H14.BC_DEMO_SEEDS == (205_000_000, 205_000_159)
    assert H14.DAGGER_ROLLOUT_SEEDS == (205_001_000, 205_001_479)
    assert H14.EVALUATION_SEEDS == (205_002_000, 205_002_159)
    assert H14.RUN_SEEDS == (206_000_000, 206_000_003)


def test_h14_dagger_noise_adapter_calls_collector_once_per_2d_repeat(monkeypatch):
    calls = []

    def fake_collect(profiles, switches, gains, switch_gains, noise, policy, *, stride=4):
        calls.append(np.asarray(noise).shape)
        assert np.asarray(noise).ndim == 2
        return _sample_dataset(), np.full((2, Plant.N_X, 3), 0.1, dtype=np.float32)

    monkeypatch.setattr(H13Training, "collect_dagger_sequences", fake_collect)
    noise = np.arange(2 * H14.SCENARIO_COUNT * H14.NOISE_REPEATS).reshape(
        2, H14.SCENARIO_COUNT, H14.NOISE_REPEATS)
    dataset, gains, stats = H14Training.collect_dagger_repeatwise(
        {"K": np.zeros((2, Plant.N_X, 1))}, {}, np.zeros(1), np.zeros(1),
        noise, policy=object())
    assert calls == [(2, H14.SCENARIO_COUNT)] * H14.NOISE_REPEATS
    assert gains.shape == (2 * H14.NOISE_REPEATS, Plant.N_X, 3)
    assert stats["repeat_count"] == H14.NOISE_REPEATS
    assert len(dataset) == 2 * H14.NOISE_REPEATS


def test_h14_noise_adapter_rejects_wrong_repeat_shape():
    with pytest.raises(ValueError, match="noise grid"):
        H14Training._validate_noise_grid(2, np.zeros((2, H14.SCENARIO_COUNT)))