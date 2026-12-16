import numpy as np
import pytest

import c1_h13_training as H13Training
import c1_h14_protocol as H14
import c1_h14_training as H14Training
import c1_training as C1Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS


def _sample_dataset(profile_index):
    n = 2
    return C1Training.C1SequenceDataset(
        history=np.zeros((n, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((n, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((n, Plant.N_X), dtype=np.int64),
        quiet_mask=np.ones((n, Plant.N_X), dtype=np.float32),
        profile_index=np.full(n, profile_index, dtype=np.int64),
        scenario_id=np.zeros(n, dtype=np.int64))


def test_h14_seed_blocks_are_disjoint_and_design_smoke_separate():
    assert H14.validate_seed_blocks()
    assert H14.DESIGN_SMOKE_SEEDS == (204_500_000, 204_500_039)
    assert H14.BC_DEMO_SEEDS == (205_000_000, 205_000_159)
    assert H14.DAGGER_ROLLOUT_SEEDS == (205_001_000, 205_001_479)
    assert H14.EVALUATION_SEEDS == (205_002_000, 205_002_159)
    assert H14.RUN_SEEDS == (206_000_000, 206_000_003)


@pytest.mark.parametrize("collector_name", ["collect_expert_sequences", "collect_dagger_sequences"])
def test_h14_per_repeat_adapter_passes_2d_noise_and_aligns_gain_labels(monkeypatch, collector_name):
    calls = []

    def fake_collect(profiles, switches, *args, **kwargs):
        noise = args[1] if collector_name == "collect_expert_sequences" else args[2]
        calls.append(np.asarray(noise).shape)
        assert np.asarray(noise).ndim == 2
        dataset = _sample_dataset(len(calls))
        gains = np.full((len(dataset), Plant.N_X, 3), len(calls) / 10.0, dtype=np.float32)
        return dataset, gains

    monkeypatch.setattr(H13Training, collector_name, fake_collect)
    profiles = {"K": np.zeros((2, Plant.N_X, 1))}
    switches = {"K": np.zeros((2, Plant.N_X, 1))}
    gains = np.zeros((2, 3, Plant.N_X))
    noise = np.arange(2 * H14.SCENARIO_COUNT * H14.NOISE_REPEATS, dtype=np.int64).reshape(
        2, H14.SCENARIO_COUNT, H14.NOISE_REPEATS)
    if collector_name == "collect_expert_sequences":
        dataset, gain_targets, stats = H14Training.collect_expert_repeatwise(
            profiles, switches, gains, gains, noise)
    else:
        dataset, gain_targets, stats = H14Training.collect_dagger_repeatwise(
            profiles, switches, gains, gains, noise, policy=object())
    assert calls == [(2, H14.SCENARIO_COUNT)] * H14.NOISE_REPEATS
    assert gain_targets.shape == (2 * H14.NOISE_REPEATS, Plant.N_X, 3)
    assert len(dataset) == 2 * H14.NOISE_REPEATS
    assert stats["repeat_count"] == H14.NOISE_REPEATS
    for repeat in range(H14.NOISE_REPEATS):
        assert np.all(gain_targets[2 * repeat:2 * repeat + 2] == (repeat + 1) / 10.0)


def test_h14_per_repeat_adapter_rejects_bad_noise_shape():
    profiles = {"K": np.zeros((2, Plant.N_X, 1))}
    with pytest.raises(ValueError, match="noise grid"):
        H14Training._validate_noise_grid(2, np.zeros((2, H14.SCENARIO_COUNT)))