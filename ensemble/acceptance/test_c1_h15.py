import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h13_training as H13Training
import c1_h14_training as H14Training
import c1_h15_protocol as H15
import c1_training as C1Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from c1_rollouts import SCENARIOS
from tools import freeze_c1_h15 as FreezeH15


def _dataset():
    n = 2
    return C1Training.C1SequenceDataset(
        history=np.zeros((n, INPUT_CHANNELS, HISTORY), dtype=np.float32),
        action_target=np.zeros((n, Plant.N_X), dtype=np.float32),
        parameter_target=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((n, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32),
        class_target=np.zeros((n, Plant.N_X), dtype=np.int64),
        quiet_mask=np.ones((n, Plant.N_X), dtype=np.float32),
        profile_index=np.zeros(n, dtype=np.int64),
        scenario_id=np.asarray([SCENARIOS.index("S4"), SCENARIOS.index("S1")], dtype=np.int64))


def test_h15_seed_blocks_are_disjoint_and_design_smoke_is_separate():
    assert H15.validate_seed_blocks()
    assert H15.DESIGN_SMOKE_SEEDS == (206_500_000, 206_500_039)
    assert H15.BC_DEMO_SEEDS == (207_000_000, 207_000_159)
    assert H15.DAGGER_ROLLOUT_SEEDS == (207_001_000, 207_001_479)
    assert H15.EVALUATION_SEEDS == (207_002_000, 207_002_159)
    assert H15.RUN_SEEDS == (208_000_000, 208_000_003)


def test_h15_freeze_exposes_and_hashes_explicit_gain_bounds_path():
    assert FreezeH15.GAIN_BOUNDS.name == "c1_h11_gain_bounds.json"
    assert "diagnostics/c1_h11_gain_bounds.json" in FreezeH15.FROZEN_INPUTS
    assert "tools/run_c1_h15.py" in FreezeH15.FROZEN_INPUTS


@pytest.mark.parametrize("collector_name", ["collect_expert_repeatwise", "collect_dagger_repeatwise"])
def test_h15_reuses_correct_repeatwise_shape_adapter(monkeypatch, collector_name):
    calls = []

    def fake_expert(profiles, switches, gains, noise, *, switch_gains=None, stride=4):
        calls.append(np.asarray(noise).shape)
        assert np.asarray(noise).ndim == 2
        data = _dataset()
        gains = np.full((len(data), Plant.N_X, 3), len(calls) / 10.0, dtype=np.float32)
        return data, gains

    def fake_dagger(profiles, switches, gains, switch_gains, noise, policy, *, stride=4):
        calls.append(np.asarray(noise).shape)
        assert np.asarray(noise).ndim == 2
        data = _dataset()
        gain_targets = np.full((len(data), Plant.N_X, 3), len(calls) / 10.0, dtype=np.float32)
        return data, gain_targets

    monkeypatch.setattr(H13Training, "collect_expert_sequences", fake_expert)
    monkeypatch.setattr(H13Training, "collect_dagger_sequences", fake_dagger)
    noise = np.arange(2 * H15.SCENARIO_COUNT * H15.NOISE_REPEATS, dtype=np.int64).reshape(
        2, H15.SCENARIO_COUNT, H15.NOISE_REPEATS)
    params = {"K": np.zeros((2, Plant.N_X, 1))}
    gains = np.zeros((2, 3, Plant.N_X))
    if collector_name == "collect_expert_repeatwise":
        dataset, labels, stats = H14Training.collect_expert_repeatwise(
            params, params, gains, gains, noise)
    else:
        dataset, labels, stats = H14Training.collect_dagger_repeatwise(
            params, params, gains, gains, noise, policy=object())
    assert calls == [(2, H15.SCENARIO_COUNT)] * H15.NOISE_REPEATS
    assert len(dataset) == 2 * H15.NOISE_REPEATS
    assert labels.shape == (len(dataset), Plant.N_X, 3)
    assert stats["repeat_count"] == H15.NOISE_REPEATS


def test_h15_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h15.py", "tools/run_c1_h15.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()