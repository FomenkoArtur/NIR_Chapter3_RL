import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h6_protocol as H6
import c1_h8_protocol as H8
import c1_training as Training
import c1_h8_training as H8Training
import plant_c1 as Plant
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS
from tools.freeze_c1_h8 import registry_state_matches


def _dataset(s4_rows, other_rows, *, quiet_s4=False):
    size = s4_rows + other_rows
    scenario_id = np.asarray([H8.S4_SCENARIO_ID] * s4_rows
                             + [0] * other_rows, dtype=np.int64)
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
        scenario_id=scenario_id)


def test_h8_fresh_seed_blocks_are_disjoint_from_c1_h5_h6_and_holdout():
    H8.validate_seed_blocks()
    assert H8.RUN_SEEDS == (192_000_000, 192_000_003)
    assert H8.BC_DEMO_SEEDS == (191_000_000, 191_000_159)
    assert H8.DAGGER_ROLLOUT_SEEDS == (191_001_000, 191_001_479)
    assert H8.EVALUATION_SEEDS == (191_002_000, 191_002_159)
    assert H8.BALANCED_SAMPLER_SEED_BLOCK == (191_003_000, 191_003_002)
    assert H8.BALANCED_SAMPLER_SEEDS == (191_003_000, 191_003_002, 191_003_001)
    assert H8.BOOTSTRAP_SEEDS == (191_004_000, 191_013_999)
    assert H6.SEED_BLOCKS["c1_validation_profiles_sealed"] == [153_000_000, 153_000_099]
    assert H6.SEED_BLOCKS["c1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]


def test_c1_collectors_preserve_registered_scenario_ids():
    rng = np.random.default_rng(21_100_000)
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    gains = np.full((1, 3, Plant.N_X), 0.05, dtype=float)
    seeds = np.arange(21_100_100, 21_100_105, dtype=np.int64).reshape(1, 5)
    dataset = Training.collect_expert_sequences(
        params, switch, gains, seeds, switch_gains=gains,
        horizon=HISTORY + 1, stride=1)
    np.testing.assert_array_equal(dataset.scenario_id, np.arange(5, dtype=np.int64))
    assert dataset.validate()


def test_h8_scenario_balanced_replay_handles_dagger_s4_without_quiet_mask_rows():
    expert = _dataset(8, 24, quiet_s4=True)
    dagger = _dataset(8, 24, quiet_s4=False)
    balanced, stats = H8Training.scenario_balanced_replay(
        expert, dagger, seed=191_003_000)
    assert len(balanced) == 2 * len(expert)
    assert stats["expert_fraction"] == pytest.approx(0.5)
    assert stats["expert"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["s4_fraction"] == pytest.approx(0.5)
    assert stats["dagger"]["all_channel_quiet_rows"] == 0
    assert np.count_nonzero(balanced.scenario_id == H8.S4_SCENARIO_ID) == len(balanced) // 2


def test_h8_sampler_rejects_missing_scenario_metadata_and_missing_s4():
    with pytest.raises(ValueError, match="scenario_id"):
        H8Training.scenario_balanced_replay(
            Training.C1SequenceDataset(
                history=np.zeros((4, INPUT_CHANNELS, HISTORY), np.float32),
                action_target=np.zeros((4, Plant.N_X), np.float32),
                parameter_target=np.zeros((4, Plant.N_X, AUX_PARAMETER_DIM), np.float32),
                parameter_mask=np.zeros((4, Plant.N_X, AUX_PARAMETER_DIM), bool),
                class_target=np.zeros((4, Plant.N_X), np.int64),
                quiet_mask=np.zeros((4, Plant.N_X), bool),
                profile_index=np.zeros(4, np.int64)),
            _dataset(2, 2), seed=191_003_000)
    with pytest.raises(ValueError, match="both S4 and non-S4"):
        H8Training.scenario_balanced_replay(
            _dataset(4, 0), _dataset(2, 2), seed=191_003_000)


def test_h8_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h8.py", "tools/run_c1_h8.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()


def test_h8_registry_state_checks_pre_run_and_same_run_resume():
    base = {"manifest_sha256": "sha", "validation_opened": False,
            "independent_test_opened": False}
    assert registry_state_matches(dict(base, run_status="NOT_STARTED", run_count=0,
                                       seed_block_status="reserved"), "sha")
    assert registry_state_matches(dict(base, run_status="RUNNING", run_count=1,
                                       seed_block_status="in_progress"), "sha", allow_running=True)
    assert not registry_state_matches(dict(base, run_status="NOT_STARTED", run_count=0,
                                          seed_block_status="reserved", validation_opened=True), "sha")