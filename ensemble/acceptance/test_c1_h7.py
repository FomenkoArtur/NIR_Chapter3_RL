import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import c1_h6_protocol as H6
import c1_h7_protocol as H7
import c1_h7_training as H7Training
import c1_training as Training
import plant_c1 as Plant
from tools.freeze_c1_h7_resume import validate_unstarted_dagger_round


def _dataset(quiet_count, other_count, offset):
    size = quiet_count + other_count
    quiet_mask = np.zeros((size, Plant.N_X), dtype=bool)
    quiet_mask[:quiet_count] = True
    return Training.C1SequenceDataset(
        history=np.zeros((size, Training.INPUT_CHANNELS, Training.HISTORY), dtype=np.float32),
        action_target=np.full((size, Plant.N_X), float(offset), dtype=np.float32),
        parameter_target=np.zeros((size, Plant.N_X, Training.AUX_PARAMETER_DIM), dtype=np.float32),
        parameter_mask=np.zeros((size, Plant.N_X, Training.AUX_PARAMETER_DIM), dtype=bool),
        class_target=np.zeros((size, Plant.N_X), dtype=np.int64),
        quiet_mask=quiet_mask,
        profile_index=np.zeros(size, dtype=np.int64))


def test_h7_seed_blocks_are_disjoint_from_h5_h6_and_holdout():
    H7.validate_seed_blocks()
    assert H7.RUN_SEEDS == (188_000_000, 188_000_003)
    assert H7.DAGGER_UPDATE_SEEDS == (188_000_001, 188_000_002, 188_000_003)
    assert H7.BC_DEMO_SEEDS == (185_000_000, 185_000_159)
    assert H7.ORIGINAL_DAGGER_ROUND1_RETIRED == (185_001_000, 185_001_159)
    assert H7.DAGGER_ROLLOUT_BLOCKS == (
        (186_000_000, 186_000_159), (185_001_160, 185_001_319),
        (185_001_320, 185_001_479))
    assert H7.EVALUATION_SEEDS == (185_002_000, 185_002_159)
    assert H7.BOOTSTRAP_SEEDS == (185_004_000, 185_013_999)
    assert H6.SEED_BLOCKS["c1_independent_test_profiles_sealed"] == [154_000_000, 154_000_299]


def test_h7_balanced_replay_is_deterministic_and_balances_quiet_sources():
    expert = _dataset(20, 20, 0.0)
    dagger = _dataset(40, 40, 0.25)
    first, first_stats = H7Training.balanced_replay_dataset(expert, dagger, seed=185_003_000)
    second, second_stats = H7Training.balanced_replay_dataset(expert, dagger, seed=185_003_000)
    assert first_stats == second_stats
    for name in H7Training._DATASET_FIELDS:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert len(first) == 80
    assert first_stats["expert_fraction"] == pytest.approx(0.5)
    assert first_stats["overall_quiet_fraction"] == pytest.approx(0.5)
    assert first_stats["expert_source"]["sampled_quiet_rows"] == 20
    assert first_stats["dagger_source"]["sampled_quiet_rows"] == 20


def test_h7_balanced_replay_rejects_missing_quiet_or_nonquiet_stratum():
    expert = _dataset(40, 0, 0.0)
    dagger = _dataset(20, 20, 0.25)
    with pytest.raises(ValueError, match="fully-quiet and other"):
        H7Training.balanced_replay_dataset(expert, dagger, seed=185_003_000)


def test_h7_resume_freeze_accepts_saved_bc_only_state_and_rejects_dagger_output():
    assert validate_unstarted_dagger_round(False, 0) is True
    with pytest.raises(RuntimeError, match="optimizer output already exists"):
        validate_unstarted_dagger_round(True, 0)
    with pytest.raises(RuntimeError, match="optimizer output already exists"):
        validate_unstarted_dagger_round(False, 1)


def test_h7_freeze_and_runner_cli_import_without_training():
    root = Path(__file__).resolve().parents[2]
    for relative in ("tools/freeze_c1_h7.py", "tools/freeze_c1_h7_resume.py",
                     "tools/run_c1_h7.py"):
        result = subprocess.run([sys.executable, str(root / relative), "--help"],
                                cwd=root, capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()