import subprocess
import sys
from pathlib import Path

import c1_g1_protocol as G1
from c1_training import C1SequenceDataset, train_updates
from c1_policy import C1CNN, HISTORY, INPUT_CHANNELS
from plant_c1 import N_X
import numpy as np
import torch


def test_g1_seed_blocks_are_disjoint_and_seal_independent_test():
    assert G1.validate_seed_blocks()
    train = G1.SEED_BLOCKS["train_profile_screen"]
    validation = G1.SEED_BLOCKS["validation_profiles_sealed"]
    independent = G1.SEED_BLOCKS["independent_test_profiles_sealed"]
    assert train[1] < validation[0] < validation[1] < independent[0]
    assert G1.SEED_BLOCKS["independent_test_evaluation_sealed"] == [163_000_000, 163_029_999]


def test_g1_profile_needs_retuning_is_baseline_only():
    assert G1.profile_needs_retuning(2.0, 1.5, False)
    assert not G1.profile_needs_retuning(1.5, 1.4, False)
    assert not G1.profile_needs_retuning(2.0, 1.5, True)
    assert not G1.profile_needs_retuning(None, 1.0, False)


def test_g1_baseline_sanity_precheck_requires_positive_gap_and_no_divergence():
    fixed = [{"primary_iae": 2.0, "divergence": False}]
    matched = [{"primary_iae": 1.5, "divergence": False}]
    assert G1.baseline_gap_is_defined(fixed, matched)
    assert not G1.baseline_gap_is_defined(
        [{"primary_iae": 1.0, "divergence": False}], matched)
    assert not G1.baseline_gap_is_defined(
        fixed, [{"primary_iae": 1.5, "divergence": True}])


def test_g1_train_screen_noise_stays_outside_validation_and_test():
    screen = G1.screen_noise_matrix()
    assert screen.shape == (G1.PROFILE_COUNT, 5, 4)
    assert screen.min() >= G1.SEED_BLOCKS["train_profile_screen_eval"][0]
    assert screen.max() <= G1.SEED_BLOCKS["train_profile_screen_eval"][1]
    assert screen.max() < G1.SEED_BLOCKS["validation_initial_tuning"][0]


def test_g1_sanity_and_freeze_clis_import_without_running_training():
    root = Path(__file__).resolve().parents[2]
    commands = (
        root / "tools" / "freeze_c1_g1.py",
        root / "tools" / "run_c1_g1_sanity.py",
    )
    for script in commands:
        result = subprocess.run([sys.executable, str(script), "--help"], cwd=root,
                                capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout.lower()


def test_synthetic_checkpoint_fsync_and_resume_smoke(tmp_path):
    torch.manual_seed(420)
    rng = np.random.default_rng(420)
    size = 8
    dataset = C1SequenceDataset(
        history=rng.normal(size=(size, INPUT_CHANNELS, HISTORY)).astype(np.float32),
        action_target=np.zeros((size, N_X), dtype=np.float32),
        parameter_target=np.zeros((size, N_X, 6), dtype=np.float32),
        parameter_mask=np.zeros((size, N_X, 6), dtype=np.float32),
        class_target=np.zeros((size, N_X), dtype=np.int64),
        quiet_mask=np.zeros((size, N_X), dtype=np.float32),
        profile_index=np.zeros((size,), dtype=np.int64),
    )
    kwargs = {"seed": 404, "run_directory": tmp_path, "stage": "synthetic_checkpoint_smoke",
              "batch_size": 4, "checkpoint_every": 1,
              "source_hashes": {"fixture": "synthetic-only"}}
    result = train_updates(C1CNN(), dataset, updates=2, **kwargs)
    assert result["final_update"] == 2
    resumed = train_updates(C1CNN(), dataset, updates=3, resume=True, **kwargs)
    assert resumed["start_update"] == 2
    assert resumed["final_update"] == 3
    assert Path(resumed["checkpoint"]).is_file()
    assert (tmp_path / "synthetic_checkpoint_smoke_updates" / "update_000003.json").is_file()


def test_synthetic_checkpoint_write_and_resume_smoke(tmp_path):
    rng = np.random.default_rng(42)
    size = 8
    dataset = C1SequenceDataset(
        history=rng.normal(size=(size, INPUT_CHANNELS, HISTORY)).astype(np.float32),
        action_target=np.zeros((size, N_X), dtype=np.float32),
        parameter_target=np.zeros((size, N_X, 6), dtype=np.float32),
        parameter_mask=np.zeros((size, N_X, 6), dtype=np.float32),
        class_target=np.zeros((size, N_X), dtype=np.int64),
        quiet_mask=np.zeros((size, N_X), dtype=np.float32),
        profile_index=np.arange(size, dtype=np.int64),
    )
    first = train_updates(C1CNN(), dataset, updates=2, seed=404,
                          run_directory=tmp_path, stage="checkpoint_smoke",
                          batch_size=4, checkpoint_every=1,
                          source_hashes={"fixture": "synthetic-only"})
    assert first["final_update"] == 2
    resumed = train_updates(C1CNN(), dataset, updates=3, seed=404,
                            run_directory=tmp_path, stage="checkpoint_smoke",
                            batch_size=4, checkpoint_every=1,
                            source_hashes={"fixture": "synthetic-only"}, resume=True)
    assert resumed["start_update"] == 2
    assert resumed["final_update"] == 3
    assert Path(resumed["checkpoint"]).is_file()
    assert (tmp_path / "checkpoint_smoke_updates" / "update_000003.json").is_file()