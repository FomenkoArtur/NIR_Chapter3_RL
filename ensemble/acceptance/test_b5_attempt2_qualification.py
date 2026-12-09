import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tools import b5_seed_registry as Registry
from tools import qualify_b5_baseline_gap_attempt2 as Attempt2
from tools.qualify_b5_baseline_gap import (
    POPULATION,
    _assert_disjoint_profiles,
    _validate_cma_es_budget,
)


def _ledger():
    return {
        "design_profiles": [96_000_000, 96_000_039],
        "design_sensor_noise": [96_100_000, 96_100_199],
        "dry_run_optimizer": [96_220_000, 96_220_003],
        "robust_optimizer": [96_300_000, 96_300_004],
        "qualification_profiles": [97_000_000, 97_000_039],
        "individual_tuning_noise": [97_100_000, 97_100_199],
        "held_out_evaluation_noise": [97_200_000, 97_200_799],
        "individual_optimizer": [97_300_000, 97_300_399],
        "bootstrap": [97_400_001, 97_400_064],
    }


def _initialize(path):
    return Registry.initialize_registry(
        path, attempt_id="test-attempt-2", protocol_sha256="a" * 64,
        seed_ledger=_ledger(), previous_ledgers=Attempt2.PREVIOUS_SEED_LEDGERS)


def test_attempt2_seed_ledger_is_fresh_and_internally_disjoint():
    assert Attempt2.validate_fresh_attempt_ledger() is True
    assert Attempt2.seed_ledger()["dry_run_optimizer"] == [96_220_000, 96_220_003]


def test_attempt2_seed_ledger_rejects_reuse_of_attempt1():
    reused = _ledger()
    reused["qualification_profiles"] = [95_000_010, 95_000_020]
    with pytest.raises(ValueError, match="seed block reused"):
        Registry.validate_fresh_seed_ledger(reused, Attempt2.PREVIOUS_SEED_LEDGERS)


def test_attempt2_seed_ledger_rejects_internal_overlap():
    reused = _ledger()
    reused["held_out_evaluation_noise"] = [97_100_150, 97_200_100]
    with pytest.raises(ValueError, match="overlap"):
        Registry.validate_fresh_seed_ledger(reused, {})


def test_seed_block_stays_reserved_until_first_heldout_metric(tmp_path):
    path = tmp_path / "seed-registry.json"
    _initialize(path)
    Registry.record_dry_run(path, {
        "dry_run_id": "test", "status": "PASS", "seed_source": "design_only",
        "profile_count": 3, "held_out_metrics_computed": False,
    })
    assert Registry.read_registry(path)["seed_block_status"] == "reserved"
    Registry.start_attempt(path)
    assert Registry.read_registry(path)["seed_block_status"] == "reserved"
    updated = Registry.consume_after_metric(path, {
        "controller": "robust_pid", "mean_IAE": 12.5, "profile_count": 40,
        "evaluation_seed_range": [97_200_000, 97_200_799],
    })
    assert updated["seed_block_status"] == "consumed"
    assert updated["first_held_out_metric"]["mean_IAE"] == 12.5


def test_qualification_cannot_start_without_successful_design_dryrun(tmp_path):
    path = tmp_path / "seed-registry.json"
    _initialize(path)
    with pytest.raises(RuntimeError, match="successful design-only dry-run"):
        Registry.start_attempt(path)
    assert Registry.read_registry(path)["seed_block_status"] == "reserved"


def test_technical_failure_before_evaluation_does_not_consume_but_closes_attempt(tmp_path):
    path = tmp_path / "seed-registry.json"
    _initialize(path)
    Registry.record_dry_run(path, {
        "dry_run_id": "test", "status": "PASS", "seed_source": "design_only",
        "profile_count": 3,
    })
    Registry.start_attempt(path)
    failed = Registry.record_technical_failure(path, {
        "error_type": "RuntimeError", "held_out_metric_observed": False,
    })
    assert failed["seed_block_status"] == "reserved"
    assert failed["attempt_status"] == "TECHNICAL_FAILURE"
    with pytest.raises(RuntimeError, match="already started"):
        Registry.start_attempt(path)


def test_consumed_seed_block_cannot_be_reconsumed(tmp_path):
    path = tmp_path / "seed-registry.json"
    _initialize(path)
    Registry.record_dry_run(path, {
        "dry_run_id": "test", "status": "PASS", "seed_source": "design_only",
        "profile_count": 3,
    })
    Registry.start_attempt(path)
    metric = {"controller": "robust_pid", "mean_IAE": 1.0, "profile_count": 40,
              "evaluation_seed_range": [97_200_000, 97_200_799]}
    Registry.consume_after_metric(path, metric)
    with pytest.raises(RuntimeError, match="already been consumed"):
        Registry.consume_after_metric(path, metric)


def test_registry_create_only_and_atomic_json_updates(tmp_path):
    path = tmp_path / "seed-registry.json"
    _initialize(path)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _initialize(path)
    payload = Registry.read_registry(path)
    assert payload["seed_block_status"] == "reserved"
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert not path.with_name(path.name + ".write-lock").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_fingerprint_guard_rejects_identical_design_and_qualification_profile():
    profile = {"K": np.asarray([[1.0, 2.0]]), "class_id": np.asarray([[0, 1]])}
    with pytest.raises(RuntimeError, match="fingerprints overlap"):
        _assert_disjoint_profiles(profile, profile)


def test_attempt2_has_a_separate_dryrun_and_qualification_optimizer_range():
    ledger = Attempt2.seed_ledger()
    assert ledger["dry_run_optimizer"][0] > 96_210_003
    assert ledger["dry_run_optimizer"][1] < ledger["robust_optimizer"][0]
    assert ledger["dry_run_optimizer"][1] < ledger["individual_optimizer"][0]


def test_attempt2_freeze_includes_dryrun_evidence_and_registry():
    inputs = set(Attempt2.ATTEMPT2_FROZEN_INPUTS)
    assert "diagnostics/b5_attempt2_seed_registry_20261209.json" in inputs
    assert "diagnostics/b5_attempt2_prerun_manifest_20261209.json" in inputs
    assert "diagnostics/b5_attempt2_dry_run_run2_20261209.json" in inputs
    assert "docs/H4_B5_ATTEMPT_2_DRY_RUN_run2.md" in inputs
    assert "diagnostics/b5_attempt2_dry_run_run3_20261209.json" in inputs
    assert "docs/H4_B5_ATTEMPT_2_DRY_RUN_run3.md" in inputs
    assert "diagnostics/b5_attempt2_seed_registry_revision1_20261209.json" in inputs
    assert "diagnostics/b5_attempt2_dry_run_run4_20261209.json" in inputs
    assert "docs/H4_B5_ATTEMPT_2_DRY_RUN_run4.md" in inputs
    assert "docs/PREREGISTRATION_B5_ATTEMPT_2_AMENDMENT_1.md" in inputs
    assert "diagnostics/b5_attempt2_prerun_manifest_revision1_20261209.json" in inputs
    assert "diagnostics/b5_attempt2_seed_registry_revision2_20261209.json" in inputs
    assert "diagnostics/b5_attempt2_dry_run_run5_20261209.json" in inputs
    assert "docs/H4_B5_ATTEMPT_2_DRY_RUN_run5.md" in inputs


def test_configure_attempt2_does_not_mutate_base_frozen_inputs():
    code = (
        "from tools import qualify_b5_baseline_gap as base; "
        "from tools.qualify_b5_baseline_gap_attempt2 import configure_b5_module; "
        "before = tuple(base.FROZEN_INPUT_PATHS); "
        "configure_b5_module(); "
        "assert tuple(base.FROZEN_INPUT_PATHS) == before"
    )
    subprocess.run([sys.executable, "-c", code],
                   cwd=Path(__file__).resolve().parents[2], check=True,
                   capture_output=True, text=True)


def test_superseded_attempt2_reservation_must_have_no_qualification_metrics():
    registry = {
        "seed_block_status": "reserved",
        "attempt_status": "NOT_STARTED",
        "attempt_count": 0,
        "dry_runs": [{"seed_source": "design_only", "held_out_metrics_computed": False}],
    }
    assert Attempt2._validate_superseded_registry(registry) is registry
    consumed = dict(registry, seed_block_status="consumed")
    with pytest.raises(RuntimeError, match="reserved and unstarted"):
        Attempt2._validate_superseded_registry(consumed)
    observed = dict(registry, dry_runs=[{"seed_source": "design_only",
                                        "held_out_metrics_computed": True}])
    with pytest.raises(RuntimeError, match="held-out metrics"):
        Attempt2._validate_superseded_registry(observed)


def test_cmaes_smoke_budget_is_explicitly_infrastructure_only():
    assert _validate_cma_es_budget(2 * POPULATION, infrastructure_smoke=True) is None
    with pytest.raises(ValueError, match="exactly two"):
        _validate_cma_es_budget(3 * POPULATION, infrastructure_smoke=True)
    with pytest.raises(ValueError, match="preregistered"):
        _validate_cma_es_budget(2 * POPULATION)


@pytest.mark.parametrize("budget", [500, 1_000, 2_000])
def test_scientific_cmaes_budgets_remain_unchanged(budget):
    assert _validate_cma_es_budget(budget) is None
