import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import c1_g0 as G0
from tools import qualify_c1_g0 as G0Runner


def _row(index, fixed_iae=2.0, tuned_iae=1.5, divergence=False) -> dict[str, Any]:
    return {
        "profile_index": index,
        "fixed": {"primary_iae": fixed_iae},
        "profile_tuned": {"primary_iae": tuned_iae, "divergence": divergence},
    }


def test_g0_seed_ledger_and_per_profile_allocations_are_disjoint():
    assert G0.validate_seed_ledger()
    tuning = np.concatenate([G0.qualification_tuning_seeds(i).ravel()
                             for i in range(G0.PROFILE_COUNT)])
    evaluation = np.concatenate([G0.qualification_evaluation_seeds(i).ravel()
                                 for i in range(G0.PROFILE_COUNT)])
    assert len(np.unique(tuning)) == G0.PROFILE_COUNT * 5
    assert len(np.unique(evaluation)) == G0.PROFILE_COUNT * 20
    assert not np.intersect1d(tuning, evaluation).size
    assert tuning.min() >= G0.SEED_LEDGER["qualification_tuning_noise"][0]
    assert evaluation.max() <= G0.SEED_LEDGER["qualification_evaluation_noise"][1]


def test_g0_profile_fingerprint_is_stable_and_sensitive_to_values():
    profile = {"a": np.array([[1.0, 2.0]]), "b": np.array([3], dtype=np.int64)}
    assert G0.profile_fingerprint(profile) == G0.profile_fingerprint(
        {"b": profile["b"].copy(), "a": profile["a"].copy()})
    changed = {key: value.copy() for key, value in profile.items()}
    changed["a"][0, 0] += 1.0
    assert G0.profile_fingerprint(profile) != G0.profile_fingerprint(changed)


def test_g0_atomic_json_and_text_refuse_overwrite(tmp_path):
    json_path = tmp_path / "record.json"
    text_path = tmp_path / "report.md"
    G0.atomic_write_json(json_path, {"status": "reserved"}, create_only=True)
    G0.atomic_write_text(text_path, "frozen\n", create_only=True)
    with pytest.raises(FileExistsError):
        G0.atomic_write_json(json_path, {"status": "consumed"}, create_only=True)
    with pytest.raises(FileExistsError):
        G0.atomic_write_text(text_path, "changed\n", create_only=True)


def test_g0_registry_consumption_recovery_is_fail_closed():
    reserved = {
        "seed_block_status": "reserved",
        "attempt_status": "RUNNING",
        "attempt_count": 1,
        "evaluation_metrics_computed": False,
        "evaluation_profile_rows_saved": 0,
    }
    with pytest.raises(RuntimeError, match="does not reflect"):
        G0.reconcile_evaluation_registry(reserved, 1, repair_partial=False)
    repaired = G0.reconcile_evaluation_registry(reserved, 1, repair_partial=True)
    assert repaired["seed_block_status"] == "consumed"
    assert repaired["evaluation_metrics_computed"] is True
    assert repaired["evaluation_profile_rows_saved"] == 1
    assert G0.reconcile_evaluation_registry(repaired, 1) == repaired


def test_g0_aggregate_requires_full_block_and_uses_profile_clusters():
    rows = [_row(index) for index in range(G0.PROFILE_COUNT)]
    comparison = G0.aggregate_g0(rows, bootstrap_replicates=1000)
    assert comparison["status"] == "PASS"
    assert comparison["ratio_of_means_fixed_over_profile_tuned"] == pytest.approx(4.0 / 3.0)
    assert comparison["profile_cluster_bootstrap_one_sided_95_lcb"] == pytest.approx(4.0 / 3.0)
    with pytest.raises(ValueError, match="requires all"):
        G0.aggregate_g0(rows[:-1], bootstrap_replicates=10)


def test_g0_matched_pid_divergence_fails_even_when_ratio_passes():
    rows = [_row(index, divergence=(index == 0)) for index in range(G0.PROFILE_COUNT)]
    comparison = G0.aggregate_g0(rows, bootstrap_replicates=1000)
    assert comparison["status"] == "FAIL"
    assert comparison["profile_tuned_divergence_count"] == 1


def test_g0_matched_divergence_with_nonfinite_iae_is_fail_not_silent_undefined():
    rows = [_row(index) for index in range(G0.PROFILE_COUNT)]
    rows[0]["profile_tuned"].update(primary_iae=None, divergence=True)
    comparison = G0.aggregate_g0(rows, bootstrap_replicates=1000)
    assert comparison["status"] == "FAIL"
    assert comparison["profile_tuned_divergence_count"] == 1


def test_c1_g0_runner_cli_imports_without_reading_qualification_data():
    root = Path(__file__).resolve().parents[2]
    runner = root / "tools" / "qualify_c1_g0.py"
    result = subprocess.run([sys.executable, str(runner), "--help"], cwd=root,
                            capture_output=True, text=True, check=True)
    assert "One-use, resumable C1 G0" in result.stdout


def test_c1_g0_freeze_input_list_is_unique_and_runner_uses_protocol_profile_count():
    assert len(G0Runner.FROZEN_INPUTS) == len(set(G0Runner.FROZEN_INPUTS))
    assert G0Runner.G0.PROFILE_COUNT == 200