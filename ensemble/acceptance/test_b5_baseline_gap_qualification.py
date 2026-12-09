import numpy as np
import pytest

from tools.qualify_b5_baseline_gap import (
    BUDGETS,
    GATE_RATIO_LCB,
    PRIMARY_BUDGET,
    PRIMARY_RESTARTS,
    _bootstrap_ratio,
    _qualification_status,
    _individual_teacher_registry,
    _robust_optimizer_seed,
    _tuning_rollout_budget,
    _validate_log_population,
    _assert_disjoint_profiles,
    _validate_manifest_entries,
    FROZEN_INPUT_PATHS,
    seed_ledger,
    validate_seed_ledger,
)


def test_b5_seed_ledger_is_disjoint_and_has_registered_sizes():
    ledger = seed_ledger()
    assert validate_seed_ledger(ledger)
    assert ledger["design_profiles"][1] - ledger["design_profiles"][0] + 1 == 40
    assert ledger["qualification_profiles"][1] - ledger["qualification_profiles"][0] + 1 == 40
    assert ledger["held_out_evaluation_noise"][1] - ledger["held_out_evaluation_noise"][0] + 1 == 800


def test_b5_seed_ledger_rejects_overlap():
    ledger = seed_ledger()
    ledger["bootstrap"] = ledger["design_profiles"]
    with pytest.raises(ValueError, match="overlap"):
        validate_seed_ledger(ledger)


def test_b5_disjoint_profile_guard_compares_design_and_qualification_profiles():
    design = {"K": np.asarray([[1.0, 2.0], [3.0, 4.0]])}
    qualification = {"K": np.asarray([[5.0, 6.0]])}
    assert _assert_disjoint_profiles(design, qualification) is None
    with pytest.raises(RuntimeError, match="fingerprints overlap"):
        _assert_disjoint_profiles(design, {"K": design["K"].copy()})


def test_b5_manifest_must_freeze_every_qualification_input_once():
    entries = [{"path": path} for path in FROZEN_INPUT_PATHS]
    assert _validate_manifest_entries(entries) is None
    with pytest.raises(ValueError, match="missing frozen inputs"):
        _validate_manifest_entries(entries[:-1])
    with pytest.raises(ValueError, match="duplicate paths"):
        _validate_manifest_entries(entries + [entries[0]])


def test_profile_cluster_bootstrap_uses_ratio_of_means_and_is_reproducible():
    robust = np.asarray([3.0, 4.0, 8.0, 10.0])
    individual = np.asarray([1.0, 2.0, 4.0, 5.0])
    first = _bootstrap_ratio(robust, individual, seed=1_234_567, replicates=2_000)
    second = _bootstrap_ratio(robust, individual, seed=1_234_567, replicates=2_000)
    assert first == second
    assert first["ratio_of_means"] == pytest.approx(robust.mean() / individual.mean())
    assert first["profile_clusters"] == len(robust)
    assert first["lower_one_sided_95"] <= first["ratio_of_means"]


def test_profile_cluster_bootstrap_rejects_zero_denominator():
    with pytest.raises(ValueError, match="positive"):
        _bootstrap_ratio(np.asarray([1.0, 2.0]), np.asarray([0.0, 1.0]), seed=1, replicates=20)


def test_b5_restart_disagreement_is_undefined():
    primary = {"overall": {"lower_one_sided_95": 1.20}}
    restart_results = [
        {"overall": {"ratio_of_means": 1.10}},
        {"overall": {"ratio_of_means": 1.20}},
        {"overall": {"ratio_of_means": 1.30}},
    ]
    status, reason = _qualification_status(primary, restart_results, individual_divergences=0)
    assert status == "UNDEFINED"
    assert "straddle" in reason


def test_b5_primary_status_passes_only_with_bootstrap_margin():
    primary = {"overall": {"lower_one_sided_95": GATE_RATIO_LCB + 0.01}}
    restart_results = [
        {"overall": {"ratio_of_means": 1.20}},
        {"overall": {"ratio_of_means": 1.25}},
        {"overall": {"ratio_of_means": 1.30}},
    ]
    assert _qualification_status(primary, restart_results, 0)[0] == "PASS"
    primary["overall"]["lower_one_sided_95"] = GATE_RATIO_LCB - 0.01
    assert _qualification_status(primary, restart_results, 0)[0] == "FAIL"


def test_b5_individual_divergence_makes_baseline_gap_undefined():
    primary = {"overall": {"lower_one_sided_95": 2.0}}
    restart_results = [{"overall": {"ratio_of_means": 2.0}}] * PRIMARY_RESTARTS
    status, reason = _qualification_status(primary, restart_results, individual_divergences=1)
    assert status == "UNDEFINED"
    assert "diverged" in reason


def test_cmaes_population_requires_frozen_dimension_and_bounds():
    assert _validate_log_population(np.zeros((2, 24))).shape == (2, 24)
    with pytest.raises(ValueError, match="shape"):
        _validate_log_population(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="bounds"):
        _validate_log_population(np.full((1, 24), 100.0))


def test_robust_and_individual_budget_is_equal_in_rollout_units():
    assert BUDGETS == (500, 1_000, 2_000)
    assert PRIMARY_BUDGET == 1_000
    assert _tuning_rollout_budget(PRIMARY_BUDGET, 40, 5, PRIMARY_RESTARTS) == 600_000
    assert _robust_optimizer_seed(500, 0) != _robust_optimizer_seed(1_000, 0)
    assert _robust_optimizer_seed(1_000, 2) != _robust_optimizer_seed(2_000, 0)


def test_individual_teacher_registry_preserves_gains_and_provenance():
    profile_ids = ["profile-a"]
    class_ids = np.asarray([[0, 1, 2, 3, 0, 1, 2, 3]])
    gains = np.arange(24, dtype=float).reshape(3, 8) + 1.0
    fits = [{"gains": gains, "metadata": {
        "optimizer_seed": 95_300_001,
        "objective_evaluations": 1_000,
        "tuning_noise_seed_start": 95_100_000,
        "tuning_noise_seed_count": 5,
        "optimizer_config_sha256": "a" * 64,
        "best_tuning_objective": 12.5,
    }}]

    registry = _individual_teacher_registry(profile_ids, class_ids, fits)
    row = registry["profiles"][0]
    assert registry["simc_role"] == "secondary descriptive baseline only"
    assert row["profile_id"] == "profile-a"
    assert row["gains"]["kp"] == gains[0].tolist()
    assert row["gains"]["ki"] == gains[1].tolist()
    assert row["gains"]["kd"] == gains[2].tolist()
    assert row["optimizer_seed"] == 95_300_001
    assert row["tuning_noise_seed_count"] == 5
    assert row["optimizer_config_sha256"] == "a" * 64


def test_individual_teacher_registry_rejects_mismatched_profiles():
    with pytest.raises(ValueError, match="counts must match"):
        _individual_teacher_registry(["profile-a"], np.zeros((0, 8)), [])
