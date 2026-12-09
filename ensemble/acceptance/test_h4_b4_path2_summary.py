import pytest

from h4_b4_structural_fallback import tune_unified_robust_pid
from tools.summarize_b4_path2_qualification import build_summary


def test_one_use_path2_summary_preserves_baseline_failure_and_closed_splits():
    summary = build_summary()
    assert summary["status"] == "FAIL"
    assert summary["family_gate"]["fixed_pid_pass"] is True
    assert summary["family_gate"]["robust_pid_pass"] is False
    assert summary["family_gate"]["expert_zero_divergence_pass"] is True
    assert summary["holdout_access"]["control"] is False
    assert summary["holdout_access"]["final"] is False


def test_robust_pid_tuner_rejects_over_budget_before_any_rollout():
    with pytest.raises(ValueError, match="max_evaluations"):
        tune_unified_robust_pid(max_evaluations=1_001)