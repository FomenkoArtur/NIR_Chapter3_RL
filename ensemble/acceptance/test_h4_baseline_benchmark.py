import numpy as np
import pytest

import h4_baselines as B
import plant_fopdt as F
from tools import benchmark_h4_baselines as study


def test_scenario_bank_has_fixed_channels_and_events():
    bank = study.scenario_bank(horizon=20, start=5)
    assert tuple(bank) == study.SCENARIOS
    assert [int(np.argmax(np.max(np.abs(bank[name][0]), axis=0))) if name != "S4" else None
            for name in study.SCENARIOS] == [0, 5, 7, None]
    assert all(value[0].shape == (20, F.N_X) for value in bank.values())


def test_episode_metrics_keep_true_measured_k_and_raw_alarm_separate():
    result = {
        "Y_TRUE": np.zeros((1, 12, F.N_X)),
        "Y_MEASURED": np.zeros((1, 12, F.N_X)),
        "U": np.zeros((1, 12, F.N_X)),
    }
    result["Y_MEASURED"][0, 3, 0] = 0.5
    metrics = study.episode_metrics(result, np.zeros((12, F.N_X)), start=0)
    assert metrics["K_true_raw_exit"] is False
    assert metrics["K_measured_raw_exit"] is True
    assert len(metrics["K_true"]) == len(metrics["K_measured"]) == 12
    assert metrics["FA"] == 0.0
    assert metrics["diverged"] is False


def test_small_paired_benchmark_is_reproducible_and_has_no_holdout_access():
    pytest.importorskip("cma")
    kwargs = dict(level=0, n_development=1, n_validation=1, seed=92, horizon=12,
                  start=4, cma_iterations=1, cma_population=4, mpc_horizon=2, mpc_iterations=2)
    first = study.run_baseline_benchmark(**kwargs)
    second = study.run_baseline_benchmark(**kwargs)
    assert first["schema"] == "h4-baseline-benchmark-v1"
    assert "final" not in first["split_policy"].lower()
    assert len(first["rows"]) == 6 * 4 * 2
    assert first["summary"] == second["summary"]
    assert [row["profile_sha256"] for row in first["rows"]] == [row["profile_sha256"] for row in second["rows"]]
    assert all(row["seed"] == row2["seed"] for row, row2 in zip(first["rows"], second["rows"]))
    assert all(np.isfinite(row["IAE"]) and row["max_abs_du"] <= 1.0 + 1e-12 for row in first["rows"])


def test_baseline_benchmark_rejects_full_double_as_implicit_fopdt():
    with pytest.raises(ValueError, match="levels 0/1"):
        study.run_baseline_benchmark(level=2)


def test_coupled_fopdt_benchmark_runs_the_six_baselines_on_paired_data():
    pytest.importorskip("cma")
    kwargs = dict(level=1, n_development=1, n_validation=1, seed=93, horizon=12,
                  start=4, cma_iterations=1, cma_population=4, mpc_horizon=2,
                  mpc_iterations=2)
    report = study.run_baseline_benchmark(**kwargs)
    expected = {
        "pid_nominal_fixed", "pid_unified_cmaes", "pid_retuned_matched",
        "rls_pid", "mpc_robust_ensemble", "mpc_matched",
    }
    assert report["level"] == 1
    assert {row["controller"] for row in report["rows"]} == expected
    assert len(report["rows"]) == len(expected) * len(study.SCENARIOS) * 2
    for scenario in study.SCENARIOS:
        scenario_rows = [row for row in report["rows"] if row["scenario"] == scenario]
        assert len({row["seed"] for row in scenario_rows}) == 2
        for seed in {row["seed"] for row in scenario_rows}:
            paired = [row for row in scenario_rows if row["seed"] == seed]
            assert {row["controller"] for row in paired} == expected
    assert all(np.isfinite(row["IAE"]) for row in report["rows"])
    assert all(row["max_abs_u"] <= 1.0 + 1e-12 for row in report["rows"])
    assert all(row["max_abs_du"] <= 1.0 + 1e-12 for row in report["rows"])
