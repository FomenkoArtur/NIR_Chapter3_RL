import numpy as np
import pytest

from h4_family_qualification import (_cluster_bootstrap, _paired_noise_interval,
                                     qualify_fopdt_family)
from h4_sanity import _gap_closure, _gap_closure_from_reference, _paired_profile_gap
import tools.identify_fopdt_parameters as identification
from tools.identify_fopdt_parameters import _ridge_predict, evaluate_parameter_recovery
from tools.run_h4_sanity import _read_qualification, _read_result


def test_clustered_qualification_bootstrap_uses_profile_clusters_and_ratio_of_means():
    rows = []
    for scenario in ("S1", "S2", "S3"):
        for index in range(8):
            expert = 1.0 + index * 0.01
            rows.append({"scenario": scenario, "IAE_fixed_PI": 2.0 * expert,
                         "IAE_expert": expert})

    result = _cluster_bootstrap(rows, resamples=1200, seed=17)

    assert result["difference_lower_95_one_sided"] > 0.0
    assert result["ratio_lower_95_one_sided"] == pytest.approx(2.0)
    assert "profile cluster" in result["bootstrap_unit"]


def test_per_profile_noise_interval_is_paired_and_deterministic():
    fixed = np.array([3.0, 3.1, 2.9, 3.05])
    expert = np.array([1.5, 1.55, 1.45, 1.52])

    first = _paired_noise_interval(fixed, expert, seed=32)
    second = _paired_noise_interval(fixed, expert, seed=32)

    assert first == second
    assert first["gap_ci95"][0] > 0.0
    assert first["ratio_ci95"][0] > 1.5


def test_ridge_recovers_a_synthetic_linear_parameter_from_history_features():
    rng = np.random.default_rng(42)
    train_x = rng.normal(size=(80, 12))
    test_x = rng.normal(size=(20, 12))
    coefficients = rng.normal(size=12)
    train_y = train_x @ coefficients + 0.3
    test_y = test_x @ coefficients + 0.3

    predicted = _ridge_predict(train_x, train_y, test_x, alpha=1e-8)

    assert np.sqrt(np.mean((predicted - test_y) ** 2)) < 1e-5


def test_existing_closure_keeps_registered_zero_action_formula_and_exposes_parts():
    zero = [{"IAE": 10.0, "diverged": False}]
    expert = [{"IAE": 7.0, "diverged": False}]
    policy = [{"IAE": 5.5, "diverged": False}]

    result = _gap_closure(zero, expert, policy)

    assert result["defined"] is True
    assert result["numerator_IAE"] == pytest.approx(4.5)
    assert result["denominator_IAE"] == pytest.approx(3.0)
    assert result["value"] == pytest.approx(1.5)


def test_family_closure_uses_the_fixed_pid_to_expert_gap_without_changing_threshold():
    fixed = [{"IAE": 12.0, "diverged": False}, {"IAE": 10.0, "diverged": False}]
    expert = [{"IAE": 6.0, "diverged": False}, {"IAE": 5.0, "diverged": False}]
    policy = [{"IAE": 8.0, "diverged": False}, {"IAE": 7.0, "diverged": False}]

    result = _gap_closure_from_reference(fixed, expert, policy, "fixed_base_PI")

    assert result["reference_controller"] == "fixed_base_PI"
    assert result["numerator_IAE"] == pytest.approx(3.5)
    assert result["denominator_IAE"] == pytest.approx(5.5)
    assert result["value"] == pytest.approx(3.5 / 5.5)


def test_family_profile_gap_uses_same_sensor_seeds_for_paired_interval():
    fixed = [{"sensor_seed": seed, "IAE": 2.0 + seed / 1000.0} for seed in range(4)]
    expert = [{"sensor_seed": seed, "IAE": 1.0 + seed / 1000.0} for seed in range(4)]

    result = _paired_profile_gap(fixed, expert, seed=7)

    assert result["defined"] is True
    assert result["paired_noise_replicates"] == 4
    assert result["gap_ci95"][0] > 0.9
    assert result["ratio_ci95"][0] > 1.9


@pytest.mark.parametrize("level", (0, 1))
def test_parameter_identifiability_reports_heldout_channel_metrics(level, monkeypatch):
    rng = np.random.default_rng(42 + level)
    features = rng.normal(size=(40, 16))
    targets = {
        "K": rng.normal(size=(40, 8)),
        "tau": rng.normal(size=(40, 8)),
        "theta": rng.uniform(0.5, 3.0, size=(40, 8)),
    }
    fake_env = type("FakeEnv", (), {"profile_hashes": [f"profile-{i}" for i in range(40)]})()
    monkeypatch.setattr(identification, "collect_probe_history",
                        lambda *_args, **_kwargs: (features, targets, fake_env))
    result = evaluate_parameter_recovery(level, profiles=40, seed=64_221_000 + level)

    assert result["status"] == "diagnostic_only"
    assert set(result["metrics"]) == {"K", "tau", "theta"}
    assert all(len(channels) == 8 for channels in result["metrics"].values())
    assert all(np.isfinite(metric["rmse_transformed"])
               for channels in result["metrics"].values() for metric in channels.values())
    assert result["probe"]["actuator_limits_respected"] is True


def test_sequential_sanity_guards_require_passing_and_registry_matched_artifacts(tmp_path):
    qualification = {"schema": "h4-fopdt-family-qualification-v1", "level": 0,
                     "status": "FAIL", "expert_registry_sha256": "registry"}
    qualification_path = tmp_path / "qualification.json"
    qualification_path.write_text(__import__("json").dumps(qualification), encoding="utf-8")
    with pytest.raises(ValueError, match="not qualified"):
        _read_qualification(qualification_path, 0, "registry")

    previous = {"level": 0, "status": "STOP_FAMILY_FAIL",
                "expert_registry_sha256": "registry"}
    previous_path = tmp_path / "previous.json"
    previous_path.write_text(__import__("json").dumps(previous), encoding="utf-8")
    with pytest.raises(ValueError, match="did not pass"):
        _read_result(previous_path, 0, "registry")


def test_level_one_baseline_qualification_requires_all_level_zero_sanity_gates():
    with pytest.raises(ValueError, match="level-1 family qualification is blocked"):
        qualify_fopdt_family({"registry_sha256": "frozen"}, level=1)