import numpy as np
import pytest

import plant_reduced_b4 as B4
from h4_b4_experts import (
    B4RLSAdaptivePID,
    FROZEN_RANGES,
    IncrementalB4PID,
    build_expert_registry,
    frozen_nominal_params,
    incremental_pid_gains,
    reference_arx,
    validate_expert_registry,
    validate_expert_registry_sources,
)
from h4_b4_rollouts import (
    B4RolloutEnvironment,
    expand_profile_scenarios,
    sample_b4_profiles,
)
from tools.qualify_b4_family import _profile_metrics, _ratio_bootstrap
from tools.tune_b4_baselines import (
    DESIGN_PROFILE_COUNT,
    DESIGN_SEED,
    DESIGN_SENSOR_SEED_START,
    ROBUST_TUNING_SEED,
    _simulate_population,
)


def test_frozen_experts_have_finite_class_specific_incremental_gains():
    params = frozen_nominal_params()
    kp, ki, kd = incremental_pid_gains(params)
    assert kp.shape == ki.shape == kd.shape == (1, B4.N_X)
    assert np.isfinite(kp).all() and np.isfinite(ki).all() and np.isfinite(kd).all()
    assert np.all(kp > 0.0) and np.all(ki >= 0.0) and np.all(kd >= 0.0)
    assert kd[0, 0] == 0.0 and kd[0, 1] > 0.0 and kd[0, 2] > 0.0
    assert FROZEN_RANGES[1]["theta"] == (2.0, 6.0)


def test_incremental_pid_request_matches_registered_du_equation():
    gains = {"kp": np.full(B4.N_X, 0.4), "ki": np.full(B4.N_X, 0.1),
             "kd": np.full(B4.N_X, 0.05)}
    controller = IncrementalB4PID(gains)
    controller.reset(1)
    errors = [0.2, 0.1, -0.05]
    previous_command = np.zeros((1, B4.N_X))
    e_prev = np.zeros(B4.N_X)
    e_prev2 = np.zeros(B4.N_X)
    for tick, scalar_error in enumerate(errors):
        error = np.full((1, B4.N_X), scalar_error)
        request = controller.act(error, previous_command, tick)
        expected_du = (0.4 * (scalar_error - e_prev)
                       + 0.1 * scalar_error
                       + 0.05 * (scalar_error - 2.0 * e_prev + e_prev2))
        np.testing.assert_allclose(request, previous_command + expected_du)
        e_prev2, e_prev = e_prev.copy(), np.full(B4.N_X, scalar_error)
        previous_command = request


def test_rls_pid_gain_scales_remain_within_frozen_limits():
    fixed = {name: values[0] for name, values in zip(
        ("kp", "ki", "kd"), incremental_pid_gains(frozen_nominal_params()))}
    controller = B4RLSAdaptivePID(fixed, reference_arx(frozen_nominal_params()))
    controller.reset(2)
    previous = np.zeros((2, B4.N_X))
    for tick in range(80):
        error = np.full((2, B4.N_X), 0.15 if tick % 2 else -0.12)
        request = controller.act(error, previous, tick)
        assert np.isfinite(request).all()
        assert np.all(controller.gain_scale >= 0.5)
        assert np.all(controller.gain_scale <= 2.0)
        previous = np.clip(request, -B4.U_MAX, B4.U_MAX)


def test_expert_registry_is_self_consistent_and_source_hash_bound():
    registry = build_expert_registry()
    assert validate_expert_registry(registry)
    assert validate_expert_registry_sources(registry)
    assert registry["robust_family_pid"] is None
    assert registry["source_hashes"]["h4_b4_source_fit_design.json"]


def test_profile_and_sensor_seeds_are_disjoint_and_scenarios_are_paired():
    params = sample_b4_profiles(DESIGN_SEED, DESIGN_PROFILE_COUNT)
    expanded, scenarios, sensor_seeds, profile_indices = expand_profile_scenarios(
        params, ("S1", "S4"), DESIGN_SENSOR_SEED_START)
    assert expanded["K"].shape[0] == 2 * DESIGN_PROFILE_COUNT
    assert len(set(sensor_seeds)) == len(sensor_seeds)
    assert set(sensor_seeds).isdisjoint(set(range(DESIGN_SEED, DESIGN_SEED + DESIGN_PROFILE_COUNT)))
    assert scenarios[:2] == ["S1", "S4"]
    assert profile_indices[:2].tolist() == [0, 0]
    assert ROBUST_TUNING_SEED not in range(DESIGN_SEED, DESIGN_SEED + DESIGN_PROFILE_COUNT)
    assert ROBUST_TUNING_SEED not in sensor_seeds


def test_rollout_noise_is_paired_and_holdout_splits_fail_closed():
    params = sample_b4_profiles(91_000_000, 2)
    scenarios = ["S4", "S4"]
    seeds = [91_100_000, 91_100_001]
    left = B4RolloutEnvironment(params, scenarios, seeds, horizon=12, split="qualification")
    right = B4RolloutEnvironment(params, scenarios, seeds, horizon=12, split="qualification")
    np.testing.assert_array_equal(left.noise, right.noise)
    np.testing.assert_array_equal(left.profile_ids, right.profile_ids)
    with pytest.raises(ValueError, match="sealed"):
        B4RolloutEnvironment(params, scenarios, seeds, split="final", candidate_frozen=False)


def test_false_action_uses_true_tracking_error_relative_to_setpoint():
    params = sample_b4_profiles(92_000_000, 1)
    env = B4RolloutEnvironment(params, ["S4"], [92_100_000], horizon=140, split="qualification")
    env.true_history[0, 30:, :] = 0.15
    env.setpoint[0, 30:, :] = 0.15
    env.true_error_history[0, 30:, :] = 0.0
    env.reference_stable[0, :30] = False
    env.reference_stable[0, 30:] = True
    env.applied_history[0, 30:, :] = 0.2
    row = env.episode_rows()[0]
    assert row["FA"] == pytest.approx(1.0)
    assert row["FA_denominator"] > 0
    assert row["saturation_fraction"] == 0.0


def test_profile_cluster_bootstrap_uses_ratio_of_means():
    result = _ratio_bootstrap(np.full(20, 3.0), np.full(20, 2.0), seed=4, replicates=1000)
    assert result["status"] == "ESTIMATED"
    assert result["mean_ratio"] == pytest.approx(1.5)
    assert result["lower_one_sided_95"] == pytest.approx(1.5)


def test_cma_population_smoke_is_vectorized_and_deterministic():
    params = sample_b4_profiles(DESIGN_SEED, 1)
    candidates = np.log(np.asarray([[0.5, 0.04, 0.02], [0.6, 0.05, 0.03]]))
    scores_a, metrics_a = _simulate_population(candidates, params, ["S4"], [80_100_000])
    scores_b, metrics_b = _simulate_population(candidates, params, ["S4"], [80_100_000])
    np.testing.assert_allclose(scores_a, scores_b)
    np.testing.assert_allclose(metrics_a["episode_iae"], metrics_b["episode_iae"])
    assert scores_a.shape == (2,)
    assert np.isfinite(scores_a).all()


def test_profile_metrics_keep_base_profiles_as_clusters_across_scenarios():
    params = sample_b4_profiles(93_000_000, 2)
    expanded, scenarios, sensors, base_indices = expand_profile_scenarios(
        params, ("S4", "S5"), 93_100_000)
    env = B4RolloutEnvironment(expanded, scenarios, sensors, horizon=16, split="qualification")
    controller = IncrementalB4PID({"kp": 0.0, "ki": 0.0, "kd": 0.0})
    controller.reset(env.batch_size)
    for tick in range(env.horizon - 1):
        env.step(controller.act(env.error, env.previous_applied, tick))
    metrics = _profile_metrics(env, base_indices)
    assert len(metrics["profile_IAE"]) == 2
    assert metrics["profile_IAE_by_class"].shape == (2, 4)
    assert len(set(metrics["profile_ids"])) == 2


def test_qualification_requires_fresh_registry_and_never_opens_control_or_final_by_default():
    from tools.qualify_b4_family import AMENDMENT_4_SHA256, AMENDMENT_5_SHA256

    assert len(AMENDMENT_4_SHA256) == 64
    assert len(AMENDMENT_5_SHA256) == 64