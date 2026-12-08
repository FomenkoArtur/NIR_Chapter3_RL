import json
from pathlib import Path

import numpy as np
import torch

import plant_reduced as R
from h4_b3_experts import (
    SIMC_CONFIG,
    b3_expert_builder,
    b3_policy_factory,
    initialize_b3_incremental_pi,
)
from h4_b3_rollouts import B3ReducedRolloutEnvironment
from h4_experts import IncrementalReducedSIMCPIExpert
from h4_b3_experts import expert_registry_sha256
from h4_sanity import evaluate, run_level_sanity
from tools.qualify_b3_reduced_family import (
    DELAY_GRID_TICKS,
    QUALIFICATION_RATIO,
    _simulate,
    _passes_family_qualification,
    _fit_source_rows,
    _source_relative_bounds,
    qualify,
    sample_identified_profiles,
    simc_incremental_gains,
)
from tools.analyze_b3_fixed_pi_stability import (
    RESERVE_RADIUS,
    _screen_block,
    _screen_new_crossings,
    incremental_pi_closed_loop_matrix,
)


IDENTIFICATION = Path("diagnostics/h4_b3_reduced_model_identification_20261207_run4.json")


def _report():
    return json.loads(IDENTIFICATION.read_text(encoding="utf-8"))


def test_b3_family_profiles_are_deterministic_and_inside_fit_derived_bounds():
    report = _report()
    first, provenance, bounds = sample_identified_profiles(report, count=8, seed=64001, level=0)
    second, _, _ = sample_identified_profiles(report, count=8, seed=64001, level=0)

    assert provenance[0]["source_product"] in report["products"]
    assert np.array_equal(first["K"], second["K"])
    assert np.array_equal(first["theta"], second["theta"])
    assert np.all(first["K"] >= bounds["K"][:, 0])
    assert np.all(first["K"] <= bounds["K"][:, 1])
    assert np.all(first["T1"] >= bounds["T1"][:, 0])
    assert np.all(first["T1"] <= bounds["T1"][:, 1])
    assert np.all(first["T2"] >= bounds["T2"][:, 0])
    assert np.all(first["T2"] <= bounds["T2"][:, 1])
    assert np.all(first["theta"] >= bounds["theta"][:, 0])
    assert np.all(first["theta"] <= bounds["theta"][:, 1])
    for channel, row in enumerate(report["channel_summary"]):
        observed_gain = np.asarray(row["K_abs_observed"], dtype=float)
        assert bounds["K"][channel, 0] == np.min(observed_gain) / 2.0
        assert bounds["K"][channel, 1] == np.max(observed_gain) * 2.0
    assert np.allclose(first["coupling"], np.eye(R.N_X)[None, :, :])
    assert np.all(first["sensor_std"] > 0.0)
    assert np.all(np.isfinite(simc_incremental_gains(first)[0]))
    assert np.all(np.isfinite(simc_incremental_gains(first)[1]))


def test_b3_level_one_profiles_respect_identified_coupling_bound():
    params, _, _ = sample_identified_profiles(_report(), count=8, seed=64002, level=1)
    offdiag = params["coupling"].copy()
    indices = np.arange(R.N_X)
    offdiag[:, indices, indices] = 0.0

    assert np.allclose(np.diagonal(params["coupling"], axis1=1, axis2=2), 1.0)
    assert np.all(np.abs(offdiag).sum(axis=2) <= R.MAX_COUPLING_ROW_SUM + 1e-10)


def test_b3_design_ranges_expand_gain_and_delay_more_than_time_constants():
    report = _report()
    _, _, bounds = sample_identified_profiles(
        report, count=8, seed=64002, level=0, expansion_factor=None,
        k_expansion_factor=3.0, tau_expansion_factor=1.5, theta_expansion_factor=3.0)
    summary = report["channel_summary"]

    for channel, row in enumerate(summary):
        gains = np.asarray(row["K_abs_observed"], dtype=float)
        assert bounds["K"][channel, 0] == np.min(gains) / 3.0
        assert bounds["K"][channel, 1] == np.max(gains) * 3.0
        for key in ("T1", "T2"):
            observed = np.asarray(row[f"{key}_observed_range"], dtype=float)
            assert bounds[key][channel, 0] == observed[0] / 1.5
            assert bounds[key][channel, 1] == observed[1] * 1.5
        delay = np.asarray(row["theta_observed_range"], dtype=float)
        assert bounds["theta"][channel, 0] == delay[0] / 3.0
        expected_theta_high = delay[1] * 3.0 if delay[1] > 0.0 else DELAY_GRID_TICKS * 3.0
        assert bounds["theta"][channel, 1] == min(R.MAX_DELAY, expected_theta_high)


def test_b3_source_relative_ranges_are_limited_around_each_identified_profile():
    report = _report()
    params, provenance, _ = sample_identified_profiles(
        report, count=20, seed=64003, level=0, expansion_factor=None,
        k_expansion_factor=3.0, tau_expansion_factor=1.5, theta_expansion_factor=3.0,
        range_mode="source_relative")

    for index, source in enumerate(provenance):
        base = R.product_params(source["source_product"], B=1, level=0,
                                identification=report,
                                regime_tick=source["source_operating_tick"])
        limits = {key: np.asarray(value, dtype=float)
                  for key, value in source["parameter_bounds"].items()}
        for key, factor in (("K", 3.0), ("T1", 1.5), ("T2", 1.5)):
            center = base[key][0]
            assert np.allclose(limits[key][:, 0], center / factor)
            assert np.allclose(limits[key][:, 1], center * factor)
            assert np.all(params[key][index] >= limits[key][:, 0])
            assert np.all(params[key][index] <= limits[key][:, 1])
        center_theta = base["theta"][0]
        expected_high = np.where(center_theta == 0.0, DELAY_GRID_TICKS * 3.0,
                                 np.minimum(R.MAX_DELAY, center_theta * 3.0))
        expected_low = np.where(center_theta == 0.0, 0.0, center_theta / 3.0)
        assert np.allclose(limits["theta"][:, 0], expected_low)
        assert np.allclose(limits["theta"][:, 1], expected_high)
        assert np.all(params["theta"][index] >= limits["theta"][:, 0])
        assert np.all(params["theta"][index] <= limits["theta"][:, 1])


def test_b3_zero_delay_floor_sensitivity_is_applied_only_at_zero_boundary():
    report = _report()
    observed_zero_boundary = False
    for floor in (0.0, 0.25, 0.5):
        _, provenance, _ = sample_identified_profiles(
            report, count=8, seed=640031, level=0, expansion_factor=None,
            k_expansion_factor=3.0, tau_expansion_factor=1.0,
            theta_expansion_factor=3.0, range_mode="source_relative",
            theta_zero_floor_ticks=floor)
        for source in provenance:
            base = R.product_params(source["source_product"], B=1, level=0,
                                    identification=report,
                                    regime_tick=source["source_operating_tick"])
            center = np.asarray(base["theta"], dtype=float)[0]
            limits = np.asarray(source["parameter_bounds"]["theta"], dtype=float)
            zero = center == 0.0
            if zero.any():
                observed_zero_boundary = True
                assert np.allclose(limits[zero, 0], 0.0)
                assert np.allclose(limits[zero, 1], floor * 3.0)
            assert np.allclose(limits[~zero, 0], center[~zero] / 3.0)
            assert np.allclose(limits[~zero, 1],
                               np.minimum(R.MAX_DELAY, center[~zero] * 3.0))

    assert observed_zero_boundary


def test_b3_source_relative_zero_delay_floor_is_explicit_and_sensitivity_is_monotone():
    report = _report()
    source = None
    for product, tick, _ in _fit_source_rows(report):
        candidate = R.product_params(product, B=1, level=0,
                                     identification=report, regime_tick=tick)
        if np.any(np.asarray(candidate["theta"])[0] == 0.0):
            source = (product, tick, np.asarray(candidate["theta"])[0] == 0.0)
            break
    assert source is not None
    product, tick, zero_mask = source
    assert zero_mask.any()

    limits = []
    for floor in (0.0, 0.25, 0.5):
        bounds = _source_relative_bounds(
            report, product, tick, 0, k_factor=3.0, tau_factor=1.0,
            theta_factor=3.0, theta_zero_floor_ticks=floor)
        limits.append(bounds["theta"])

    assert np.all(limits[0][zero_mask, 1] == 0.0)
    assert np.allclose(limits[1][zero_mask, 1], 0.75)
    assert np.allclose(limits[2][zero_mask, 1], 1.5)
    assert np.all(limits[0][zero_mask, 1] <= limits[1][zero_mask, 1])
    assert np.all(limits[1][zero_mask, 1] <= limits[2][zero_mask, 1])


def test_b3_source_relative_zero_delay_floor_is_configurable_before_expansion():
    report = _report()
    samples = {}
    for floor in (0.0, 0.25, 0.5):
        _, provenance, _ = sample_identified_profiles(
            report, count=100, seed=64900000, level=0, expansion_factor=None,
            k_expansion_factor=3.0, tau_expansion_factor=1.0,
            theta_expansion_factor=3.0, range_mode="source_relative",
            theta_zero_floor_ticks=floor)
        samples[floor] = provenance

    zero_fit_cases = []
    for item in samples[0.25]:
        base = R.product_params(item["source_product"], B=1, level=0,
                                identification=report,
                                regime_tick=item["source_operating_tick"])
        zero_channels = np.flatnonzero(np.asarray(base["theta"])[0] == 0.0)
        if zero_channels.size:
            zero_fit_cases.append((item, zero_channels))

    assert zero_fit_cases
    by_source = {
        floor: {(item["source_product"], item["source_operating_tick"]): item
                for item in provenance}
        for floor, provenance in samples.items()
    }
    for source, channels in zero_fit_cases:
        key = (source["source_product"], source["source_operating_tick"])
        for floor, expanded_upper in ((0.0, 0.0), (0.25, 0.75), (0.5, 1.5)):
            bounds = np.asarray(by_source[floor][key]["parameter_bounds"]["theta"])
            assert np.all(bounds[channels, 0] == 0.0)
            assert np.allclose(bounds[channels, 1], expanded_upper)


def test_b3_rollout_uses_the_same_source_relative_family_sampler():
    report = _report()
    seed = 64004
    expected, _, _ = sample_identified_profiles(
        report, count=4, seed=seed, level=0, expansion_factor=None,
        k_expansion_factor=3.0, tau_expansion_factor=1.0,
        theta_expansion_factor=3.0, range_mode="source_relative")
    env = B3ReducedRolloutEnvironment(
        0, 4, seed, adr_progress=1.0, horizon=40, split="train", identification=report,
        scenario_names=["S1", "S2", "S3", "S4"], range_mode="source_relative")

    assert env.expansion_factors == {"K": 3.0, "T1_T2": 1.0, "theta": 3.0}
    for key in ("K", "T1", "T2", "theta"):
        assert np.array_equal(env.params[key], expected[key])


def test_b3_analytic_incremental_pi_matrix_and_profile_screen_are_finite():
    matrices = [incremental_pi_closed_loop_matrix(
        K=1.2, T1=2.0, T2=8.0, theta=theta, kp=0.4, ki=0.05)
        for theta in (1.5, R.MAX_DELAY)]
    eigenvalues = [np.linalg.eigvals(matrix) for matrix in matrices]
    summary = _screen_block(np.asarray([[0.98, 0.97], [1.01, 0.98]]), RESERVE_RADIUS)

    assert all(matrix.shape == (2 + R.N_HISTORY + 2, 2 + R.N_HISTORY + 2)
               for matrix in matrices)
    assert all(np.isfinite(matrix).all() for matrix in matrices)
    assert all(np.isfinite(values).all() for values in eigenvalues)
    assert summary["outside_reserve_profiles"] == 1
    assert summary["linearly_unstable_profiles"] == 1


def test_b3_analytic_screen_distinguishes_new_margin_loss_from_existing_violation():
    baseline = np.asarray([[1.1, 0.5], [0.5, 0.5]])
    candidate = np.asarray([[1.2, 1.0], [0.5, 1.0]])
    summary = _screen_new_crossings(candidate, baseline, RESERVE_RADIUS)

    assert summary["baseline_profiles_with_any_channel_outside_reserve"] == 1
    assert summary["profiles_with_at_least_one_baseline_stable_channel"] == 2
    assert summary["profiles_newly_crossing_reserve"] == 2
    assert summary["new_crossing_fraction_all_profiles"] == 1.0


def test_b3_qualification_uses_only_registered_ratio_and_expert_divergence_gates():
    interval = {"ratio_lower_95_one_sided": QUALIFICATION_RATIO,
                "gap_ci95": [-100.0, -50.0]}

    assert _passes_family_qualification(interval, expert_divergent_profiles=0)
    assert not _passes_family_qualification(
        {**interval, "ratio_lower_95_one_sided": QUALIFICATION_RATIO - 0.001}, 0)
    assert not _passes_family_qualification(interval, expert_divergent_profiles=1)


def test_b3_analytic_pi_matrix_matches_reduced_plant_step():
    K, T1, T2, theta, kp, ki = 1.2, 2.0, 8.0, 1.5, 0.4, 0.05
    matrix = incremental_pi_closed_loop_matrix(K, T1, T2, theta, kp, ki)
    state = np.linspace(-0.2, 0.3, matrix.shape[0])
    process = R.product_params("nominal", B=1)
    process["K"][0, 0] = K
    process["T1"][0, 0] = T1
    process["T2"][0, 0] = T2
    process["theta"][0, 0] = theta
    plant_state = np.zeros((1, R.N_S), dtype=float)
    plant_state[0, 0] = state[0]
    plant_state[0, R.N_X] = state[1]
    history_indices = 2 * R.N_X + np.arange(R.N_HISTORY) * R.N_X
    plant_state[0, history_indices] = state[2:2 + R.N_HISTORY]
    measurement = R.outputs(plant_state, np.zeros((1, R.N_X)),
                            np.zeros((1, R.N_X)), 0.0, process)[0, 0]
    previous_command = state[2 + R.N_HISTORY]
    previous_error = state[3 + R.N_HISTORY]
    requested = previous_command + kp * (measurement - previous_error) + ki * measurement
    command = np.zeros((1, R.N_X), dtype=float)
    command[0, 0] = requested
    next_plant_state = R.advance(plant_state, command, np.zeros_like(command), 0.0, process)
    expected = np.concatenate((
        [next_plant_state[0, 0], next_plant_state[0, R.N_X]],
        next_plant_state[0, 2 * R.N_X:].reshape(R.N_HISTORY, R.N_X)[:, 0],
        [requested, measurement],
    ))

    assert np.allclose(matrix @ state, expected, rtol=1e-12, atol=1e-12)


def test_b3_reduced_simulation_is_finite_and_uses_incremental_pi_requests():
    params, _, _ = sample_identified_profiles(_report(), count=8, seed=64003, level=0)
    gains = simc_incremental_gains(params)
    iae, diverged, truth, applied = _simulate(params, {"kp": gains[0], "ki": gains[1]}, "S1", 64004, horizon=64)

    assert iae.shape == (8,)
    assert truth.shape == (8, 64, R.N_X)
    assert applied.shape == truth.shape
    assert np.isfinite(iae).all()
    assert np.isfinite(truth).all()
    assert np.isfinite(applied).all()
    assert not diverged.any()
    assert np.max(np.abs(applied)) <= 1.0 + 1e-12
    assert np.max(np.abs(np.diff(applied, axis=1))) <= 0.25 + 1e-12


def test_b3_baseline_qualification_is_baseline_only_and_profile_clustered():
    result = qualify(_report(), profiles_per_scenario=8, noise_replicates=2,
                     seed=64005, level=0, bootstrap_resamples=1000)

    assert result["network_loaded"] is False
    assert result["cnn_outcomes_evaluated"] is False
    assert result["profiles_per_scenario"] == 8
    assert result["family_expansion_factor"] == 2.0
    assert len(result["per_profile"]) == 24
    assert result["uncertainty"]["bootstrap_unit"].startswith("profile clusters")
    assert result["status"] in {"PASS", "FAIL"}


def test_b3_linear_policy_matches_incremental_expert_through_saturation_and_slew():
    report = _report()

    def environment(seed):
        env = B3ReducedRolloutEnvironment(
            0, 1, seed, horizon=80, split="train", profile_seed=64101,
            disturbance_seed=64102, sensor_seed=64103, scenario_names=["S1"],
            identification=report, range_mode="source_relative",
            k_expansion_factor=3.0, tau_expansion_factor=1.0,
            theta_expansion_factor=3.0, theta_zero_floor_ticks=0.25)
        env.params["sensor_std"][:] = 0.0
        env.params["sensor_ar"][:] = 0.0
        env.params["sensor_bias"][:] = 0.0
        env.params["sensor_quantization"][:] = 0.0
        env.disturbances[:] = 0.0
        env.disturbances[:, 35:, 0] = 5.0
        env._observe()
        return env

    expert_env, policy_env = environment(64104), environment(64104)
    expert = b3_expert_builder(expert_env, "expert")
    expert.reset(1)
    model = b3_policy_factory().double()
    initialize_b3_incremental_pi(model, expert)
    history = torch.zeros((1, 16, model.window), dtype=torch.float64)
    requested_history = []

    for tick in range(expert_env.horizon - 1):
        history = torch.roll(history, shifts=-1, dims=2)
        history[:, :R.N_X, -1] = torch.as_tensor(expert_env.measurement, dtype=history.dtype)
        history[:, R.N_X:, -1] = torch.as_tensor(expert_env.previous_applied, dtype=history.dtype)
        with torch.no_grad():
            policy_request = model.command(model(history)["mean"],
                                           torch.as_tensor(policy_env.previous_applied,
                                                           dtype=history.dtype))
        policy_request = policy_request.cpu().numpy()
        expert_request = expert.act(expert_env.measurement, tick,
                                    previous_command=expert_env.previous_applied)
        requested_history.append(expert_request.copy())
        assert np.allclose(policy_request, expert_request, rtol=0.0, atol=1e-6)
        expert_env.step(expert_request)
        policy_env.step(policy_request)

    expert_iae = float(np.abs(expert_env.true_history[:, :-1]).sum())
    policy_iae = float(np.abs(policy_env.true_history[:, :-1]).sum())
    assert abs(expert_iae - policy_iae) <= 1e-6
    assert np.allclose(expert_env.applied_history, policy_env.applied_history,
                       rtol=0.0, atol=1e-12)
    assert np.max(np.abs(requested_history)) > 1.0
    assert np.max(np.abs(expert_env.applied_history)) >= 1.0 - 1e-12
    assert np.max(np.abs(np.diff(expert_env.applied_history, axis=1))) >= 0.25 - 1e-12


def test_b3_incremental_expert_does_not_apply_actuator_limits_itself():
    params, _, _ = sample_identified_profiles(_report(), count=1, seed=64105, level=0)
    gains = {"kp": np.full((1, R.N_X), 3.0), "ki": np.full((1, R.N_X), 2.0)}
    expert = IncrementalReducedSIMCPIExpert(params, level=0, config=SIMC_CONFIG,
                                             fixed_gains=gains)
    expert.reset(1)
    request = expert.act(np.ones((1, R.N_X)), 0, previous_command=np.zeros((1, R.N_X)))

    assert np.all(np.abs(request) > 1.0)


def test_b3_setpoint_excitation_is_reference_only_and_produces_tracking_error():
    report = _report()

    def environment(seed, excitation):
        env = B3ReducedRolloutEnvironment(
            0, 1, seed, horizon=48, split="train", profile_seed=64106,
            disturbance_seed=64107, sensor_seed=64108, scenario_names=["S1"],
            setpoint_excitation=excitation, identification=report, expansion_factor=2.0)
        env.params["sensor_std"][:] = 0.0
        env.params["sensor_ar"][:] = 0.0
        env.params["sensor_bias"][:] = 0.0
        env.disturbances[:] = 0.0
        env._observe()
        return env

    excited, nominal = environment(64109, True), environment(64109, False)
    assert not np.array_equal(excited.x_star[:, 12:36], nominal.x_star[:, 12:36])
    for tick in range(24):
        excited.step(np.zeros((1, R.N_X)))
        nominal.step(np.zeros((1, R.N_X)))

    assert np.allclose(excited.state, nominal.state, rtol=0.0, atol=1e-12)
    assert np.max(np.abs(excited.true_history[:, 12:36])) > 0.05
    assert np.allclose(nominal.true_history[:, :24], 0.0, rtol=0.0, atol=1e-12)


def test_b3_sanity_evaluator_uses_reduced_incremental_expert_and_fails_closed():
    report = _report()
    registry = {"registry_sha256": expert_registry_sha256(report)}
    rows = evaluate(
        level=0, registry=registry, seed=64110, batch_size=1,
        scenario_names=["S1"], profile_seed=64111, disturbance_seed=64112,
        sensor_seed=64113, horizon=64, controller="expert", split="development",
        environment_factory=B3ReducedRolloutEnvironment,
        expert_builder=b3_expert_builder,
        environment_kwargs={"identification": report, "expansion_factor": 2.0})

    assert len(rows) == 1
    assert np.isfinite(rows[0]["IAE"])
    assert rows[0]["scenario"] == "S1"

    stopped = run_level_sanity(
        level=0, registry=registry, seed=64114,
        qualification={"status": "FAIL", "level": 0,
                       "expert_registry_sha256": registry["registry_sha256"]},
        environment_factory=B3ReducedRolloutEnvironment,
        expert_builder=b3_expert_builder,
        environment_kwargs={"identification": report, "expansion_factor": 2.0},
        model_factory=lambda: (_ for _ in ()).throw(AssertionError("learner must not be constructed")))
    assert stopped["status"] == "STOP_FAMILY_UNQUALIFIED"
