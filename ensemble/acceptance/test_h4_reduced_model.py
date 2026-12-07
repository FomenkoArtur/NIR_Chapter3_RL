import numpy as np
import pytest

import plant_equations as O
import plant_reduced as R
from tools.identify_reduced_model import (
    DELAY_GRID_TICKS,
    MAX_DELAY_TICKS,
    RESPONSE_TICKS,
    STEP_AMPLITUDE,
    VALIDATION_STEP_AMPLITUDE,
    _step_response,
    _step_response_matrix,
    fit_two_lag_step,
    identify_model,
    _theta_range,
)


def _zeros(batch=1):
    return np.zeros((batch, R.N_X), dtype=float)


def test_two_lag_fit_recovers_signed_gain_time_constants_and_fractional_delay():
    ticks = np.arange(RESPONSE_TICKS + 1, dtype=float)
    expected = {"K": -2.4, "T1": 2.25, "T2": 9.0, "theta": 1.5}
    response = _step_response(ticks, expected["K"], expected["T1"],
                              expected["T2"], expected["theta"])

    result = fit_two_lag_step(ticks, response)

    assert result["K"] == pytest.approx(expected["K"], abs=1e-5)
    assert result["T1"] == pytest.approx(expected["T1"], abs=1e-4)
    assert result["T2"] == pytest.approx(expected["T2"], abs=1e-4)
    assert result["theta"] == pytest.approx(expected["theta"], abs=1e-12)
    assert result["fit_rmse"] < 1e-7


def test_full_ode_step_response_design_is_paired_normalized_and_finite():
    ticks, response = _step_response_matrix(O.BASE_PRODUCT, 40)

    assert ticks.shape == (RESPONSE_TICKS + 1,)
    assert response.shape == (RESPONSE_TICKS + 1, R.N_X, R.N_X)
    assert np.isfinite(response).all()
    assert response[0].max() == pytest.approx(0.0, abs=1e-12)
    assert STEP_AMPLITUDE == 0.05
    assert MAX_DELAY_TICKS / DELAY_GRID_TICKS == pytest.approx(48)
    assert VALIDATION_STEP_AMPLITUDE == pytest.approx(STEP_AMPLITUDE / 2.0)


def test_identification_delay_expansion_is_capped_and_boundary_fit_is_marked():
    identified = identify_model(products=(O.BASE_PRODUCT,), operating_ticks=(100,))
    assert _theta_range([MAX_DELAY_TICKS, MAX_DELAY_TICKS]) == [MAX_DELAY_TICKS, MAX_DELAY_TICKS]
    summary = identified["channel_summary"]
    for channel in summary:
        assert channel["theta_expanded_range"][1] <= MAX_DELAY_TICKS
        assert channel["theta_identification_status"] in {"weak_boundary", "interior_fit"}
    assert summary[7]["theta_identification_status"] == "weak_boundary"
    heldout = identified["heldout_validation_summary"]
    assert heldout["regime_count"] == 1
    assert len(heldout["per_output"]) == R.N_X
    assert np.isfinite(heldout["overall_nrmse_median"])


def test_reduced_plant_has_changing_nominal_program_and_finite_state_api():
    params = R.product_params("nominal", B=2)
    x_star, states = R.nominal_program(params, 120, states=True)

    assert R.N_X == 8
    assert states.shape == (2, 120, R.N_S)
    assert x_star.shape == (2, 120, 8)
    assert np.isfinite(states).all() and np.isfinite(x_star).all()
    assert np.ptp(x_star[0, :, 6]) > 0.1
    assert np.ptp(x_star[0, :, 7]) > 0.1
    assert np.all(R.band(x_star) == 1.0)


def test_measurement_delay_interpolates_output_history():
    params = R.product_params("nominal", B=1)
    params["theta"][:] = 2.5
    state = R.initial_state(params)
    state[0, R.N_X:2 * R.N_X] = 100.0
    history = state[:, 2 * R.N_X:].reshape(1, R.N_HISTORY, R.N_X)
    history[0, 0, 0] = 10.0
    history[0, 1, 0] = 20.0
    history[0, 2, 0] = 30.0

    measured = R.outputs(state, _zeros(), _zeros(), 0, params)

    assert measured[0, 0] == pytest.approx(25.0)
    assert measured[0, 1] == pytest.approx(0.0)


def test_positive_control_reduces_positive_deviation_and_response_decays():
    params = R.product_params("nominal", B=1)
    state = R.initial_state(params)
    command = np.zeros((1, R.N_X))
    command[0, 0] = 0.4
    for tick in range(60):
        state = R.advance(state, command, _zeros(), tick, params)
    output = R.outputs(state, command, _zeros(), 60, params)
    assert output[0, 0] < -0.3

    state = R.initial_state(params)
    disturbance = np.zeros((1, R.N_X))
    disturbance[0, 0] = 0.5
    for tick in range(80):
        state = R.advance(state, _zeros(), disturbance, tick, params)
    response_at_plateau = R.outputs(state, _zeros(), disturbance, 80, params)[0, 0]
    for tick in range(80, 180):
        state = R.advance(state, _zeros(), _zeros(), tick, params)
    response_after_release = R.outputs(state, _zeros(), _zeros(), 180, params)[0, 0]
    nominal = R.nominal_program(params, 181)[0, 180, 0]
    assert response_at_plateau > 0.4
    assert abs(response_after_release - nominal) < 0.01


def test_reduced_model_linearization_is_strictly_stable():
    params = R.product_params("nominal", B=1)
    _, state_trajectory = R.nominal_program(params, 90, states=True)
    A, B, C = R.linearize(params, 70, state_trajectory[0, 70])

    assert A.shape == (R.N_S, R.N_S)
    assert B.shape == (R.N_S, R.N_X)
    assert C.shape == (R.N_X, R.N_S)
    assert np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(C).all()
    assert max(abs(np.linalg.eigvals(A))) < 1.0


def test_actuator_limits_are_applied_outside_the_plant():
    previous = np.zeros((1, R.N_X))
    requested = np.full_like(previous, 3.0)
    first = R.apply_actuator(requested, previous, u_max=1.0, du_max=0.2)
    second = R.apply_actuator(requested, first, u_max=1.0, du_max=0.2)

    assert np.allclose(first, 0.2)
    assert np.allclose(second, 0.4)
    assert np.max(np.abs(first)) <= 1.0
    assert np.max(np.abs(first - previous)) <= 0.2
    assert np.max(np.abs(second - first)) <= 0.2


def test_scenarios_are_bounded_and_include_silent_s4_and_furnace_s5():
    s1 = R.scenario_profile("S1", 140)
    s4 = R.scenario_profile("S4", 140)
    s5 = R.scenario_profile("S5", 140)

    assert np.all(np.diff(s1[:, 0]) >= -1e-12)
    assert np.allclose(s1[-1, 0], 0.35)
    assert np.count_nonzero(s4) == 0
    assert np.all(s5[:, 6] >= 0.0)
    assert np.allclose(s5[-1, 6], 0.25)
    with pytest.raises(KeyError):
        R.scenario_profile("S6", 140)


def test_level_one_coupling_is_diagonally_dominant_and_invalid_matrix_rejected():
    params = R.product_params("nominal", B=1)
    params["coupling"][0, 1, 0] = 0.2
    assert R.validate_params(params)
    params["coupling"][0, 1, 0] = 0.31
    with pytest.raises(ValueError, match="0.30"):
        R.validate_params(params)


def test_identified_product_parameters_load_and_level_zero_removes_coupling():
    channels = [{"K": -1.0 - channel, "T1": 2.0, "T2": 5.0, "theta": 1.0}
                for channel in range(R.N_X)]
    coupling = np.eye(R.N_X)
    coupling[0, 1] = 0.2
    report = {"products": {"profile-a": {"regimes": {"70": {
        "channels": channels,
        "control_polarity": [1.0] * R.N_X,
        "coupling_projected": coupling.tolist(),
    }}}}}

    level_zero = R.product_params("profile-a", B=2, level=0, identification=report)
    level_one = R.product_params("profile-a", B=2, level=1, identification=report)

    assert np.allclose(level_zero["K"], np.broadcast_to(np.arange(1.0, 9.0), (2, 8)))
    assert np.allclose(level_zero["coupling"], np.eye(8)[None])
    assert level_one["coupling"][0, 0, 1] == pytest.approx(0.2)


def test_reduced_model_numpy_and_torch_paths_match():
    torch = pytest.importorskip("torch")
    params_np = R.product_params("nominal", B=2)
    params_np["coupling"][:, 0, 1] = 0.1
    params_torch = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in params_np.items()}
    state_np = R.initial_state(params_np)
    state_torch = R.initial_state(params_torch, xp=torch)
    rng = np.random.default_rng(20261207)
    for tick in range(8):
        command = rng.uniform(-0.2, 0.2, (2, 8))
        disturbance = rng.uniform(-0.1, 0.1, (2, 8))
        output_np = R.outputs(state_np, command, disturbance, tick, params_np)
        output_torch = R.outputs(state_torch, torch.as_tensor(command), torch.as_tensor(disturbance),
                                 tick, params_torch, xp=torch)
        assert np.allclose(output_np, output_torch.numpy(), rtol=1e-12, atol=1e-12)
        state_np = R.advance(state_np, command, disturbance, tick, params_np)
        state_torch = R.advance(state_torch, torch.as_tensor(command), torch.as_tensor(disturbance),
                                tick, params_torch, xp=torch)
        assert np.allclose(state_np, state_torch.numpy(), rtol=1e-12, atol=1e-12)


def test_reduced_parameter_randomization_is_seeded_and_respects_bounds():
    params = R.product_params("nominal", B=10)
    first = R.randomize(params, np.random.default_rng(21), strength=1.0,
                        ranges={"K": (0.5, 2.0), "T1": (0.5, 2.0),
                                "T2": (0.5, 2.0), "theta": (0.0, 3.0)})
    second = R.randomize(params, np.random.default_rng(21), strength=1.0,
                         ranges={"K": (0.5, 2.0), "T1": (0.5, 2.0),
                                 "T2": (0.5, 2.0), "theta": (0.0, 3.0)})

    for key in first:
        assert np.array_equal(first[key], second[key])
    assert np.all((first["K"] >= 0.5) & (first["K"] <= 2.0))
    assert np.all((first["T1"] >= 1.0) & (first["T1"] <= 4.0))
    assert np.all((first["T2"] >= 4.0) & (first["T2"] <= 16.0))
    assert np.all((first["theta"] >= 0.0) & (first["theta"] <= 3.0))
