import numpy as np
import pytest

import plant_fopdt as F


def _zero_inputs(batch):
    return np.zeros((batch, F.N_X), dtype=float)


def test_fopdt_api_has_eight_outputs_and_finite_nominal_trajectory():
    params = F.product_params('nominal', B=3)
    x_star, states = F.nominal_program(params, 12, states=True)
    assert x_star.shape == (3, 12, 8)
    assert states.shape == (3, 12, F.N_S)
    assert np.isfinite(x_star).all()
    assert np.allclose(x_star, 0.0)
    assert F.band(x_star).shape == x_star.shape
    assert np.all(F.band(x_star) > 0.0)


def test_fopdt_dead_time_and_actuator_lag_delay_the_control_response():
    params = F.product_params('nominal', B=1)
    params['theta'][:] = 2
    params['actuator_tau'][:] = 0.0
    state = F.initial_state(params)
    outputs = [F.outputs(state, _zero_inputs(1), _zero_inputs(1), 0, params)[0]]
    for tick in range(4):
        command = np.ones((1, 8)) if tick == 0 else _zero_inputs(1)
        state = F.advance(state, command, _zero_inputs(1), tick, params)
        outputs.append(F.outputs(state, _zero_inputs(1), _zero_inputs(1), tick + 1, params)[0])
    outputs = np.asarray(outputs)
    assert np.allclose(outputs[1:3], 0.0)
    assert np.all(outputs[3] < 0.0)


def test_fopdt_fractional_dead_time_interpolates_adjacent_command_samples():
    params = F.product_params('nominal', B=1)
    params['theta'][:] = 1.5
    params['actuator_tau'][:] = 0.0
    params['tau'][:] = 1.0
    state = F.initial_state(params)
    command = np.zeros((1, 8))
    command[0, 0] = 1.0
    state = F.advance(state, command, _zero_inputs(1), 0, params)
    assert F.outputs(state, _zero_inputs(1), _zero_inputs(1), 1, params)[0, 0] == pytest.approx(0.0)
    state = F.advance(state, _zero_inputs(1), _zero_inputs(1), 1, params)
    response = F.outputs(state, _zero_inputs(1), _zero_inputs(1), 2, params)[0, 0]
    assert response == pytest.approx(-0.5 * (1.0 - np.exp(-1.0)), abs=1e-12)


def test_fopdt_fractional_delay_numpy_and_torch_paths_match():
    torch = pytest.importorskip('torch')
    params_np = F.sample_params(np.random.default_rng(20261208), 2, level=1,
                                split='family_qualification')
    params_torch = {key: torch.as_tensor(value, dtype=torch.float64)
                    for key, value in params_np.items()}
    state_np = F.initial_state(params_np)
    state_torch = F.initial_state(params_torch, xp=torch)
    rng = np.random.default_rng(20261209)
    for tick in range(8):
        command = rng.uniform(-0.2, 0.2, size=(2, 8))
        disturbance = rng.uniform(-0.1, 0.1, size=(2, 8))
        output_np = F.outputs(state_np, command, disturbance, tick, params_np)
        output_torch = F.outputs(state_torch, torch.as_tensor(command),
                                 torch.as_tensor(disturbance), tick, params_torch, xp=torch)
        assert np.allclose(output_np, output_torch.numpy(), rtol=1e-10, atol=1e-10)
        state_np = F.advance(state_np, command, disturbance, tick, params_np)
        state_torch = F.advance(state_torch, torch.as_tensor(command),
                                torch.as_tensor(disturbance), tick, params_torch, xp=torch)
        assert np.allclose(state_np, state_torch.numpy(), rtol=1e-10, atol=1e-10)


def test_fopdt_coupling_uses_only_declared_off_diagonal_terms():
    params = F.product_params('nominal', B=1)
    params['theta'][:] = 0
    params['tau'][:] = 1.0
    params['K'][:] = 1.0
    params['coupling'][0, 1, 0] = 0.1
    state = F.initial_state(params)
    disturbance = _zero_inputs(1)
    disturbance[0, 0] = 1.0
    state = F.advance(state, _zero_inputs(1), disturbance, 0, params)
    y = F.outputs(state, _zero_inputs(1), _zero_inputs(1), 1, params)[0]
    assert y[0] > 0.0
    assert y[1] == pytest.approx(0.1 * y[0])
    assert np.allclose(y[2:], 0.0)


def test_fopdt_parameter_sampling_is_seeded_and_respects_level_envelope():
    first = F.sample_params(np.random.default_rng(20261206), 24, level=1, split='train')
    second = F.sample_params(np.random.default_rng(20261206), 24, level=1, split='train')
    for key in first:
        assert np.array_equal(first[key], second[key])
    assert np.all((first['K'] >= F.FAMILY_GAIN_RANGE[0]) & (first['K'] <= F.FAMILY_GAIN_RANGE[1]))
    tau_ratio = first['tau'] / F.BASE_TAU
    assert np.all((tau_ratio >= F.FAMILY_TAU_RANGE[0]) & (tau_ratio <= F.FAMILY_TAU_RANGE[1]))
    assert not np.array_equal(first['K'] / F.BASE_GAIN, tau_ratio)
    theta_ratio = first['theta'] / F.BASE_THETA
    assert np.all((theta_ratio >= F.FAMILY_THETA_RATIO_RANGE[0])
                  & (theta_ratio <= F.FAMILY_THETA_RATIO_RANGE[1]))
    off_diagonal = first['coupling'].copy()
    diagonal = np.arange(8)
    off_diagonal[:, diagonal, diagonal] = 0.0
    assert np.all(np.abs(off_diagonal).sum(axis=2) <= 0.1000001)


def test_fopdt_adr_and_validation_extrapolation_respect_preregistered_ranges():
    rng = np.random.default_rng(20261207)
    narrow = F.sample_params(rng, 200, level=0, split='train', adr_progress=0.0)
    assert np.all((narrow['K'] >= 0.95) & (narrow['K'] <= 1.05))
    assert np.all((narrow['tau'] / F.BASE_TAU >= 0.95) & (narrow['tau'] / F.BASE_TAU <= 1.05))
    assert np.all((narrow['theta'] >= 0.95 * F.BASE_THETA)
                  & (narrow['theta'] <= 1.05 * F.BASE_THETA))
    validation = F.sample_params(rng, 512, level=1, split='validation')
    gain_ratio = validation['K'] / F.BASE_GAIN
    tau_ratio = validation['tau'] / F.BASE_TAU
    assert np.all((gain_ratio >= F.FAMILY_GAIN_RANGE[0]) & (gain_ratio <= F.FAMILY_GAIN_RANGE[1]))
    assert np.all((tau_ratio >= F.FAMILY_TAU_RANGE[0]) & (tau_ratio <= F.FAMILY_TAU_RANGE[1]))
    theta_ratio = validation['theta'] / F.BASE_THETA
    assert np.all((theta_ratio >= F.FAMILY_THETA_RATIO_RANGE[0])
                  & (theta_ratio <= F.FAMILY_THETA_RATIO_RANGE[1]))
    off_diagonal = validation['coupling'].copy()
    diagonal = np.arange(8)
    off_diagonal[:, diagonal, diagonal] = 0.0
    assert np.all(np.abs(off_diagonal).sum(axis=2) <= F.VALIDATION_MAX_COUPLING_ROW_SUM + 1e-10)
    with pytest.raises(ValueError, match='family_qualification'):
        F.sample_params(rng, 1, split='final')


def test_fopdt_rejects_invalid_physical_parameters():
    params = F.product_params('nominal', B=1)
    params['tau'][0, 0] = 0.0
    with pytest.raises(ValueError, match='tau'):
        F.validate_params(params)


def test_fopdt_step_response_is_bounded_and_linearization_dimensions_are_consistent():
    params = F.product_params('nominal', B=1)
    params['theta'][:] = 0
    state = F.initial_state(params)
    outputs = []
    control = np.zeros((1, 8))
    disturbance = np.zeros_like(control)
    disturbance[0, 0] = 1.0
    for tick in range(80):
        state = F.advance(state, control, disturbance, tick, params)
        outputs.append(F.outputs(state, control, disturbance, tick + 1, params)[0, 0])
    outputs = np.asarray(outputs)
    assert np.all(np.diff(outputs) >= -1e-12)
    assert outputs[-1] == pytest.approx(params['K'][0, 0], abs=1e-4)
    A, B, C = F.linearize(params, 0)
    assert A.shape == (F.N_S, F.N_S)
    assert B.shape == (F.N_S, F.N_X)
    assert C.shape == (F.N_X, F.N_S)
    assert np.isfinite(A).all() and np.isfinite(B).all() and np.isfinite(C).all()


def test_fopdt_torch_batch_matches_numpy_when_torch_is_available():
    torch = pytest.importorskip('torch')
    numpy_params = F.sample_params(np.random.default_rng(19), 2, level=1, split='validation')
    torch_params = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in numpy_params.items()}
    numpy_state = F.initial_state(numpy_params)
    torch_state = F.initial_state(torch_params, xp=torch)
    command = np.full((2, 8), 0.2)
    disturbance = np.full((2, 8), 0.1)
    for tick in range(5):
        numpy_state = F.advance(numpy_state, command, disturbance, tick, numpy_params)
        torch_state = F.advance(torch_state, torch.as_tensor(command), torch.as_tensor(disturbance), tick,
                                torch_params, xp=torch)
    torch_outputs = F.outputs(torch_state, torch.as_tensor(command), torch.as_tensor(disturbance), 5,
                              torch_params, xp=torch)
    assert torch_outputs.shape == (2, 8)
    assert np.allclose(F.outputs(numpy_state, command, disturbance, 5, numpy_params),
                       torch_outputs.numpy(), rtol=1e-12, atol=1e-12)
