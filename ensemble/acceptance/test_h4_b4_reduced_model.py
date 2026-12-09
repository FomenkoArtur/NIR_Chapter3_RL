import numpy as np
import pytest

import plant_reduced as B3
import plant_reduced_b4 as B4


def test_b4_namespaced_api_does_not_replace_b3_state_schema():
    assert B3.N_S == 2 * B3.N_X + 12 * B3.N_X
    assert B3.advance is not B4.advance
    np.testing.assert_array_equal(B4.CLASS_BY_OUTPUT, [1, 2, 3, 1, 2, 3, 0, 0])


def test_seeded_profiles_are_balanced_and_respect_level_bounds():
    profile_a = B4.sample_profile(np.random.default_rng(42), level=1)
    profile_b = B4.sample_profile(np.random.default_rng(42), level=1)
    for key in profile_a:
        np.testing.assert_array_equal(profile_a[key], profile_b[key])
    np.testing.assert_array_equal(np.bincount(profile_a["class_id"][0], minlength=4), [2, 2, 2, 2])
    coupling = profile_a["coupling"][0]
    np.testing.assert_allclose(np.diag(coupling), 1.0)
    off_diagonal = coupling.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    assert np.max(np.abs(off_diagonal).sum(axis=1)) <= B4.MAX_COUPLING_ROW_SUM + 1e-12
    for channel, class_id in enumerate(profile_a["class_id"][0]):
        limits = B4.DESIGN_RANGES[int(class_id)]
        assert limits["K"][0] <= profile_a["K"][0, channel] <= limits["K"][1]
        assert limits["theta"][0] <= profile_a["theta"][0, channel] <= limits["theta"][1]


def test_level_zero_sampler_has_identity_coupling_and_profile_clusters():
    profiles = B4.sample_profiles(np.random.default_rng(7), 3, level=0)
    assert profiles["class_id"].shape == (3, B4.N_X)
    assert profiles["coupling"].shape == (3, B4.N_X, B4.N_X)
    np.testing.assert_allclose(profiles["coupling"], np.broadcast_to(np.eye(B4.N_X), profiles["coupling"].shape))
    assert B4.validate_params(profiles)


def test_first_order_and_two_lag_classes_follow_the_declared_recurrence():
    classes = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    params = B4.product_params(B=1, class_ids=classes)
    params["theta"][:] = 0.0
    state = B4.initial_state(params)
    zero = np.zeros((1, B4.N_X))
    disturbance = np.ones_like(zero)
    next_state = B4.advance(state, zero, disturbance, 0, params)

    channel_a, channel_b, channel_c = 0, 1, 2
    expected_a = (1.0 - np.exp(-1.0 / params["T"][0, channel_a])) * params["K"][0, channel_a]
    expected_b = (1.0 - np.exp(-1.0 / params["T"][0, channel_b])) * params["K"][0, channel_b]
    expected_c_first = (1.0 - np.exp(-1.0 / params["T1"][0, channel_c])) * params["K"][0, channel_c]
    expected_c_output = (1.0 - np.exp(-1.0 / params["T2"][0, channel_c])) * expected_c_first
    np.testing.assert_allclose(next_state[0, channel_a], expected_a, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(next_state[0, channel_b], expected_b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(next_state[0, B4.N_X + channel_c], expected_c_output, rtol=1e-12, atol=1e-12)


def test_fractional_delay_interpolates_newest_first_history():
    params = B4.product_params()
    params["theta"][:] = 0.0
    params["theta"][0, 0] = 1.5
    state = B4.initial_state(params)
    history = state[:, 2 * B4.N_X:].reshape(1, B4.N_HISTORY, B4.N_X)
    state[0, 0] = 9.0
    history[0, 0, 0] = 5.0
    history[0, 1, 0] = 1.0
    actual = B4.outputs(state, np.zeros((1, B4.N_X)), np.zeros((1, B4.N_X)), 0, params)
    assert actual[0, 0] == pytest.approx(3.0)


def test_extended_delay_buffer_supports_fractional_delay_at_128_ticks():
    assert B4.MAX_DELAY == 128.0
    assert B4.N_HISTORY == 128
    params = B4.product_params()
    params["theta"][:] = 0.0
    params["theta"][0, 0] = 127.5
    state = B4.initial_state(params)
    history = state[:, 2 * B4.N_X:].reshape(1, B4.N_HISTORY, B4.N_X)
    history[0, 126, 0] = 3.0
    history[0, 127, 0] = 7.0
    actual = B4.outputs(state, np.zeros((1, B4.N_X)), np.zeros((1, B4.N_X)), 0, params)
    assert actual[0, 0] == pytest.approx(5.0)

    params["theta"][0, 0] = 128.0
    assert B4.validate_params(params)
    params["theta"][0, 1] = 128.25
    with pytest.raises(ValueError, match="theta must be in"):
        B4.validate_params(params)


@pytest.mark.parametrize("theta", [0.0, 1.5, 6.0, 18.0])
def test_legacy_delay_range_remains_valid_with_extended_buffer(theta):
    params = B4.product_params()
    params["theta"][:] = theta
    state = B4.initial_state(params)
    zero = np.zeros((1, B4.N_X))
    for tick in range(4):
        state = B4.advance(state, zero, zero, tick, params)
        output = B4.outputs(state, zero, zero, tick + 1, params)
        assert np.isfinite(output).all()


def test_time_varying_reference_scenarios_and_actuator_limits():
    reference = B4.setpoint_profile(120)
    assert reference[19, 0] == 0.0
    assert reference[20, 0] == 0.15
    assert reference[55, 0] == -0.15
    assert reference[90, 0] == 0.10
    assert np.max(np.abs(B4.scenario_profile("S1", 140))) <= 0.35
    assert np.count_nonzero(B4.scenario_profile("S2", 140)[:, 5]) == 2
    assert np.all(B4.scenario_profile("S4", 140) == 0.0)
    assert B4.scenario_profile("S5", 140)[40, 6] == 0.25

    applied = B4.apply_actuator(np.array([[2.0, -2.0]]), np.zeros((1, 2)))
    np.testing.assert_allclose(applied, [[0.25, -0.25]])
    applied = B4.apply_actuator(np.array([[2.0, -2.0]]), np.array([[0.9, -0.9]]))
    np.testing.assert_allclose(applied, [[1.0, -1.0]])
    with pytest.raises(ValueError, match="previous command"):
        B4.apply_actuator(np.zeros((1, 1)), np.array([[1.1]]))


def test_nominal_rollout_and_linearization_are_finite_and_stable():
    params = B4.product_params()
    x_star, states = B4.nominal_program(params, 8, states=True)
    assert x_star.shape == (1, 8, B4.N_X)
    assert states.shape == (1, 8, B4.N_S)
    assert np.isfinite(x_star).all() and np.isfinite(states).all()
    A, Bm, C = B4.linearize(params, 0, states[0, 0])
    assert A.shape == (B4.N_S, B4.N_S)
    assert Bm.shape == (B4.N_S, B4.N_X)
    assert C.shape == (B4.N_X, B4.N_S)
    assert np.isfinite(A).all() and np.isfinite(Bm).all() and np.isfinite(C).all()
    assert np.max(np.abs(np.linalg.eigvals(A))) < 1.0


@pytest.mark.parametrize("wn,zeta", [(0.2, 0.15), (0.2, 0.6), (0.8, 0.15), (0.8, 0.6)])
def test_damped_oscillator_envelope_has_strictly_stable_sampled_modes(wn, zeta):
    params = B4.product_params(class_ids=np.full(B4.N_X, 3))
    params["wn"][:] = wn
    params["zeta"][:] = zeta
    params["theta"][:] = B4.MAX_DELAY
    A, _, _ = B4.linearize(params, 0)
    assert np.max(np.abs(np.linalg.eigvals(A))) < 1.0


def test_torch_path_matches_numpy_and_keeps_action_gradient():
    torch = pytest.importorskip("torch")
    np_params = B4.product_params()
    np_params["theta"][:] = 0.0
    like = torch.zeros((1, 1), dtype=torch.float64)
    torch_params = B4.product_params(xp=torch, like=like)
    torch_params["theta"][:] = 0.0
    np_state = B4.initial_state(np_params)
    torch_state = B4.initial_state(torch_params, xp=torch)
    np_zero = np.zeros((1, B4.N_X))
    torch_zero = torch.zeros((1, B4.N_X), dtype=torch.float64)
    requested = torch.full((1, B4.N_X), 0.05, dtype=torch.float64, requires_grad=True)
    np_next = B4.advance(np_state, requested.detach().numpy(), np_zero, 0, np_params)
    torch_next = B4.advance(torch_state, requested, torch_zero, 0, torch_params, xp=torch)
    np.testing.assert_allclose(torch_next.detach().numpy(), np_next, rtol=1e-12, atol=1e-12)
    torch_output = B4.outputs(torch_next, requested, torch_zero, 1, torch_params, xp=torch)
    torch_output.sum().backward()
    assert requested.grad is not None
    assert torch.isfinite(requested.grad).all()