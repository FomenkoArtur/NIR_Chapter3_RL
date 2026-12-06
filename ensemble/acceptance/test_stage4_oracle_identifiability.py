import numpy as np
import pytest

from config import N_PARAMS, WINDOW
from tools.identify_stage4_oracle import (
    bootstrap_validation,
    feature_rows,
    pid_state_history,
    _ridge_fit_predict,
)
from tools.screen_stage4_baselines import _load_base_pid


def test_feature_rows_use_only_current_past_measurements_and_previous_commands():
    batch, ticks = 2, 12
    measurements = np.linspace(0.1, 0.9, batch * ticks * N_PARAMS).reshape(batch, ticks, N_PARAMS)
    commands = np.linspace(-0.8, 0.8, batch * ticks * N_PARAMS).reshape(batch, ticks, N_PARAMS)
    fixed_state = np.ones((batch, ticks, 3 * N_PARAMS), dtype=float)
    retuned_state = np.full_like(fixed_state, 2.0)
    target = np.zeros_like(measurements)
    altered_commands = commands.copy()
    altered_commands[:, 5:] = 99.0

    features = feature_rows(measurements, commands, fixed_state, retuned_state, target,
                            sample_ticks=(4, 8))
    altered = feature_rows(measurements, altered_commands, fixed_state, retuned_state, target,
                           sample_ticks=(4, 8))

    base_width = 2 * N_PARAMS * WINDOW
    assert features['window_n_u'].shape == (batch * 2, base_width)
    assert features['window_n_u_fixed_pid_state'].shape == (batch * 2, base_width + 3 * N_PARAMS)
    assert features['window_n_u_both_pid_states'].shape == (batch * 2, base_width + 6 * N_PARAMS)
    np.testing.assert_array_equal(features['window_n_u'][0], altered['window_n_u'][0])
    np.testing.assert_array_equal(features['target'], altered['target'])
    np.testing.assert_array_equal(features['window_n_u_fixed_pid_state'][0, base_width:], fixed_state[0, 4])
    np.testing.assert_array_equal(features['window_n_u_both_pid_states'][0, base_width:],
                                  np.concatenate((fixed_state[0, 4], retuned_state[0, 4])))
    n_window = features['window_n_u'][0, :N_PARAMS * WINDOW].reshape(N_PARAMS, WINDOW)
    np.testing.assert_allclose(n_window[:, -1], (measurements[0, 4] - 0.5) * 2.0)


def test_pid_state_history_matches_reference_pid_commands_and_records_pre_action_state():
    gains, _ = _load_base_pid()
    observations = np.full((2, 6, N_PARAMS), 0.5, dtype=float)

    states, commands = pid_state_history(observations, gains)

    assert states.shape == (2, 6, 3 * N_PARAMS)
    assert commands.shape == observations.shape
    np.testing.assert_array_equal(states[:, 0], np.zeros((2, 3 * N_PARAMS), dtype=np.float32))
    assert np.isfinite(states).all() and np.isfinite(commands).all()


def test_ridge_predictor_and_profile_cluster_bootstrap_are_finite_and_paired():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(90, 5))
    coefficients = rng.normal(size=(5, N_PARAMS))
    y = x @ coefficients
    train_prediction, validation_prediction = _ridge_fit_predict(x[:60], y[:60], x[60:])
    assert np.sqrt(np.mean((train_prediction - y[:60]) ** 2)) < 0.05
    assert np.sqrt(np.mean((validation_prediction - y[60:]) ** 2)) < 0.05

    slices = [{'profile': f'p{index}', 'start': index * 10, 'stop': (index + 1) * 10}
              for index in range(3)]
    predictions = {'window_n_u': y[60:],
                   'window_n_u_fixed_pid_state': y[60:] + 0.01,
                   'window_n_u_both_pid_states': y[60:]}
    metrics, paired = bootstrap_validation(y[60:], predictions, slices,
                                           replicates=100, seed=7)

    assert metrics['window_n_u']['pooled_r2']['estimate'] == pytest.approx(1.0, abs=1e-10)
    assert metrics['window_n_u']['rmse']['cluster_bootstrap_ci95'][1] < 0.01
    assert paired['window_n_u_both_pid_states_minus_window_n_u_r2']['estimate'] == pytest.approx(0.0)