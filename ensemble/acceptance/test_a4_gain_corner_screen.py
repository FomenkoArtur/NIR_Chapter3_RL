import numpy as np
import pytest

import plant_equations as O
from config import N_PARAMS
from config import WINDOW
from tools.stage4_hybrid_stability import hybrid_closed_loop_matrix
from tools.audit_h3_gain_corners import (
    PID_STATE_DIM,
    _batch_mode_radii,
    _corner_matrix_batch,
    _output_radius,
    gain_scheduled_pid_matrix,
)
from tools.audit_h3_gain_target_coverage import summarize_coverage


def _small_frozen_model():
    A = np.eye(O.N_S) * 0.8
    B = np.zeros((O.N_S, N_PARAMS))
    C = np.zeros((N_PARAMS, O.N_S))
    for channel in range(N_PARAMS):
        B[channel, channel] = -0.02
        C[channel, channel] = 1.0
    gains = {'kp': np.full(N_PARAMS, 0.5),
             'ki': np.full(N_PARAMS, 0.02),
             'kd': np.full(N_PARAMS, 0.01)}
    return A, B, C, gains


def test_gain_scheduled_pid_matrix_has_expected_shape_and_finite_values():
    A, B, C, gains = _small_frozen_model()

    matrix = gain_scheduled_pid_matrix(A, B, C, gains['kp'], gains['ki'], gains['kd'])

    assert matrix.shape == (PID_STATE_DIM, PID_STATE_DIM)
    assert np.isfinite(matrix).all()


def test_gain_scheduled_matrix_matches_existing_stage4_pid_block():
    A, B, C, gains = _small_frozen_model()

    matrix = gain_scheduled_pid_matrix(A, B, C, gains['kp'], gains['ki'], gains['kd'])
    reference = hybrid_closed_loop_matrix(A, B, C, np.zeros((N_PARAMS, WINDOW)),
                                          gains['kp'], gains['ki'], gains['kd'],
                                          residual_scale=0.0)

    np.testing.assert_allclose(reference[:PID_STATE_DIM, :PID_STATE_DIM],
                               matrix, rtol=0.0, atol=1e-14)


def test_vectorized_corner_matrix_matches_scalar_pid_matrix():
    A, B, C, gains = _small_frozen_model()
    bits = np.array([[0] * (2 * N_PARAMS), [1] * (2 * N_PARAMS)], dtype=bool)

    matrices = _corner_matrix_batch(A, B, C, gains, 0.5, 3.0, bits)

    for row, multiplier in zip(matrices, (0.5, 3.0)):
        expected = gain_scheduled_pid_matrix(A, B, C,
                                             gains['kp'] * multiplier,
                                             gains['ki'] * multiplier,
                                             gains['kd'])
        np.testing.assert_allclose(row, expected, rtol=0.0, atol=1e-14)


def test_batch_mode_radii_match_single_mode_classification():
    A, B, C, gains = _small_frozen_model()
    matrices = np.stack([
        gain_scheduled_pid_matrix(A, B, C, gains['kp'] * multiplier,
                                  gains['ki'] * multiplier, gains['kd'])
        for multiplier in (0.5, 3.0)
    ])

    output, internal, full = _batch_mode_radii(matrices, C, batch_size=1)
    expected = [_output_radius(matrix, C) for matrix in matrices]

    np.testing.assert_allclose(output, [row[0] for row in expected], atol=1e-12)
    np.testing.assert_allclose(internal, [row[1] for row in expected], atol=1e-12)
    assert np.max(full) == pytest.approx(max(np.max(np.abs(np.linalg.eigvals(matrix)))
                                             for matrix in matrices))


def test_h3_validation_gain_target_coverage_is_frozen_and_report_only():
    report = summarize_coverage()

    assert report['profile_count'] == 16
    assert report['control_final_opened'] is False
    assert report['cnn_weights_loaded'] is False
    assert report['gain_summary']['kp0']['outside_box_count'] == 121
    assert report['gain_summary']['ki']['outside_box_count'] == 127