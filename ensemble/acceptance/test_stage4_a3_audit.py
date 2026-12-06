import numpy as np
import pytest
import torch

from tools.audit_stage4_a3 import (
    gap_closure,
    regression_summary,
    residual_action_from_command_correction,
    scaled_limited_residual,
)


def test_oracle_command_correction_is_converted_to_residual_action_scale():
    correction = np.full((2, 8), 0.1)

    residual = residual_action_from_command_correction(correction, alpha=0.25)

    np.testing.assert_allclose(0.25 * residual, correction)


def test_oracle_residual_conversion_rejects_invalid_alpha_and_values():
    with pytest.raises(ValueError, match='alpha'):
        residual_action_from_command_correction(np.zeros((1, 8)), alpha=0.0)
    with pytest.raises(ValueError, match='finite'):
        residual_action_from_command_correction(np.full((1, 8), np.nan), alpha=0.25)


def test_scaled_residual_obeys_local_gain_and_amplitude_limits():
    residual = torch.tensor([[1.0, -0.5], [0.2, -0.2]])
    local_norm = torch.tensor([10.0, 0.1])

    result = scaled_limited_residual(residual, local_norm, 0.1, 0.5, 0.04)

    torch.testing.assert_close(result, torch.tensor([[0.04, -0.025], [0.02, -0.02]]))
    zero = scaled_limited_residual(residual, local_norm, 0.0, 0.5, 0.04)
    torch.testing.assert_close(zero, torch.zeros_like(residual))
    reversed_result = scaled_limited_residual(residual, local_norm, -0.1, 0.5, 0.04)
    torch.testing.assert_close(reversed_result, -result)


def test_scaled_residual_rejects_invalid_limits():
    with pytest.raises(ValueError, match='limits'):
        scaled_limited_residual(torch.ones((1, 2)), torch.ones(1), 1.0, 0.0, 0.1)


def test_gap_closure_uses_ratio_of_means():
    result = gap_closure([10.0, 20.0], [5.0, 10.0], [7.5, 15.0])

    assert result['closure_ratio_of_means'] == pytest.approx(0.5)
    assert result['eligible_gap'] is True


def test_regression_summary_reports_perfect_fit_and_degenerate_channels():
    target = np.arange(32, dtype=float).reshape(4, 8)

    result = regression_summary(target.copy(), target)

    assert result['pooled_r2'] == pytest.approx(1.0)
    assert result['rmse'] == pytest.approx(0.0)
    assert result['per_channel_r2'] == pytest.approx([1.0] * 8)