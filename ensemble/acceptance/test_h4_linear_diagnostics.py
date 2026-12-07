import numpy as np
import pytest

from h4_linear_diagnostics import regression_metrics, ridge_predict


def test_h4_ridge_recovers_a_linear_multioutput_rule_on_held_out_rows():
    rng = np.random.default_rng(20261207)
    x_train = rng.normal(size=(300, 12))
    x_test = rng.normal(size=(80, 12))
    coefficients = rng.normal(size=(12, 3))
    offset = np.array([0.1, -0.2, 0.3])
    y_train = x_train @ coefficients + offset
    y_test = x_test @ coefficients + offset

    prediction = ridge_predict(x_train, y_train, x_test, alpha=1e-10)
    metrics = regression_metrics(y_test, prediction)

    assert metrics["r2_pooled"] == pytest.approx(1.0, abs=1e-9)
    assert metrics["rmse"] < 1e-8
    assert metrics["mae"] < 1e-8


def test_h4_ridge_validates_seed_data_and_metrics_handle_constant_channels():
    with pytest.raises(ValueError, match="disjoint"):
        from h4_linear_diagnostics import diagnose_expert_linear_mapping
        diagnose_expert_linear_mapping((1,), (1,), horizon=40)

    target = np.column_stack((np.arange(5, dtype=float), np.ones(5)))
    metrics = regression_metrics(target, target.copy())
    assert metrics["r2_by_channel"][0] == pytest.approx(1.0)
    assert metrics["r2_by_channel"][1] is None
    assert metrics["rmse"] == 0.0
