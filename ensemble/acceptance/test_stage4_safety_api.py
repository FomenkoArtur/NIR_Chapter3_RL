import csv

import numpy as np
import pytest

from config import N_PARAMS, T_TOTAL
from controller_api import ControllerAPI, SPCReference, WindowOODReference
from ode_regulators import PID
from tools.replay_log import replay_csv
from tools.spc_shadow import ewma_statistic


class FixedResidual:
    window = 4

    def reset(self, batch_size):
        assert batch_size == 1

    def correction(self, observations, tick, u_prev):
        return np.full_like(observations, 0.2)


def _zero_pid():
    zeros = np.zeros(N_PARAMS)
    return PID(zeros, zeros, zeros, du_limit=1.0)


def test_spc_monitor_matches_variance_standardized_report_only_ewma():
    mean = np.linspace(0.49, 0.51, 6)
    sigma = np.linspace(0.02, 0.04, 6)
    values = np.array([0.50, 0.54, 0.47, 0.53, 0.49, 0.51])
    reference = SPCReference(mean, sigma, limit=1.5, lam=0.2, dwell=2)
    expected = ewma_statistic(values[None, :], mean, sigma, 0.2)[0]
    actual = [reference.update(value, tick)['statistic'] for tick, value in enumerate(values)]
    assert np.allclose(actual, expected)


def test_ood_is_fitted_from_train_windows_and_fallback_fades_residual():
    rng = np.random.default_rng(42)
    train_windows = 0.5 + rng.normal(0.0, 0.002, size=(128, 4, N_PARAMS))
    detector = WindowOODReference.fit(train_windows, threshold_quantile=0.95)
    assert detector.score(train_windows[0]) <= detector.threshold
    assert detector.score(np.full((4, N_PARAMS), 0.9)) > detector.threshold

    api = ControllerAPI(_zero_pid(), FixedResidual(), ood_reference=detector,
                        alpha_fade_per_tick=0.5)
    command = api.step(np.full(N_PARAMS, 0.9), tick=0, product='test')
    assert api.fallback_latched
    assert api.fallback_reasons == {'ood'}
    assert api.residual_scale == pytest.approx(0.5)
    assert np.allclose(command, 0.1)
    api.acknowledge_fallback()
    assert not api.fallback_latched
    assert api.residual_scale == 1.0


def test_ewma_alarm_does_not_change_controller_without_explicit_opt_in(tmp_path):
    reference = SPCReference(np.full(T_TOTAL, 0.5), np.full(T_TOTAL, 0.01),
                             limit=1.0, lam=1.0)
    path = tmp_path / 'controller-log.csv'
    api = ControllerAPI(_zero_pid(), FixedResidual(), spc_reference=reference,
                        residual_fallback_on_spc=False, log_path=path)
    command = api.step(np.full(N_PARAMS, 0.9), tick=0, product='test',
                       reference=np.full(N_PARAMS, 10.0),
                       measured_physical=np.full(N_PARAMS, 11.0), true_k=0.8)
    assert api.spc_reference.first_alarm_tick == 0
    assert not api.fallback_latched
    assert api.residual_scale == 1.0
    assert np.allclose(command, 0.2)
    with path.open(encoding='utf-8', newline='') as stream:
        row = next(csv.DictReader(stream))
    assert row['raw_measured_k']
    assert row['true_k'] == '0.8'
    assert row['ewma_statistic']
    assert row['spc_signal'] == '1'
    assert row['spc_first_signal_tick'] == '0'
    assert row['y0'] == '11.0'
    assert row['reference0'] == '10.0'


def test_spc_fallback_requires_reference_and_fades_only_after_alarm():
    with pytest.raises(ValueError, match='frozen SPC reference'):
        ControllerAPI(_zero_pid(), FixedResidual(), residual_fallback_on_spc=True)
    reference = SPCReference(np.full(T_TOTAL, 0.5), np.full(T_TOTAL, 0.01),
                             limit=1.0, lam=1.0)
    api = ControllerAPI(_zero_pid(), FixedResidual(), spc_reference=reference,
                        residual_fallback_on_spc=True, alpha_fade_per_tick=0.5)
    command = api.step(np.full(N_PARAMS, 0.9), tick=0)
    assert api.fallback_reasons == {'spc_ewma'}
    assert api.residual_scale == pytest.approx(0.5)
    assert np.allclose(command, 0.1)


def test_replay_csv_reproduces_pid_commands_and_refuses_overwrite(tmp_path):
    input_path, output_path = tmp_path / 'input.csv', tmp_path / 'replay.csv'
    fields = ['tick', 'product', *(f'n{i}' for i in range(N_PARAMS)),
              *(f'reference{i}' for i in range(N_PARAMS))]
    with input_path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for tick in range(3):
            writer.writerow({'tick': tick, 'product': 'shaft',
                             **{f'n{i}': 0.5 for i in range(N_PARAMS)},
                             **{f'reference{i}': 1.0 for i in range(N_PARAMS)}})

    count = replay_csv(input_path, output_path, _zero_pid())
    assert count == 3
    with output_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert rows[-1]['tick'] == '2'
    assert rows[-1]['product'] == 'shaft'
    assert all(float(rows[-1][f'u{i}']) == 0.0 for i in range(N_PARAMS))
    with pytest.raises(FileExistsError):
        replay_csv(input_path, output_path, _zero_pid())