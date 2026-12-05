import numpy as np
import pytest

import ode_scenarios as Sc
import plant_equations as O
from config import N_PARAMS, T_TOTAL
from plant_batch import PlantBatch
from ode_regulators import tune_pid_for_params
from tools.scalability_profiles import (
    measurement_noise,
    sensor_arguments,
    stage4_a2_validation_profiles,
    stage4_profile_registry,
)
from tools.stage4_hybrid_benchmark import DelayedActuator, profile_fingerprint


class UnitCommand:
    def reset(self, batch_size):
        self.batch_size = batch_size

    def act(self, observations, tick=0):
        return np.ones((len(observations), N_PARAMS))


def test_frozen_stage4_registry_has_unique_predeclared_split_profiles():
    first = stage4_profile_registry()
    second = stage4_profile_registry()

    assert set(first) == {'train', 'validation', 'development', 'final', 'control'}
    assert len(first['train']) == 8
    assert len(first['validation']) == 72
    assert len(first['final']) == 24
    assert len(first['control']) == 133
    assert [profile_fingerprint(item) for item in first['final'].values()] == [
        profile_fingerprint(item) for item in second['final'].values()]
    assert [profile_fingerprint(item) for item in first['control'].values()] == [
        profile_fingerprint(item) for item in second['control'].values()]
    final_sample = first['final']['final_actuator_deadtime_00']
    changed_lag = dict(final_sample, actuator_lag_ticks=final_sample['actuator_lag_ticks'] + 0.1)
    changed_sensor = dict(final_sample, sensor_model={**final_sample['sensor_model'], 'colored_noise_rho': 0.9})
    assert profile_fingerprint(final_sample) != profile_fingerprint(changed_lag)
    assert profile_fingerprint(final_sample) != profile_fingerprint(changed_sensor)

    all_names = [profile['name'] for split in first.values() for profile in split.values()]
    assert len(all_names) == len(set(all_names))
    assert all(profile['split'] == split for split, profiles in first.items()
               for profile in profiles.values())
    assert sum(profile.get('control_screening_required', False)
               for profile in first['validation'].values()) == 64
    assert all(profile['actuator_lag_ticks'] == 0.0 and profile['sensor_model'] is None
               for profile in first['train'].values())
    assert all(profile['actuator_lag_ticks'] == 0.0 and profile['sensor_model'] is None
               for profile in first['development'].values())
    assert all(0.5 <= profile['actuator_lag_ticks'] <= 1.5
               and 0.55 <= profile['sensor_model']['colored_noise_rho'] <= 0.8
               for profile in first['final'].values())


def test_a2_validation_profiles_are_fresh_deterministic_and_outside_training_range():
    first = stage4_a2_validation_profiles()
    second = stage4_a2_validation_profiles()
    fingerprints = [profile_fingerprint(item) for item in first]
    registered = stage4_profile_registry()
    existing = {profile_fingerprint(item) for split in registered.values()
                for item in split.values()}

    assert len(first) == 16
    assert len(set(fingerprints)) == 16
    assert fingerprints == [profile_fingerprint(item) for item in second]
    assert not set(fingerprints) & existing
    assert all(profile['split'] == 'validation' and profile['validation_role'] is None
               and not profile['control_screening_required'] for profile in first)
    for profile in first:
        factors = np.concatenate([np.asarray(values, dtype=float).reshape(-1)
                                  for values in profile['multipliers'].values()])
        assert np.all((factors >= 1.8) & (factors <= 2.2))


def test_final_colored_sensor_noise_is_deterministic_and_has_declared_correlation():
    profile = stage4_profile_registry()['final']['final_actuator_deadtime_00']
    first = measurement_noise(profile, [13, 17], 4000, 1)
    second = measurement_noise(profile, [13, 17], 4000, 1)

    np.testing.assert_array_equal(first, second)
    rho = profile['sensor_model']['colored_noise_rho']
    measured_rho = np.corrcoef(first[0, :-1, 0], first[0, 1:, 0])[0, 1]
    assert measured_rho == pytest.approx(rho, abs=0.06)


def test_sensor_bias_quantization_leave_true_process_output_unchanged():
    profile = stage4_profile_registry()['final']['final_actuator_deadtime_00']
    P = profile['P']
    D = Sc.scenario('S4')
    noise = np.zeros((1, T_TOTAL, N_PARAMS))
    plain = PlantBatch(P, D, noise)
    biased = PlantBatch(P, D, noise, **sensor_arguments(profile))
    bias = np.asarray(profile['sensor_model']['bias'])

    np.testing.assert_array_equal(plain.Y_TRUE, biased.Y_TRUE)
    assert np.max(np.abs(biased.Y - plain.Y)) > 0.0
    quantized_steps = biased.Y / profile['sensor_model']['quantization_step']
    np.testing.assert_allclose(quantized_steps, np.round(quantized_steps), atol=1e-10)
    assert np.isfinite(bias).all()


def test_torch_sensor_measurements_match_numpy_and_preserve_true_outputs():
    torch = pytest.importorskip('torch')
    profile = stage4_profile_registry()['final']['final_actuator_deadtime_00']
    params = profile['P']
    disturbance = Sc.scenario('S4')
    noise = np.random.default_rng(59).standard_normal((1, T_TOTAL, N_PARAMS))
    sensor = sensor_arguments(profile)
    expected = PlantBatch(params, disturbance, noise, **sensor)
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    for device in devices:
        dtype = torch.float64
        torch_params = {key: torch.as_tensor(value, dtype=dtype, device=device)
                        for key, value in params.items()}
        actual = PlantBatch(
            torch_params,
            torch.as_tensor(disturbance, dtype=dtype, device=device),
            torch.as_tensor(noise, dtype=dtype, device=device),
            xp=torch, dev=device, dt=dtype, **sensor)
        np.testing.assert_allclose(actual.Y_TRUE.cpu().numpy(), expected.Y_TRUE, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(actual.Y.cpu().numpy(), expected.Y, rtol=1e-10, atol=1e-10)


def test_first_order_actuator_lag_is_applied_after_command_delay():
    actuator = DelayedActuator(UnitCommand(), delay_ticks=1, lag_ticks=1.0)
    actuator.reset(1)
    observations = np.full((1, N_PARAMS), 0.5)

    first = actuator.act(observations, 0)
    second = actuator.act(observations, 1)

    np.testing.assert_array_equal(first, np.zeros((1, N_PARAMS)))
    assert np.all(second > 0.0)
    assert np.all(second < 1.0)


def test_pid_tuning_accepts_the_same_delay_lag_and_sensor_mismatch_as_rollout():
    P = O.product_params(O.BASE_PRODUCT, 1)
    gains = tune_pid_for_params(
        P, n_cand=2, seed=891,
        actuator_delay=2, actuator_lag_ticks=0.75,
        sensor_bias=np.full(N_PARAMS, 0.01), sensor_quantization=0.02,
        noise_rho=0.6)
    assert all(np.isfinite(getattr(gains, key)).all() for key in ('kp', 'ki', 'kd'))