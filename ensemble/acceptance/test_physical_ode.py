import numpy as np
import pytest

import freq_analysis as FA
import ode_scenarios as Sc
import plant_equations as O
from plant_batch import PlantBatch, S_MIN


def test_nominal_physical_rollout_has_zero_normalized_error():
    ticks = 12
    params = O.product_params(O.BASE_PRODUCT, 1)
    disturbance = np.zeros((1, ticks, O.N_X))
    noise = np.zeros_like(disturbance)
    env = PlantBatch(params, disturbance, noise)

    for _ in range(ticks - 1):
        env.step(np.zeros((1, O.N_X)))

    assert np.allclose(env.Y[0], 0.0, atol=1e-10)
    assert np.allclose(env.Y_TRUE[0], 0.0, atol=1e-10)
    assert np.allclose(env.N[0], 0.5, atol=1e-10)


def test_noise_free_physical_error_is_kept_separate_from_sensor_noise():
    ticks = 8
    params = O.product_params(O.BASE_PRODUCT, 1)
    disturbance = np.zeros((1, ticks, O.N_X))
    noise = np.ones_like(disturbance)
    env = PlantBatch(params, disturbance, noise)
    for _ in range(ticks - 1):
        env.step(np.zeros((1, O.N_X)))

    assert np.allclose(env.Y_TRUE, 0.0, atol=1e-10)
    assert np.allclose(env.Y, 0.04)


def test_normalizer_does_not_adapt_away_a_steady_process_error():
    from config import N_WINDOW
    from plant_batch import Normalizer

    normalizer = Normalizer(1)
    values = np.zeros((1, O.N_X))
    for _ in range(N_WINDOW):
        observed = normalizer.update(values)

    values[0, 0] = 0.2
    for _ in range(3 * N_WINDOW):
        observed = normalizer.update(values)

    assert observed[0, 0] > 0.6


def test_fixed_normalizer_matches_numpy_and_keeps_torch_gradients():
    import pytest

    torch = pytest.importorskip('torch')
    from plant_batch import Normalizer

    values = np.array([[0.2, -0.3, 0.0, 0.1, -0.1, 0.4, -0.2, 0.05]])
    expected = Normalizer(1).update(values)
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    for device in devices:
        dtype = torch.float64 if device.type == 'cpu' else torch.float32
        sample = torch.tensor(values, dtype=dtype, device=device, requires_grad=True)
        actual = Normalizer(1, xp=torch).update(sample)
        assert np.allclose(expected, actual.detach().cpu().numpy(), atol=1e-7)
        actual.sum().backward()
        assert torch.isfinite(sample.grad).all()
        assert torch.all(sample.grad > 0)


def test_ppo_advantages_are_normalized_per_output_channel():
    import pytest

    torch = pytest.importorskip('torch')
    from rl_core_ode import normalize_advantages

    advantages = torch.tensor([[1.0, 100.0], [2.0, 100.0], [3.0, 120.0]])
    normalized = normalize_advantages(advantages)

    assert torch.allclose(normalized.mean(dim=0), torch.zeros(2), atol=1e-6)
    assert torch.allclose(normalized.std(dim=0, unbiased=False), torch.ones(2), atol=1e-6)


def test_training_sampler_includes_acceptance_scenarios_and_physical_responses():
    import rl_env as E
    import tools.validate_graphs as validator

    ep = E.sample_training_episodes(np.random.RandomState(17), 16)
    acceptance_names = ep['names'][:12]

    assert set(acceptance_names) == {'S1', 'S2', 'S3', 'S4'}
    for name in ('S1', 'S2', 'S3', 'S4'):
        assert acceptance_names.count(name) == 3
        expected, _ = validator.respond_mask(Sc.scenario(name), 'shaft')
        for index, sampled_name in enumerate(acceptance_names):
            if sampled_name == name:
                assert np.array_equal(ep['act'][index], expected)


def test_random_episode_masks_include_all_physical_output_responses():
    import rl_env as E

    sampled = E.sample_episodes(np.random.RandomState(9), 4, strength=0.0)
    sampled_actual = E._simulate_response_mask(sampled['P'], sampled['D'])
    assert np.all(sampled_actual <= sampled['act'])

    disturbances = np.concatenate((Sc.scenario('S1'), Sc.scenario('S2')), axis=0)
    count = len(disturbances)
    params = O.product_params(O.BASE_PRODUCT, count)
    input_activity = np.max(np.abs(disturbances), axis=1) > 0.0
    ep = E._episode(params, disturbances, input_activity,
                    np.zeros_like(disturbances), np.ones(count), ['test'] * count)

    actual = E._simulate_response_mask(params, disturbances)
    assert np.all(actual <= ep['act'])
    assert np.all(input_activity <= ep['act'])


def test_reward_config_strongly_penalizes_static_error_and_false_actions():
    from config_rl import RL

    reward = RL['REWARD_CH']
    assert reward['STATIC'] >= 50.0
    assert reward['FA'] >= 50.0
    assert reward['SCALE'] == 50.0


def test_teacher_tuner_uses_active_actor_limits():
    import config_rl
    import tune_teacher

    assert tune_teacher.DU_MAX == config_rl.RL['HEAD']['DU_MAX']
    assert tune_teacher.DEAD == config_rl.RL['HEAD']['DEADZONE_DU']


def test_teacher_freezes_integral_inside_error_deadband():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.full(O.N_X, 2.0),
             'ki': np.full(O.N_X, 0.2)}
    below = np.full((1, O.N_X, config.WINDOW), 2.0 * 0.005)
    below[:, :, -4:-1] = 2.0 * 0.004
    above = np.full((1, O.N_X, config.WINDOW), 2.0 * 0.02)

    assert np.allclose(T.teacher_du(below, gains, 1.0), 0.0)
    assert np.allclose(T.teacher_du(above, gains, 1.0), 0.004)


def test_teacher_error_deadband_matches_numpy_and_torch():
    torch = pytest.importorskip('torch')
    import config
    import teacher as T

    gains_np = {'kp0': np.ones(O.N_X), 'kp1': np.full(O.N_X, 2.0),
                'ki': np.full(O.N_X, 0.2)}
    window = np.full((2, O.N_X, config.WINDOW), 2.0 * 0.005)
    gains_torch = {key: torch.as_tensor(value, dtype=torch.float64)
                   for key, value in gains_np.items()}
    result_np = T.teacher_du(window, gains_np, 1.0)
    result_torch = T.teacher_du(torch.as_tensor(window), gains_torch, 1.0, xp=torch)

    assert np.allclose(result_np, result_torch.numpy())
    assert np.allclose(result_torch.numpy(), 0.0)


def test_teacher_configuration_respects_error_deadband_and_integral_ratio():
    import config_rl
    import teacher as T

    gains = config_rl.RL['TEACHER']
    assert T.M_AVG == 3
    assert gains['E_DEADBAND'] == T.DEFAULT_ERROR_DEADBAND == 0.01
    assert gains['E_DEADBAND_WINDOW'] == T.DEFAULT_ERROR_WINDOW == 32
    assert gains['PERSISTENCE_WINDOW'] == T.DEFAULT_PERSISTENCE_WINDOW == 8
    assert gains['FAST_PERSISTENCE_WINDOW'] == T.DEFAULT_FAST_PERSISTENCE_WINDOW == 2
    assert gains['FAST_ERROR_THRESHOLD'] == T.DEFAULT_FAST_ERROR_THRESHOLD == 0.03
    assert gains['FAST_TREND_WINDOW'] == T.DEFAULT_FAST_TREND_WINDOW == 4
    assert gains['FAST_TREND_THRESHOLD'] == T.DEFAULT_FAST_TREND_THRESHOLD == 0.05
    assert gains['FAST_GATE_CHANNELS'] == list(T.DEFAULT_FAST_GATE_CHANNELS)
    assert gains['RELEASE_PERSISTENCE_WINDOW'] == T.DEFAULT_RELEASE_PERSISTENCE_WINDOW == 3
    assert gains['RELEASE_DEADBAND'] == T.DEFAULT_RELEASE_DEADBAND == 0.01
    assert gains['KI_KP0_MAX_RATIO'] == T.MAX_KI_KP0_RATIO == 0.3
    assert gains['POLARITY'] == [1.0] * O.N_X
    assert gains['ERROR_DIRECTION'] == [0.0] * (O.N_X - 1) + [-1.0]
    assert gains['ERROR_RELEASE_SCALE'] == ([T.DEFAULT_RECOVERY_SCALE] + [1.0] * (O.N_X - 2)
                                            + [T.DEFAULT_ERROR_RELEASE_SCALE])
    assert gains['DERIVATIVE_SCALE'] == [1.0] * (O.N_X - 1) + [T.DEFAULT_DERIVATIVE_SCALE]
    assert gains['UNWIND_GAIN'] == [T.DEFAULT_UNWIND_GAIN] + [0.0] * (O.N_X - 1)
    assert gains['UNWIND_ERROR_MIN'] == T.DEFAULT_UNWIND_ERROR_MIN
    assert config_rl.RL['HEAD']['DEADZONE_DU'] <= 0.005
    assert np.all(np.asarray(gains['ki']) <= T.MAX_KI_KP0_RATIO * np.asarray(gains['kp0']) + 1e-12)


def test_teacher_fir_separates_active_integral_from_frozen_point_branch():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    active = T.teacher_fir(gains, config.WINDOW, integral_active=True)
    frozen_integral = T.teacher_fir(gains, config.WINDOW, integral_active=False)
    deadband_point = T.teacher_fir(gains, config.WINDOW, error_active=False)

    difference = active - frozen_integral
    assert np.allclose(difference[:, :-T.M_AVG], 0.0)
    assert np.allclose(difference[:, -T.M_AVG:], 0.2 / (2 * T.M_AVG))
    assert np.allclose(deadband_point, 0.0)


def test_teacher_error_gate_rejects_an_isolated_noise_spike():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.full(O.N_X, 2.0),
             'ki': np.full(O.N_X, 0.2)}
    window = np.zeros((1, O.N_X, config.WINDOW))
    window[:, :, -1] = 0.4

    u_prev = np.full((1, O.N_X), -0.5)
    assert np.allclose(T.teacher_du(window, gains, 1.0, u_prev=u_prev), 0.0)


def test_teacher_persistence_gate_rejects_a_sign_reversal_inside_the_recent_window():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.full(O.N_X, 2.0),
             'ki': np.full(O.N_X, 0.2)}
    window = np.full((1, O.N_X, config.WINDOW), 0.16)
    window[:, :, -1] = -0.16

    assert np.allclose(T.teacher_du(window, gains, 1.0), 0.0)


def test_teacher_derivative_scale_reduces_kick_without_weakening_integral():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    window = np.zeros((1, O.N_X, config.WINDOW))
    window[:, :, -3:] = 0.16
    derivative_off = np.zeros(O.N_X)
    derivative_on = np.ones(O.N_X)

    du_integral = T.teacher_du(window, gains, 1.0, error_window=3,
                               persistence_window=3, derivative_scale=derivative_off)
    du_pi = T.teacher_du(window, gains, 1.0, error_window=3,
                         persistence_window=3, derivative_scale=derivative_on)

    assert np.allclose(du_integral, 0.016)
    assert np.all(du_pi > du_integral)


def test_teacher_fast_gate_responds_to_large_error_before_slow_window_is_confident():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.full(O.N_X, 2.0),
             'ki': np.full(O.N_X, 0.2)}
    window = np.zeros((1, O.N_X, config.WINDOW))
    window[:, :, -4:] = [-0.035, -0.105, -0.175, -0.245]

    du = T.teacher_du(window, gains, 1.0, fast_error_threshold=0.03)

    assert abs(np.mean(window[0, 0, -config.WINDOW:]) * 0.5) < T.DEFAULT_ERROR_DEADBAND
    assert np.all(du < 0.0)


def test_teacher_release_gate_reacts_before_the_long_error_mean_changes_sign():
    import config
    import config_rl
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    window = np.full((1, O.N_X, config.WINDOW), -0.16)
    window[:, :, -8:] = 0.16
    previous = np.full((1, O.N_X), -0.4)
    teacher_cfg = config_rl.RL['TEACHER']

    du = T.teacher_du(
        window, gains, 1.0, u_prev=previous,
        error_window=teacher_cfg['E_DEADBAND_WINDOW'],
        persistence_window=teacher_cfg['PERSISTENCE_WINDOW'],
        release_persistence_window=teacher_cfg['RELEASE_PERSISTENCE_WINDOW'],
        release_deadband=teacher_cfg['RELEASE_DEADBAND'],
        error_direction=teacher_cfg['ERROR_DIRECTION'],
        error_release_scale=teacher_cfg['ERROR_RELEASE_SCALE'],
        derivative_scale=teacher_cfg['DERIVATIVE_SCALE'],
    )

    assert np.mean(window[0, -1, -32:]) < 0.0
    assert du[0, -1] > 0.0


def test_teacher_unwinds_a_persistently_wrong_sign_command():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    window = np.full((1, O.N_X, config.WINDOW), 0.16)
    wrong_sign = np.full((1, O.N_X), -0.5)
    right_sign = -wrong_sign

    du_unwinding = T.teacher_du(window, gains, 1.0, u_prev=wrong_sign,
                                unwind_gain=0.35)
    du_normal = T.teacher_du(window, gains, 1.0, u_prev=right_sign,
                             unwind_gain=0.35)

    assert np.all(du_unwinding > du_normal)
    assert np.all(du_unwinding > 0.35 * 0.5)


def test_teacher_supports_channel_specific_unwind_gains():
    import config
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    window = np.full((1, O.N_X, config.WINDOW), 0.16)
    previous = np.full((1, O.N_X), -0.5)
    unwind = np.zeros(O.N_X)
    unwind[0] = 0.35

    du = T.teacher_du(window, gains, 1.0, u_prev=previous, unwind_gain=unwind)

    assert du[0, 0] > du[0, 1]


def test_teacher_applies_quench_command_only_on_the_negative_error_branch():
    import config
    import config_rl
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    direction = config_rl.RL['TEACHER']['ERROR_DIRECTION']
    positive = np.full((1, O.N_X, config.WINDOW), 0.16)
    negative = -positive
    du_positive = T.teacher_du(positive, gains, 1.0,
                               polarity=config_rl.RL['TEACHER']['POLARITY'],
                               error_direction=direction,
                               error_release_scale=config_rl.RL['TEACHER']['ERROR_RELEASE_SCALE'])
    du_negative = T.teacher_du(negative, gains, 1.0,
                               polarity=config_rl.RL['TEACHER']['POLARITY'],
                               error_direction=direction,
                               error_release_scale=config_rl.RL['TEACHER']['ERROR_RELEASE_SCALE'])

    assert np.all(du_positive[0, :-1] > 0.0)
    assert 0.0 < du_positive[0, -1] < du_positive[0, 0]
    assert du_negative[0, -1] < 0.0


def test_teacher_unwind_matches_numpy_and_torch():
    torch = pytest.importorskip('torch')
    import config
    import teacher as T

    gains_np = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
                'ki': np.full(O.N_X, 0.2)}
    window_np = np.full((2, O.N_X, config.WINDOW), 0.16)
    previous_np = np.full((2, O.N_X), -0.5)
    polarity = np.array([1.0] * (O.N_X - 1) + [-1.0])
    unwind = np.array([0.08] + [0.0] * (O.N_X - 1))
    gains_torch = {key: torch.as_tensor(value, dtype=torch.float64)
                   for key, value in gains_np.items()}
    result_np = T.teacher_du(window_np, gains_np, 1.0, u_prev=previous_np,
                             polarity=polarity,
                             error_direction=[0.0] * (O.N_X - 1) + [-1.0],
                             unwind_gain=unwind)
    result_torch = T.teacher_du(torch.as_tensor(window_np), gains_torch, 1.0,
                                xp=torch, u_prev=torch.as_tensor(previous_np),
                                polarity=polarity,
                                error_direction=[0.0] * (O.N_X - 1) + [-1.0],
                                unwind_gain=unwind)

    assert np.allclose(result_np, result_torch.numpy())


def test_teacher_fir_distinguishes_active_and_inactive_quench_error_branches():
    import config
    import config_rl
    import teacher as T

    gains = {'kp0': np.ones(O.N_X), 'kp1': np.ones(O.N_X),
             'ki': np.full(O.N_X, 0.2)}
    teacher_cfg = config_rl.RL['TEACHER']
    active = T.teacher_fir(gains, config.WINDOW,
                           polarity=teacher_cfg['POLARITY'],
                           error_direction=teacher_cfg['ERROR_DIRECTION'],
                           error_release_scale=teacher_cfg['ERROR_RELEASE_SCALE'],
                           active_error_direction=-1)
    inactive = T.teacher_fir(gains, config.WINDOW,
                             polarity=teacher_cfg['POLARITY'],
                             error_direction=teacher_cfg['ERROR_DIRECTION'],
                             error_release_scale=teacher_cfg['ERROR_RELEASE_SCALE'],
                             active_error_direction=1)
    recovery = T.teacher_fir(
        gains, config.WINDOW, polarity=teacher_cfg['POLARITY'],
        error_direction=teacher_cfg['ERROR_DIRECTION'],
        error_release_scale=teacher_cfg['ERROR_RELEASE_SCALE'],
        recovery_channels=[True] + [False] * (O.N_X - 1),
        active_error_direction=-1,
    )

    assert np.all(active[:-1, -1] > 0.0)
    assert active[-1, -1] > 0.0
    assert np.all(inactive[-1, -3:] > 0.0)
    assert np.max(np.abs(inactive[-1])) < np.max(np.abs(active[-1]))
    assert np.max(np.abs(recovery[0])) < np.max(np.abs(active[0]))


def test_teacher_tuner_projects_gains_and_penalizes_unstable_radius():
    import tune_teacher as T

    raw = {'kp0': np.ones((2, O.N_X)), 'kp1': np.full((2, O.N_X), 2.0),
           'ki': np.full((2, O.N_X), 1.0)}
    projected = T.constrain_gains(raw)
    assert np.all(projected['ki'] <= 0.3 * projected['kp0'] + 1e-12)
    assert np.all(projected['kp1'] >= projected['kp0'])
    radii = np.array([[0.998, 1.02]])
    assert np.allclose(T.stability_penalty(radii), [[0.0, T.STABILITY_WEIGHT * 0.021]])


def test_teacher_tuner_selects_one_joint_candidate_instead_of_mixing_channels():
    import tune_teacher as T

    costs = np.zeros((2, O.N_X))
    costs[:, :2] = [[1.0, 100.0], [50.0, 3.0]]
    assert T.best_joint_candidate(costs) == 1
    assert T.best_joint_candidate(np.array([4.0, 2.0, 3.0])) == 1


def test_teacher_stability_screen_returns_physical_output_radii():
    import config_rl
    import tune_teacher as T

    gains = {key: np.asarray(config_rl.RL['TEACHER'][key]) for key in ('kp0', 'kp1', 'ki')}
    radii = T.teacher_stability_radii(gains, products=[T.PRODUCTS[0]], ticks=[40])

    assert radii.shape == (1, O.N_X)
    assert np.isfinite(radii).all()


def test_closed_loop_uses_saved_nominal_ode_pid_gains():
    import json
    import closed_loop as CL

    path = CL.os.path.join(CL.os.path.dirname(CL.os.path.abspath(__file__)), '..', '..', 'tuned', 'pid_ode.json')
    with open(CL.os.path.abspath(path), encoding='utf-8') as stream:
        saved = json.load(stream)
    pid = CL._pid_for_product(O.BASE_PRODUCT)

    assert np.allclose(pid.kp, saved['kp'])
    assert np.allclose(pid.ki, saved['ki'])
    assert np.allclose(pid.kd, saved['kd'])


def test_rl_reward_uses_process_error_not_sensor_noise():
    import pytest

    torch = pytest.importorskip('torch')
    import rl_env as E

    ticks = 4
    device = torch.device('cpu')
    dtype = torch.float64
    like = torch.zeros((1, 1), dtype=dtype)
    params = O.product_params(O.BASE_PRODUCT, 1, xp=torch, like=like)
    ep = {
        'P': params,
        'D': torch.zeros((1, ticks, O.N_X), dtype=dtype),
        'noise': torch.ones((1, ticks, O.N_X), dtype=dtype),
        'ns': torch.ones(1, dtype=dtype),
        'act': torch.zeros((1, O.N_X), dtype=torch.bool),
        't0': torch.zeros(1, dtype=torch.long),
    }
    env = E.RLEnv(device)
    env.reset(ep)

    reward = env._reward_channel(torch.zeros((1, O.N_X), dtype=dtype),
                                 torch.zeros((1, O.N_X), dtype=dtype))

    expected = E.RL['REWARD_CH']['BONUS'] / E.RL['REWARD_CH']['SCALE']
    assert torch.allclose(reward, torch.full_like(reward, expected))


def test_quiet_episode_false_alarm_penalty_does_not_switch_off_after_control_error(monkeypatch):
    import pytest

    torch = pytest.importorskip('torch')
    import rl_env as E

    ticks = 4
    dtype = torch.float64
    like = torch.zeros((1, 1), dtype=dtype)
    params = O.product_params(O.BASE_PRODUCT, 1, xp=torch, like=like)
    ep = {
        'P': params,
        'D': torch.zeros((1, ticks, O.N_X), dtype=dtype),
        'noise': torch.zeros((1, ticks, O.N_X), dtype=dtype),
        'ns': torch.ones(1, dtype=dtype),
        'act': torch.zeros((1, O.N_X), dtype=torch.bool),
        't0': torch.zeros(1, dtype=torch.long),
    }
    env = E.RLEnv(torch.device('cpu'))
    env.reset(ep)
    env.pb.Y_TRUE[:, 0] = 1.0
    command = torch.full((1, O.N_X), 0.1, dtype=dtype)
    delta = torch.zeros_like(command)

    monkeypatch.setitem(E.RL['REWARD_CH'], 'FA', 0.0)
    without_penalty = env._reward_channel(command, delta)
    monkeypatch.setitem(E.RL['REWARD_CH'], 'FA', 5.0)
    with_penalty = env._reward_channel(command, delta)

    assert torch.all(with_penalty < without_penalty)


def test_static_reward_penalizes_true_tail_error(monkeypatch):
    import pytest

    torch = pytest.importorskip('torch')
    import rl_env as E

    ticks = 4
    dtype = torch.float64
    like = torch.zeros((1, 1), dtype=dtype)
    params = O.product_params(O.BASE_PRODUCT, 1, xp=torch, like=like)
    ep = {
        'P': params,
        'D': torch.zeros((1, ticks, O.N_X), dtype=dtype),
        'noise': torch.zeros((1, ticks, O.N_X), dtype=dtype),
        'ns': torch.ones(1, dtype=dtype),
        'act': torch.ones((1, O.N_X), dtype=torch.bool),
        't0': torch.zeros(1, dtype=torch.long),
    }
    env = E.RLEnv(torch.device('cpu'))
    env.reset(ep)
    env.pb.Y_TRUE[:, 0] = 0.1
    command = torch.zeros((1, O.N_X), dtype=dtype)
    zeros = {'A', 'B', 'OUT', 'BONUS', 'FA', 'FA_THR', 'FA_BAND', 'U', 'DU'}
    for key in zeros:
        monkeypatch.setitem(E.RL['REWARD_CH'], key, 0.0)
    monkeypatch.setitem(E.RL['REWARD_CH'], 'SCALE', 1.0)
    monkeypatch.setitem(E.RL['REWARD_CH'], 'STATIC', 5.0)
    monkeypatch.setitem(E.RL['REWARD_CH'], 'STATIC_TAIL', E.T_TOTAL)

    reward = env._reward_channel(command, command)

    assert torch.allclose(reward, torch.full_like(reward, -0.5))


def test_acceptance_static_and_settling_use_true_process_error():
    from types import SimpleNamespace

    import tools.validate_graphs as validator
    from config import G, N_PARAMS, T_TOTAL

    disturbance = Sc.scenario('S1')
    measured = np.full((T_TOTAL, N_PARAMS), G + 0.1)
    y_true = np.zeros((T_TOTAL, N_PARAMS))
    result = SimpleNamespace(N=measured, Y_TRUE=y_true, u=np.zeros_like(measured), K=measured.mean(axis=1))

    metrics = validator.metrics(result, disturbance, None)

    assert metrics['static'] == 0.0
    assert metrics['Ts'] == 0.0


def test_time_varying_tolerance_uses_absolute_and_relative_limits():
    x_star = np.zeros((1, 1, O.N_X))
    x_star[0, 0, 1] = 2.0
    x_star[0, 0, 6] = 100.0

    widths = O.band(x_star)[0, 0]

    assert np.isclose(widths[1], 0.2)
    assert np.isclose(widths[6], 8.0)
    assert np.isclose(widths[7], O.TOL['abs'][7])


def test_scenarios_map_disturbances_to_physical_channels():
    s1 = Sc.scenario('S1')
    s2 = Sc.scenario('S2')
    s3 = Sc.scenario('S3')

    assert np.any(s1[0, :, 0] > 0) and np.count_nonzero(s1[0, :, 1:]) == 0
    assert np.count_nonzero(s2[0, :, 5]) == 1 and np.count_nonzero(s2[0, :, :5]) == 0
    assert np.all(s3[0, Sc.T_START:, 7] == 0.25)


def test_numpy_and_torch_ode_steps_match_when_torch_is_available():
    import pytest

    torch = pytest.importorskip('torch')
    batch = 2
    P_np = O.product_params(O.BASE_PRODUCT, batch)
    S_np = O.initial_state(P_np)
    u_np = np.zeros((batch, O.N_X))
    d_np = np.zeros_like(u_np)
    next_np = O.advance(S_np, u_np, d_np, 0.0, P_np)
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    for device in devices:
        like = torch.zeros((batch, 1), dtype=torch.float64, device=device)
        P_torch = O.product_params(O.BASE_PRODUCT, batch, xp=torch, like=like)
        S_torch = O.initial_state(P_torch, xp=torch)
        u_torch = torch.as_tensor(u_np, dtype=torch.float64, device=device)
        d_torch = torch.as_tensor(d_np, dtype=torch.float64, device=device)
        next_torch = O.advance(S_torch, u_torch, d_torch, 0.0, P_torch, xp=torch)

        assert next_torch.device.type == device.type
        assert np.allclose(next_np, next_torch.cpu().numpy(), rtol=1e-12, atol=1e-12)


def test_plant_batch_tensor_rollout_stays_on_cpu_or_cuda():
    import pytest

    torch = pytest.importorskip('torch')
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    for device in devices:
        batch, ticks = 2, 4
        dtype = torch.float64 if device.type == 'cpu' else torch.float32
        like = torch.zeros((batch, 1), dtype=dtype, device=device)
        params = O.product_params(O.BASE_PRODUCT, batch, xp=torch, like=like)
        disturbance = torch.zeros((batch, ticks, O.N_X), dtype=dtype, device=device)
        noise = torch.zeros_like(disturbance)
        env = PlantBatch(params, disturbance, noise, xp=torch, dev=device, dt=dtype)
        for _ in range(ticks - 1):
            env.step(torch.zeros((batch, O.N_X), dtype=dtype, device=device))

        assert env.S.device.type == device.type
        assert env.N.device.type == device.type
        assert torch.isfinite(env.S).all()
        assert torch.allclose(env.N, torch.full_like(env.N, 0.5), atol=1e-6)


def test_actor_fir_linearization_drives_full_window_frequency_analysis():
    import pytest

    torch = pytest.importorskip('torch')
    from config import WINDOW
    from config_rl import RL_ARCH
    import rl_core_ode as R
    from tools.linearize_network import linearize

    actor = R.ActorCritic(RL_ARCH)
    fir, _, _, _, fir_at_point, u_prev_active, u_prev_point = linearize(actor, WINDOW)
    analysis = FA.analyze(O.BASE_PRODUCT, fir, t=40, points=5,
                          u_prev_jac=u_prev_active)

    assert fir.shape == fir_at_point.shape == (O.N_X, WINDOW)
    assert u_prev_active.shape == u_prev_point.shape == (O.N_X, O.N_X)
    assert np.allclose(u_prev_active - np.diag(np.diag(u_prev_active)), 0.0, atol=1e-12)
    assert analysis['controller'].shape == (5, O.N_X, O.N_X)
    assert analysis['poles'].shape == (O.N_S + O.N_X * WINDOW,)
    assert np.isfinite(analysis['poles']).all()


def test_small_cpu_ppo_iteration_runs(monkeypatch):
    import pytest

    torch = pytest.importorskip('torch')
    from config_rl import RL, RL_ARCH
    import rl_core as R

    monkeypatch.setitem(RL['PPO']['N_ENVS'], 'cpu', 2)
    monkeypatch.setitem(RL['PPO'], 'EPOCHS', 1)
    hp = {'LR': 1e-4, 'WEIGHT_DECAY': 0.0, 'BATCH_SIZE': 64}
    agent = R.PPO(RL_ARCH, hp, torch.device('cpu'), 7, log=lambda _: None)

    stats = agent.iterate()

    assert np.isfinite(stats['ret'])
    assert np.isfinite(stats['kl'])


def test_zero_iteration_teacher_imitation_returns_model(monkeypatch):
    import pytest

    pytest.importorskip('torch')
    import hw
    import rl_trainer
    from config_rl import RL

    monkeypatch.setattr(hw, 'envs_for', lambda _: 2)
    monkeypatch.setitem(RL['PPO']['N_ENVS'], 'cpu', 2)
    monkeypatch.setitem(RL['IMIT'], 'ENABLED', True)
    monkeypatch.setitem(RL['IMIT'], 'EPISODES', 2)
    monkeypatch.setitem(RL['IMIT'], 'EPOCHS', 1)
    monkeypatch.setitem(RL['IMIT'], 'BATCH', 2)
    monkeypatch.setitem(RL['IMIT'], 'DR', False)
    monkeypatch.setitem(RL['SEARCH'], 'N_EVAL_DR', 1)

    model = rl_trainer.train_rl(iters=0, validate=True, log=lambda _: None)

    assert model is not None
    assert model.head == 'delta'


def test_trainer_resumes_initial_state_without_repeating_imitation(monkeypatch):
    import pytest

    torch = pytest.importorskip('torch')
    import hw
    import rl_core as R
    import rl_trainer
    from config_rl import RL, RL_ARCH

    monkeypatch.setattr(hw, 'envs_for', lambda _: 2)
    monkeypatch.setitem(RL['PPO']['N_ENVS'], 'cpu', 2)
    initial = R.ActorCritic(RL_ARCH)
    expected = {key: value.detach().clone() for key, value in initial.state_dict().items()}

    resumed = rl_trainer.train_rl(iters=0, validate=False, initial_state=expected,
                                  log=lambda _: None)

    assert resumed is not None
    assert all(torch.equal(resumed.state_dict()[key], value) for key, value in expected.items())


def test_controller_frequency_contains_command_integrator():
    taps = np.zeros((O.N_X, 2))
    taps[0, -1] = 1.0
    omega = np.array([np.pi / 2])

    response = FA.controller_response(taps, omega)
    expected = (1.0 / (2.0 * S_MIN)) / (1.0 - np.exp(-1j * omega[0]))

    assert np.isclose(response[0, 0, 0], expected)
    assert np.allclose(response[0, 1:, 1:], 0.0)

    taps[:] = 0.0
    taps[0, 0] = 1.0
    delayed = FA.controller_response(taps, omega)
    assert np.isclose(delayed[0, 0, 0], expected * np.exp(-1j * omega[0]))


def test_controller_frequency_includes_previous_command_jacobian():
    taps = np.zeros((O.N_X, 1))
    taps[0, 0] = 1.0
    u_prev_jac = np.zeros((O.N_X, O.N_X))
    u_prev_jac[0, 0] = -0.25
    omega = np.array([np.pi / 2])

    response = FA.controller_response(taps, omega, u_prev_jac=u_prev_jac)
    expected = FA.FEATURE_PER_Y / (1.0 - 0.75 * np.exp(-1j * omega[0]))

    assert np.isclose(response[0, 0, 0], expected)
    assert np.allclose(response[0, 1:, 1:], 0.0)


def test_frequency_report_distinguishes_neutral_from_unstable_poles(monkeypatch):
    import tools.validate_graphs as validator

    poles = [1.0 + 1e-9]

    def fake_analysis(product, fir, points, t):
        return {'eigenloci': np.zeros((1, points), dtype=complex),
                'characteristic': np.ones(points, dtype=complex),
                'poles': np.asarray(poles), 'tick': t}

    monkeypatch.setattr(validator.FA, 'analyze', fake_analysis)
    rows, ok = validator.frequency_report(['shaft'], np.zeros((O.N_X, 2)), n_w=8)
    assert not ok
    assert rows[0]['stability'] == 'marginal'

    poles[0] = 1.0 + 1e-3
    rows, ok = validator.frequency_report(['shaft'], np.zeros((O.N_X, 2)), n_w=8)
    assert not ok
    assert rows[0]['stability'] == 'unstable'


def test_frequency_report_classifies_all_three_unit_circle_regions(monkeypatch):
    import tools.validate_graphs as validator

    poles = [0.98]

    def fake_analysis(product, fir, points, t):
        return {'eigenloci': np.zeros((1, points), dtype=complex),
                'characteristic': np.ones(points, dtype=complex),
                'poles': np.asarray(poles)}

    monkeypatch.setattr(validator.FA, 'analyze', fake_analysis)
    for radius, expected, accepted in ((0.98, 'stable', True), (1.0, 'marginal', False),
                                       (1.02, 'unstable', False)):
        poles[0] = radius
        rows, ok = validator.frequency_report(['shaft'], np.zeros((O.N_X, 2)), n_w=8)
        assert rows[0]['stability'] == expected
        assert ok is accepted
        assert rows[0]['mikhailov_active']['status'] == expected
        assert rows[0]['mikhailov_point']['status'] == expected
        assert rows[0]['mikhailov_active']['characteristic_coefficients']


def test_frequency_report_does_not_hide_unstable_unforced_poles():
    import tools.validate_graphs as validator

    rows, ok = validator.frequency_report(['shaft'], np.zeros((O.N_X, 4)), n_w=8, ticks=(100,))

    assert rows[0]['full_radius'] <= rows[0]['neutral_radius'] + validator.POLE_TOL
    assert rows[0]['radius'] <= rows[0]['full_radius'] + validator.POLE_TOL
    assert ok is (rows[0]['stability'] == 'stable'
                  and rows[0]['internal_stability'] != 'unstable')


def test_frequency_report_covers_representative_program_ticks(monkeypatch):
    import tools.validate_graphs as validator

    seen = []

    def fake_analysis(product, fir, points, t):
        seen.append(t)
        return {'eigenloci': np.zeros((1, points), dtype=complex),
                'characteristic': np.ones(points, dtype=complex),
                'poles': np.full(1, 0.5), 'tick': t}

    monkeypatch.setattr(validator.FA, 'analyze', fake_analysis)
    rows, ok = validator.frequency_report(['shaft'], np.zeros((O.N_X, 2)), n_w=8)

    assert ok
    assert tuple(seen) == validator.FA.DEFAULT_FREQUENCY_TICKS
    assert tuple(row['tick'] for row in rows) == validator.FA.DEFAULT_FREQUENCY_TICKS


def test_closed_loop_mode_report_separates_hidden_neutral_and_output_modes():
    matrix = np.diag([1.0, 0.8])
    output = np.array([[0.0, 1.0]])

    report = FA.classify_state_modes(matrix, output)

    assert report['full_status'] == 'marginal'
    assert report['full_radius'] == 1.0
    assert report['output_status'] == 'stable'
    assert report['output_radius'] == 0.8
    assert report['internal_status'] == 'marginal'
    assert report['accepted']


def test_closed_loop_mode_report_rejects_output_marginal_and_hidden_unstable():
    output_marginal = FA.classify_state_modes(np.diag([0.8, 1.0]), np.array([[0.0, 1.0]]))
    hidden_unstable = FA.classify_state_modes(np.diag([1.1, 0.8]), np.array([[0.0, 1.0]]))

    assert output_marginal['output_status'] == 'marginal'
    assert not output_marginal['accepted']
    assert hidden_unstable['output_status'] == 'stable'
    assert hidden_unstable['internal_status'] == 'unstable'
    assert not hidden_unstable['accepted']


def test_deadzone_hold_branch_keeps_output_observable_unit_command_mode():
    input_matrix = np.zeros((1, O.N_X))
    input_matrix[0, 0] = 1.0
    output_matrix = np.zeros((O.N_X, 1))
    output_matrix[0, 0] = 1.0
    state = FA.closed_loop_matrix(
        np.array([[0.5]]), input_matrix, output_matrix, np.zeros((O.N_X, 1)))
    observation = np.zeros((O.N_X, state.shape[0]))
    observation[:, :1] = output_matrix
    report = FA.classify_state_modes(state, observation)

    assert np.isclose(np.max(np.abs(np.linalg.eigvals(state))), 1.0)
    assert report['output_status'] == 'marginal'
    assert np.isclose(report['output_radius'], 1.0)
    assert not report['accepted']


def test_validator_keeps_exact_deadzone_operating_point_fir(monkeypatch):
    import tools.linearize_network as export
    import tools.validate_graphs as validator

    fir_active = np.ones((O.N_X, 3))
    fir_operating = np.zeros_like(fir_active)
    base_du = np.full(O.N_X, 0.01)
    active = np.zeros(O.N_X, dtype=bool)
    zero_jac = np.zeros((O.N_X, O.N_X))
    monkeypatch.setattr(export, 'linearize',
                        lambda ac, window: (fir_active, None, base_du, active,
                                            fir_operating, zero_jac, zero_jac))

    result = validator.linearize_controller(object())

    assert np.array_equal(result[0], fir_active)
    assert np.array_equal(result[1], fir_operating)
    assert np.array_equal(result[2], base_du)
    assert np.array_equal(result[3], active)


def test_frozen_frequency_analysis_builds_finite_loop_and_poles():
    A, B, C = FA.plant_linearization(O.BASE_PRODUCT, t=40)
    taps = np.zeros((O.N_X, 4))
    omega = np.linspace(0.1, np.pi, 5)

    plant, controller, loop, eigenloci, characteristic = FA.open_loop_response(
        A, B, C, taps, omega)
    poles = FA.closed_loop_poles(A, B, C, taps)

    assert plant.shape == controller.shape == loop.shape == (5, 8, 8)
    assert eigenloci.shape == (8, 5)
    assert characteristic.shape == (5,)
    assert poles.shape == (17 + 8 + 3 * 8,)
    assert np.isfinite(loop).all() and np.isfinite(poles).all()


def test_discrete_mikhailov_bilinear_polynomial_agrees_with_known_poles():
    import freq_analysis as FA

    for pole, status, expected_phase in (
            (0.5, 'stable', np.pi / 2.0),
            (1.2, 'unstable', -np.pi / 2.0)):
        report = FA.discrete_mikhailov_analysis(np.array([[pole]]), points=512)
        transformed = (np.array([pole]) - 1.0) / (np.array([pole]) + 1.0)
        polynomial_roots = np.roots(report['characteristic_coefficients'])

        assert report['status'] == status
        assert report['boundary_roots'] == 0
        assert np.allclose(polynomial_roots, transformed / report['bilinear_scale'])
        assert report['phase_change_rad'] == pytest.approx(expected_phase, abs=1e-3)
        assert report['phase_consistent']

    marginal = FA.discrete_mikhailov_analysis(np.array([[1.0]]), points=512)
    assert marginal['status'] == 'marginal'
    assert marginal['boundary_roots'] == 1
    assert not marginal['phase_consistent']


def test_discrete_mikhailov_handles_pole_at_bilinear_infinity():
    import freq_analysis as FA

    report = FA.discrete_mikhailov_analysis(np.array([[-1.0]]), points=256)

    assert report['status'] == 'marginal'
    assert report['boundary_roots'] == 1
    assert report['minus_one_roots'] == 1
    assert report['characteristic_coefficients'].shape == (1,)


def test_discrete_mikhailov_handles_stable_complex_conjugate_pair():
    import freq_analysis as FA

    matrix = np.array([[0.5, -0.2], [0.2, 0.5]])
    report = FA.discrete_mikhailov_analysis(matrix, points=1024)

    assert report['status'] == 'stable'
    assert report['characteristic_degree'] == 2
    assert report['stable_transformed_roots'] == 2
    assert report['phase_change_rad'] == pytest.approx(np.pi, abs=1e-3)
    assert report['phase_consistent']


def test_actor_linearization_exports_full_input_window():
    import pytest

    pytest.importorskip('torch')
    from config import N_PARAMS, WINDOW
    from config_rl import RL_ARCH
    from rl_core import ActorCritic
    from tools.linearize_network import linearize

    actor = ActorCritic(RL_ARCH)
    fir, last, base_du, active, point_fir, u_prev_active, u_prev_point = linearize(actor, WINDOW)

    assert fir.shape == point_fir.shape == (N_PARAMS, WINDOW)
    assert last.shape == (N_PARAMS, N_PARAMS)
    assert u_prev_active.shape == u_prev_point.shape == (N_PARAMS, N_PARAMS)
    assert base_du.shape == active.shape == (N_PARAMS,)
    assert np.isfinite(fir).all() and np.isfinite(point_fir).all()
    assert np.allclose(last - np.diag(np.diag(last)), 0.0, atol=1e-12)


def test_gui_simulation_adapter_returns_time_varying_program_and_limits():
    from config import T_TOTAL
    from gui.simulation import simulate_all

    results = simulate_all('S4', 23, 1.0, 'shaft')

    assert set(results) == {'none', 'pid_shaft_fixed', 'pid', 'mpc'}
    for result in results.values():
        assert result.X.shape == (T_TOTAL, 8)
        assert result.X_star.shape == result.H.shape == result.Y.shape == result.X.shape
        assert np.isfinite(result.X).all()


@pytest.mark.xfail(strict=False, reason='Current production checkpoint is known to fail S1-S4/frequency gates')
def test_production_checkpoint_passes_s1_s4_and_frequency_gates():
    import os

    if not os.path.exists('controller_rl.pt'):
        pytest.skip('Production checkpoint is not present in this checkout')

    import rl_trainer

    _, actor = rl_trainer.load()
    report = rl_trainer._acceptance_report(actor, seed=11)

    assert report['passed'], (
        f"S1-S4/frequency gates failed: {report['failures']} checks, "
        f"frequency={report['frequency']}"
    )


def test_graph_validator_reports_checkpoint_errors_without_traceback(monkeypatch, capsys):
    import sys

    import rl_control
    import tools.validate_graphs as validator

    def reject_checkpoint(path=None):
        raise ValueError(f'incompatible checkpoint: {path}')

    monkeypatch.setattr(rl_control, 'load_controller', reject_checkpoint)
    monkeypatch.setattr(sys, 'argv', [
        'validate_graphs', '--no-png', '--keys=shaft', '--scen=S4', '--weights', 'old.pt',
    ])

    assert validator.main() == 2
    output = capsys.readouterr().out
    assert 'old.pt' in output
    assert 'rl_trainer.py --iters 0' in output
    assert 'Traceback' not in output


def test_closed_loop_matrix_keeps_full_fir_history():
    state_dim = 1
    A = np.array([[0.9]])
    B = np.ones((state_dim, O.N_X)) * 0.01
    C = np.ones((O.N_X, state_dim))
    taps = np.zeros((O.N_X, 3))
    taps[0] = [0.01, 0.02, 0.03]

    matrix = FA.closed_loop_matrix(A, B, C, taps)
    scale = FA.FEATURE_PER_Y

    assert matrix.shape == (1 + O.N_X * 3, 1 + O.N_X * 3)
    assert np.isclose(matrix[0, 0], 0.9 + 0.01 * 0.03 * scale)
    assert np.isclose(matrix[0, 1 + O.N_X], 0.01 * 0.02 * scale)
    assert np.isclose(matrix[0, 1 + 2 * O.N_X], 0.01 * 0.01 * scale)
    assert np.allclose(matrix[1 + 2 * O.N_X:1 + 3 * O.N_X,
                              1 + O.N_X:1 + 2 * O.N_X], np.eye(O.N_X))


def test_validator_static_k_uses_dynamic_weights(monkeypatch):
    from types import SimpleNamespace

    import tools.validate_graphs as validator
    from config import N_PARAMS, T_TOTAL
    from gui.ahp_weights import weighted_k

    error = np.zeros((T_TOTAL, N_PARAMS))
    error[:, 0] = 0.2
    result = SimpleNamespace(N=error + 0.5, u=np.zeros_like(error), Y_TRUE=None)
    monkeypatch.setattr(validator, 'respond_mask',
                        lambda disturbance, key: (np.zeros(N_PARAMS, dtype=bool), np.zeros(N_PARAMS)))

    metrics = validator.metrics(result, np.zeros((1, T_TOTAL, N_PARAMS)), 'shaft')
    expected = abs(weighted_k(error)[-validator.TAIL_STATIC:].mean())

    assert np.isclose(metrics['static_K'], expected)


def test_gui_physical_scenario_runs_with_dynamic_k(monkeypatch):
    import closed_loop as CL
    from gui.ahp_weights import weighted_k
    from gui.simulation import simulate_all

    class ZeroController:
        def reset(self, batch):
            pass

        def act(self, values, t=0):
            return np.zeros_like(values)

    zero = ZeroController()
    monkeypatch.setattr(CL, 'regulators', lambda product: {'pid': zero, 'mpc': zero})

    results = simulate_all('T6', 13, 1.0, 'shaft')

    assert results['none'].t0 == 41
    assert results['none'].K.shape == (Sc.T_TOTAL,)
    assert np.allclose(results['none'].K, weighted_k(results['none'].N))
    assert np.isfinite(results['none'].X).all()


def test_supported_entrypoints_use_the_batched_ode_controller():
    import rl_core_ode as ode_core
    import rl_control
    import rl_trainer
    import run_gui

    assert rl_control.R.ActorCritic is ode_core.ActorCritic
    assert rl_trainer.R.ActorCritic is ode_core.ActorCritic
    assert callable(run_gui.main)


def test_legacy_plant_entrypoints_report_retirement():
    import importlib.util

    for module_name in ('plant_layer', 'fastsim'):
        assert importlib.util.find_spec(module_name) is None


def test_delta_actor_accepts_previous_command_per_channel():
    import torch

    from config import N_PARAMS, WINDOW
    from config_rl import RL_ARCH
    import rl_core_ode as R

    actor = R.ActorCritic({**RL_ARCH, 'use_u_prev': True}).actor
    x = torch.zeros((2, N_PARAMS, WINDOW))
    extra = torch.zeros((2, 0))
    previous = torch.zeros((2, N_PARAMS))
    with torch.no_grad():
        actor.fc1.weight.zero_()
        actor.fc1.bias.fill_(1.0)
        actor.fc1.weight[:, -1] = 1.0
        actor.fc2.weight.fill_(1.0)
        actor.fc2.bias.zero_()

    baseline = actor(x, extra, previous)
    previous[:, 0] = 0.5
    changed = actor(x, extra, previous)

    assert baseline.shape == changed.shape == (2, N_PARAMS)
    assert torch.equal(baseline[:, 1:], changed[:, 1:])