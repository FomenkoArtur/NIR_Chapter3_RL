"""Configuration for PPO on the physical ODE environment."""

import json
import os

from teacher import (DEFAULT_ERROR_DEADBAND, DEFAULT_ERROR_RELEASE_SCALE,
                    DEFAULT_ERROR_WINDOW, DEFAULT_PERSISTENCE_WINDOW,
                    DEFAULT_DERIVATIVE_SCALE,
                    DEFAULT_FAST_ERROR_THRESHOLD, DEFAULT_FAST_PERSISTENCE_WINDOW,
                    DEFAULT_FAST_GATE_CHANNELS, DEFAULT_FAST_TREND_THRESHOLD,
                    DEFAULT_FAST_TREND_WINDOW,
                    DEFAULT_RELEASE_DEADBAND, DEFAULT_RELEASE_PERSISTENCE_WINDOW,
                    DEFAULT_RECOVERY_SCALE,
                    DEFAULT_UNWIND_ERROR_MIN, DEFAULT_UNWIND_GAIN,
                    MAX_KI_KP0_RATIO, validate_gains)
import plant_equations as O

_TUNED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tuned')

RL = {
    'ALGO': os.environ.get('NIR_RL_ALGO') or 'ppo',
    'FEAT': 'u',
    'REF': {'MODE': 'tau'},
    'IMIT': {
        'ENABLED': (os.environ.get('NIR_RL_IMIT') or '1') == '1',
        'EPISODES': 256, 'EPOCHS': 20, 'LR': 2e-3, 'BATCH': 4096,
        'DR': True, 'LOG_STD_AFTER': -3.0, 'VF_WARMUP_ITERS': 3,
    },
    'TEACHER': {
        'kp0': [0.2209269763, 0.7428475463, 0.4348103163, 0.0938304681,
                0.1961041579, 0.6242249260, 0.2018884692, 0.1247123485],
        'kp1': [6.0093764859, 0.7428475463, 1.3797322017, 6.8353024132,
                0.5635147358, 1.3547486297, 2.5809258314, 2.3184362152],
        'ki': [0.0662780928, 0.1133424937, 0.1304430948, 0.0281491404,
               0.0588312473, 0.1872674778, 0.0605665407, 0.0374137045],
        'POLARITY': [1.0] * 8,
        'ERROR_DIRECTION': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        'E_DEADBAND': DEFAULT_ERROR_DEADBAND,
        'E_DEADBAND_WINDOW': DEFAULT_ERROR_WINDOW,
        'PERSISTENCE_WINDOW': DEFAULT_PERSISTENCE_WINDOW,
        'FAST_ERROR_THRESHOLD': DEFAULT_FAST_ERROR_THRESHOLD,
        'FAST_PERSISTENCE_WINDOW': DEFAULT_FAST_PERSISTENCE_WINDOW,
        'FAST_TREND_WINDOW': DEFAULT_FAST_TREND_WINDOW,
        'FAST_TREND_THRESHOLD': DEFAULT_FAST_TREND_THRESHOLD,
        'FAST_GATE_CHANNELS': list(DEFAULT_FAST_GATE_CHANNELS),
        'RELEASE_PERSISTENCE_WINDOW': DEFAULT_RELEASE_PERSISTENCE_WINDOW,
        'RELEASE_DEADBAND': DEFAULT_RELEASE_DEADBAND,
        'ERROR_RELEASE_SCALE': [DEFAULT_RECOVERY_SCALE] + [1.0] * 6 + [DEFAULT_ERROR_RELEASE_SCALE],
        'DERIVATIVE_SCALE': [1.0] * 7 + [DEFAULT_DERIVATIVE_SCALE],
        'KI_KP0_MAX_RATIO': MAX_KI_KP0_RATIO,
        'UNWIND_GAIN': [DEFAULT_UNWIND_GAIN] + [0.0] * 7,
        'UNWIND_ERROR_MIN': DEFAULT_UNWIND_ERROR_MIN,
    },
    'REWARD_CH': {
        'A': 1.0, 'B': 1.0, 'OUT': 1.0, 'BONUS': 0.2,
        'FA': 50.0, 'FA_THR': 0.015, 'FA_BAND': 0.008, 'U': 0.02, 'DU': 0.1,
        'STATIC': 50.0, 'STATIC_TAIL': 20,
        'SCALE': 50.0,
    },
    'DR': {
        'STRENGTH': 1.0,
        'NOISE': (0.5, 3.0),
        # Broader training marginals for zero-shot transfer; the 2.5x
        # strong_slow benchmark remains strictly outside these ranges.
        'RANGES': {key: (0.4, 1.8) for key in O.RANDOMIZED},
    },
    'OOD': [
        {'name': 'износ x3', 'mult': {'kw': 3.0}},
        {'name': 'привод x0.5', 'mult': {'kx': 0.5, 'kf': 0.5, 'kv': 0.5, 'kh': 0.5, 'kag': 0.5}},
        {'name': 'привод x1.8', 'mult': {'kx': 1.8, 'kf': 1.8, 'kv': 1.8, 'kh': 1.8, 'kag': 1.8}},
        {'name': 'жёсткость x0.5', 'mult': {'j': 0.5}},
        {'name': 'инерция x2', 'mult': {'Tth': 2.0, 'Tf': 2.0, 'TR': 2.0, 'Tv': 2.0,
                                        'Tpl': 2.0, 'Tag': 2.0, 'Cf': 1.8, 'Cp': 2.0}},
        {'name': 'связи x4', 'mult': {'cw': 4.0, 'cv': 4.0, 'cvz': 4.0, 'cb': 4.0, 'kpw': 4.0}},
        {'name': 'шум x8', 'ns': 8.0},
        {'name': 'новая номенклатура', 'product': 'Вал Ø40, сталь 40Х (новая)'},
    ],
    'PPO': {
        'N_ENVS': {'cuda': 1024, 'cpu': 64, 'xpu': 64},
        'ACCEPTANCE_FRACTION': 0.75,
        'GAMMA': 0.98, 'LAMBDA': 0.95, 'CLIP': 0.2, 'EPOCHS': 4,
        'VF_COEF': 0.5, 'ENT_COEF': 0.001, 'MAX_GRAD': 0.5, 'TARGET_KL': 0.03,
        'LOG_STD_INIT': -0.7, 'LOG_STD_MIN': -5.0, 'PRIV_CRITIC': True,
        'CUDA_GRAPH': True, 'ITERS': 200, 'BC_COEF': 0.0,
    },
    'HEAD': {
        'DU_MAX': 1.0,
        'DEADZONE_DU': 0.003,
    },
    'HYBRID': {
        'ALPHA': 0.25,
        'RESIDUAL_MAX': 0.10,
        'LOCAL_GAIN_LIMIT': 0.25,
        'APPLY_LOCAL_GAIN_LIMIT': False,
        'RESIDUAL_PENALTY': 0.1,
        'ACTUATOR_DU_MAX': 1.0,
        'LOG_STD_INIT': -2.0,
    },
    'METRIC': {
        'W_IAE': 1.0, 'W_TS': 3.0, 'W_OS': 5.0, 'W_EN': 0.5, 'W_FA': 2.0,
        'W_ZE': 10.0, 'OS_FROM': 10, 'W_ST': 60.0, 'W_FAC': 40.0, 'ST_TAIL': 20,
    },
    'SEARCH': {'EVAL_EVERY': 10, 'N_EVAL_DR': 48, 'N_OOD_EP': 4, 'N_QUIET': 4, 'N_TEST_REP': 3},
    'SEEDS': {'EVAL': 160000, 'OOD': 170000, 'NOMINAL': 180000, 'TESTS': 190000},
}
RL_ARCH = {
    'net': 'channel', 'c1': 32, 'c2': 64, 'c3': 64,
    'k1': 5, 'k2': 3, 'k3': 3, 'norm': 'none', 'pool': 8,
    'skip': 4, 'fc': 128, 'head': 'delta', 'use_u_prev': True,
}
RL_TRAIN = {'LR': float(os.environ.get('NIR_RL_LR') or 1e-4),
            'WEIGHT_DECAY': 1e-8, 'BATCH_SIZE': 1024}

_teacher_path = os.environ.get('NIR_TEACHER_FILE') or os.path.join(_TUNED_DIR, 'teacher_ode.json')
if not os.path.isabs(_teacher_path):
    _teacher_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), _teacher_path)
if os.path.exists(_teacher_path):
    with open(_teacher_path, encoding='utf-8') as f:
        _teacher = json.load(f)
    RL['TEACHER'].update({key: _teacher[key] for key in ('kp0', 'kp1', 'ki')})
    for key in ('POLARITY', 'ERROR_DIRECTION', 'ERROR_RELEASE_SCALE', 'DERIVATIVE_SCALE',
                'PERSISTENCE_WINDOW', 'RELEASE_PERSISTENCE_WINDOW', 'RELEASE_DEADBAND',
                'FAST_ERROR_THRESHOLD', 'FAST_PERSISTENCE_WINDOW',
                'FAST_TREND_WINDOW', 'FAST_TREND_THRESHOLD',
                'FAST_GATE_CHANNELS',
                'UNWIND_GAIN', 'UNWIND_ERROR_MIN'):
        if key in _teacher:
            RL['TEACHER'][key] = _teacher[key]

validate_gains(RL['TEACHER'], RL['TEACHER']['KI_KP0_MAX_RATIO'])

if RL['ALGO'] != 'ppo':
    raise AssertionError("NIR_RL_ALGO: реализован только 'ppo'")