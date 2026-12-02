"""Configuration for PPO on the physical ODE environment."""

import json
import os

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
        'kp0': [0.877, 0.609, 0.437, 1.135, 0.676, 0.414, 0.067, 0.211],
        'kp1': [2.070, 1.270, 1.145, 1.138, 0.676, 3.708, 2.627, 1.673],
        'ki': [0.188, 0.104, 0.194, 0.014, 0.173, 0.249, 0.076, 0.102],
    },
    'REWARD_CH': {
        'A': 1.0, 'B': 1.0, 'OUT': 1.0, 'BONUS': 0.2,
        'FA': 50.0, 'FA_THR': 0.015, 'FA_BAND': 0.008, 'U': 0.02, 'DU': 0.1,
        'STATIC': 50.0, 'STATIC_TAIL': 20,
        'SCALE': 50.0,
    },
    'DR': {'STRENGTH': 1.0, 'NOISE': (0.5, 3.0)},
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
    'HEAD': {'DU_MAX': 1.0, 'DEADZONE_DU': 0.015},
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
    RL['TEACHER'] = {key: _teacher[key] for key in ('kp0', 'kp1', 'ki')}

if RL['ALGO'] != 'ppo':
    raise AssertionError("NIR_RL_ALGO: реализован только 'ppo'")