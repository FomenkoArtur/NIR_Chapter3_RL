"""Predeclared synthetic parameter profiles for scale-transfer experiments."""

import numpy as np

import plant_equations as O

# What-if multipliers, not calibrated machine or material specifications.
STRESS_FACTORS = {
    'weak_fast_actuators': {**{key: 0.35 for key in O.AUTH},
                            **{key: 0.65 for key in O.TIMES}},
    'strong_slow_actuators': {**{key: 2.5 for key in O.AUTH},
                              **{key: 2.5 for key in O.TIMES}},
    'coupled_slow_process': {**{key: 2.0 for key in O.TIMES},
                             **{key: 4.0 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')},
                             'j': 0.65},
    'joint_high_variation': {**{key: 0.45 for key in O.AUTH},
                             **{key: 2.25 for key in O.TIMES},
                             **{key: 3.0 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')},
                             'j': 0.65, 'kc': 1.8},
}
VALIDATION_PROFILE_NAME = 'transfer_validation'
VALIDATION_PROFILE_FACTOR = 1.5
STAGE4_TRAIN_MULTIPLIER_RANGE = (0.4, 1.8)
STAGE4_VALIDATION_EXTRAPOLATION_RANGE = (1.8, 2.2)
STAGE4_TRAIN_PROFILE_COUNT = 8
STAGE4_VALIDATION_PROFILE_COUNT = 8
STAGE4_VALIDATION_CONTROL_PROFILE_COUNT = 64
STAGE4_TRAIN_PROFILE_SEED = 8_000_000
STAGE4_VALIDATION_PROFILE_SEED = 8_050_000
STAGE4_VALIDATION_CONTROL_PROFILE_SEED = 8_060_000
STAGE4_CONTROL_PROFILE_COUNT = 128
STAGE4_CONTROL_PROFILE_SEED = 8_150_000
FINAL_PROFILE_COUNT_PER_MECHANISM = 8
FINAL_PROFILE_SEED = 8_400_000
FINAL_MISMATCH_SEED = 8_410_000
FINAL_ACTUATOR_LAG_RANGE = (0.5, 1.5)
FINAL_SENSOR_BIAS_RANGE = (-0.02, 0.02)
FINAL_COLORED_NOISE_RHO_RANGE = (0.55, 0.80)
FINAL_SENSOR_QUANTIZATION_STEP = 0.02
A2_VALIDATION_PROFILE_COUNT = 16
A2_VALIDATION_PROFILE_SEED = 82_000_000
A2_VALIDATION_MULTIPLIER_RANGE = (1.8, 2.2)

# Predeclared digital what-if products. These are engineering stress axes,
# not measured machine specifications and not selected using CNN results.
HARD_PRODUCT_SPECS = {
    'authority_x2p5_delay_3': {
        'multipliers': {**{key: 2.5 for key in O.AUTH}, **{key: 1.5 for key in O.TIMES}},
        'actuator_delay_ticks': 3,
        'rationale': 'high actuator authority with added command dead time',
    },
    'coupling_x4_slow_delay_2': {
        'multipliers': {**{key: 4.0 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')},
                        **{key: 2.0 for key in O.TIMES}, 'j': 0.65},
        'actuator_delay_ticks': 2,
        'rationale': 'stronger cross-channel effects, slower process, and command dead time',
    },
    'combined_authority_coupling_delay_3': {
        'multipliers': {**{key: 2.0 for key in O.AUTH + O.TIMES},
                        **{key: 3.0 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')}, 'j': 0.65},
        'actuator_delay_ticks': 3,
        'rationale': 'combined actuator, inertia, and coupling mismatch with command dead time',
    },
}

STAGE4_TRAIN_FACTORS = {
    'dr_low_authority': {**{key: 0.85 for key in O.AUTH}, **{key: 0.90 for key in O.TIMES}, 'j': 0.90},
    'dr_high_coupling': {**{key: 1.10 for key in O.AUTH}, **{key: 1.15 for key in O.TIMES},
                         **{key: 1.25 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')}, 'j': 1.10},
}
STAGE4_VALIDATION_FACTORS = {
    'in_envelope_holdout': {**{key: 1.20 for key in O.AUTH}, **{key: 1.30 for key in O.TIMES},
                            **{key: 1.20 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')}, 'j': 1.40},
    'mild_extrapolation': {**{key: 2.0 for key in O.AUTH}, **{key: 2.0 for key in O.TIMES},
                           **{key: 2.0 for key in ('cw', 'cv', 'cvz', 'cb', 'kpw')}, 'j': 2.0},
}
STAGE4_FINAL_ONLY = {
    'deadtime_only_final_2': {
        'multipliers': {}, 'actuator_delay_ticks': 2,
        'rationale': 'unseen mechanism: two-tick command dead time with nominal plant parameters',
    },
}


def stress_profiles():
    """Return deterministic, positive synthetic profiles declared independently of CNN performance."""
    profiles = {'base': O.product_params(O.BASE_PRODUCT, 1)}
    for name, factors in STRESS_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in factors.items():
            if key not in params or not np.isfinite(factor) or factor <= 0.0:
                raise ValueError(f'Некорректный stress-множитель {key}={factor!r}')
            params[key] *= factor
        profiles[name] = params
    return profiles


def transfer_validation_profile():
    """Return a fixed in-envelope validation point, separate from the 2.5x test profile."""
    params = O.product_params(O.BASE_PRODUCT, 1)
    for key in O.AUTH + O.TIMES:
        params[key] *= VALIDATION_PROFILE_FACTOR
    return params


def hard_product_profiles():
    """Return fixed synthetic stress products and their explicit actuator delays."""
    profiles = {}
    for name, spec in HARD_PRODUCT_SPECS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in spec['multipliers'].items():
            if key not in params or not np.isfinite(factor) or factor <= 0.0:
                raise ValueError(f'Некорректный hard-product множитель {key}={factor!r}')
            params[key] *= factor
        profiles[name] = {
            'P': params,
            'actuator_delay_ticks': int(spec['actuator_delay_ticks']),
            'multipliers': dict(spec['multipliers']),
            'rationale': spec['rationale'],
            'synthetic': True,
        }
    return profiles


def stage4_profile_registry():
    """Return the predeclared Stage-4 data split registry.

    Previously inspected stress cases are development data, never final
    holdout. Final cases are fresh deterministic profile clusters for three
    held-out mechanisms. This registry is a DRAFT until supervisor approval;
    control entries are candidates pending PID-only screening.
    """
    registry = {'train': {}, 'validation': {}, 'development': {}, 'final': {}, 'control': {}}

    def profile(name, split, params, delay, multipliers, rationale, exposure, mechanism=None,
                actuator_lag_ticks=0.0, sensor_model=None):
        return {'name': name, 'split': split, 'P': params, 'actuator_delay_ticks': int(delay),
                'actuator_lag_ticks': float(actuator_lag_ticks), 'sensor_model': sensor_model,
                'multipliers': dict(multipliers), 'rationale': rationale,
                'synthetic': True, 'calibrated_to_equipment': False,
                'cnn_training_exposure': exposure, 'mechanism': mechanism}

    def randomized_profile(rng, name, split, multiplier_range, exposure):
        params = O.product_params(O.BASE_PRODUCT, 1)
        multipliers = {}
        keys = tuple(dict.fromkeys(O.RANDOMIZED + ('j',)))
        for key in keys:
            factor = rng.uniform(*multiplier_range, size=params[key].shape)
            params[key] *= factor
            multipliers[key] = factor.tolist()
        return profile(name, split, params, 0, multipliers,
                       f'fresh deterministic profile sampled from the declared {split} multiplier range', exposure)

    train_rng = np.random.default_rng(STAGE4_TRAIN_PROFILE_SEED)
    for index in range(STAGE4_TRAIN_PROFILE_COUNT):
        name = f'train_dr_{index:02d}'
        registry['train'][name] = randomized_profile(
            train_rng, name, 'train', STAGE4_TRAIN_MULTIPLIER_RANGE,
            'fresh_train_support; actual rollouts must sample full domain-randomization distribution')

    validation_rng = np.random.default_rng(STAGE4_VALIDATION_PROFILE_SEED)
    for index in range(STAGE4_VALIDATION_PROFILE_COUNT):
        name = f'validation_extrapolation_{index:02d}'
        registry['validation'][name] = randomized_profile(
            validation_rng, name, 'validation', STAGE4_VALIDATION_EXTRAPOLATION_RANGE,
            'fresh_validation_only; mild extrapolation of seen mechanisms')

    validation_control_rng = np.random.default_rng(STAGE4_VALIDATION_CONTROL_PROFILE_SEED)
    for index in range(STAGE4_VALIDATION_CONTROL_PROFILE_COUNT):
        name = f'validation_control_{index:02d}'
        item = randomized_profile(
            validation_control_rng, name, 'validation', (0.9, 1.1),
            'fresh_validation_control_candidate; PID-only screening required')
        item['validation_role'] = 'control_candidate'
        item['control_screening_required'] = True
        registry['validation'][name] = item

    # These pre-existing recipes have already appeared in development reports;
    # do not recycle their fingerprints as fresh train/validation evidence.
    for name, multipliers in STAGE4_TRAIN_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in multipliers.items():
            params[key] *= factor
        registry['development'][name] = profile(
            name, 'development', params, 0, multipliers,
            'previously examined recipe; retained for development only', 'previously_viewed_development')

    for name, multipliers in STAGE4_VALIDATION_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in multipliers.items():
            params[key] *= factor
        registry['development'][name] = profile(
            name, 'development', params, 0, multipliers,
            'previously examined recipe; retained for development only', 'previously_viewed_development')

    for name, multipliers in STRESS_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in multipliers.items():
            params[key] *= factor
        registry['development'][name] = profile(
            name, 'development', params, 0, multipliers,
            'previously inspected synthetic stress profile; development only, excluded from final inference',
            'previously_viewed_development')

    for name, item in hard_product_profiles().items():
        registry['development'][name] = profile(
            name, 'development', item['P'], item['actuator_delay_ticks'], item['multipliers'], item['rationale'],
            'previously_viewed_development')
    for name, spec in STAGE4_FINAL_ONLY.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in spec['multipliers'].items():
            params[key] *= factor
        registry['development'][name] = profile(
            name, 'development', params, spec['actuator_delay_ticks'], spec['multipliers'], spec['rationale'],
            'previously_viewed_development')

    rng = np.random.default_rng(FINAL_PROFILE_SEED)
    mismatch_rng = np.random.default_rng(FINAL_MISMATCH_SEED)
    coupling = ('cw', 'cv', 'cvz', 'cb', 'kpw')
    mechanisms = ('actuator_deadtime', 'strong_cross_coupling', 'high_actuator_authority')
    for mechanism in mechanisms:
        for index in range(FINAL_PROFILE_COUNT_PER_MECHANISM):
            name = f'final_{mechanism}_{index:02d}'
            params = O.product_params(O.BASE_PRODUCT, 1)
            multipliers = {}
            randomize_authority = mechanism != 'high_actuator_authority'
            for key in O.TIMES + (O.AUTH if randomize_authority else ()):
                factor = float(rng.uniform(0.85, 1.15))
                params[key] *= factor
                multipliers[key] = factor
            delay = 0
            if mechanism == 'actuator_deadtime':
                delay = int(rng.choice((1, 2, 3)))
            elif mechanism == 'strong_cross_coupling':
                for key in coupling:
                    factor = float(rng.uniform(3.2, 4.2))
                    params[key] *= factor
                    multipliers[key] = factor
            else:
                for key in O.AUTH:
                    factor = float(rng.uniform(2.05, 2.95))
                    params[key] *= factor
                    multipliers[key] = factor
            actuator_lag = float(mismatch_rng.uniform(*FINAL_ACTUATOR_LAG_RANGE))
            sensor_model = {
                'bias': mismatch_rng.uniform(*FINAL_SENSOR_BIAS_RANGE, size=8).tolist(),
                'colored_noise_rho': float(mismatch_rng.uniform(*FINAL_COLORED_NOISE_RHO_RANGE)),
                'quantization_step': FINAL_SENSOR_QUANTIZATION_STEP,
                'units': 'tolerance-normalized measurement error',
            }
            registry['final'][name] = profile(
                name, 'final', params, delay, multipliers,
                f'fresh synthetic holdout for {mechanism}; includes actuator lag and sensor mismatch; never use for CNN selection',
                'final_test_not_for_CNN_training_or_selection', mechanism,
                actuator_lag_ticks=actuator_lag, sensor_model=sensor_model)

    for key, product in O.PRODUCTS.items():
        name = f'control_{key}'
        exposure = ('known_training_product_family' if key != O.NEW_PRODUCT else
                    'new_product_profile_inside_domain_randomization; checkpoint exposure unverified')
        registry['control'][name] = {
            'name': name, 'split': 'control', 'P': O.product_params(key, 1),
            'product': key, 'actuator_delay_ticks': 0, 'multipliers': dict(product),
            'actuator_lag_ticks': 0.0, 'sensor_model': None,
            'rationale': 'control candidate; must pass a predeclared PID-only fixed-versus-retuned screen before confirmatory use',
            'synthetic': False, 'calibrated_to_equipment': False,
            'cnn_training_exposure': exposure, 'control_screening_required': True,
        }
    control_rng = np.random.default_rng(STAGE4_CONTROL_PROFILE_SEED)
    control_keys = tuple(dict.fromkeys(O.RANDOMIZED + ('j',)))
    for index in range(STAGE4_CONTROL_PROFILE_COUNT):
        name = f'control_candidate_{index:02d}'
        params = O.product_params(O.BASE_PRODUCT, 1)
        multipliers = {}
        for key in control_keys:
            factor = control_rng.uniform(0.9, 1.1, size=params[key].shape)
            params[key] *= factor
            multipliers[key] = factor.tolist()
        registry['control'][name] = profile(
            name, 'control', params, 0, multipliers,
            'fresh nominal-neighbour candidate; eligibility is determined only by the preregistered PID-only screen',
            'control_screen_only', 'nominal_neighbour')
        registry['control'][name]['control_screening_required'] = True
    return registry


def stage4_a2_validation_profiles():
    """Fresh, isolated validation clusters for the preregistered A2 run."""
    rng = np.random.default_rng(A2_VALIDATION_PROFILE_SEED)
    keys = tuple(dict.fromkeys(O.RANDOMIZED + ('j',)))
    profiles = []
    for index in range(A2_VALIDATION_PROFILE_COUNT):
        name = f'validation_extrapolation_a2_{index:02d}'
        params = O.product_params(O.BASE_PRODUCT, 1)
        multipliers = {}
        for key in keys:
            factor = rng.uniform(*A2_VALIDATION_MULTIPLIER_RANGE, size=params[key].shape)
            params[key] *= factor
            multipliers[key] = factor.tolist()
        profiles.append({
            'name': name, 'split': 'validation', 'P': params,
            'actuator_delay_ticks': 0, 'actuator_lag_ticks': 0.0,
            'sensor_model': None, 'multipliers': multipliers,
            'rationale': 'fresh A2-only validation extrapolation profile, generated before A2 training',
            'synthetic': True, 'calibrated_to_equipment': False,
            'cnn_training_exposure': 'A2_validation_only_never_train_control_or_final',
            'validation_role': None, 'control_screening_required': False,
            'mechanism': 'parameter_extrapolation',
        })
    return profiles


def measurement_noise(profile, seeds, horizon, n_channels):
    """Generate deterministic white or stationary AR(1) standard-normal sensor noise."""
    seeds = [int(seed) for seed in seeds]
    white = np.stack([np.random.default_rng(seed).standard_normal((horizon, n_channels))
                      for seed in seeds])
    rho = float((profile.get('sensor_model') or {}).get('colored_noise_rho', 0.0))
    if not np.isfinite(rho) or abs(rho) >= 1.0:
        raise ValueError('colored_noise_rho must be finite and strictly between -1 and 1')
    if rho == 0.0:
        return white
    colored = np.empty_like(white)
    colored[:, 0] = white[:, 0]
    innovation_scale = np.sqrt(1.0 - rho ** 2)
    for tick in range(1, horizon):
        colored[:, tick] = rho * colored[:, tick - 1] + innovation_scale * white[:, tick]
    return colored


def sensor_arguments(profile):
    model = profile.get('sensor_model') or {}
    return {'sensor_bias': model.get('bias'),
            'sensor_quantization': model.get('quantization_step')}