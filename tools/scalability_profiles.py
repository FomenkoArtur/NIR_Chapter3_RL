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

    The registry separates in-domain training support examples, a fixed
    in-envelope validation point, final stress profiles, and familiar
    product controls. It does not claim that a historical checkpoint was
    trained on exactly these examples; checkpoint data provenance must be
    supplied separately.
    """
    registry = {'train': {}, 'validation': {}, 'final': {}, 'control': {}}

    def profile(name, split, params, delay, multipliers, rationale, exposure):
        return {'name': name, 'split': split, 'P': params, 'actuator_delay_ticks': int(delay),
                'multipliers': dict(multipliers), 'rationale': rationale,
                'synthetic': True, 'calibrated_to_equipment': False,
                'cnn_training_exposure': exposure}

    for name, multipliers in STAGE4_TRAIN_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in multipliers.items():
            params[key] *= factor
        registry['train'][name] = profile(
            name, 'train', params, 0, multipliers,
            'illustrative in-domain support point; actual training must sample the full declared DR distribution',
            'intended_train_support_not_checkpoint_provenance')

    for name, multipliers in STAGE4_VALIDATION_FACTORS.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in multipliers.items():
            params[key] *= factor
        registry['validation'][name] = profile(
            name, 'validation', params, 0, multipliers,
            'fixed in-domain point evaluated only with validation seeds; held out by recipe, not outside the DR support',
            'validation_only_for_new_training')

    for name, item in hard_product_profiles().items():
        registry['final'][name] = profile(
            name, 'final', item['P'], item['actuator_delay_ticks'], item['multipliers'], item['rationale'],
            'final_test_not_for_CNN_training_or_selection')
    for name, spec in STAGE4_FINAL_ONLY.items():
        params = O.product_params(O.BASE_PRODUCT, 1)
        for key, factor in spec['multipliers'].items():
            params[key] *= factor
        registry['final'][name] = profile(
            name, 'final', params, spec['actuator_delay_ticks'], spec['multipliers'], spec['rationale'],
            'final_test_not_for_CNN_training_or_selection')

    for key, product in O.PRODUCTS.items():
        name = f'control_{key}'
        exposure = ('known_training_product_family' if key != O.NEW_PRODUCT else
                    'new_product_profile_inside_domain_randomization; checkpoint exposure unverified')
        registry['control'][name] = {
            'name': name, 'split': 'control', 'P': O.product_params(key, 1),
            'product': key, 'actuator_delay_ticks': 0, 'multipliers': dict(product),
            'rationale': 'control case for checking that the hybrid does not degrade an easy/familiar operating profile',
            'synthetic': False, 'calibrated_to_equipment': False,
            'cnn_training_exposure': exposure,
        }
    return registry