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