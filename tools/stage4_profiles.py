"""Pre-registered profile split for a future CNN-residual transfer study.

Training is specified as the existing domain-randomization recipe. Validation
and final-test profiles are fixed independently; actuator dead time appears
only in the final-test split. All profiles remain synthetic digital-twin
what-ifs, not measured production specifications.
"""

from copy import deepcopy

import numpy as np

import plant_equations as O


TRAIN_PROFILES = ("domain_randomization_train",)
VALIDATION_PROFILES = ("in_domain_validation",)
CONTROL_PROFILES = ("nominal_shaft_control", "nominal_flange_control")
FINAL_TEST_PROFILES = ("heldout_deadtime_2", "heldout_deadtime_3", "heldout_deadtime_coupling_3")


def _scaled_params(product, factors):
    params = O.product_params(product, 1)
    for key, factor in factors.items():
        if key not in params or not np.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"invalid profile multiplier {key}={factor!r}")
        params[key] = params[key] * factor
    return params


def profile_registry():
    """Return a fresh registry; train entries are recipes, other entries have P."""
    registry = {
        TRAIN_PROFILES[0]: {
            "partition": "train", "product": O.BASE_PRODUCT, "P": None,
            "actuator_delay_ticks": 0, "synthetic": True,
            "recipe": "O.randomize(product_params, rng, strength=RL['DR']['STRENGTH'])",
            "mechanisms": ["parameter variation within the declared DR ranges"],
        },
        VALIDATION_PROFILES[0]: {
            "partition": "validation", "product": O.BASE_PRODUCT,
            "P": _scaled_params(O.BASE_PRODUCT, {key: 1.20 for key in O.AUTH + O.TIMES}),
            "actuator_delay_ticks": 0, "synthetic": True,
            "recipe": "fixed in-DR authority and time-constant point (1.20x)",
            "mechanisms": ["in-DR parameter transfer; no actuator dead time"],
        },
        CONTROL_PROFILES[0]: {
            "partition": "control", "product": O.BASE_PRODUCT,
            "P": O.product_params(O.BASE_PRODUCT, 1), "actuator_delay_ticks": 0,
            "synthetic": True, "recipe": "nominal shaft; no transfer challenge",
            "mechanisms": ["nominal control profile"],
        },
        CONTROL_PROFILES[1]: {
            "partition": "control", "product": "Фланец Ø80, сталь 40Х",
            "P": O.product_params("Фланец Ø80, сталь 40Х", 1), "actuator_delay_ticks": 0,
            "synthetic": True, "recipe": "declared product profile; no actuator dead time",
            "mechanisms": ["nominal in-family product change"],
        },
        FINAL_TEST_PROFILES[0]: {
            "partition": "final_test", "product": O.BASE_PRODUCT,
            "P": O.product_params(O.BASE_PRODUCT, 1), "actuator_delay_ticks": 2,
            "synthetic": True, "recipe": "nominal parameters plus unseen two-tick command dead time",
            "mechanisms": ["actuator dead time (absent from train and validation recipes)"],
        },
        FINAL_TEST_PROFILES[1]: {
            "partition": "final_test", "product": O.BASE_PRODUCT,
            "P": _scaled_params(O.BASE_PRODUCT, {key: 1.20 for key in O.AUTH}),
            "actuator_delay_ticks": 3, "synthetic": True,
            "recipe": "in-DR authority plus unseen three-tick command dead time",
            "mechanisms": ["actuator dead time (absent from train and validation recipes)"],
        },
        FINAL_TEST_PROFILES[2]: {
            "partition": "final_test", "product": O.BASE_PRODUCT,
            "P": _scaled_params(O.BASE_PRODUCT, {
                **{key: 2.0 for key in O.AUTH + O.TIMES},
                **{key: 3.0 for key in ("cw", "cv", "cvz", "cb", "kpw")},
                "j": 0.65,
            }),
            "actuator_delay_ticks": 3, "synthetic": True,
            "recipe": "unseen three-tick command dead time with 3x cross-channel coupling and reduced stiffness",
            "mechanisms": ["actuator dead time", "out-of-DR coupling strength", "reduced structural stiffness"],
        },
    }
    return deepcopy(registry)


def validate_registry(registry=None):
    """Reject split overlap, invalid parameters, or dead time outside final test."""
    registry = profile_registry() if registry is None else registry
    required = set(TRAIN_PROFILES + VALIDATION_PROFILES + CONTROL_PROFILES + FINAL_TEST_PROFILES)
    if set(registry) != required:
        raise ValueError("profile registry keys do not match the pre-registered split")
    seen = set()
    for name, profile in registry.items():
        if name in seen:
            raise ValueError(f"profile leakage/duplicate profile id: {name}")
        seen.add(name)
        partition = profile["partition"]
        delay = profile["actuator_delay_ticks"]
        if partition not in {"train", "validation", "control", "final_test"} or delay < 0:
            raise ValueError(f"invalid split metadata for {name}")
        if partition != "final_test" and delay != 0:
            raise ValueError("actuator dead time is reserved for final_test")
        if partition == "final_test" and delay < 1:
            raise ValueError("every final_test profile must use the held-out dead-time mechanism")
        params = profile["P"]
        if params is not None:
            if params["kc"].shape != (1, 2) or any(not np.isfinite(value).all() for value in params.values()):
                raise ValueError(f"invalid parameter arrays in profile {name}")
    return True


def evaluation_profiles(partitions=("validation", "control", "final_test")):
    """Return copied, evaluable profiles, excluding the train-only DR recipe."""
    registry = profile_registry()
    unknown = set(partitions) - {"validation", "control", "final_test"}
    if unknown:
        raise ValueError(f"non-evaluable or unknown partitions requested: {sorted(unknown)}")
    validate_registry(registry)
    return {name: profile for name, profile in registry.items()
            if profile["partition"] in set(partitions)}
