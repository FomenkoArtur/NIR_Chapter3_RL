import plant_equations as O

PRODUCT_OF = {
    'shaft': O.BASE_PRODUCT,
    'flange': 'Фланец Ø80, сталь 40Х',
    'housing': 'Корпус, сталь 20',
    'axis': 'Ось Ø60, сталь 45',
    'new': O.NEW_PRODUCT,
}

if set(PRODUCT_OF.values()) != set(O.PRODUCTS):
    raise RuntimeError('GUI product map does not match plant_equations.PRODUCTS')

# Compatibility data for the retired plant_layer.py model only. The active
# physical ODE and its product parameters are defined in plant_equations.py.
_LEGACY_PLANT_PHYSICS = {
    "shaft":   {"mass": 12.5, "stiffness": 2.4e7, "tool_wear_rate": 3.3e-3,
                "heat_transfer": 18.0,
                "a": 0.99,  "c": 0.10, "k": 1.00, "tau": 1.0, "delay": 1},
    "flange":  {"mass": 6.0,  "stiffness": 1.8e7, "tool_wear_rate": 5.0e-3,
                "heat_transfer": 26.0,
                "a": 0.98,  "c": 0.15, "k": 1.50, "tau": 0.5, "delay": 1},
    "housing": {"mass": 45.0, "stiffness": 4.0e7, "tool_wear_rate": 8.0e-4,
                "heat_transfer": 9.0,
                "a": 0.995, "c": 0.05, "k": 0.50, "tau": 2.0, "delay": 1},
}

_LABELS = {
    'shaft': ('Вал', 'Номинальный цифровой профиль.'),
    'flange': ('Фланец', 'Отдельный цифровой профиль изделия.'),
    'housing': ('Корпус', 'Отдельный цифровой профиль изделия.'),
    'axis': ('Ось', 'Отдельный цифровой профиль изделия.'),
    'new': ('Новая номенклатура',
            'Не является строгим OOD-примером: профиль находится внутри диапазонов domain randomization.'),
}
NOMENCLATURE = [
    {'key': key, 'name': _LABELS[key][0], 'description': f'{PRODUCT_OF[key]}. {_LABELS[key][1]}'}
    for key in PRODUCT_OF
]

def items():
    return NOMENCLATURE

def names():
    return [item["name"] for item in NOMENCLATURE]

def product_name(key):
    return PRODUCT_OF.get(key, PRODUCT_OF['shaft'])

def physical_params(key):
    """Legacy plant_layer.py compatibility data; not parameters of the active ODE."""
    return dict(_LEGACY_PLANT_PHYSICS.get(key, _LEGACY_PLANT_PHYSICS['shaft']))