
import inspect
from pathlib import Path

import numpy as np


def test_file_exists():
    assert Path("plant_equations.py").exists(), \
        "plant_equations.py не найден в корне проекта"


def test_physical_model_has_17_states_and_8_outputs():
    import plant_equations as pe
    assert pe.N_S == 17
    assert pe.N_X == 8


def test_batch_ode_api_is_available():
    import plant_equations as pe
    for name in ("product_params", "initial_state", "advance", "outputs",
                 "nominal_program", "band", "linearize"):
        assert callable(getattr(pe, name, None)), f"нет функции {name}"


def test_initial_state_shape():
    import plant_equations as pe
    params = pe.product_params(pe.BASE_PRODUCT, 2)
    x0 = pe.initial_state(params)
    assert isinstance(x0, np.ndarray), "initial_state() должен возвращать numpy.ndarray"
    assert x0.shape == (2, 17), f"shape {x0.shape}, ожидается (2, 17)"
    assert np.all(np.isfinite(x0)), "initial_state() содержит NaN или inf"


def test_nominal_program_changes_with_technology_schedule():
    import plant_equations as pe
    program = pe.nominal_program(pe.product_params(pe.BASE_PRODUCT, 1), 100)[0]
    assert program.shape == (100, 8)
    delta = max(np.abs(program[50] - program[0]).max(),
                np.abs(program[90] - program[50]).max())
    assert delta > 1e-6, \
        "x*(t) не меняется вместе с технологическим заданием"


def test_tolerance_shape():
    import plant_equations as pe
    program = pe.nominal_program(pe.product_params(pe.BASE_PRODUCT, 1), 4)
    widths = pe.band(program)
    assert widths.shape == (1, 4, 8)
    assert (widths > 0).all(), "допуски должны быть > 0"


def test_derivatives_shape():
    import plant_equations as pe
    params = pe.product_params(pe.BASE_PRODUCT, 2)
    dx = pe.deriv(pe.initial_state(params), np.zeros((2, 8)), np.zeros((2, 8)),
                  pe.schedule(0.0, params), params)
    assert dx.shape == (2, 17), f"shape {dx.shape}, ожидается (2, 17)"
    assert np.all(np.isfinite(dx)), "derivatives() содержит NaN или inf"


def test_physical_rollout_remains_finite():
    import plant_equations as pe
    params = pe.product_params(pe.BASE_PRODUCT, 1)
    x = pe.initial_state(params)
    u = np.zeros((1, 8))
    d = np.zeros_like(u)
    for k in range(200):
        x = pe.advance(x, u, d, float(k), params)
        assert np.all(np.isfinite(x)), \
            f"шаг {k}: состояние содержит NaN или inf"
    assert np.abs(x).max() < 1e6, \
        f"состояние взорвалось: max|x| = {np.abs(x).max():.2e}"


def test_nominal_program_returns_state_trajectory():
    import plant_equations as pe
    outputs, states = pe.nominal_program(pe.product_params(pe.BASE_PRODUCT, 1), 5, states=True)
    assert outputs.shape == (1, 5, 8)
    assert states.shape == (1, 5, 17)


def test_no_supercriterion_in_plant():
    import plant_equations as pe
    src = inspect.getsource(pe).lower()
    for word in ("supercrit", "superkrit", "supercriterion",
                 "ahp_w", "k_total", "суперкритери"):
        assert word not in src, \
            f"plant_equations.py содержит '{word}' — суперкритерий здесь не нужен"


def test_has_physical_comments():
    src = Path("plant_equations.py").read_text(encoding="utf-8").lower()
    physics = ["износ", "вибрац", "шероховат", "температур", "охлажд",
               "резан", "wear", "vibration", "roughness", "cooling", "chatter",
               "теплов", "нагрев"]
    found = [p for p in physics if p in src]
    assert len(found) >= 3, \
        f"мало физических обоснований: найдено {found}. Нужно минимум 3 из {physics}"


def test_disturbance_affects_state():
    import plant_equations as pe
    params = pe.product_params(pe.BASE_PRODUCT, 1)
    x = pe.initial_state(params)
    u, d = np.zeros((1, 8)), np.zeros((1, 8))
    d[0, 0] = 0.5
    x2 = pe.advance(x, u, d, 0.0, params)
    assert not np.allclose(x, x2), "disturbance не влияет на состояние"


def test_noise_affects_state():
    import plant_equations as pe
    from plant_batch import PlantBatch
    params = pe.product_params(pe.BASE_PRODUCT, 1)
    disturbance = np.zeros((1, 2, 8))
    quiet = PlantBatch(params, disturbance, np.zeros_like(disturbance))
    noise = np.zeros_like(disturbance)
    noise[0, 0, 3] = 1.0
    noisy = PlantBatch(params, disturbance, noise)
    assert not np.allclose(quiet.Y[:, 0], noisy.Y[:, 0]), "шум датчика не влияет на измерение"


def test_no_torch_import():
    src = Path("plant_equations.py").read_text(encoding="utf-8")
    assert "import torch" not in src, "plant_equations.py не должен импортировать torch"
    assert "from torch" not in src, "plant_equations.py не должен импортировать torch"


def test_plant_py_unchanged():
    assert Path("plant.py").exists(), "plant.py отсутствует"
    assert Path("plant.py").stat().st_size > 1000, "plant.py повреждён (слишком маленький)"