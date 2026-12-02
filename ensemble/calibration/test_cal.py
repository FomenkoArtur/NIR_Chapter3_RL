from pathlib import Path

import numpy as np


def test_physical_model_module_exists():
    assert Path("plant_equations.py").exists()


def test_model_uses_physical_batch_state_and_output_dimensions():
    import plant_equations as pe

    assert pe.N_S == 17
    assert pe.N_X == 8


def test_product_parameters_and_initial_state_are_batched():
    import plant_equations as pe

    params = pe.product_params(pe.BASE_PRODUCT, 3)
    state = pe.initial_state(params)

    assert state.shape == (3, pe.N_S)
    assert np.isfinite(state).all()
    assert params["kc"].shape == (3, 2)


def test_program_and_tolerance_are_finite_and_time_varying():
    import plant_equations as pe

    params = pe.product_params(pe.BASE_PRODUCT, 1)
    program = pe.nominal_program(params, 100)
    widths = pe.band(program)

    assert program.shape == widths.shape == (1, 100, pe.N_X)
    assert np.isfinite(program).all() and np.isfinite(widths).all()
    assert np.max(np.abs(program[:, 85] - program[:, 0])) > 1e-6


def test_nominal_batch_stays_on_its_program():
    import plant_equations as pe
    from plant_batch import PlantBatch

    ticks = 12
    params = pe.product_params(pe.BASE_PRODUCT, 2)
    disturbance = np.zeros((2, ticks, pe.N_X))
    env = PlantBatch(params, disturbance, np.zeros_like(disturbance))
    for _ in range(ticks - 1):
        env.step(np.zeros((2, pe.N_X)))

    assert np.allclose(env.Y, 0.0, atol=1e-10)
    assert np.allclose(env.N, 0.5, atol=1e-10)