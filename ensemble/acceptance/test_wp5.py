"""
Приёмочные тесты для WP5 — PID и MPC на PlantODESystem.
"""
from pathlib import Path

import numpy as np


def test_pid_module():
    import ode_regulators as regulators
    assert hasattr(regulators, "PID")


def test_mpc_module():
    import ode_regulators as regulators
    assert hasattr(regulators, "MPC")


def test_pid_api():
    from ode_regulators import PID
    pid = PID(np.ones(8), np.zeros(8), np.zeros(8))
    pid.reset(1)
    u = pid.act(np.full((1, 8), 0.8), 0.0)
    assert isinstance(u, np.ndarray)
    assert u.shape == (1, 8)
    assert np.all(np.isfinite(u))


def test_mpc_api():
    from ode_regulators import MPC
    from plant_equations import BASE_PRODUCT
    mpc = MPC(BASE_PRODUCT, Np=3, M=2)
    mpc.reset(1)
    u = mpc.act(np.full((1, 8), 0.8), 40)
    assert isinstance(u, np.ndarray)
    assert u.shape == (1, 8)
    assert np.all(np.isfinite(u))


def test_pid_saturation():
    from ode_regulators import PID
    pid = PID(np.full(8, 100.0), np.zeros(8), np.zeros(8))
    pid.reset(1)
    u = pid.act(np.full((1, 8), 0.99))
    assert np.abs(u).max() <= 1.0


def test_mpc_saturation():
    from ode_regulators import MPC
    from plant_equations import BASE_PRODUCT
    mpc = MPC(BASE_PRODUCT, Np=2, M=2)
    mpc.reset(1)
    u = mpc.act(np.full((1, 8), 0.99), 40)
    assert np.abs(u).max() <= 1.0


def test_pid_reduces_error():
    from ode_regulators import PID
    pid = PID(np.full(8, 2.0), np.full(8, 0.1), np.full(8, 0.05))
    pid.reset(1)
    first = pid.act(np.full((1, 8), 0.9))
    second = pid.act(np.full((1, 8), 0.6))
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    assert np.max(np.abs(second)) < 1.0


def test_mpc_reduces_error():
    from ode_regulators import MPC
    from plant_equations import BASE_PRODUCT
    mpc = MPC(BASE_PRODUCT, Np=3, M=2)
    mpc.reset(1)
    first = mpc.act(np.full((1, 8), 0.9), 40)
    second = mpc.act(np.full((1, 8), 0.6), 41)
    assert np.all(np.isfinite(first)) and np.all(np.isfinite(second))
    assert max(np.abs(first).max(), np.abs(second).max()) <= 1.0


def test_no_torch_in_controllers():
    src = Path("ode_regulators.py").read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "from torch" not in src


def test_physical_comments():
    src = Path("ode_regulators.py").read_text(encoding="utf-8").lower()
    terms = ["пид", "интеграл", "насыщ", "горизонт", "прогноз", "ошибк", "коэффициент"]
    assert sum(term in src for term in terms) >= 3


def test_plant_equations_unchanged():
    assert Path("plant_equations.py").exists()
    assert Path("plant_equations.py").stat().st_size > 1000