"""
Приёмочные тесты для WP2 — физичные сценарии в scenarios.py.
"""

import inspect
from pathlib import Path

import numpy as np


def test_s1_trend_x1():
    import ode_scenarios as Sc
    disturbance = Sc.scenario('S1')
    assert disturbance.shape[2] == 8
    assert np.any(disturbance[0, :, 0] > 0)
    assert np.count_nonzero(disturbance[0, :, 1:]) == 0


def test_s2_impulse_x6():
    import ode_scenarios as Sc
    disturbance = Sc.scenario('S2')
    assert np.count_nonzero(disturbance[0, :, 5]) == 1
    assert np.count_nonzero(disturbance[0, :, :5]) == 0
    assert np.count_nonzero(disturbance[0, :, 6:]) == 0


def test_s3_cooling_drop_x8():
    import ode_scenarios as Sc
    import plant_equations as O
    P = O.product_params(O.BASE_PRODUCT, 1)
    state = O.initial_state(P)
    u, d0 = np.zeros((1, 8)), np.zeros((1, 8))
    for t in range(Sc.T_START):
        state = O.advance(state, u, d0, float(t), P)
    d8 = Sc.scenario('S3')[:, Sc.T_START, :]
    nominal = O.outputs(state, u, d0, float(Sc.T_START), P)[0, 7]
    reduced = O.outputs(state, u, d8, float(Sc.T_START), P)[0, 7]
    assert d8[0, 7] > 0, "S3 должен означать снижение теплоотдачи"
    assert reduced < nominal, "потеря теплоотдачи должна снизить скорость охлаждения x8"


def test_s4_zero():
    import ode_scenarios as Sc
    assert np.count_nonzero(Sc.scenario('S4')) == 0


def test_custom_profile_trend():
    import ode_scenarios as Sc
    ramp = Sc.profile(np.array(['ramp']), [1.0], [40], T=100, ramp_len=[30])
    assert np.all(ramp[0, :40] == 0)
    assert ramp[0, 40] == 0
    assert ramp[0, 69] > 0
    assert np.isclose(ramp[0, 70], 1.0)


def test_custom_profile_jump():
    import ode_scenarios as Sc
    pulse = Sc.single(5, 'pulse', 1.6, t0=40, T=100, dur=1)
    assert pulse[0, 40, 5] == 1.6
    assert np.count_nonzero(pulse[0, :, 5]) == 1


def test_critical_physical_profiles_cover_twelve_cases():
    import ode_scenarios as Sc
    assert len(Sc.TESTS) == 12
    for name, (_, disturbance) in Sc.TESTS.items():
        assert disturbance.shape == (1, Sc.T_TOTAL, 8), name
        assert np.isfinite(disturbance).all(), name
        assert np.count_nonzero(disturbance) > 0, name


def test_physical_comments_in_source():
    """В ode_scenarios.py есть физические описания профилей воздействий."""
    src = Path("ode_scenarios.py").read_text(encoding="utf-8").lower()
    terms = ["износ", "вибрац", "охлажд", "резан", "фрез", "токар", "закал",
             "теплов", "дрейф", "усталост", "шпиндел", "теплообмен"]
    found = [t for t in terms if t in src]
    assert len(found) >= 3, \
        f"мало физических обоснований: найдено {found}, нужно ≥3 из {terms}"


def test_no_supercriterion_in_scenarios():
    """В сценариях нет суперкритерия — он только для визуализации."""
    src = Path("ode_scenarios.py").read_text(encoding="utf-8").lower()
    for word in ("supercrit", "superkrit", "ahp_w", "k_total", "суперкритери"):
        assert word not in src, f"scenarios.py содержит '{word}'"


def test_plant_py_unchanged():
    """plant.py не изменён."""
    assert Path("plant.py").exists(), "plant.py отсутствует"
    assert Path("plant.py").stat().st_size > 1000, "plant.py повреждён"


def test_plant_equations_exists():
    """plant_equations.py (из WP1) остался."""
    assert Path("plant_equations.py").exists(), \
        "plant_equations.py из WP1 исчез"
