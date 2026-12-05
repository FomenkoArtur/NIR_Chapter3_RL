import numpy as np
from dataclasses import dataclass
from copy import deepcopy

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import G, N_PARAMS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from metrics import compute_metrics, out_of_control_rate
from gui.nomenclature import product_name

@dataclass
class EpisodeResult:
    X: np.ndarray
    N: np.ndarray
    K: np.ndarray
    eps: np.ndarray
    u: np.ndarray
    ts: int
    iae: float
    idle_rate: float
    oc_rate: float
    X_star: np.ndarray = None
    H: np.ndarray = None
    Y: np.ndarray = None
    ch: int = 0
    Y_TRUE: np.ndarray = None
    t0: int = T_START
    switch_tick: int = None
    product_schedule: tuple = ()


def scenario_profile(scenario, scale):
    if scenario in Sc.SCENARIOS:
        return Sc.scenario(scenario, scale)
    return Sc.TESTS[scenario][1] * scale


def scenario_start(scenario):
    disturbance = scenario_profile(scenario, 1.0)
    active = np.flatnonzero(np.max(np.abs(disturbance[0]), axis=1) > 0.0)
    return int(active[0]) if active.size else T_START


def available_scenarios():
    """Сценарии GUI: S1-S4 acceptance, report-only S5 и физические T1-T12."""
    standard = [(key, Sc.SCENARIOS[key]) for key in ('S1', 'S2', 'S3', 'S4', 'S5')]
    return standard + [(key, description) for key, (description, _) in Sc.TESTS.items()]


def scenario_description(scenario):
    if scenario in Sc.SCENARIOS:
        return Sc.SCENARIOS[scenario]
    return Sc.TESTS[scenario][0]


def simulate_all(scenario, seed, scale, nom_key, rl_controller=None,
                 next_nom_key=None, switch_tick=None):
    product = product_name(nom_key)
    product_switch = None
    product_schedule = (product,)
    if next_nom_key is not None:
        next_product = product_name(next_nom_key)
        if next_product == product:
            raise ValueError("Для демонстрации смены выберите другое изделие")
        if switch_tick is None:
            raise ValueError("Для смены номенклатуры нужно задать такт переключения")
        product_switch = (int(switch_tick), next_product)
        product_schedule = (product, next_product)
    D = scenario_profile(scenario, scale)
    t0 = scenario_start(scenario)
    noise = np.random.RandomState(seed).standard_normal((1, T_TOTAL, N_PARAMS))
    regs = CL.regulators(product)
    pid_shaft = deepcopy(CL.regulators(O.BASE_PRODUCT)['pid'])
    runs = {'none': None, 'pid_shaft_fixed': pid_shaft, 'pid': regs['pid'], 'mpc': regs['mpc']}
    if rl_controller is not None:
        runs['rl'] = rl_controller.regulator()
    envs = {}
    for key, regulator in runs.items():
        factory = (lambda next_product, mode=key: CL.regulators(next_product)[mode]
                   if mode in ('pid', 'mpc') else None)
        envs[key] = CL.simulate_batch(
            product, D, noise, regulator, product_switch=product_switch,
            regulator_factory=factory if key in ('pid', 'mpc') else None)
    ch = int(np.argmax(np.abs(envs['none'].Y_TRUE[0, t0:]).max(axis=0)))
    results = {}
    for key, env in envs.items():
        N, u = env.N[0], env.U[0]
        K = weighted_k(N)
        eps = G - K
        ts, iae, idle = compute_metrics(eps, u, t0)
        results[key] = EpisodeResult(
            env.X[0], N, K, eps, u, ts, iae, idle, out_of_control_rate(N, t0),
            env.x_star[0], env.h[0], env.Y[0], ch, env.Y_TRUE[0], t0,
            product_switch[0] if product_switch else None, product_schedule)
    return results