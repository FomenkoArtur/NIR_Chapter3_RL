"""
Проведение вычислительного эксперимента (п. 3.3.1).
"""

import numpy as np
import pandas as pd

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import (G, N_PARAMS, N_REAL, SEED_EXPERIMENT_START,
                    SEED_FALSE_ALARM_START, T_START, T_TOTAL)
from metrics import compute_metrics, out_of_control_rate
from scenarios import get_scenario_description


def run_experiment_episode(scenario, mode, seed=None, model=None):
    """Run one scenario on the physical object and return aggregate output, error and control."""
    regulator = model.regulator() if mode == 'rl' and model is not None else None
    result = CL.run(O.BASE_PRODUCT, Sc.scenario(scenario), regulator,
                    int(seed if seed is not None else 42))
    return result.K, result.eps, result.u


def _noise(seeds):
    return np.stack([np.random.RandomState(seed).standard_normal((T_TOTAL, N_PARAMS))
                     for seed in seeds])


def _batch(product, D1, noise, regulator):
    D = np.repeat(D1, noise.shape[0], axis=0)
    env = CL.simulate_batch(product, D, noise, regulator)
    return G - CL.weighted_k(env.N), env.U, env.N


def run_full_experiment(controller, product=O.BASE_PRODUCT):
    """Compare PID, MPC and RL on common S1-S3 disturbances/noise; retain open loop as reference."""
    regs = CL.regulators(product)
    pid, mpc = regs['pid'], regs['mpc']
    rl = None
    if controller is not None:
        from rl_core import RLRegulator
        rl = RLRegulator(controller.ac)
    rows = []
    for k, scenario in enumerate(('S1', 'S2', 'S3'), start=1):
        noise = _noise([SEED_EXPERIMENT_START + 1000 * k + rep for rep in range(N_REAL)])
        disturbance = Sc.scenario(scenario)
        e_open, u_open, n_open = _batch(product, disturbance, noise, None)
        e_pid, u_pid, n_pid = _batch(product, disturbance, noise, pid)
        e_mpc, u_mpc, n_mpc = _batch(product, disturbance, noise, mpc)
        if rl is not None:
            e_rl, u_rl, n_rl = _batch(product, disturbance, noise, rl)
        ts_pid, ts_mpc, ts_rl = [], [], []
        iae_pid, iae_mpc, iae_rl = [], [], []
        oc_pid, oc_mpc, oc_rl = [], [], []
        iae_open, oc_open = [], []
        for r in range(N_REAL):
            _, iae_open_run, _ = compute_metrics(e_open[r], u_open[r], T_START)
            settle, iae_pid_run, _ = compute_metrics(e_pid[r], u_pid[r], T_START)
            settle_mpc, iae_mpc_run, _ = compute_metrics(e_mpc[r], u_mpc[r], T_START)
            iae_open.append(iae_open_run)
            iae_pid.append(iae_pid_run)
            iae_mpc.append(iae_mpc_run)
            ts_pid.append(settle)
            ts_mpc.append(settle_mpc)
            oc_open.append(100 * out_of_control_rate(n_open[r], T_START))
            oc_pid.append(100 * out_of_control_rate(n_pid[r], T_START))
            oc_mpc.append(100 * out_of_control_rate(n_mpc[r], T_START))
            if rl is not None:
                settle, iae_rl_run, _ = compute_metrics(e_rl[r], u_rl[r], T_START)
                ts_rl.append(settle)
                iae_rl.append(iae_rl_run)
                oc_rl.append(100 * out_of_control_rate(n_rl[r], T_START))

        mean_pid = float(np.mean(iae_pid))
        mean_mpc = float(np.mean(iae_mpc))
        mean_rl = float(np.mean(iae_rl)) if iae_rl else np.nan
        reduction_pid = CL.reduction_percent(mean_pid, mean_rl) if iae_rl else None
        reduction_mpc = CL.reduction_percent(mean_mpc, mean_rl) if iae_rl else None
        rows.append([
            scenario, get_scenario_description(scenario), round(np.mean(ts_pid)), round(np.mean(ts_mpc)),
            round(np.mean(ts_rl)) if ts_rl else np.nan, round(mean_pid, 1), round(mean_mpc, 1),
            round(mean_rl, 1) if iae_rl else np.nan,
            round(reduction_pid, 1) if reduction_pid is not None else np.nan,
            round(reduction_mpc, 1) if reduction_mpc is not None else np.nan,
            round(float(np.mean(iae_open)), 1), round(float(np.mean(oc_pid)), 1),
            round(float(np.mean(oc_mpc)), 1), round(float(np.mean(oc_rl)), 1) if oc_rl else np.nan,
            round(float(np.mean(oc_open)), 1),
        ])
    noise = _noise([SEED_FALSE_ALARM_START + rep for rep in range(N_REAL)])
    if rl is not None:
        e, u, _ = _batch(product, Sc.scenario('S4'), noise, rl)
        false_alarm = 100 * np.mean([compute_metrics(e[r], u[r], T_START)[2]
                                     for r in range(N_REAL)])
    else:
        false_alarm = np.nan
    df = pd.DataFrame(rows, columns=[
        'Сценарий', 'Особая причина изменчивости', 'Ts_PID, тактов', 'Ts_MPC, тактов', 'Ts_RL, тактов',
        'IAE_PID', 'IAE_MPC', 'IAE_RL', 'Снижение IAE относительно PID, %',
        'Снижение IAE относительно MPC, %', 'IAE без регулятора (справочно)',
        'Вне [0,05; 0,95] PID, %', 'Вне [0,05; 0,95] MPC, %',
        'Вне [0,05; 0,95] RL, %', 'Вне [0,05; 0,95] без регулятора, %'])
    means = df.iloc[:, 2:].mean(numeric_only=True).round(1)
    row = ['Среднее', '-'] + [means[column] for column in df.columns[2:]]
    df.loc[len(df)] = row
    return df, false_alarm