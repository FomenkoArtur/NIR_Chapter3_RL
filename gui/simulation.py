import numpy as np
from dataclasses import dataclass

import closed_loop as CL
import ode_scenarios as Sc
from config import G, N_PARAMS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from metrics import compute_metrics, out_of_control_rate
from gui.nomenclature import product_name

'''

def _make_mpc(layer, a, c_vec):
    """MPC на физическом слое; совместимо со старой и новой сигнатурой.

    Новая сигнатура принимает объект первым аргументом ``plant``, текущая —
    явным ``plant_layer``. Параметры a, c всё равно передаём: прежние версии
    конструктора требовали их позиционно.
    """
    params = inspect.signature(MPCController).parameters
    if 'plant' in params:
        return MPCController(layer, a=a, c=c_vec)
    if 'plant_layer' in params:
        return MPCController(plant_layer=layer, a=a, c=c_vec)
    return MPCController(a=a, c=c_vec)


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


def simulate_all(scenario, seed, scale, nom_key, rl_controller=None):
    np.random.seed(seed)

    p = PLANT_PARAMS[nom_key]
    a = p['a']
    # ТОЧНЫЙ ВЕКТОР эффективности привода (как в plant.py)
    c_vec = p['c'] * twin_plant.S

    # ПИД на физическом объекте: вход - СЫРОЕ состояние, ошибка и знак канала
    # берутся из PlantLayer (control_sign, dt = PLANT_DT). Гейны из
    # get_pid_gains настроены на шкалу отклонения в единицах состояния.
    # Физические слои номенклатуры: у каждого метода свой экземпляр ОДУ.
    layers = {m: make_plant(nom_key) for m in ('rl', 'pid', 'mpc')}
    pid = PIDController(plant_layer=layers['pid'], **get_pid_gains(nom_key))

    mpc = _make_mpc(layers['mpc'], a, c_vec)
    rl_policy = rl_controller.policy() if rl_controller else None

    rate, jump = get_disturbance_profile(scenario, T_START, scale)

    # PROGRAM HOLD: программа выполняется только до HOLD_S секунд.
    hold_s = float(RL.get('PLANT', {}).get('HOLD_S', 80.0))

    x = {m: layers[m].initial_state() for m in layers}
    norm = {"rl": twin_plant.make_normalizer(), "pid": twin_plant.make_normalizer(),
            "mpc": twin_plant.make_normalizer()}

    eps_win, n_win = [], []
    u_rl_hist = []
    cref = np.array(RL['REF']['EVAL_TAU'], dtype=float) if RL['REF']['MODE'] == 'tau' else np.array(
        RL['REF']['EVAL_PID'])
    cref_f = cref_features(torch.tensor(cref)).float().unsqueeze(0)

    res = {m: {'X': [], 'N': [], 'K': [], 'E': [], 'U': []} for m in ['rl', 'pid', 'mpc']}

    u_prev = torch.zeros((1, 8))                                 # последняя команда RL (для головы 'delta')
    for t in range(T_TOTAL):
        t_prog = min(t * layers['rl'].dt, hold_s)                # время программы, с (HOLD)
        if t == T_START:
            for m in x: x[m] += jump

        noise = np.random.normal(0, SIG_CUR, 8) if t > 0 else np.zeros(8)
        # На нормализатор идёт шкала контрольной карты x - g(t) + x_bar с
        # ФИКСИРОВАННЫМ центром x_bar и масштабом s_min: N = 0.5 означает
        # «на программе», а N_i - 0.5 ~ 1.5*(x_i - g_i)/S_i. Адаптивная
        # медиана окна на эпизоде короче N_WINDOW смешивает переходный
        # процесс с установившимся и даёт ложное смещение статики.
        n_vals = {m: norm[m].fixed(layers[m].chart_state(x[m], t_prog)) for m in x}

        # Веса МАИ на такте t; ими взвешивается суперкритерий K (сумма w = 1).
        w_t = weights_at(t, n_params=8)
        k_vals = {m: (float(np.dot(w_t, n_vals[m])) if len(n_vals[m]) == 8
                      else float(np.mean(n_vals[m]))) for m in x}

        # --- RL ---
        if rl_policy:
            eps_val = G - k_vals['rl']
            eps_win.append(eps_val)
            n_win.append(n_vals['rl'])
            if len(eps_win) > 32:
                eps_win.pop(0);
                n_win.pop(0)
            pad = 32 - len(eps_win)
            eps_p = [eps_win[0]] * pad + eps_win
            n_p = [n_win[0]] * pad + n_win

            n_arr = np.array(n_p).T
            features = torch.from_numpy((n_arr - 0.5) * 2.0).float().unsqueeze(0)
            with torch.no_grad():
                extra = cref_f[:, :0] if rl_policy.ac.per_ch else cref_f   # сеть по каналам c_ref не принимает
                raw = rl_policy.ac.actor(features, extra)
                if rl_policy.head == 'direct':                   # прежние веса: u = tanh(raw), сглаживание и мёртвая зона 0.1
                    u_rl_raw = torch.tanh(raw).squeeze(0).numpy()
                    u_rl_hist.append(u_rl_raw)
                    if len(u_rl_hist) > 3: u_rl_hist.pop(0)
                    u_rl_smooth = np.mean(u_rl_hist, axis=0)
                    dz = 0.1
                    u_rl = np.where(np.abs(u_rl_smooth) < dz, 0.0, u_rl_smooth - np.sign(u_rl_smooth) * dz)
                else:                                            # 'delta': ровно та же команда, что в обучении и в check_rl.py
                    u_prev = command(rl_policy.head, raw, u_prev, None)
                    u_rl = u_prev.squeeze(0).numpy().astype(float)
        else:
            u_rl = np.zeros(8)

        # --- PID и MPC ---
        u_pid = pid.act(x["pid"], t_prog)                       # ПИД на физическом объекте
        # MPC принимает СЫРОЕ состояние и темп возмущения в секунду.
        u_mpc = mpc.act(x["mpc"], t_prog, rate[t] / layers['mpc'].dt)

        u = {"rl": u_rl, "pid": u_pid, "mpc": u_mpc}

        for m in x:
            res[m]['X'].append(x[m].copy())
            res[m]['N'].append(n_vals[m].copy())
            res[m]['K'].append(k_vals[m])
            res[m]['E'].append(G - k_vals[m])
            res[m]['U'].append(u[m].copy())

            if t < T_TOTAL - 1:
                # Шаг RK4 физического ОДУ; шум и возмущение заданы за такт,
                # а PlantLayer.step ждёт добавку к dx/dt (делим на dt).
                x[m] = layers[m].step(x[m], u[m], t_prog,
                                      noise=noise / layers[m].dt,
                                      disturbance=rate[t] / layers[m].dt)

    out = {}
    for m in x:
        X = np.array(res[m]['X']);
        N = np.array(res[m]['N']);
        K = np.array(res[m]['K'])
        E = np.array(res[m]['E']);
        U = np.array(res[m]['U'])
        ts, iae, idle = compute_metrics(E, U, T_START)
        oc = out_of_control_rate(N, T_START)
        out[m] = EpisodeResult(X, N, K, E, U, ts, iae, idle, oc)

    return out


'''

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
    """Сценарии GUI: S1-S4 и физические тестовые ситуации T1-T12."""
    standard = [('S1', Sc.SCENARIOS['S1']), ('S2', Sc.SCENARIOS['S2']),
                ('S3', Sc.SCENARIOS['S3']), ('S4', Sc.SCENARIOS['S4'])]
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
    runs = {'none': None, 'pid': regs['pid'], 'mpc': regs['mpc']}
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