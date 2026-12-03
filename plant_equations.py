"""
plant_equations.py - дифференциальные уравнения технологического процесса участка (все 8 показателей) и номенклатура.

Один и тот же код работает на numpy и на torch (аргумент xp - модуль numpy или torch), поэтому GUI, ПИД, MPC
и обучение RL на видеокарте считают один и тот же объект. Все параметры - массивы формы (B,) или (B, 2):
первая ось - номер среды (изделие со своими параметрами), вторая - станок (0 - токарный, 1 - фрезерный).

Время дискретно: такт = опрос датчиков. Физическая длительность такта своя у каждой операции (DT_S).

Состояние S (B, 17):
  0..5   токарный станок:  VB износ задней грани, мкм | TH нагрев заготовки, К | X коррекция вылета резца, мкм |
                           F фактическая подача, мм | RA шероховатость x2, мкм | AV виброускорение x3, м/с2
  6..11  фрезерный станок: те же шесть величин (F - подача на зуб fz, формула (20); RA - x5; AV - x6)
  12,13  печь:             T температура x7, C | P мощность нагревателей, кВт
  14..16 закалочная ванна: TP температура детали, C | TO температура масла, C | AG положение мешалки (лаг u8)

Выходы x1..x8 (формулы РПЗ (16)-(22)); u > 0 уменьшает показатель у всех каналов:
  x1,x4 = mx*kr*VB + mx*1000*0.4*Pz/j + gth*TH + cvz*AV - mx*X   (размер: износ + упругий отжим + нагрев + вибрация - коррекция)
  x2,x5 = RA,  RA' = (1000 F^2/(32 rn) + cw*VB + cv*AV + d - RA)/TR                  (формулы (19), (21) + износ и вибрация)
  x3,x6 = AV,  AV' = (((a0 + ka*Pz)(1 + cb*VB/100) + d)(1 - kv*u) - AV)/Tv            (вибрация растёт с силой резания и износом)
  x7    = T,   Cf T' = 1000 P - (h0 + h2 (T/1000)^3)(T - Ta) - 1000 d7                (баланс мощности печи, излучение)
  x8    = -TP' = hA(TP)(1 - kag*AG)(1 - d8)(TP - TO)/Cp                                (формула (22) в пределе m*dt -> 0)
Возмущения d1..d8 и их физический смысл - в ode_scenarios.py.

Активный интерфейс модели пакетный: ``product_params``, ``initial_state``, ``advance``, ``outputs``,
``nominal_program`` и ``linearize``. Старый класс ``PlantODESystem`` в этом модуле не реализован.
"""

import numpy as np

N_X = 8
N_S = 17
DT_S = {'machine': 10.0, 'furnace': 60.0, 'quench': 3.0}          # секунд на такт: резание, нагрев, закалка
T_RAMP, T_SWITCH, T_QUENCH = 70.0, (70.0, 85.0), 25.0            # конец нагрева; переход черновая->чистовая (токарная, фрезерная); вход детали в масло
N_SUB = 2                                                         # подшагов RK4 на такт

# базовое изделие (токарная, фрезерная)
BASE = {
    'kc': (2000.0, 1900.0),      # удельная сила резания, Н/мм2
    'kpw': (0.025, 0.025),       # рост силы резания от износа, на 100 мкм VB
    'j': (22000.0, 30000.0),     # жёсткость технологической системы, Н/мм
    'ap_r': (1.5, 2.0), 'ap_f': (0.3, 0.4),                    # глубина резания: черновая / чистовая, мм
    'f_r': (0.30, 0.125), 'f_f': (0.12, 0.0625),               # подача на оборот (точение) / на зуб fz = vf/(z n) (фрезерование), мм
    'rn': (0.8, 0.8),            # радиус при вершине rε, мм
    'v': (160.0, 220.0),         # скорость резания, м/мин
    'kw': (0.9, 1.1),            # номинальная скорость износа VB, мкм/такт
    'kr': (0.12, 0.10),          # доля износа VB, переходящая в размер (радиальный / осевой)
    'mx': (2.0, 1.0),            # множитель на диаметр (точение: размер = 2 радиуса)
    'gth': (0.47, 2.30),         # тепловой рост размера, мкм/К (alpha_T * D или L)
    'Rth': (0.0030, 0.0020),     # тепловое сопротивление, К/Вт
    'Tth': (15.0, 25.0),         # постоянная времени нагрева, тактов
    'kx': (1.2, 2.2),            # скорость коррекции вылета при |u| = 1, мкм/такт
    'Tf': (3.0, 3.0), 'kf': (0.30, 0.30),                      # привод подачи: лаг, тактов; глубина коррекции подачи
    'TR': (4.0, 4.0),            # усреднение профиля шероховатости, тактов
    'cw': (0.00003, 0.000025),   # износ -> Ra, мкм/мкм
    'cv': (0.008, 0.008),        # вибрация -> Ra, мкм на м/с2
    'cvz': (0.30, 0.25),         # вибрация -> размер, мкм на м/с2
    'a0': (0.6, 0.7), 'ka': (0.0020, 0.0016),                  # вибрация: холостая и от силы резания
    'cb': (0.004, 0.004),        # износ -> вибрация, доля на 100 мкм
    'Tv': (3.0, 3.0), 'kv': (0.60, 0.60),                      # лаг вибрации; глубина демпфирования
}
BASE_SCALAR = {
    'Ta': 840.0, 'T0': 500.0, 'Cf': 2.5e4, 'h0': 8.0, 'h2': 12.0, 'Pmax': 25.0, 'Tpl': 1.5, 'kh': 0.12,      # печь
    'Cp': 3.0e4, 'hA': 500.0, 'Co': 3.0e5, 'Uc': 300.0, 'Tcool': 40.0, 'To0': 45.0, 'Tag': 2.0, 'kag': 0.5,  # закалка в масле
    'Tamb': 20.0,
}
TOL = {  # допуск (полуширина контрольного коридора): абсолютный и относительный к программе, h = max(abs, rel*|x*|)
    'abs': np.array([15.0, 0.10, 0.35, 20.0, 0.08, 0.35, 8.0, 0.25]),
    'rel': np.array([0.0, 0.10, 0.18, 0.0, 0.10, 0.18, 0.0, 0.10]),
}

# номенклатура: множители к базовым параметрам (физика изделия: жёсткость, материал, масса садки, теплоёмкость)
PRODUCTS = {
    'Вал Ø32, сталь 45': {},
    'Фланец Ø80, сталь 40Х': {'kc': 1.12, 'j': 0.70, 'kw': 1.20, 'gth': 0.8, 'Cf': 0.85, 'Cp': 0.5, 'hA': 0.7, 'Ta': 850.0 / 840},
    'Корпус, сталь 20': {'j': 1.50, 'kw': 1.40, 'gth': 1.5, 'Rth': 1.2, 'Tth': 1.3, 'Cf': 1.30, 'Cp': 2.5, 'hA': 1.6, 'Ta': 870.0 / 840},
    'Ось Ø60, сталь 45': {'kc': 1.05, 'j': 1.25, 'kw': 1.25, 'Rth': 1.1, 'Cf': 1.15, 'Cp': 1.8, 'hA': 1.3},
    'Вал Ø40, сталь 40Х (новая)': {'kc': 1.20, 'j': 0.85, 'kw': 1.30, 'Cp': 1.3, 'hA': 1.1, 'Ta': 845.0 / 840, 'gth': 1.2},
}
NEW_PRODUCT = 'Вал Ø40, сталь 40Х (новая)'                        # в обучении фиксированно не участвует, лежит внутри DR-диапазона
BASE_PRODUCT = 'Вал Ø32, сталь 45'


def _arr(xp, v, B, like=None):
    """Параметр -> массив (B,) или (B, 2); dtype и устройство как у like (для torch)."""
    a = np.asarray(v, dtype=float)
    if xp is np:
        return np.broadcast_to(a, (B,) + a.shape).copy()
    return xp.as_tensor(a, dtype=like.dtype, device=like.device).expand((B,) + a.shape).clone()


def product_params(name, B=1, xp=np, like=None):
    """Параметры изделия из номенклатуры (одинаковые во всех B средах)."""
    mult = PRODUCTS[name]
    P = {}
    for k, v in BASE.items():
        P[k] = _arr(xp, np.asarray(v) * mult.get(k, 1.0), B, like)
    for k, v in BASE_SCALAR.items():
        P[k] = _arr(xp, v * mult.get(k, 1.0), B, like)
    return P


DR_RANGE = {'default': (0.70, 1.45), 'j': (0.60, 1.60), 'authority': (0.75, 1.25)}
AUTH = ('kx', 'kf', 'kv', 'kh', 'kag')
TIMES = ('Tth', 'Tf', 'TR', 'Tv', 'Tpl', 'Tag')
RANDOMIZED = ('kc', 'kpw', 'j', 'kw', 'kr', 'gth', 'Rth', 'Cf', 'h0', 'h2', 'Cp', 'hA', 'Co', 'cw', 'cv', 'cvz', 'a0', 'ka', 'cb') + AUTH + TIMES


def randomize(P, rng, strength=1.0, ranges=None):
    """Domain randomization with optional per-parameter multiplier ranges."""
    out = {k: v.copy() for k, v in P.items()}
    ranges = ranges or {}
    for k in RANDOMIZED:
        default = DR_RANGE['j'] if k == 'j' else DR_RANGE['authority'] if k in AUTH else DR_RANGE['default']
        lo, hi = ranges.get(k, default)
        if not np.isfinite((lo, hi)).all() or lo <= 0.0 or hi < lo:
            raise ValueError(f'Некорректный диапазон domain randomization для {k}: {(lo, hi)}')
        lo, hi = lo ** strength, hi ** strength
        out[k] = out[k] * np.exp(rng.uniform(np.log(lo), np.log(hi), out[k].shape))
    out['Ta'] = out['Ta'] * rng.uniform(0.98, 1.04, out['Ta'].shape)
    return out


def _smooth(x):
    """Гладкая ступенька 0 -> 1 (smoothstep)."""
    return x * x * (3.0 - 2.0 * x)


def _clip(xp, x, lo, hi):
    return np.clip(x, lo, hi) if xp is np else xp.clamp(x, lo, hi)


def _min(xp, a, b):
    return np.minimum(a, b) if xp is np else xp.minimum(a, b)


def _clipf(x, lo, hi):
    return min(max(x, lo), hi)


def _stack(xp, a, axis):
    return np.stack(a, axis=axis) if xp is np else xp.stack(a, dim=axis)


def _cat(xp, a, axis):
    return np.concatenate(a, axis=axis) if xp is np else xp.cat(a, dim=axis)


def schedule(t, P, xp=np):
    """Технологическая программа в такт t (число): подача, глубина, программа нагрева и мощность Pff. Всё по параметрам изделия."""
    sw = _arr(xp, T_SWITCH, P['kc'].shape[0], P['kc'])
    s = _smooth(_clip(xp, (t - sw + 3.0) / 6.0, 0.0, 1.0))            # 0 - черновая, 1 - чистовая (переход за 6 тактов)
    f = P['f_r'] + (P['f_f'] - P['f_r']) * s
    ap = P['ap_r'] + (P['ap_f'] - P['ap_r']) * s

    def tprog(tt):                                                       # программа нагрева: T0 -> Ta за T_RAMP тактов, затем выдержка
        w = _smooth(_clipf(tt / T_RAMP, 0.0, 1.0))
        return P['T0'] + (P['Ta'] - P['T0']) * w
    T_star = tprog(t)
    dT_s = (tprog(t + 0.5) - tprog(t - 0.5)) / DT_S['furnace']          # К/с
    Pff = (P['Cf'] * dT_s + _loss(P, T_star)) / 1000.0                   # программа мощности (технолог задаёт её по изделию)
    return {'f': f, 'ap': ap, 'Pff': Pff, 'T_star': T_star, 'gate': 1.0 if t >= T_QUENCH else 0.0}


def _loss(P, T):
    return (P['h0'] + P['h2'] * (T / 1000.0) ** 3) * (T - P['Tamb'])


def _boil(xp, T):
    """Стадии охлаждения в масле: максимум теплоотдачи в зоне пузырькового кипения (~550 C)."""
    return 1.0 + 1.2 * xp.exp(-((T - 550.0) / 180.0) ** 2)


def _machine_terms(Sm, sch, P):
    """Общие величины станков (B, 2): сила резания Pz, Н, и мощность резания W, Вт."""
    VB, F = Sm[..., 0], Sm[..., 3]
    Pz = P['kc'] * sch['ap'] * F * (1.0 + P['kpw'] * VB / 100.0)
    W = Pz * P['v'] / 60.0
    return Pz, W


def _mask(xp, B, v, like):
    a = np.asarray(v, dtype=float)
    if xp is np:
        return np.broadcast_to(a, (B, 2)).copy()
    return xp.as_tensor(a, dtype=like.dtype, device=like.device).expand(B, 2)


def deriv(S, u, d, sch, P, xp=np):
    """dS/dt на такт при команде u (B, 8) в [-1, 1] и возмущениях d (B, 8) (физические единицы, см. ode_scenarios.py)."""
    B = S.shape[0]
    Sm = S[:, :12].reshape(B, 2, 6)
    VB, TH, X, F, RA, AV = (Sm[..., k] for k in range(6))
    um = u[:, :6].reshape(B, 2, 3)
    ux, uf, uv = um[..., 0], um[..., 1], um[..., 2]
    dm = d[:, :6].reshape(B, 2, 3)
    Pz, W = _machine_terms(Sm, sch, P)
    d_wear = dm[..., 0] * _mask(xp, B, (1.0, 0.0), S)                   # d1: ускоренный износ резца (токарный)
    d_heat = dm[..., 0] * _mask(xp, B, (0.0, 1.0), S)                   # d4: нагрев шпинделя (фрезерный)
    dVB = P['kw'] * (1.0 + 0.1 * AV) + d_wear
    dTH = (P['Rth'] * W + d_heat - TH) / P['Tth']
    dX = P['kx'] * ux + P['kr'] * P['kw']                                 # коррекция вылета + плановая компенсация среднего износа
    dF = (sch['f'] * (1.0 - P['kf'] * uf) - F) / P['Tf']
    ra_stat = 1000.0 * F ** 2 / (32.0 * P['rn']) + P['cw'] * VB + P['cv'] * AV + dm[..., 1]
    dRA = (ra_stat - RA) / P['TR']
    av_stat = ((P['a0'] + P['ka'] * Pz) * (1.0 + P['cb'] * VB / 100.0) + dm[..., 2]) * (1.0 - P['kv'] * uv)
    dAV = (av_stat - AV) / P['Tv']
    dM = _stack(xp, [dVB, dTH, dX, dF, dRA, dAV], -1)
    # печь
    T, Pw = S[:, 12], S[:, 13]
    dT = DT_S['furnace'] * (1000.0 * Pw - _loss(P, T) - 1000.0 * d[:, 6]) / P['Cf']
    Pcmd = _min(xp, _clip(xp, sch['Pff'] * (1.0 - P['kh'] * u[:, 6]), 0.0, 1e9), P['Pmax'])    # u7 > 0 снижает температуру, как у остальных каналов
    dP = (Pcmd - Pw) / P['Tpl']
    # закалка
    Tp, To, AG = S[:, 14], S[:, 15], S[:, 16]
    hA = sch['gate'] * P['hA'] * _boil(xp, Tp) * (1.0 - P['kag'] * AG) * (1.0 - d[:, 7])
    q = hA * (Tp - To)
    dTp = -DT_S['quench'] * q / P['Cp']
    dTo = DT_S['quench'] * (q - P['Uc'] * (To - P['Tcool'])) / P['Co']
    dAG = (u[:, 7] - AG) / P['Tag']
    return _cat(xp, [dM.reshape(B, 12), _stack(xp, [dT, dP, dTp, dTo, dAG], 1)], 1)


def advance(S, u, d, t, P, xp=np):
    """Один такт: RK4 с N_SUB подшагами, u и d постоянны на такте, программа - значение в такт t."""
    sch = schedule(t, P, xp)
    h = 1.0 / N_SUB
    for _ in range(N_SUB):
        k1 = deriv(S, u, d, sch, P, xp)
        k2 = deriv(S + 0.5 * h * k1, u, d, sch, P, xp)
        k3 = deriv(S + 0.5 * h * k2, u, d, sch, P, xp)
        k4 = deriv(S + h * k3, u, d, sch, P, xp)
        S = S + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return S


def outputs(S, u, d, t, P, xp=np):
    """Показатели x1..x8 (B, 8) в физических единицах по состоянию S."""
    B = S.shape[0]
    sch = schedule(t, P, xp)
    Sm = S[:, :12].reshape(B, 2, 6)
    VB, TH, X, F, RA, AV = (Sm[..., k] for k in range(6))
    Pz, _ = _machine_terms(Sm, sch, P)
    size = (P['mx'] * P['kr'] * VB + P['mx'] * 1000.0 * 0.4 * Pz / P['j'] + P['gth'] * TH + P['cvz'] * AV - P['mx'] * X)
    Tp, To, AG = S[:, 14], S[:, 15], S[:, 16]
    hA = sch['gate'] * P['hA'] * _boil(xp, Tp) * (1.0 - P['kag'] * AG) * (1.0 - d[:, 7])
    x8 = hA * (Tp - To) / P['Cp']
    cols = [size[:, 0], RA[:, 0], AV[:, 0], size[:, 1], RA[:, 1], AV[:, 1], S[:, 12], x8]
    return _stack(xp, cols, 1)


def initial_state(P, xp=np):
    """Начальное квазистационарное состояние такта 0."""
    B = P['kc'].shape[0]
    sch = schedule(0.0, P, xp)
    VB = P['kc'] * 0.0
    Pz = P['kc'] * sch['ap'] * sch['f']
    W = Pz * P['v'] / 60.0
    ra = 1000.0 * sch['f'] ** 2 / (32.0 * P['rn'])
    av = (P['a0'] + P['ka'] * Pz)
    M = _stack(xp, [VB, P['Rth'] * W, VB, sch['f'], ra, av], -1).reshape(B, 12)
    tail = _stack(xp, [P['T0'], sch['Pff'], P['Ta'], P['To0'], P['Ta'] * 0.0], 1)
    return _cat(xp, [M, tail], 1)


def nominal_program(P, T, xp=np, states=False):
    """Программа показателей x*(t) = траектория объекта без возмущений, управления и шума: (B, T, 8).
    states=True - дополнительно состояния программы (B, T, 17) (точки линеаризации для MPC и частотного анализа)."""
    S = initial_state(P, xp)
    u = S[:, :8] * 0.0
    d = u
    out, st = [], []
    for t in range(T):
        out.append(outputs(S, u, d, float(t), P, xp))
        st.append(S)
        S = advance(S, u, d, float(t), P, xp)
    x = _stack(xp, out, 1)
    return (x, _stack(xp, st, 1)) if states else x


def band(x_star, xp=np):
    """Полуширина допуска h_i(t) = max(abs_i, rel_i * |x*_i(t)|): (B, T, 8)."""
    ab, rl = TOL['abs'], TOL['rel']
    if xp is not np:
        ab, rl = (xp.as_tensor(a, dtype=x_star.dtype, device=x_star.device) for a in (ab, rl))
        return xp.maximum(ab.expand_as(x_star), rl * x_star.abs())
    return np.maximum(ab, rl * np.abs(x_star))


def linearize(P, t, S_star, h_t, eps=1e-4):
    """
    Линеаризация одного такта объекта около программы в такт t (numpy, одно изделие B = 1):
        dS(t+1) = A dS(t) + Bm u(t),   y(t) = C dS(t)       (y - отклонение от программы в долях допуска h_i).
    S_star - состояние программы (17,), h_t - допуск в такт t (8,). Центральные конечные разности.
    """
    n = N_S
    scale = np.maximum(np.abs(S_star), 1.0)
    dS = np.eye(n) * (eps * scale)[None, :]
    Sp, Sm = S_star[None, :] + dS, S_star[None, :] - dS
    Pb = {k: np.broadcast_to(v, (n,) + v.shape[1:]) for k, v in P.items()}
    z8 = np.zeros((n, 8))
    A = ((advance(Sp, z8, z8, float(t), Pb) - advance(Sm, z8, z8, float(t), Pb)) / (2.0 * eps * scale)[:, None]).T
    Cm = ((outputs(Sp, z8, z8, float(t), Pb) - outputs(Sm, z8, z8, float(t), Pb)) / (2.0 * eps * scale)[:, None]).T
    C = Cm / h_t[:, None]
    du = 0.05
    Pb8 = {k: np.broadcast_to(v, (8,) + v.shape[1:]) for k, v in P.items()}
    S8 = np.broadcast_to(S_star, (8, n))
    e8 = np.eye(8) * du
    Bm = ((advance(S8, e8, np.zeros((8, 8)), float(t), Pb8) - advance(S8, -e8, np.zeros((8, 8)), float(t), Pb8)) / (2 * du)).T
    return A, Bm, C
