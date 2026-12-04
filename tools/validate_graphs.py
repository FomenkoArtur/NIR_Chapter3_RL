#!/usr/bin/env python3
"""
Приёмочная проверка графиков и числовых показателей NIR_RL.

Что делает
----------
1. Гоняет ``gui.simulation.simulate_all`` для выбранных изделий и сценариев на
   пакетной физической модели ``plant_equations.py``.
2. Считает числовые критерии на установившемся хвосте и сравнивает с порогами.
3. Строит частотные характеристики по FIR-матрице производных актора на всём
   окне наблюдений; команда-интегратор включается в контур явно.
4. Сохраняет PNG в diagnostics/ и печатает итог ``OVERALL: PASS|FAIL``.

Метрики (одинаковы для всех номенклатур)
---------------------------------------
* ``static`` - модуль среднего истинного отклонения процесса на последних 30 тактах,
  преобразованного в шкалу ``N`` при фиксированном ``s_min``; это bias, а не
  средняя абсолютная ошибка датчика. Максимум берётся по физически отвечающим каналам.
* ``Ts`` - время переходного процесса по тому же истинному выходу объекта: первый
  такт, после которого отвечающие каналы остаются в ``|N_i - G| <= DELTA``
  непрерывно ``N_CONS = 9`` тактов. Шумный ``N`` по-прежнему используется сетью и для FA.
* ``OS`` - перерегулирование суперкритерия относительно пика начального
  отклонения: ``max(-sign(e0)*e_K)/max|e_K|``. Пороги: S1 < 0.10,
  S2/S3 < 0.15.
* ``FA`` - доля тактов t >= 80 (программа уже заморожена), на которых хотя бы
  один ФИЗИЧЕСКИ НЕВОЗМУЩЁННЫЙ канал имеет |u_i| > 0.02. Порог: < 0.02.
  Набор невозмущённых каналов определяется прогоном с u = 0 на том же
  возмущении: канал «отвечает», если его установившееся отклонение > 0.01.
* ``S4`` - ``max_i max_{t>=80} |u_i|``: при отсутствии возмущения регулятор не
  должен действовать. Порог: < 0.02.

Частотные критерии
------------------
* ``L(z) = G(z) C(z)`` строится по физической линеаризации ``plant_equations``
  и двум производным актора: ``du/dfeature`` на полном окне и ``du/du_prev``.
  Deadzone проверяется как на активной ветви, так и в точной рабочей точке.
* Проверяются контрольные такты 40, 70, 85 и 100; считаются winding собственных
  ветвей и ``det(I + L)``, а локальная динамика проверяется по выходным и внутренним
  полюсам расширенной системы с FIR-историей и предыдущей командой. Для выхода
  требуется радиус меньше ``1 - 0.001``; marginal не проходит gate.

Запуск
------
    python -m tools.validate_graphs
    python -m tools.validate_graphs --no-png      # только числа
    python -m tools.validate_graphs --weights controller_rl.pt --no-png

Код возврата: 0 - OVERALL: PASS, 1 - OVERALL: FAIL.
Код возврата 2 означает, что checkpoint отсутствует или несовместим; сначала выполните
``python rl_trainer.py --iters 0`` для создания весов новой модели.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                                        # запуск из любого каталога
    sys.path.insert(0, ROOT)

import numpy as np

import config
import closed_loop as CL
import freq_analysis as FA
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, IDLE_THRESHOLD, N_CONS, T_OBS, T_START, T_TOTAL
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF, items
from plant_batch import S_MIN

N = config.N_PARAMS
DIAG = os.path.join(ROOT, 'diagnostics')
TAIL_STATIC = 30                                                # тактов для статической ошибки
TAIL_FA = 60                                                    # тактов для ложных срабатываний (t >= T_TOTAL - 60 = 80)
U_FA = IDLE_THRESHOLD                                           # порог «регулятор действует» для ложных срабатываний
RESP_EPS = 0.01                                                 # канал физически отвечает, если |Y_true| > 0.01 допуска
POLE_TOL = FA.STABILITY_TOL                                      # численный допуск около единичной окружности

#: Пороги приёмки: сценарий -> {метрика: предел}
THRESH = {
    'S1': {'static': 0.01, 'Ts': 20.0, 'OS': 0.10, 'FA': 0.02},
    'S2': {'static': 0.01, 'Ts': 20.0, 'OS': 0.15, 'FA': 0.02},
    'S3': {'static': 0.01, 'Ts': 20.0, 'OS': 0.15, 'FA': 0.02},
    'S4': {'max_u': 0.02},
}
SCEN = ('S1', 'S2', 'S3', 'S4')


# ----------------------------------------------------------------------------
# Числовые метрики
# ----------------------------------------------------------------------------
def respond_mask(disturbance, key, P=None):
    """Найти каналы, на которые воздействует сценарий, прогоном нового ОДУ при u=0."""
    D = np.asarray(disturbance, dtype=float)
    product = PRODUCT_OF.get(key, PRODUCT_OF['shaft'])
    if P is None:
        env = CL.simulate_batch(product, D, np.zeros_like(D))
    else:
        env = CL.simulate_batch(product, D, np.zeros_like(D), P=P)
    active_ticks = np.flatnonzero(np.max(np.abs(D[0]), axis=1) > 0.0)
    t0 = int(active_ticks[0]) if active_ticks.size else T_START
    dev = np.max(np.abs(env.Y_TRUE[0, t0:]), axis=0)
    return dev > RESP_EPS, dev


def metrics(res, disturbance, key, P=None):
    """Метрики одного прогона регулятора по установившемуся хвосту."""
    Nt, Ut = res.N, res.u
    y_true = getattr(res, 'Y_TRUE', None)
    error = Nt - G if y_true is None else 0.5 * np.tanh(np.asarray(y_true) / (2.0 * S_MIN))
    resp, _ = respond_mask(disturbance, key) if P is None else respond_mask(disturbance, key, P=P)
    tail = slice(T_TOTAL - TAIL_STATIC, T_TOTAL)
    e_k = weighted_k(error)
    static_k = float(abs(e_k[tail].mean()))
    static_ch = float(np.abs(error[tail][:, resp].mean(axis=0)).max()) if resp.any() else 0.0

    # Ts: первый такт, после которого все возмущённые каналы в допуске N_CONS тактов
    err = np.abs(error[T_START:T_START + T_OBS][:, resp]) if resp.any() else np.zeros((T_OBS, 1))
    ok = (err <= DELTA).all(axis=1)
    if ok.size >= N_CONS:
        win = np.lib.stride_tricks.sliding_window_view(ok, N_CONS).all(axis=1)
        ts = float(win.argmax()) if win.any() else float(T_OBS)
    else:
        ts = float(T_OBS)

    # OS: выброс суперкритерия против знака начального отклонения
    seg = e_k[T_START:T_START + T_OBS]
    sign = float(np.sign(seg[:5].mean()))
    peak = float(np.abs(seg[:max(5, min(T_OBS, 20))]).max()) or 1.0
    os_ = max(0.0, float((-sign * seg).max())) / peak if sign != 0 else 0.0

    # FA: действие на физически невозмущённых каналах после заморозки программы
    quiet = ~resp
    fa = 0.0
    if quiet.any():
        uq = np.abs(Ut[T_TOTAL - TAIL_FA:, quiet])
        fa = float(np.mean((uq > U_FA).any(axis=1)))
    max_u = float(np.abs(Ut[T_TOTAL - TAIL_FA:]).max())
    return {'static': max(static_k, static_ch), 'static_K': static_k, 'static_ch': static_ch,
            'Ts': ts, 'OS': os_, 'FA': fa, 'max_u': max_u, 'respond': resp.tolist()}


def gate(scen, m):
    """Список (имя, значение, предел, ok) для сценария."""
    out = []
    for name, lim in THRESH[scen].items():
        val = m['max_u'] if name == 'max_u' else m[name]
        out.append((name, float(val), float(lim), float(val) <= float(lim)))
    return out


# ----------------------------------------------------------------------------
# Частотные характеристики по физической линеаризации
# ----------------------------------------------------------------------------
def winding(curve):
    """Число обходов начала координат замкнутой кривой (0 - не охватывает)."""
    pts = np.asarray(curve).reshape(-1)
    pts = np.concatenate([pts, pts[:1]])
    if pts.size < 4 or np.min(np.abs(pts)) < 1e-12:
        return 0
    ang = np.unwrap(np.angle(pts))
    return int(round(float(np.sum(np.diff(ang))) / (2.0 * np.pi)))


def full(curve):
    """Замкнутая кривая для w in [0, 2pi]: вторая половина - сопряжение."""
    return np.concatenate([curve, np.conj(curve[::-1])])


def frequency_report(keys, fir, n_w=300, u_prev_jac=None, ticks=None,
                    point_fir=None, point_u_prev_jac=None):
    """Analyze Nyquist, poles, and bilinear Mikhailov polynomials at schedule ticks."""
    ticks = tuple(FA.DEFAULT_FREQUENCY_TICKS if ticks is None else ticks)
    if not ticks or any(int(t) != t or not 0 <= int(t) < T_TOTAL for t in ticks):
        raise ValueError(f'Некорректные такты частотного анализа: {ticks}')
    rows, ok_all = [], True
    for key in keys:
        for tick in ticks:
            analysis_args = {'points': n_w, 't': int(tick)}
            if u_prev_jac is not None:
                analysis_args['u_prev_jac'] = u_prev_jac
            analysis = FA.analyze(PRODUCT_OF.get(key, PRODUCT_OF['shaft']), fir, **analysis_args)
            nyq_wind = [winding(full(1.0 + branch)) for branch in analysis['eigenloci']]
            mih_wind = winding(full(analysis['characteristic']))
            mikhailov_active_raw = FA.discrete_mikhailov_from_poles(analysis['poles'])
            active_mikhailov = _mikhailov_summary(mikhailov_active_raw)
            if all(name in analysis for name in ('A', 'B', 'C')):
                point_taps = fir if point_fir is None else point_fir
                point_jac = u_prev_jac if point_u_prev_jac is None else point_u_prev_jac
                point_matrix = FA.closed_loop_matrix(
                    analysis['A'], analysis['B'], analysis['C'], point_taps,
                    u_prev_jac=point_jac)
                point_mikhailov_raw = FA.discrete_mikhailov_analysis(point_matrix)
            else:
                point_mikhailov_raw = mikhailov_active_raw
            point_mikhailov = _mikhailov_summary(point_mikhailov_raw)
            modes = analysis.get('modes')
            if modes is None:
                stability, radius = FA.classify_poles(analysis['poles'])
                full_stability, full_radius = stability, radius
                internal_stability, internal_radius = 'stable', 0.0
                accepted = stability == 'stable'
            else:
                stability, radius = modes['output_status'], modes['output_radius']
                full_stability, full_radius = modes['full_status'], modes['full_radius']
                internal_stability, internal_radius = modes['internal_status'], modes['internal_radius']
                accepted = modes['accepted']
            neutral_radius = 1.0
            if all(name in analysis for name in ('A', 'B', 'C')):
                neutral_poles = FA.closed_loop_poles(
                    analysis['A'], analysis['B'], analysis['C'], np.zeros_like(fir)
                )
                neutral_radius = float(np.max(np.abs(neutral_poles)))
            ok = bool(accepted)
            ok_all &= ok
            rows.append({'key': key, 'tick': int(tick),
                         'nyq': [i for i, value in enumerate(nyq_wind) if value],
                         'mih': mih_wind, 'wind': nyq_wind, 'radius': radius,
                         'full_radius': full_radius, 'full_stability': full_stability,
                         'internal_radius': internal_radius, 'internal_stability': internal_stability,
                         'neutral_radius': neutral_radius,
                         'stability': stability, 'ok': ok,
                         'mikhailov_active': active_mikhailov,
                         'mikhailov_point': point_mikhailov})
    return rows, ok_all


def _mikhailov_summary(report):
    """JSON-safe full-polynomial verdict shared by CLI and GUI diagnostics."""
    keys = ('status', 'spectral_radius', 'boundary_roots', 'minus_one_roots',
            'stable_transformed_roots', 'unstable_transformed_roots',
            'characteristic_degree', 'bilinear_scale', 'phase_change_rad',
            'expected_phase_change_rad', 'phase_error_rad', 'phase_consistent',
            'coefficient_imaginary_residual')
    summary = {key: report[key] for key in keys}
    summary['characteristic_coefficients'] = report['characteristic_coefficients'].tolist()
    return summary


def linearize_controller(ac):
    """Вернуть активную и точную локальную производные актора с параметрами рабочей точки."""
    from tools.linearize_network import linearize

    fir, _, base_du, active, fir_at_point, u_prev_active, u_prev_at_point = linearize(ac, config.WINDOW)
    return fir, fir_at_point, base_du, active, u_prev_active, u_prev_at_point


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------
def plot_run(key, scen, out, res, m):
    """PNG: K(t) для RL/ПИД/MPC, N_i(t) RL с коридором, u(t) RL, отклонение каналов."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    palette = {'rl': ('RL', 'tab:blue'), 'pid': ('ПИД', 'tab:orange'), 'mpc': ('MPC', 'tab:green')}
    t = np.arange(T_TOTAL)
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"{key} / {scen}: пакетная физическая модель ОДУ", fontsize=13)

    a = ax[0, 0]
    for p, (label, color) in palette.items():
        a.plot(t, res[p].K, color=color, lw=1.8, label=label)
    a.axhline(G, color='k', lw=0.8, ls='--', label='G = 0.5')
    a.axvline(T_START, color='gray', lw=0.8, ls=':')
    a.set_ylabel('K(t)'); a.set_title('Суперкритерий (веса МАИ)'); a.grid(alpha=0.3); a.legend(fontsize=8)

    a = ax[0, 1]
    for i in range(N):
        a.plot(t, res['rl'].N[:, i], lw=1.0, alpha=0.8, label=f'N{i + 1}')
    a.axhline(G, color='k', lw=0.8, ls='--')
    a.axhspan(G - DELTA, G + DELTA, color='green', alpha=0.08)
    a.axvline(T_START, color='gray', lw=0.8, ls=':')
    a.set_ylabel('N_i(t)'); a.set_title('Показатели под RL'); a.grid(alpha=0.3); a.legend(fontsize=7, ncol=2)

    a = ax[1, 0]
    for p, (label, color) in palette.items():
        a.plot(t, np.abs(res[p].u).max(axis=1), color=color, lw=1.4, label=f'max|u| {label}')
    a.axhline(U_FA, color='r', lw=0.8, ls='--', label='порог 0.02')
    a.axvline(T_START, color='gray', lw=0.8, ls=':')
    a.set_xlabel('такт'); a.set_ylabel('max|u_i|'); a.set_title('Управляющие воздействия'); a.grid(alpha=0.3); a.legend(fontsize=8)

    a = ax[1, 1]
    resp = np.asarray(m['respond'], dtype=bool)
    txt = (f"static = {m['static']:.4f} (K {m['static_K']:.4f}, кан. {m['static_ch']:.4f})\n"
           f"Ts = {m['Ts']:.0f} тактов, OS = {m['OS']:.3f}\n"
           f"FA = {m['FA']:.3f}, max|u| = {m['max_u']:.3f}\n"
           f"отвечают каналы: {[i + 1 for i in np.where(resp)[0]] or '-'}")
    a.axis('off'); a.text(0.02, 0.95, txt, va='top', family='monospace', fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Приёмка графиков NIR_RL на физическом объекте')
    ap.add_argument('--no-png', action='store_true', help='не сохранять PNG')
    ap.add_argument('--keys', default='', help='номенклатуры через запятую (по умолчанию все)')
    ap.add_argument('--scen', default='', help='сценарии через запятую (по умолчанию S1..S4)')
    ap.add_argument('--seed', type=int, default=11, help='зерно шума графиков')
    ap.add_argument('--weights', default=None, help='путь к совместимому checkpoint (по умолчанию controller_rl.pt)')
    args = ap.parse_args()

    keys = [k.strip() for k in args.keys.split(',') if k.strip()] or [it['key'] for it in items()]
    scens = [s.strip() for s in args.scen.split(',') if s.strip()] or list(SCEN)

    from rl_control import load_controller
    from gui.simulation import simulate_all

    try:
        ctrl = load_controller(args.weights)
    except Exception as exc:
        print(f"ОШИБКА: не удалось загрузить совместимый checkpoint: {exc}")
        print('Сначала обучите новую модель: python rl_trainer.py --iters 0')
        return 2

    if not args.no_png:
        os.makedirs(DIAG, exist_ok=True)
    (fir_active, fir_operating, base_du, active_deadzone,
     u_prev_active, u_prev_operating) = linearize_controller(ctrl.ac)

    all_ok = True
    print("=" * 78)
    print("ЧИСЛОВЫЕ КРИТЕРИИ (RL на физическом объекте)")
    print("=" * 78)
    header = f"{'изд.':8s} {'сц.':4s} {'static':>8s} {'Ts':>5s} {'OS':>6s} {'FA':>6s} {'max|u|':>7s}  итог"
    print(header)
    for key in keys:
        for scen in scens:
            disturbance = Sc.scenario(scen, 1.0)
            res = simulate_all(scen, args.seed, 1.0, key, ctrl)
            m = metrics(res['rl'], disturbance, key)
            checks = gate(scen, m)
            ok = all(c[3] for c in checks)
            all_ok &= ok
            print(f"{key:8s} {scen:4s} {m['static']:8.4f} {m['Ts']:5.0f} {m['OS']:6.3f} "
                  f"{m['FA']:6.3f} {m['max_u']:7.3f}  {'PASS' if ok else 'FAIL'}  "
                  f"({', '.join(f'{c[0]}={c[1]:.3f}<{c[2]:g}' for c in checks)})")
            if not args.no_png:
                out = os.path.join(DIAG, f"{key}_{scen}.png")
                plot_run(key, scen, out, res, m)
    print("-" * 78)

    print("=" * 78)
    print("УСТОЙЧИВОСТЬ: FIR всего окна + интегратор команды, frozen-time модель")
    print("=" * 78)
    freq_operating, operating_ok = frequency_report(
        keys, fir_operating, u_prev_jac=u_prev_operating,
        point_fir=fir_operating, point_u_prev_jac=u_prev_operating)
    freq_active, active_ok = frequency_report(
        keys, fir_active, u_prev_jac=u_prev_active,
        point_fir=fir_operating, point_u_prev_jac=u_prev_operating)
    all_ok &= operating_ok and active_ok
    print(f"Точка feature=0: operating_du={np.round(base_du, 4).tolist()}, "
          f"deadzone active={active_deadzone.astype(int).tolist()}")
    point_fir_max = float(np.max(np.abs(fir_operating)))
    point_u_prev_max = float(np.max(np.abs(u_prev_operating)))
    if not active_deadzone.any() and point_fir_max <= 1e-12 and point_u_prev_max <= 1e-12:
        print("Точная ветвь: deadzone зануляет локальные производные DU; u_prev удерживается. "
              "Её output-visible unit/unstable modes остаются отказом gate, не PASS.")
    point_by_key_tick = {(row['key'], row['tick']): row for row in freq_operating}
    for active_row in freq_active:
        row = point_by_key_tick[(active_row['key'], active_row['tick'])]
        status = {'stable': 'PASS', 'marginal': 'FAIL (нет запаса устойчивости)',
                  'unstable': 'FAIL'}[row['stability']]
        active_status = {'stable': 'PASS', 'marginal': 'FAIL (нет запаса)', 'unstable': 'FAIL'}[
            active_row['stability']]
        print(f"{row['key']:8s} t={row['tick']:3d} point: rho_out={row['radius']:.6f} {status}, "
              f"rho_internal={row['internal_radius']:.6f} ({row['internal_stability']}); "
              f"active: rho_out={active_row['radius']:.6f} {active_status}, "
              f"rho_internal={active_row['internal_radius']:.6f} ({active_row['internal_stability']}); "
              f"rho_full={active_row['full_radius']:.6f}, "
              f"unforced rho={row['neutral_radius']:.6f}; "
              f"wind[-1]={active_row['wind']} wind(det(I+L))={active_row['mih']:+d}")
        for label, mikhailov in (('point', active_row['mikhailov_point']),
                                  ('active', active_row['mikhailov_active'])):
            phase = ('not defined (unit-circle root)' if mikhailov['phase_change_rad'] is None else
                     f"delta_arg={np.degrees(mikhailov['phase_change_rad']):.2f} deg "
                     f"expected={np.degrees(mikhailov['expected_phase_change_rad']):.2f}° "
                     f"phase_check={mikhailov['phase_consistent']}")
            print(f"  Михайлов {label}: full={mikhailov['status']}, "
                  f"rho={mikhailov['spectral_radius']:.8f}, degree={mikhailov['characteristic_degree']}, "
                  f"boundary={mikhailov['boundary_roots']} (z=-1: {mikhailov['minus_one_roots']}), "
                  f"LHP/RHP={mikhailov['stable_transformed_roots']}/"
                  f"{mikhailov['unstable_transformed_roots']}; {phase}")

    print("=" * 78)
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
