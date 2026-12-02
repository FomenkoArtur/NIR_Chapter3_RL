"""Validate the normal-process K band and report noisy S4 excursions."""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import closed_loop as CL
import plant_equations as O
from config import DELTA, G, N_PARAMS, T_TOTAL
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF


def k_statistics(values):
    """Summarize K samples against the unchanged acceptance band G ± DELTA."""
    values = np.asarray(values, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("K samples must be non-empty and finite")
    flat = values.reshape(-1)
    deviation = np.abs(flat - G)
    outside = (flat < G - DELTA) | (flat > G + DELTA)
    return {
        'samples': int(flat.size),
        'outside': int(outside.sum()),
        'outside_fraction': float(outside.mean()),
        'p95_abs_error': float(np.quantile(deviation, 0.95)),
        'p99_abs_error': float(np.quantile(deviation, 0.99)),
        'minimum': float(flat.min()),
        'maximum': float(flat.max()),
    }


def _simulate(product, noise, regulator):
    batch = noise.shape[0]
    disturbances = np.zeros((batch, T_TOTAL, N_PARAMS))
    env = CL.simulate_batch(product, disturbances, noise, regulator,
                            P=O.product_params(product, batch))
    return weighted_k(env.N)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys', default=','.join(PRODUCT_OF),
                        help='номенклатуры GUI через запятую (по умолчанию все)')
    parser.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                          'controller_rl.pt'),
                        help='путь к checkpoint RL')
    parser.add_argument('--no-rl', action='store_true', help='не загружать RL checkpoint')
    parser.add_argument('--noise-seeds', type=int, default=20,
                        help='число повторов шумного S4 для оценки доли/квантилей')
    parser.add_argument('--noise-scale', type=float, default=1.0,
                        help='множитель стандартного шума датчика')
    parser.add_argument('--seed', type=int, default=41000,
                        help='начальное зерно повторных S4-прогонов')
    args = parser.parse_args(argv)
    keys = [key.strip() for key in args.keys.split(',') if key.strip()]
    unknown = sorted(set(keys) - set(PRODUCT_OF))
    if not keys or unknown:
        parser.error(f'неизвестные/пустые номенклатуры: {unknown or args.keys!r}')
    if args.noise_seeds < 2 or args.noise_scale < 0:
        parser.error('--noise-seeds должен быть не меньше 2, --noise-scale неотрицателен')

    rl_regulator = None
    weights = '' if args.no_rl else args.weights.strip()
    if weights:
        try:
            from rl_control import load_controller

            rl_regulator = load_controller(weights).regulator()
        except Exception as exc:
            print(f'Не удалось загрузить RL checkpoint {weights!r}: {exc}')
            return 2

    print(f'Полоса K: [{G - DELTA:.6f}, {G + DELTA:.6f}]; шумный S4 — статистика, не ослабление gate.')
    print('Номенклатура | режим | без шума: min..max | gate | шумный S4: выходы, p95, p99')
    failed = False
    for product_index, key in enumerate(keys):
        product = PRODUCT_OF[key]
        regulators = CL.regulators(product)
        modes = {'none': None, 'PID': regulators['pid'], 'MPC': regulators['mpc']}
        if rl_regulator is not None:
            modes['CNN/RL'] = rl_regulator
        rng = np.random.default_rng(args.seed + product_index * args.noise_seeds)
        noisy = rng.standard_normal((args.noise_seeds, T_TOTAL, N_PARAMS)) * args.noise_scale
        for mode, regulator in modes.items():
            noiseless_k = _simulate(product, np.zeros((1, T_TOTAL, N_PARAMS)), regulator)
            noisy_k = _simulate(product, noisy, regulator)
            base, stochastic = k_statistics(noiseless_k), k_statistics(noisy_k)
            passed = base['outside'] == 0
            failed |= not passed
            print(f'{key} | {mode} | {base["minimum"]:.6f}..{base["maximum"]:.6f} | '
                  f'{"PASS" if passed else "FAIL"} | {stochastic["outside_fraction"]:.3%}, '
                  f'{stochastic["p95_abs_error"]:.6f}, {stochastic["p99_abs_error"]:.6f}')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())