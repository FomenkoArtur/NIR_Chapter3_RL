"""Check S1-S4 control, false alarms and transfer across the physical product range."""

import argparse

import hw

hw.prepare()

import numpy as np

import ode_scenarios as Sc
import plant_equations as O
import rl_core as R
import rl_env as E
import rl_trainer
from config import G, IDLE_THRESHOLD, N_PARAMS, T_TOTAL, WINDOW
from gui.nomenclature import PRODUCT_OF
from plant_batch import PlantBatch

SCENARIOS = [('S1', 0, 1.0), ('S2', 5, 1.0), ('S3', 7, -1.0), ('S4', None, 0.0)]
FA_THRESHOLD = IDLE_THRESHOLD
RESPONSE_THRESHOLD = 0.01


def build(name, n, seed0, product=None, dr=False):
    rng = np.random.RandomState(seed0)
    D = np.repeat(Sc.scenario(name), n, axis=0)
    P = E.make_params(rng, n, 1.0) if dr else O.product_params(product, n)
    ns = rng.uniform(0.5, 3.0, n) if dr else np.ones(n)
    noise = rng.standard_normal((n, T_TOTAL, N_PARAMS))
    ep = E._episode(P, D, np.abs(D).max(axis=1) > 0, noise, ns, [name] * n)
    return ep, D


def evaluate(policy, dev, label, n, seed0, product=None, dr=False, bins=None):
    for name, ch, sign in SCENARIOS:
        ep, D = build(name, n, seed0, product, dr)
        open_loop = PlantBatch(ep['P'], D, np.zeros_like(ep['noise']), ep['ns'])
        response = np.max(np.abs(open_loop.Y[:, int(ep['t0'][0]):]), axis=1) > RESPONSE_THRESHOLD
        _, U, N = R.run_policy(policy, R.to_device(ep, dev), dev)
        N, U = N.cpu().numpy(), U.cpu().numpy()
        ns = ep['ns']
        groups = ([('все', np.ones(n, bool))] if not dr else
                  [(f'шум x{lo}-{hi}', (ns >= lo) & (ns < hi)) for lo, hi in bins])
        for group, selected in groups:
            if not selected.any():
                continue
            if ch is None:
                idle = np.abs(U[selected, WINDOW:]) > FA_THRESHOLD
                false_alarm = idle.any(axis=(1, 2)).mean()
                maximum = np.abs(U[selected, WINDOW:]).max()
                print(f"  {label:20s} {name} {group:14s} FA эп. {false_alarm:5.2f}  max|u| {maximum:.3f}")
                continue
            signed_error = sign * (N[selected, -20:, ch] - G)
            quiet_actions = [np.abs(U[b, WINDOW:, ~response[b]])
                             for b in np.flatnonzero(selected) if (~response[b]).any()]
            false_alarm = (float(np.mean([np.any(actions > FA_THRESHOLD) for actions in quiet_actions]))
                           if quiet_actions else 0.0)
            maximum = max((float(actions.max()) for actions in quiet_actions if actions.size), default=0.0)
            print(f"  {label:20s} {name} {group:14s} сист.ош. {signed_error.mean():+.4f}  "
                  f"|ez| хвост {np.abs(signed_error).mean():.4f}  FA эп. {false_alarm:5.2f}  "
                  f"max|u| {maximum:.3f}")


def main(weights=None):
    feat, ac = rl_trainer.load(weights)
    dev = rl_trainer.get_device()
    policy = R.RLPolicy(ac.to(dev), feat)
    print(f"Устройство: {dev}; head = {ac.head}; net = channel")
    print("\nИЗДЕЛИЯ НОМЕНКЛАТУРЫ (шум x1):")
    for key, product in PRODUCT_OF.items():
        evaluate(policy, dev, key, 40, 91000, product=product)
    print("\nРАНДОМИЗИРОВАННЫЕ ОБЪЕКТЫ (параметры изделия, шум x0.5-3):")
    evaluate(policy, dev, 'DR', 240, 91500, dr=True,
             bins=[(0.5, 1.0), (1.0, 1.5), (1.5, 3.1)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Проверка RL-регулятора на физических сценариях S1-S4')
    parser.add_argument('--weights', default=None, help='checkpoint; по умолчанию controller_rl.pt')
    main(parser.parse_args().weights)