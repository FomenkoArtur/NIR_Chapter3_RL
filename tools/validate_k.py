"""Validate the normal-process K band and report noisy S4 excursions."""

import argparse
import hashlib
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
from config import DELTA, G, N_CONS, N_PARAMS, T_TOTAL
from gui.ahp_weights import weighted_k
from gui.nomenclature import PRODUCT_OF
from plant_batch import S_MIN

MAX_EPISODE_EXIT_RATE = 0.05
CONFIDENCE_LEVEL = 0.95
WILSON_Z = 1.6448536269514722
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'k_acceptance.json')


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


def wilson_interval(events, episodes, z=WILSON_Z):
    """One-sided 95% Wilson interval for a binomial episode-event probability."""
    events, episodes, z = int(events), int(episodes), float(z)
    if episodes <= 0 or events < 0 or events > episodes or not np.isfinite(z) or z <= 0:
        raise ValueError('Ожидаются 0 <= events <= episodes, episodes > 0 и z > 0')
    rate = events / episodes
    z2 = z * z
    denominator = 1.0 + z2 / episodes
    center = (rate + z2 / (2.0 * episodes)) / denominator
    half = z * np.sqrt(rate * (1.0 - rate) / episodes + z2 / (4.0 * episodes ** 2)) / denominator
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def episode_k_statistics(values, lower=None, upper=None):
    """Measure whether each episode had any K excursion, with a Wilson confidence interval."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError('K must be a non-empty finite array with shape (episodes, ticks)')
    lower = G - DELTA if lower is None else float(lower)
    upper = G + DELTA if upper is None else float(upper)
    if not np.isfinite([lower, upper]).all() or lower >= upper:
        raise ValueError('K acceptance band must have finite lower < upper bounds')
    outside = (values < lower) | (values > upper)
    episode_events = outside.any(axis=1)
    event_count, episode_count = int(episode_events.sum()), int(values.shape[0])
    ci = wilson_interval(event_count, episode_count)
    return {
        'episodes': episode_count,
        'episodes_with_any_excursion': event_count,
        'episode_exit_fraction': float(episode_events.mean()),
        'wilson_95_one_sided': {'lower': ci[0], 'upper': ci[1]},
        'ticks': int(values.size),
        'tick_exit_fraction': float(outside.mean()),
        'p95_abs_error_from_G': float(np.quantile(np.abs(values - G), 0.95)),
        'p99_abs_error_from_G': float(np.quantile(np.abs(values - G), 0.99)),
        'minimum': float(values.min()),
        'maximum': float(values.max()),
        'passes_5_percent_gate': bool(ci[1] <= MAX_EPISODE_EXIT_RATE),
    }


def noiseless_k_reference(values):
    """Apply the deterministic all-ticks K reference without a noise confidence interval."""
    stats = episode_k_statistics(values)
    stats.pop('wilson_95_one_sided')
    stats.pop('passes_5_percent_gate')
    stats['passes_noiseless_reference'] = bool(stats['episodes_with_any_excursion'] == 0)
    return stats


def product_switch_statistics(y_true, k_measured, k_true, commands, switch_tick):
    """Quantify sustained all-channel recovery and post-switch K exits per episode."""
    y_true = np.asarray(y_true, dtype=float)
    k_measured = np.asarray(k_measured, dtype=float)
    k_true = np.asarray(k_true, dtype=float)
    commands = np.asarray(commands, dtype=float)
    if (y_true.ndim != 3 or y_true.shape[2] != N_PARAMS or k_measured.shape != y_true.shape[:2]
            or k_true.shape != k_measured.shape or commands.shape != y_true.shape
            or not all(np.isfinite(values).all() for values in (y_true, k_measured, k_true, commands))):
        raise ValueError('Ожидаются конечные Y/U (episodes, ticks, 8) и K (episodes, ticks)')
    switch_tick = int(switch_tick)
    if not 0 <= switch_tick < y_true.shape[1] - N_CONS:
        raise ValueError('Для оценки восстановления после switch_tick должно оставаться N_CONS тактов')

    in_output_band = (np.abs(y_true[:, switch_tick:]) <= DELTA).all(axis=2)
    recovery_ticks = []
    for episode in in_output_band:
        windows = (np.lib.stride_tricks.sliding_window_view(episode, N_CONS).all(axis=1)
                   if episode.size >= N_CONS else np.zeros(1, dtype=bool))
        sustained = [int(index) for index in np.flatnonzero(windows)
                     if episode[index:].all()]
        recovery_ticks.append(switch_tick + sustained[0] if sustained else None)
    recovered = np.asarray([tick is not None for tick in recovery_ticks], dtype=bool)
    failures = int((~recovered).sum())
    recovery_ci = wilson_interval(failures, len(recovery_ticks))
    measured_k = episode_k_statistics(k_measured[:, switch_tick:])
    true_k = episode_k_statistics(k_true[:, switch_tick:])
    true_k.pop('passes_5_percent_gate')
    recovery = {
        'episodes': len(recovery_ticks),
        'episodes_recovered_and_stayed_in_band': int(recovered.sum()),
        'recovery_failure_fraction': float((~recovered).mean()),
        'recovery_failure_wilson_95_one_sided': {'lower': recovery_ci[0], 'upper': recovery_ci[1]},
        'recovery_tick_from_episode_start': recovery_ticks,
        'target': f'all {N_PARAMS} true outputs within +/-{DELTA} tolerance for at least {N_CONS} ticks, '
                  'then remaining in band through episode end',
        'passes_5_percent_gate': bool(recovery_ci[1] <= MAX_EPISODE_EXIT_RATE),
    }
    saturation_fraction = float((np.abs(commands[:, switch_tick:]) >= 0.98).mean())
    return {
        'output_recovery': recovery,
        'measured_K_after_switch': measured_k,
        'true_K_after_switch': true_k,
        'saturation_fraction_after_switch': saturation_fraction,
        'passes_switch_gate': bool(recovery['passes_5_percent_gate']
                                   and measured_k['passes_5_percent_gate']),
    }


def _simulate(product, noise, regulator):
    batch = noise.shape[0]
    disturbances = np.zeros((batch, T_TOTAL, N_PARAMS))
    env = CL.simulate_batch(product, disturbances, noise, regulator,
                            P=O.product_params(product, batch))
    n_true = 0.5 * (1.0 + np.tanh(env.Y_TRUE / (2.0 * S_MIN)))
    return {'measured': weighted_k(env.N), 'true': weighted_k(n_true),
            'commands': env.U, 'y_true': env.Y_TRUE}


def _sha256_array(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def _checkpoint_hash(path):
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _switch_rollout(source, target, scenario, noise, regulator, mode):
    batch = noise.shape[0]
    disturbance = np.repeat(Sc.scenario(scenario), batch, axis=0)
    factory = None if mode == 'CNN/RL' else lambda product: CL.regulators(product)[mode.lower()]
    env = CL.simulate_batch(
        source, disturbance, noise, regulator, product_switch=(int(O.T_RAMP), target),
        regulator_factory=factory)
    measured_k = weighted_k(env.N)
    n_true = 0.5 * (1.0 + np.tanh(env.Y_TRUE / (2.0 * S_MIN)))
    true_k = weighted_k(n_true)
    return env, measured_k, true_k


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys', default=','.join(PRODUCT_OF),
                        help='номенклатуры GUI через запятую (по умолчанию все)')
    parser.add_argument('--weights', default=os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                                          'controller_rl.pt'),
                        help='путь к checkpoint RL')
    parser.add_argument('--no-rl', action='store_true', help='не загружать RL checkpoint')
    parser.add_argument('--noise-seeds', type=int, default=1000,
                        help='число независимых шумных S4-эпизодов на изделие (default: 1000)')
    parser.add_argument('--noise-scale', type=float, default=1.0,
                        help='множитель стандартного шума датчика')
    parser.add_argument('--seed', type=int, default=41000,
                        help='начальное зерно повторных S4-прогонов')
    parser.add_argument('--switch-seeds', type=int, default=100,
                        help='число парных эпизодов для каждой смены изделия')
    parser.add_argument('--output', default=DEFAULT_OUTPUT, help='путь JSON-отчёта')
    args = parser.parse_args(argv)
    keys = [key.strip() for key in args.keys.split(',') if key.strip()]
    unknown = sorted(set(keys) - set(PRODUCT_OF))
    if not keys or unknown:
        parser.error(f'неизвестные/пустые номенклатуры: {unknown or args.keys!r}')
    if args.noise_seeds < 2 or args.switch_seeds < 2 or args.noise_scale < 0:
        parser.error('число noise/switch seeds должно быть не меньше 2, --noise-scale неотрицателен')

    rl_regulator = None
    weights = '' if args.no_rl else args.weights.strip()
    checkpoint_path = os.path.abspath(weights) if weights else None
    if weights:
        try:
            from rl_control import load_controller

            rl_regulator = load_controller(weights).regulator()
        except Exception as exc:
            print(f'Не удалось загрузить RL checkpoint {weights!r}: {exc}')
            return 2

    print(f'Полоса K: [{G - DELTA:.6f}, {G + DELTA:.6f}]; episode gate: Wilson UCB95 <= 5%.')
    print('Номенклатура | режим | S4 без шума: K_true range / gate | шумный S4: episode exits / UCB95 / gate')
    failed = False
    records = []
    transition_records = []
    for product_index, key in enumerate(keys):
        product = PRODUCT_OF[key]
        regulators = CL.regulators(product)
        modes = {'none': None, 'PID': regulators['pid'], 'MPC': regulators['mpc']}
        if rl_regulator is not None:
            modes['CNN/RL'] = rl_regulator
        rng = np.random.default_rng(args.seed + product_index * args.noise_seeds)
        noisy = rng.standard_normal((args.noise_seeds, T_TOTAL, N_PARAMS)) * args.noise_scale
        noise_hash = _sha256_array(noisy)
        for mode, regulator in modes.items():
            noiseless = _simulate(product, np.zeros((1, T_TOTAL, N_PARAMS)), regulator)
            stochastic = _simulate(product, noisy, regulator)
            no_noise_stats = noiseless_k_reference(noiseless['true'])
            measured_stats = episode_k_statistics(stochastic['measured'])
            true_stats = episode_k_statistics(stochastic['true'])
            true_stats.pop('passes_5_percent_gate')
            passed = (no_noise_stats['passes_noiseless_reference']
                      and measured_stats['passes_5_percent_gate'])
            failed |= not passed
            measured_ci = measured_stats['wilson_95_one_sided']['upper']
            true_ci = true_stats['wilson_95_one_sided']['upper']
            print(f'{key} | {mode} | {noiseless["true"].min():.6f}..{noiseless["true"].max():.6f} / '
                  f'{"PASS" if no_noise_stats["passes_noiseless_reference"] else "FAIL"} | '
                  f'{measured_stats["episode_exit_fraction"]:.3%} (UCB95={measured_ci:.3%}), '
                  f'true={true_stats["episode_exit_fraction"]:.3%} (UCB95={true_ci:.3%}) / '
                  f'{"PASS" if passed else "FAIL"}')
            records.append({
                'product_key': key, 'product': product, 'controller': mode,
                'noise_seed_start': args.seed + product_index * args.noise_seeds,
                'noise_seeds': args.noise_seeds, 'noise_scale': args.noise_scale,
                'noise_sha256': noise_hash,
                'noise_free_true_K': no_noise_stats,
                'noisy_measured_K': measured_stats,
                'noisy_true_K': true_stats,
                'passes_product_gate': bool(passed),
            })

    source_key = 'shaft'
    if source_key in keys:
        source = PRODUCT_OF[source_key]
        source_regs = CL.regulators(source)
        switch_controllers = {'PID': source_regs['pid'], 'MPC': source_regs['mpc']}
        if rl_regulator is not None:
            switch_controllers['CNN/RL'] = rl_regulator
        targets = [(index, key) for index, key in enumerate(PRODUCT_OF) if key != source_key]
        for target_index, target_key in targets:
            target = PRODUCT_OF[target_key]
            for scenario_index, scenario in enumerate(('S1', 'S3')):
                seed_start = args.seed + 500000 + target_index * 10000 + scenario_index * args.switch_seeds
                noise = np.random.default_rng(seed_start).standard_normal(
                    (args.switch_seeds, T_TOTAL, N_PARAMS)) * args.noise_scale
                noise_hash = _sha256_array(noise)
                for mode, regulator in switch_controllers.items():
                    env, measured_k, true_k = _switch_rollout(source, target, scenario, noise, regulator, mode)
                    metrics = product_switch_statistics(
                        env.Y_TRUE, measured_k, true_k, env.U, int(O.T_RAMP))
                    metrics.update({
                        'source_key': source_key, 'target_key': target_key,
                        'source_product': source, 'target_product': target,
                        'scenario': scenario, 'switch_tick': int(O.T_RAMP),
                        'seed_start': seed_start, 'episodes': args.switch_seeds,
                        'noise_scale': args.noise_scale, 'noise_sha256': noise_hash,
                        'controller': mode,
                    })
                    failed |= not metrics['passes_switch_gate']
                    recovery = metrics['output_recovery']
                    print(f"switch {source_key}->{target_key} {scenario} | {mode} | "
                          f"recovered={recovery['episodes_recovered_and_stayed_in_band']}/"
                          f"{recovery['episodes']} (failure UCB95="
                          f"{recovery['recovery_failure_wilson_95_one_sided']['upper']:.3%}), "
                          f"K-exits UCB95={metrics['measured_K_after_switch']['wilson_95_one_sided']['upper']:.3%} | "
                          f"{'PASS' if metrics['passes_switch_gate'] else 'FAIL'}")
                    transition_records.append(metrics)

    report = {
        'study': 'statistical dynamic-K and continuous product-switch recovery acceptance',
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'torch': torch.__version__, 'cuda_available': bool(torch.cuda.is_available())},
        'checkpoint': {'path': checkpoint_path, 'sha256': _checkpoint_hash(checkpoint_path)},
        'acceptance': {
            'band': [G - DELTA, G + DELTA],
            'max_episode_exit_fraction': MAX_EPISODE_EXIT_RATE,
            'confidence_level': CONFIDENCE_LEVEL,
            'interval': 'one-sided Wilson score upper confidence bound',
            'event': 'at least one raw measured weighted K(t) sample outside the unchanged band per S4 episode',
            'true_process_K': 'reported separately as a diagnostic; its noise-run excursions do not define the raw measurement gate',
            'recovery': f'all {N_PARAMS} true outputs within +/-{DELTA} for {N_CONS} consecutive ticks '
                        'and remain in band through episode end',
            'switch_gate': 'one-sided 95% Wilson UCB <= 5% for output-recovery failures and post-switch measured-K exits',
        },
        's4_results': records,
        'product_switch_results': transition_records,
        'overall_pass': not failed,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(f"JSON report: {os.path.abspath(args.output)}; overall={'PASS' if not failed else 'FAIL'}")
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())