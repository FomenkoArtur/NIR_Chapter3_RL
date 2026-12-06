"""Development-only nonlinear safety check for retuned PID gain targets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

import ode_regulators as R
from config import N_PARAMS, T_TOTAL
from tools import evaluate_h3_dev_corners as corner_screen
from tools.scalability_profiles import stage4_profile_registry
from tools.screen_stage4_baselines import _load_base_pid
from tools.stage4_hybrid_benchmark import DelayedActuator, profile_fingerprint

TARGET_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_dev_gain_targets.json')
CORNER_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_dev_corner_screen.json')
OUTPUT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_real_gain_target_safety.json')
OUTPUT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_REAL_GAIN_TARGET_SAFETY.md')
REPLICATES = 6
SEED_BASE = corner_screen.SEED_BASE
BLEND_LEVELS = (0.25, 0.50, 0.75)
IAE_RATIO_LIMIT = 1.5
FA_DELTA_LIMIT = 0.01


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_target_metadata(report):
    """Reject non-development sources and any CNN/holdout-derived gain targets."""
    design = report.get('design', {})
    if design.get('split') != 'development':
        raise ValueError('gain-target safety audit accepts development profiles only')
    if report.get('cnn_weights_loaded') is not False:
        raise ValueError('CNN weights must not be loaded or used to select targets')
    if report.get('control_final_opened') is not False:
        raise ValueError('control/final results must remain unopened')
    profiles = report.get('profiles')
    if not isinstance(profiles, list) or not profiles:
        raise ValueError('development target report must contain profile rows')
    if any(row.get('split') != 'development' for row in profiles):
        raise ValueError('every target profile must be explicitly development-only')
    return profiles


def _gain_vector(values, name, allow_zero=False):
    result = np.asarray(values, dtype=float)
    if (result.shape != (N_PARAMS,) or not np.isfinite(result).all()
            or np.any(result < 0.0 if allow_zero else result <= 0.0)):
        qualifier = 'non-negative' if allow_zero else 'positive'
        raise ValueError(f'{name} must be a finite {qualifier} vector of length {N_PARAMS}')
    return result


def _blend_gains(fixed, target, fraction):
    if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError('blend fraction must be in [0, 1]')
    return {key: (1.0 - fraction) * fixed[key] + fraction * target[key]
            for key in ('kp', 'ki', 'kd')}


def build_gain_strategies(fixed, target_row):
    """Create exact H3 targets, full retuned PID targets, and convex blends."""
    base = {key: _gain_vector(fixed[key], f'fixed {key}', allow_zero=(key == 'kd'))
            for key in ('kp', 'ki', 'kd')}
    kp_ratio = _gain_vector(target_row['kp_ratio'], 'target kp ratio')
    ki_ratio = _gain_vector(target_row['ki_ratio'], 'target ki ratio')
    matched = {
        'kp': base['kp'] * kp_ratio,
        'ki': base['ki'] * ki_ratio,
        'kd': _gain_vector(target_row['retuned_kd'], 'target kd', allow_zero=True),
    }
    h3_target = {'kp': matched['kp'], 'ki': matched['ki'], 'kd': base['kd']}
    strategies = {
        'fixed_pid': {'mode': 'fixed', 'gains': base},
        'matched_retuned_pid': {'mode': 'fixed', 'gains': matched},
        'h3_target_direct': {'mode': 'fixed', 'gains': h3_target},
        'h3_target_rate_limited': {
            'mode': 'rate_limited', 'gains': base,
            'target_kp_ratio': kp_ratio, 'target_ki_ratio': ki_ratio,
        },
    }
    for fraction in BLEND_LEVELS:
        strategies[f'h3_blend_{fraction:.2f}'] = {
            'mode': 'fixed', 'gains': _blend_gains(base, h3_target, fraction),
        }
        strategies[f'full_pid_blend_{fraction:.2f}'] = {
            'mode': 'fixed', 'gains': _blend_gains(base, matched, fraction),
        }
    return strategies


def summarize_gate_cells(cells):
    """Apply the existing point gates across profile/scenario cells without pooling away failures."""
    if not cells:
        raise ValueError('at least one profile/scenario cell is required')
    valid_iae = [row for row in cells if row['iae_ratio_vs_fixed'] is not None]
    worst_iae = max(valid_iae, key=lambda row: row['iae_ratio_vs_fixed']) if valid_iae else None
    zero_baseline_failures = [row for row in cells if row.get('iae_zero_baseline_degradation', False)]
    if zero_baseline_failures:
        worst_iae = zero_baseline_failures[0]
    worst_fa = max(cells, key=lambda row: row['fa_delta_vs_fixed'])
    divergence_cells = [row for row in cells if row['diverged_fraction'] > 0.0]
    iae_failures = ([row for row in valid_iae if row['iae_ratio_vs_fixed'] > IAE_RATIO_LIMIT]
                    + zero_baseline_failures)
    fa_failures = [row for row in cells if row['fa_delta_vs_fixed'] > FA_DELTA_LIMIT]
    iae_pass = len(iae_failures) == 0
    fa_pass = len(fa_failures) == 0
    divergence_pass = len(divergence_cells) == 0
    return {
        'profile_scenario_cell_count': len(cells),
        'iae_gate': {'limit': IAE_RATIO_LIMIT, 'pass': iae_pass,
                     'failed_cells': len(iae_failures),
                     'zero_baseline_degradation_cells': len(zero_baseline_failures),
                     'worst_case': worst_iae},
        'fa_gate': {'limit': FA_DELTA_LIMIT, 'pass': fa_pass,
                    'failed_cells': len(fa_failures),
                    'worst_case': worst_fa},
        'divergence_gate': {'pass': divergence_pass,
                            'divergent_cells': len(divergence_cells),
                            'divergent_fraction_max': max(row['diverged_fraction'] for row in cells)},
        'combined_point_gate': bool(iae_pass and fa_pass and divergence_pass),
    }


class _BatchGainPolicy:
    """Run all gain targets in one shared-seed batch for efficient paired simulation."""

    need_pid = False

    def __init__(self, strategies, repeats):
        self.strategies = strategies
        self.strategy_names = list(strategies)
        self.repeats = int(repeats)

    def reset(self, batch_size):
        expected = len(self.strategies) * self.repeats
        if batch_size != expected:
            raise ValueError(f'expected batch size {expected}, got {batch_size}')
        self.row_strategy = np.repeat(np.arange(len(self.strategies)), self.repeats)
        self.kp = np.stack([self.strategies[self.strategy_names[int(index)]]['gains']['kp']
                            for index in self.row_strategy]).copy()
        self.ki = np.stack([self.strategies[self.strategy_names[int(index)]]['gains']['ki']
                            for index in self.row_strategy]).copy()
        self.kd = np.stack([self.strategies[self.strategy_names[int(index)]]['gains']['kd']
                            for index in self.row_strategy]).copy()
        self.base_kp = self.kp.copy()
        self.base_ki = self.ki.copy()
        self.rate_limited_rows = np.asarray([
            self.strategies[self.strategy_names[int(index)]]['mode'] == 'rate_limited'
            for index in self.row_strategy
        ], dtype=bool)
        self.log_kp = np.zeros_like(self.kp)
        self.log_ki = np.zeros_like(self.ki)
        kp_targets, ki_targets = [], []
        for index in self.row_strategy:
            spec = self.strategies[self.strategy_names[int(index)]]
            kp_targets.append(np.asarray(spec.get('target_kp_ratio', np.ones(N_PARAMS)), dtype=float))
            ki_targets.append(np.asarray(spec.get('target_ki_ratio', np.ones(N_PARAMS)), dtype=float))
        self.target_log_kp = np.log(np.stack(kp_targets))
        self.target_log_ki = np.log(np.stack(ki_targets))
        self.pid = R.PID(self.kp, self.ki, self.kd)
        self.pid.reset(batch_size)

    def act(self, observations, t=0):
        if self.rate_limited_rows.any():
            mask = self.rate_limited_rows
            self.log_kp[mask] = _advance_log_gain(
                self.log_kp[mask], self.target_log_kp[mask])
            self.log_ki[mask] = _advance_log_gain(
                self.log_ki[mask], self.target_log_ki[mask])
            self.pid.kp = self.kp.copy()
            self.pid.ki = self.ki.copy()
            self.pid.kp[mask] = self.base_kp[mask] * np.exp(self.log_kp[mask])
            self.pid.ki[mask] = self.base_ki[mask] * np.exp(self.log_ki[mask])
        return self.pid.act(observations, t)


def _advance_log_gain(current, target):
    smoothed = current + corner_screen.GAIN_EMA_BETA * (target - current)
    change = np.clip(smoothed - current, -corner_screen.MAX_LOG_GAIN_STEP,
                     corner_screen.MAX_LOG_GAIN_STEP)
    return current + change


def _target_final_multiplier_summary(strategies):
    result = {}
    for name, spec in strategies.items():
        if spec['mode'] != 'rate_limited':
            continue
        kp_log = np.zeros(N_PARAMS)
        ki_log = np.zeros(N_PARAMS)
        for _ in range(T_TOTAL):
            kp_log = _advance_log_gain(kp_log, np.log(spec['target_kp_ratio']))
            ki_log = _advance_log_gain(ki_log, np.log(spec['target_ki_ratio']))
        result[name] = {
            'kp_multiplier_min': float(np.exp(kp_log).min()),
            'kp_multiplier_median': float(np.median(np.exp(kp_log))),
            'kp_multiplier_max': float(np.exp(kp_log).max()),
            'ki_multiplier_min': float(np.exp(ki_log).min()),
            'ki_multiplier_median': float(np.median(np.exp(ki_log))),
            'ki_multiplier_max': float(np.exp(ki_log).max()),
            'updates': T_TOTAL,
        }
    return result


def _gain_ratio_ranges(target_rows):
    result = {}
    for key in ('kp_ratio', 'ki_ratio'):
        values = np.concatenate([np.asarray(row[key], dtype=float) for row in target_rows])
        result[key] = {'min': float(values.min()), 'median': float(np.median(values)),
                       'max': float(values.max())}
    return result


def _cell_metrics(metrics, strategy_index, repeats, fixed_iae, fixed_fa,
                  profile_name, scenario):
    start = strategy_index * repeats
    stop = start + repeats
    values = {key: np.asarray(value, dtype=float)[start:stop]
              for key, value in metrics.items()}
    iae = float(np.mean(values['IAE']))
    fa = float(np.mean(values['FA']))
    if fixed_iae <= 1e-12:
        ratio = 1.0 if iae <= 1e-12 else None
        zero_denominator_degradation = bool(iae > 1e-12)
    else:
        ratio = iae / fixed_iae
        zero_denominator_degradation = False
    return {
        'profile': profile_name, 'scenario': scenario,
        'iae': iae, 'fixed_iae': fixed_iae, 'iae_ratio_vs_fixed': ratio,
        'iae_zero_baseline_degradation': zero_denominator_degradation,
        'fa': fa, 'fixed_fa': fixed_fa, 'fa_delta_vs_fixed': fa - fixed_fa,
        'diverged_fraction': float(np.mean(values['diverged'])),
        'max_u': float(np.max(values['max_u'])),
        'max_du': float(np.max(values['max_du'])),
        'true_k_iae': float(np.mean(values['K_IAE_true'])),
        'per_seed': [{'seed_index': index,
                      'iae': float(values['IAE'][index]),
                      'fa': float(values['FA'][index]),
                      'diverged': bool(values['diverged'][index] > 0.0)}
                     for index in range(repeats)],
    }


def _load_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def run_diagnostic(target_path=TARGET_JSON, corner_path=CORNER_JSON,
                   replicates=REPLICATES, profile_limit=None):
    if int(replicates) < 1:
        raise ValueError('replicates must be positive')
    target_report = _load_json(target_path)
    target_rows = validate_target_metadata(target_report)
    corner_report = _load_json(corner_path)
    if (corner_report.get('design', {}).get('split') != 'development'
            or corner_report.get('training_started') is not False
            or corner_report.get('control_final_opened') is not False
            or corner_report.get('cnn_weights_loaded') is not False):
        raise ValueError('prior corner report must be development-only and holdout/CNN-free')
    started = time.perf_counter()
    profiles = sorted(stage4_profile_registry()['development'].values(), key=lambda item: item['name'])
    if any(item.get('split') != 'development' for item in profiles):
        raise ValueError('profile registry returned a non-development profile')
    if profile_limit is not None:
        if int(profile_limit) < 1:
            raise ValueError('profile_limit must be positive')
        profiles = profiles[:int(profile_limit)]
    targets_by_name = {row['name']: row for row in target_rows}
    if {item['name'] for item in profiles} - set(targets_by_name):
        raise ValueError('missing development gain target for a selected profile')
    for profile in profiles:
        target = targets_by_name[profile['name']]
        if target.get('fingerprint') != profile_fingerprint(profile):
            raise ValueError(f"development profile fingerprint mismatch: {profile['name']}")

    fixed, fixed_path = _load_base_pid()
    fixed = {key: np.asarray(fixed[key], dtype=float) for key in ('kp', 'ki', 'kd')}
    records = []
    strategy_names = None
    for profile_index, profile in enumerate(profiles):
        target_row = targets_by_name[profile['name']]
        strategies = build_gain_strategies(fixed, target_row)
        if strategy_names is None:
            strategy_names = list(strategies)
        elif strategy_names != list(strategies):
            raise RuntimeError('gain strategy order changed across profiles')
        delay = int(profile.get('actuator_delay_ticks', 0))
        lag = float(profile.get('actuator_lag_ticks', 0.0))
        for scenario_index, scenario in enumerate(corner_screen.SCENARIOS):
            seeds = [SEED_BASE + profile_index * 10_000 + scenario_index * 100 + idx
                     for idx in range(int(replicates))]
            episode = corner_screen._make_episode(
                profile, scenario, seeds * len(strategies), profile_index, scenario_index)
            policy = _BatchGainPolicy(strategies, int(replicates))
            wrapped = DelayedActuator(policy, delay, lag_ticks=lag)
            metrics, _ = corner_screen._simulate(profile, episode, wrapped)
            fixed_start, fixed_stop = 0, int(replicates)
            fixed_iae = float(np.mean(metrics['IAE'][fixed_start:fixed_stop]))
            fixed_fa = float(np.mean(metrics['FA'][fixed_start:fixed_stop]))
            for strategy_index, name in enumerate(strategy_names):
                cell = _cell_metrics(metrics, strategy_index, int(replicates), fixed_iae,
                                     fixed_fa, profile['name'], scenario)
                cell['controller'] = name
                cell['seeds'] = seeds
                records.append(cell)
        print(f'development targets: {profile_index + 1}/{len(profiles)} '
              f'({profile["name"]})', flush=True)

    summaries = {}
    for name in strategy_names or ():
        cells = [row for row in records if row['controller'] == name]
        summaries[name] = summarize_gate_cells(cells)
        summaries[name]['mean_iae'] = float(np.mean([row['iae'] for row in cells]))
        summaries[name]['mean_fa'] = float(np.mean([row['fa'] for row in cells]))
        summaries[name]['mean_true_k_iae'] = float(np.mean([row['true_k_iae'] for row in cells]))
        summaries[name]['max_u'] = float(max(row['max_u'] for row in cells))
        summaries[name]['max_du'] = float(max(row['max_du'] for row in cells))
    prior_corners = []
    for item in corner_report.get('corner_results', []):
        safety = item['nonlinear_safety']
        prior_corners.append({
            'corner': item['corner'],
            'any_divergence': bool(safety['any_divergence']),
            'worst_iae_ratio_vs_fixed': float(safety['max_profile_scenario_iae_ratio_vs_fixed']),
            'worst_fa_delta_vs_fixed': float(safety['max_profile_scenario_fa_delta_vs_fixed']),
            'iae_gate_pass': bool(safety['iae_le_1_5x_fixed']),
            'fa_gate_pass': bool(safety['fa_delta_le_0_01']),
            'combined_gate_pass': bool(safety['combined_point_gate']),
        })
    prior_summary = {
        'corner_count': len(prior_corners),
        'divergence_failures': sum(row['any_divergence'] for row in prior_corners),
        'iae_failures': sum(not row['iae_gate_pass'] for row in prior_corners),
        'fa_failures': sum(not row['fa_gate_pass'] for row in prior_corners),
        'combined_passes': sum(row['combined_gate_pass'] for row in prior_corners),
        'max_iae_ratio': max((row['worst_iae_ratio_vs_fixed'] for row in prior_corners), default=None),
        'min_iae_ratio': min((row['worst_iae_ratio_vs_fixed'] for row in prior_corners), default=None),
        'max_fa_delta': max((row['worst_fa_delta_vs_fixed'] for row in prior_corners), default=None),
        'min_fa_delta': min((row['worst_fa_delta_vs_fixed'] for row in prior_corners), default=None),
    }
    rate_limited_reachability = {}
    for profile in profiles:
        profile_strategies = build_gain_strategies(fixed, targets_by_name[profile['name']])
        rate_limited_reachability[profile['name']] = _target_final_multiplier_summary(
            profile_strategies)['h3_target_rate_limited']
    return {
        'study': 'H3 actual retuned-PID gain targets and convex blends; development-only nonlinear safety diagnostic',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_started': False, 'cnn_weights_loaded': False,
        'control_final_opened': False, 'production_weights_modified': False,
        'design': {
            'split': 'development', 'profile_count': len(profiles),
            'replicates_per_profile_scenario': int(replicates),
            'scenarios': list(corner_screen.SCENARIOS),
            'profile_scenario_cell_count': len(profiles) * len(corner_screen.SCENARIOS),
            'seed_rule': 'same profile/scenario/replicate seeds as the preceding corner screen',
            'convex_blends': list(BLEND_LEVELS),
            'safety_gates': {'no_divergence': True, 'iae_ratio_vs_fixed_max': IAE_RATIO_LIMIT,
                             'fa_delta_vs_fixed_max': FA_DELTA_LIMIT,
                             'gate_scope': 'each development profile × S1-S4 cell; point diagnostic, not inferential acceptance'},
            'rate_limited_h3_rule': {'ema_beta': corner_screen.GAIN_EMA_BETA,
                                     'max_abs_delta_log_gain_per_tick': corner_screen.MAX_LOG_GAIN_STEP,
                                     'updates_per_episode': T_TOTAL},
            'target_gain_ratio_ranges_over_development_profiles': _gain_ratio_ranges(
                [targets_by_name[profile['name']] for profile in profiles]),
        },
        'source': {
            'git_commit_at_run': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'target_json': os.path.relpath(target_path, ROOT),
            'target_json_sha256': sha256(target_path),
            'previous_corner_json': os.path.relpath(corner_path, ROOT),
            'previous_corner_json_sha256': sha256(corner_path),
            'fixed_pid_json': os.path.relpath(fixed_path, ROOT),
            'fixed_pid_json_sha256': sha256(fixed_path),
            'script_sha256': sha256(__file__),
            'supporting_code_sha256': {
                path: sha256(os.path.join(ROOT, path))
                for path in ('tools/evaluate_h3_dev_corners.py',
                             'tools/scalability_profiles.py',
                             'tools/stage4_hybrid_benchmark.py',
                             'tools/screen_stage4_baselines.py')
            },
        },
        'previous_50_corner_gate_breakdown': prior_summary,
        'previous_50_corner_rows': prior_corners,
        'rate_limited_reachable_gain_multipliers_by_profile': rate_limited_reachability,
        'strategy_summaries': summaries,
        'profile_scenario_results': records,
        'interpretation': (
            'This checks exact profile-retuned gains and fixed-to-target convex mixtures on previously inspected '
            'synthetic development profiles. Passing target vectors would show that the axis-corner screen is '
            'conservative for those specific gain targets, not that a measurement-only CNN can identify them or '
            'that the switched nonlinear system is globally stable. The rate-limited H3 schedule is reported '
            'separately because it may not reach its target within one episode.'
        ),
        'elapsed_seconds': time.perf_counter() - started,
    }


def _fmt(value):
    return '—' if value is None else f'{value:.4g}'


def render_markdown(report):
    prior = report['previous_50_corner_gate_breakdown']
    lines = [
        '# H3 real gain-target safety diagnostic', '',
        'Development-only diagnostic; no CNN training/checkpoint loading, no control/final access, and no production-weight changes.',
        f"Profiles `{report['design']['profile_count']}`, profile/scenario cells `"
        f"{report['design']['profile_scenario_cell_count']}`, paired seeds/cell `"
        f"{report['design']['replicates_per_profile_scenario']}`; scenarios `S1–S4`.",
        f"H3 amendment point gates: IAE/fixed ≤ `{IAE_RATIO_LIMIT}`, ΔFA ≤ `{FA_DELTA_LIMIT}`, and no divergence.", '',
        '## Why the preceding corner result needs qualification', '',
        '| Prior axis-corner result | Count/value |', '|---|---:|',
        f"| Corners evaluated | {prior['corner_count']} |",
        f"| IAE gate failures | {prior['iae_failures']} |",
        f"| FA gate failures | {prior['fa_failures']} |",
        f"| Divergence failures | {prior['divergence_failures']} |",
        f"| Combined gate passes | {prior['combined_passes']} |",
        f"| Range of worst IAE/fixed values | {_fmt(prior['min_iae_ratio'])}–{_fmt(prior['max_iae_ratio'])} |",
        f"| Range of worst ΔFA values | {_fmt(prior['min_fa_delta'])}–{_fmt(prior['max_fa_delta'])} |", '',
        '| Previous corner | Worst IAE/fixed | Worst ΔFA | IAE | FA | Divergence | Combined |',
        '|---|---:|---:|:---:|:---:|:---:|:---:|',
    ]
    for row in report['previous_50_corner_rows']:
        lines.append(f"| `{row['corner']}` | {row['worst_iae_ratio_vs_fixed']:.4g} | "
                     f"{row['worst_fa_delta_vs_fixed']:+.4g} | {row['iae_gate_pass']} | "
                     f"{row['fa_gate_pass']} | {row['any_divergence']} | {row['combined_gate_pass']} |")
    lines += ['', '## Actual target vectors and convex blends', '',
              '| Controller | IAE/fixed worst | IAE failed cells | ΔFA worst | FA failed cells | Divergent cells | Combined gate | Mean IAE | Mean FA |',
              '|---|---:|---:|---:|---:|---:|:---:|---:|---:|']
    for name, summary in report['strategy_summaries'].items():
        lines.append(f"| `{name}` | {_fmt(summary['iae_gate']['worst_case']['iae_ratio_vs_fixed'] if summary['iae_gate']['worst_case'] else None)} | "
                     f"{summary['iae_gate']['failed_cells']} | "
                     f"{summary['fa_gate']['worst_case']['fa_delta_vs_fixed']:+.4g} | "
                     f"{summary['fa_gate']['failed_cells']} | "
                     f"{summary['divergence_gate']['divergent_cells']} | "
                     f"{summary['combined_point_gate']} | {summary['mean_iae']:.4g} | {summary['mean_fa']:.4g} |")
    ratio_ranges = report['design']['target_gain_ratio_ranges_over_development_profiles']
    lines += ['', 'Development target-ratio ranges across profiles/channels: '
              f"`kp` {ratio_ranges['kp_ratio']['min']:.4g} / {ratio_ranges['kp_ratio']['median']:.4g} / "
              f"{ratio_ranges['kp_ratio']['max']:.4g}; `ki` {ratio_ranges['ki_ratio']['min']:.4g} / "
              f"{ratio_ranges['ki_ratio']['median']:.4g} / {ratio_ranges['ki_ratio']['max']:.4g} "
              '(min / median / max).', '',
              '## Rate-limited target reachability by profile', '',
              '| Profile | P multiplier min / median / max | I multiplier min / median / max |',
              '|---|---:|---:|']
    for name, values in report['rate_limited_reachable_gain_multipliers_by_profile'].items():
        lines.append(f"| `{name}` | {values['kp_multiplier_min']:.4g} / "
                     f"{values['kp_multiplier_median']:.4g} / {values['kp_multiplier_max']:.4g} | "
                     f"{values['ki_multiplier_min']:.4g} / {values['ki_multiplier_median']:.4g} / "
                     f"{values['ki_multiplier_max']:.4g} |")
    lines += ['', '## Cell-level detail', '',
              'The JSON artifact contains every profile × scenario × controller cell and per-seed IAE/FA/divergence. '
              'A gate is checked cell-by-cell; a good pooled mean cannot hide a failing profile.', '',
              '## Interpretation and limits', '',
              f"{report['interpretation']}",
              '- Profiles are previously inspected synthetic development profiles; they are not independent confirmatory evidence or calibrated production recipes.',
              '- Exact retuned PID targets use the profile-specific kp, ki, and kd. H3-compatible targets and blends change kp/ki while keeping shaft kd fixed, matching the authored H3 structure.',
              '- Direct-target and convex-blend rows assume the target vector is known at episode start; the rate-limited row separately tests the proposed EMA/log-slew schedule.',
              '- These results do not authorize H3 training or opening control/final. The A4 amendment remains an author DRAFT pending supervisor review.', '',
              f"Source revision: `{report['source']['git_commit_at_run']}`; target SHA-256: "
              f"`{report['source']['target_json_sha256']}`.", '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target-data', default=TARGET_JSON)
    parser.add_argument('--corner-report', default=CORNER_JSON)
    parser.add_argument('--replicates', type=int, default=REPLICATES)
    parser.add_argument('--profile-limit', type=int, help='development-only smoke test limit')
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--markdown', default=OUTPUT_MD)
    args = parser.parse_args(argv)
    report = run_diagnostic(args.target_data, args.corner_report, args.replicates,
                            args.profile_limit)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(render_markdown(report))
    print(f"saved={os.path.relpath(args.output, ROOT)}; elapsed={report['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
