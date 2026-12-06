"""Derive H3 gain-label ranges from development-only PID retunes; no CNN outcomes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from config import N_PARAMS
from ode_regulators import tune_pid_for_params
from tools.scalability_profiles import stage4_profile_registry
from tools.screen_stage4_baselines import _load_base_pid
from tools.stage4_hybrid_benchmark import profile_fingerprint

OUTPUT_JSON = os.path.join(ROOT, 'diagnostics', 'stage4_a4_dev_gain_targets.json')
OUTPUT_MD = os.path.join(ROOT, 'docs', 'STAGE4_A4_DEV_GAIN_TARGETS.md')
RETUNE_CANDIDATES = 128
RETUNE_SEED_BASE = 38_500_000
MARGIN_FACTOR = 1.10


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values):
    array = np.asarray(values, dtype=float)
    return {'min': float(array.min()), 'p05': float(np.quantile(array, 0.05)),
            'median': float(np.median(array)), 'p95': float(np.quantile(array, 0.95)),
            'max': float(array.max())}


def collect_development_targets(retune_candidates=RETUNE_CANDIDATES,
                                 seed_base=RETUNE_SEED_BASE,
                                 margin_factor=MARGIN_FACTOR):
    if int(retune_candidates) < 1:
        raise ValueError('retune_candidates must be positive')
    if not np.isfinite(margin_factor) or margin_factor <= 1.0:
        raise ValueError('margin_factor must be greater than one')
    registry = stage4_profile_registry()
    profiles = sorted(registry['development'].values(), key=lambda item: item['name'])
    if not profiles or any(profile.get('split') != 'development' for profile in profiles):
        raise ValueError('only explicitly marked development profiles are allowed')
    base, base_path = _load_base_pid()
    base = {key: np.asarray(base[key], dtype=float) for key in ('kp', 'ki')}
    kd_values = []
    ratios = {'kp': [], 'ki': []}
    rows = []
    for index, profile in enumerate(profiles):
        retuned = tune_pid_for_params(
            profile['P'], n_cand=int(retune_candidates), seed=int(seed_base + index),
            actuator_delay=int(profile.get('actuator_delay_ticks', 0)),
            actuator_lag_ticks=float(profile.get('actuator_lag_ticks', 0.0)))
        profile_ratios = {}
        for key in ('kp', 'ki'):
            target = np.asarray(getattr(retuned, key), dtype=float)
            ratio = target / base[key]
            if ratio.shape != (N_PARAMS,) or not np.isfinite(ratio).all() or np.any(ratio <= 0.0):
                raise ValueError(f'invalid positive gain ratios in development profile {profile["name"]}')
            ratios[key].append(ratio)
            profile_ratios[key] = ratio.tolist()
        kd_gains = np.asarray(retuned.kd, dtype=float)
        if kd_gains.shape != (N_PARAMS,) or not np.isfinite(kd_gains).all() or np.any(kd_gains < 0.0):
            raise ValueError(f'invalid derivative gains in development profile {profile["name"]}')
        kd_values.append(kd_gains)
        rows.append({
            'name': profile['name'], 'split': profile['split'],
            'fingerprint': profile_fingerprint(profile),
            'actuator_delay_ticks': int(profile.get('actuator_delay_ticks', 0)),
            'actuator_lag_ticks': float(profile.get('actuator_lag_ticks', 0.0)),
            'retune_seed': int(seed_base + index),
            'retune_candidates': int(retune_candidates),
            'kp_ratio': profile_ratios['kp'], 'ki_ratio': profile_ratios['ki'],
            'retuned_kd': kd_gains.tolist(),
        })

    array = {key: np.stack(value) for key, value in ratios.items()}
    lower, upper = {}, {}
    channel_summary = {}
    for key, values in array.items():
        lower[key] = (values.min(axis=0) / margin_factor).tolist()
        upper[key] = (values.max(axis=0) * margin_factor).tolist()
        channel_summary[key] = [
            {'channel': f'x{channel + 1}', **_summary(values[:, channel]),
             'lower_with_margin': lower[key][channel],
             'upper_with_margin': upper[key][channel]}
            for channel in range(N_PARAMS)
        ]
    kd_array = np.stack(kd_values)
    all_values = np.concatenate([array[key].reshape(-1) for key in ('kp', 'ki')])
    return {
        'study': 'H3 PID gain target coverage; development profiles only; no CNN outcomes or holdout data',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_started': False, 'cnn_weights_loaded': False,
        'control_final_opened': False,
        'design': {'split': 'development', 'profile_count': len(profiles),
                   'retune_candidates_per_profile': int(retune_candidates),
                   'retune_seed_base': int(seed_base),
                   'margin_factor': float(margin_factor),
                   'margin_rule': 'per-channel lower bound = observed development minimum / 1.10; upper bound = observed development maximum * 1.10; frozen before any H3 outcome',
                   'target': 'matched PID kp and ki divided by fixed shaft PID gains; kp ratio labels both kp0 and kp1',
                   'excluded_splits': ['validation', 'control', 'final']},
        'source': {
            'git_commit_at_run': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'base_pid_path': os.path.relpath(base_path, ROOT),
            'base_pid_sha256': _sha256(base_path),
            'code_sha256': {
                'tools/audit_h3_dev_gain_targets.py': _sha256(__file__),
                'tools/scalability_profiles.py': _sha256(os.path.join(ROOT, 'tools', 'scalability_profiles.py')),
                'ode_regulators.py': _sha256(os.path.join(ROOT, 'ode_regulators.py')),
            },
        },
        'overall_target_ratio_summary': _summary(all_values),
        'retuned_kd_by_channel': [_summary(kd_array[:, channel])
                                  for channel in range(N_PARAMS)],
        'per_channel_target_ratios_and_bounds': channel_summary,
        'proposed_per_channel_bounds': {'kp_low': lower['kp'], 'kp_high': upper['kp'],
                                        'ki_low': lower['ki'], 'ki_high': upper['ki']},
        'profiles': rows,
        'interpretation': 'These ranges describe retuned-PID labels on previously inspected synthetic development profiles. They are proposals for an author-drafted H3 envelope, not a stability result or equipment specification; each endpoint/range requires the separate frozen-time diagnostic and nonlinear safety checks before any training.',
    }


def render_markdown(report):
    lines = [
        '# H3 development-only gain targets', '',
        'Status: author-generated development diagnostic; no CNN was loaded; validation/control/final outcomes were not read.',
        f"Development profiles: `{report['design']['profile_count']}`; PID candidates/profile: `"
        f"{report['design']['retune_candidates_per_profile']}`; log-space margin factor: `"
        f"{report['design']['margin_factor']}`.",
        '', report['design']['margin_rule'], '',
        '| PID gain | Channel | min | p05 | median | p95 | max | proposed low | proposed high |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for key in ('kp', 'ki'):
        for item in report['per_channel_target_ratios_and_bounds'][key]:
            lines.append(f"| `{key}` | {item['channel']} | {item['min']:.5g} | {item['p05']:.5g} | "
                         f"{item['median']:.5g} | {item['p95']:.5g} | {item['max']:.5g} | "
                         f"{item['lower_with_margin']:.5g} | {item['upper_with_margin']:.5g} |")
    lines += ['', '## Matched PID derivative gain reference (absolute `kd`)', '',
              '| Channel | min | p05 | median | p95 | max |', '|---|---:|---:|---:|---:|---:|']
    for channel, item in enumerate(report['retuned_kd_by_channel'], start=1):
        lines.append(f"| x{channel} | {item['min']:.5g} | {item['p05']:.5g} | "
                     f"{item['median']:.5g} | {item['p95']:.5g} | {item['max']:.5g} |")
    lines += ['', '## Profiles used', '',
              '| Profile | Delay | Lag | Retune seed |', '|---|---:|---:|---:|']
    for profile in report['profiles']:
        lines.append(f"| `{profile['name']}` | {profile['actuator_delay_ticks']} | "
                     f"{profile['actuator_lag_ticks']:.3g} | {profile['retune_seed']} |")
    lines += ['', report['interpretation'],
              f"Code revision: `{report['source']['git_commit_at_run']}`; full profile fingerprints and target arrays are in the JSON artifact.", '']
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retune-candidates', type=int, default=RETUNE_CANDIDATES)
    parser.add_argument('--seed-base', type=int, default=RETUNE_SEED_BASE)
    parser.add_argument('--margin-factor', type=float, default=MARGIN_FACTOR)
    parser.add_argument('--output', default=OUTPUT_JSON)
    parser.add_argument('--markdown', default=OUTPUT_MD)
    args = parser.parse_args(argv)
    report = collect_development_targets(args.retune_candidates, args.seed_base,
                                         args.margin_factor)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with open(args.markdown, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write(render_markdown(report))
    print(f"saved={os.path.relpath(args.output, ROOT)}; development_profiles={report['design']['profile_count']}",
          flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())