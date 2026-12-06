"""Summarize PID gain-target coverage for H3 using baseline-only validation data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from tools.screen_stage4_baselines import _load_base_pid

SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_a2_validation_pid_screen_frozen_v2.json')
OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_a4_gain_target_coverage.json')
LOW, HIGH = 0.975, 1.025


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_coverage(screen_path=SCREEN, low=LOW, high=HIGH):
    if not (0.0 < low <= high and np.isfinite(low) and np.isfinite(high)):
        raise ValueError('gain multiplier bounds must be finite, positive, and ordered')
    with open(screen_path, encoding='utf-8') as stream:
        screen = json.load(stream)
    if (screen.get('cnn_weights_loaded') is not False
            or screen.get('cnn_outcomes_evaluated') is not False
            or screen.get('splits') != ['validation']):
        raise ValueError('only the frozen validation PID-only screen is allowed')
    base, base_path = _load_base_pid()
    base = {key: np.asarray(base[key], dtype=float) for key in ('kp', 'ki')}
    targets = {key: [] for key in ('kp0', 'kp1', 'ki')}
    profile_rows = []
    for profile in screen['profiles']:
        gains = profile['retuned_pid_gains']
        kp_ratio = np.asarray(gains['kp'], dtype=float) / base['kp']
        ki_ratio = np.asarray(gains['ki'], dtype=float) / base['ki']
        targets['kp0'].extend(kp_ratio.tolist())
        targets['kp1'].extend(kp_ratio.tolist())
        targets['ki'].extend(ki_ratio.tolist())
        profile_rows.append({
            'profile': profile['profile'],
            'kp_outside_count': int(((kp_ratio < low) | (kp_ratio > high)).sum()),
            'ki_outside_count': int(((ki_ratio < low) | (ki_ratio > high)).sum()),
            'channels': int(kp_ratio.size),
        })
    summary = {}
    for name, values in targets.items():
        array = np.asarray(values, dtype=float)
        clipped = np.clip(array, low, high)
        summary[name] = {
            'target_count': int(array.size),
            'min_ratio': float(array.min()),
            'max_ratio': float(array.max()),
            'outside_box_count': int(((array < low) | (array > high)).sum()),
            'outside_box_fraction': float(((array < low) | (array > high)).mean()),
            'mean_abs_log_clipping_error': float(np.abs(np.log(array) - np.log(clipped)).mean()),
            'max_abs_log_clipping_error': float(np.abs(np.log(array) - np.log(clipped)).max()),
        }
    return {
        'study': 'H3 validation-only gain-label coverage; no CNN outcomes or holdouts',
        'bounds': [float(low), float(high)],
        'split': screen['splits'],
        'profile_count': len(screen['profiles']),
        'replicates_per_profile': screen.get('replicates_per_profile_scenario'),
        'screen_sha256': _sha256(screen_path),
        'base_pid_path': os.path.relpath(base_path, ROOT),
        'base_pid_sha256': _sha256(base_path),
        'target_definition': 'log(retuned PID coefficient / fixed shaft PID coefficient); kp target is duplicated for kp0 and kp1 because the retuned PID has one proportional gain.',
        'gain_summary': summary,
        'profiles': profile_rows,
        'control_final_opened': False,
        'cnn_weights_loaded': False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--low', type=float, default=LOW)
    parser.add_argument('--high', type=float, default=HIGH)
    parser.add_argument('--output', default=OUTPUT)
    args = parser.parse_args(argv)
    result = summarize_coverage(SCREEN, args.low, args.high)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for name, values in result['gain_summary'].items():
        print(f"{name}: outside={values['outside_box_count']}/{values['target_count']} "
              f"({values['outside_box_fraction']:.1%}), range="
              f"[{values['min_ratio']:.4g}, {values['max_ratio']:.4g}]")
    print(f"saved={os.path.relpath(args.output, ROOT)}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())