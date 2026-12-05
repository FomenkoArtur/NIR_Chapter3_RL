"""Freeze paired PID-only references for the fresh A2 validation split."""
from __future__ import annotations

from datetime import date
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.scalability_profiles import (
    A2_VALIDATION_PROFILE_SEED,
    stage4_a2_validation_profiles,
)
from tools.screen_stage4_baselines import run_pid_only_screen
from tools.stage4_hybrid_benchmark import profile_fingerprint

A2_SCREEN_SEED = 61_400_000
A2_RETUNE_SEED = 38_400_000
A2_PID_CANDIDATES = 128
A2_REPLICATES = 40
A2_BOOTSTRAP_REPLICATES = 5000
DEFAULT_OUTPUT = os.path.join(ROOT, 'diagnostics', 'stage4_a2_validation_pid_screen_frozen_v2.json')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(output_path=DEFAULT_OUTPUT):
    if os.path.exists(output_path):
        raise FileExistsError(f'refusing to overwrite frozen A2 baseline screen: {output_path}')
    profiles = stage4_a2_validation_profiles()
    report = run_pid_only_screen(
        splits=('validation',), replicates=A2_REPLICATES,
        pid_candidates=A2_PID_CANDIDATES,
        bootstrap_replicates=A2_BOOTSTRAP_REPLICATES,
        seed=A2_SCREEN_SEED, workers=min(4, os.cpu_count() or 1),
        profile_names=[profile['name'] for profile in profiles],
        profile_index_offset=1_000_000,
        retune_seed_base=A2_RETUNE_SEED,
        include_validation_extrapolation=True, extra_profiles=profiles)
    path_fingerprint = {profile['name']: profile_fingerprint(profile) for profile in profiles}
    if set(path_fingerprint) != set(report['selected_profile_names']):
        raise RuntimeError('PID-only screen did not cover the complete frozen A2 validation split')
    report.update({
        'study': 'A2-only fresh validation PID baseline screen; no CNN/checkpoint loaded',
        'a2_protocol_variant': 'A2_PROJECTED_ORACLE_IMITATION_PLUS_PPO',
        'a2_validation_seed': A2_VALIDATION_PROFILE_SEED,
        'a2_validation_profile_count': len(profiles),
        'a2_validation_profile_fingerprints': path_fingerprint,
        'a2_reference_screen_seed': A2_SCREEN_SEED,
        'a2_retune_seed_base': A2_RETUNE_SEED,
        'a2_pid_candidates_per_profile': A2_PID_CANDIDATES,
        'created_local_date': date.today().isoformat(),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': {
            'tools/prepare_stage4_a2_validation.py': _sha256(__file__),
            'tools/scalability_profiles.py': _sha256(os.path.join(ROOT, 'tools', 'scalability_profiles.py')),
            'tools/screen_stage4_baselines.py': _sha256(os.path.join(ROOT, 'tools', 'screen_stage4_baselines.py')),
        },
    })
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(description='PID-only screen for fresh A2 validation profiles')
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = prepare(args.output)
    print(f"profiles={report['a2_validation_profile_count']}; seeds/profile/scenario={A2_REPLICATES}; "
          f"cnn_loaded={report['cnn_weights_loaded']}; output={args.output}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())