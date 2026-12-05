"""Post-hoc train-only gap audit for the four frozen A1 checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from tools.diagnose_stage4_h2 import (
    ACTIVE_SCENARIOS,
    _evaluate_checkpoint_on_train,
    _load_base_pid,
    _read_json,
    _retuned_gains,
)
from tools.scalability_profiles import stage4_profile_registry
from tools.stage4_hybrid_benchmark import profile_fingerprint

DEFAULT_A1_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a1_train_validation.json')
DEFAULT_PID_SCREEN = os.path.join(ROOT, 'diagnostics', 'stage4_validation_pid_screen_v2.json')
DEFAULT_REPORT = os.path.join(ROOT, 'diagnostics', 'stage4_a1_train_audit.json')
DEFAULT_PLOT = os.path.join(ROOT, 'diagnostics', 'stage4_a1_training_h2_curves.png')
DEFAULT_MARKDOWN = os.path.join(ROOT, 'docs', 'STAGE4_A1_RESULT.md')


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_plot(a1, train, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    training = a1['training_trace']
    axes[0].plot([row['update'] for row in training], [row['return'] for row in training], marker='o')
    axes[0].set_title('A1 PPO training return')
    axes[0].set_xlabel('Update')
    axes[0].set_ylabel('Episode return')

    updates = [row['update'] for row in a1['validation_trace']]
    axes[1].plot(updates, [row['median_gap_closure_S1_S3'] for row in a1['validation_trace']],
                 marker='o', label='validation extrapolation')
    axes[1].plot([row['update'] for row in train],
                 [row['train_metrics']['median_gap_closure_S1_S3'] for row in train],
                 marker='s', label='train audit')
    axes[1].axhline(0.30, color='tab:red', linestyle='--', label='q_min = 0.30')
    axes[1].axhline(0.0, color='black', linewidth=0.8)
    axes[1].set_title('Gap closure, eligible PID-only profiles')
    axes[1].set_xlabel('PPO update')
    axes[1].set_ylabel('Ratio-of-means gap closure')
    axes[1].legend(fontsize=8)

    for row in train:
        residual = row['train_metrics']['residual_distribution_train']
        quantiles = residual.get('applied_abs_quantiles', {})
        axes[2].plot(row['update'], quantiles.get('0.95', np.nan), marker='o', color='tab:purple')
    axes[2].set_title('Train residual magnitude')
    axes[2].set_xlabel('PPO update')
    axes[2].set_ylabel('P95 |r|')
    axes[2].grid(True, alpha=0.3)
    for axis in axes:
        axis.grid(True, alpha=0.3)
    figure.suptitle('A1 diagnostics — train/validation only; not confirmatory')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_markdown(a1, report, path):
    lines = [
        '# A1 imitation-start result (train/validation only)',
        '',
        f"Protocol: `docs/PREREGISTRATION_A1.md`, SHA-256 `{a1['protocol_sha256']}`.",
        f"A1 commit: `{a1['git_commit']}`; seed `{a1['seed']}`; device `{a1['device']}`.",
        'Control/final outcomes were not evaluated; production weights were not changed.',
        '',
        '## Outcome',
        '',
        'A1 did not produce a validation-qualified candidate. All four checkpoints passed the configured local stability gate, '
        'but H2 remained negative on S1 and S3; no checkpoint is selected or promoted.',
        '',
        '| Update | PPO return | Validation median gap | Train median gap | Stability |',
        '|---:|---:|---:|---:|---|',
    ]
    validation = {row['update']: row for row in a1['validation_trace']}
    training = {row['update']: row for row in a1['training_trace']}
    for row in report['checkpoints']:
        update = row['update']
        lines.append(f"| {update} | {training[update]['return']:.3f} | "
                     f"{validation[update]['median_gap_closure_S1_S3']:.4f} | "
                     f"{row['train_metrics']['median_gap_closure_S1_S3']:.4f} | "
                     f"{row['stability_gate_pass']} |")
    lines.extend(['', '![A1 train/validation curves](../diagnostics/stage4_a1_training_h2_curves.png)', '',
                  '## Validation family metrics', '',
                  '| Update | Scenario | Gap closure | Lower one-sided 95% cluster bootstrap | Eligible profiles |',
                  '|---:|---|---:|---:|---:|'])
    for row in report['checkpoints']:
        for scenario in ACTIVE_SCENARIOS:
            family = validation[row['update']]
            closure = family['gap_closure_by_family'][scenario]
            lower = family['lower_95_by_family'][scenario]
            eligible = family['eligible_profile_counts'][scenario]
            lines.append(f"| {row['update']} | {scenario} | {closure:.4f} | "
                         f"{lower if lower is not None else float('nan'):.4f} | {eligible} profiles |")
    lines.extend(['', '## Ограничения', '',
                  '- Train audit — один парный seed на профиль/сценарий; он диагностический и не использовался для выбора checkpoint.',
                  '- Validation H2 использует только заранее зафиксированные validation-extrapolation профили и девять парных seed.',
                  '- H1 на control не проверялся; final/control остаются закрытыми. Успешная локальная stability-проверка не заменяет H2.',
                  '- Отрицательный результат сохраняется; обучение сверх этого единственного A1-запуска не выполнялось.', ''])
    with open(path, 'w', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


def run_train_audit(a1_path=DEFAULT_A1_REPORT, pid_screen_path=DEFAULT_PID_SCREEN,
                    output_path=DEFAULT_REPORT, markdown_path=DEFAULT_MARKDOWN,
                    plot_path=DEFAULT_PLOT):
    if os.path.exists(output_path) or os.path.exists(markdown_path) or os.path.exists(plot_path):
        raise FileExistsError('refusing to overwrite an existing A1 train-audit artifact')
    a1 = _read_json(a1_path)
    if a1.get('control_profiles_evaluated') or a1.get('final_profiles_evaluated'):
        raise ValueError('A1 report unexpectedly includes locked split outcomes')
    registry = stage4_profile_registry()
    train_profiles = list(registry['train'].values())
    if not train_profiles or any(profile['split'] != 'train' for profile in train_profiles):
        raise ValueError('train audit accepts train profiles only')
    screen = _read_json(pid_screen_path)
    fixed_gains, _ = _load_base_pid()
    tuned_gains = _retuned_gains(train_profiles, screen)
    checkpoints = []
    for checkpoint in a1['checkpoints']:
        item = {
            'architecture': 'channel_cnn', 'seed': int(a1['seed']),
            'updates': int(checkpoint['update']),
            'checkpoint_path': checkpoint['checkpoint_path'],
            'checkpoint_sha256': checkpoint['checkpoint_sha256'],
        }
        metrics, rows = _evaluate_checkpoint_on_train(item, train_profiles, fixed_gains, tuned_gains)
        checkpoints.append({
            'update': int(checkpoint['update']), 'checkpoint_path': checkpoint['checkpoint_path'],
            'checkpoint_sha256': checkpoint['checkpoint_sha256'],
            'stability_gate_pass': checkpoint['stability_gate_pass'],
            'train_metrics': metrics, 'train_gap_by_profile': rows,
        })
    report = {
        'study': 'post-hoc train-only A1 gap and residual audit',
        'a1_report_sha256': _sha256(a1_path),
        'validation_pid_screen_sha256': _sha256(pid_screen_path),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'seed_base': 56_000_000, 'profiles': [
            {'name': profile['name'], 'sha256': profile_fingerprint(profile)} for profile in train_profiles],
        'scenarios': ['S1', 'S2', 'S3', 'S4'], 'replicates_per_profile_scenario': 1,
        'control_profiles_evaluated': False, 'final_profiles_evaluated': False,
        'new_training_started': False, 'checkpoints': checkpoints,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    _write_plot(a1, report['checkpoints'], plot_path)
    _write_markdown(a1, report, markdown_path)
    return report


def render_saved_audit(a1_path=DEFAULT_A1_REPORT, report_path=DEFAULT_REPORT,
                       markdown_path=DEFAULT_MARKDOWN, plot_path=DEFAULT_PLOT):
    a1 = _read_json(a1_path)
    report = _read_json(report_path)
    if report.get('control_profiles_evaluated') or report.get('final_profiles_evaluated'):
        raise ValueError('refusing to render an audit that evaluated locked splits')
    _write_plot(a1, report['checkpoints'], plot_path)
    _write_markdown(a1, report, markdown_path)
    return report


def main():
    parser = argparse.ArgumentParser(description='Post-hoc train-only audit; does not train or open control/final')
    parser.add_argument('--a1-report', default=DEFAULT_A1_REPORT)
    parser.add_argument('--pid-screen', default=DEFAULT_PID_SCREEN)
    parser.add_argument('--output', default=DEFAULT_REPORT)
    parser.add_argument('--markdown', default=DEFAULT_MARKDOWN)
    parser.add_argument('--plot', default=DEFAULT_PLOT)
    parser.add_argument('--render-existing', action='store_true',
                        help='render Markdown/PNG from a saved train-only JSON without rerunning simulations')
    args = parser.parse_args()
    if args.render_existing:
        report = render_saved_audit(args.a1_report, args.output, args.markdown, args.plot)
        print(f"rendered existing train-only audit; checkpoints={len(report['checkpoints'])}; control/final=False")
        return 0
    report = run_train_audit(args.a1_report, args.pid_screen, args.output, args.markdown, args.plot)
    print(f"checkpoints={len(report['checkpoints'])}; median train H2="
          f"{[row['train_metrics']['median_gap_closure_S1_S3'] for row in report['checkpoints']]}; "
          'control/final=False')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())