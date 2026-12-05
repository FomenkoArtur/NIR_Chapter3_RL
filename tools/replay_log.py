"""Replay recorded normalized measurements through the research ControllerAPI."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from config import N_PARAMS
from controller_api import ControllerAPI, SPCReference, WindowOODReference
from ode_regulators import PID


def _read_json(path):
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


def _load_pid(path):
    data = _read_json(path)
    return PID(data['kp'], data['ki'], data['kd'], du_limit=1.0)


def _load_residual(path):
    from rl_core_ode import ActorCritic
    from tools.stage4_hybrid_benchmark import CNNResidual

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not {'architecture', 'state_dict'} <= checkpoint.keys():
        raise ValueError('weights file must contain architecture and state_dict')
    actor = ActorCritic(checkpoint['architecture'], hybrid=True).cpu().float().eval()
    actor.load_state_dict(checkpoint['state_dict'], strict=True)
    return CNNResidual(actor)


def _optional_vector(row, prefix):
    columns = [f'{prefix}{index}' for index in range(N_PARAMS)]
    if not any(row.get(column, '') for column in columns):
        return None
    if not all(row.get(column, '') for column in columns):
        raise ValueError(f'CSV must provide all eight {prefix} columns or none')
    values = np.asarray([float(row[column]) for column in columns], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'{prefix} columns must be finite')
    return values


def replay_csv(input_path, output_path, pid, residual=None, ood_reference=None,
               spc_reference=None, spc_fallback=False):
    if os.path.exists(output_path):
        raise FileExistsError(f'refusing to overwrite replay output: {output_path}')
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    api = ControllerAPI(pid, residual=residual, ood_reference=ood_reference,
                        spc_reference=spc_reference,
                        residual_fallback_on_spc=spc_fallback,
                        log_path=output_path)
    count = 0
    with open(input_path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        expected = {'tick', *(f'n{i}' for i in range(N_PARAMS))}
        if not reader.fieldnames or not expected <= set(reader.fieldnames):
            raise ValueError('input CSV requires tick and n0..n7 (normalized measurements) columns')
        for row in reader:
            measured = np.asarray([float(row[f'n{i}']) for i in range(N_PARAMS)], dtype=float)
            reference = _optional_vector(row, 'reference')
            physical = _optional_vector(row, 'y')
            true_k = float(row['true_k']) if row.get('true_k', '') else None
            api.step(measured, tick=int(row['tick']), product=row.get('product') or 'replay',
                     reference=reference, measured_physical=physical, true_k=true_k)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description='Replay logged N[8] measurements through the guarded PID/residual API')
    parser.add_argument('--input', required=True, help='CSV with tick,n0..n7; optional y0..y7, reference0..reference7, true_k')
    parser.add_argument('--output', required=True, help='new CSV path; existing files are not overwritten')
    parser.add_argument('--pid-profile', default=os.path.join(ROOT, 'tuned', 'pid_ode.json'))
    parser.add_argument('--weights', help='optional hybrid candidate checkpoint; omitted means PID-only replay')
    parser.add_argument('--ood-reference', help='frozen train-only OOD JSON reference')
    parser.add_argument('--spc-reference', help='frozen S4-calibrated SPC JSON reference')
    parser.add_argument('--enable-spc-fallback', action='store_true',
                        help='opt in to EWMA fallback; default remains report-only')
    args = parser.parse_args()
    if args.enable_spc_fallback and not args.spc_reference:
        parser.error('--enable-spc-fallback requires --spc-reference')

    residual = _load_residual(args.weights) if args.weights else None
    ood = None
    if args.ood_reference:
        data = _read_json(args.ood_reference)
        ood = WindowOODReference(data['mean'], data['inverse_covariance'],
                                 data['threshold'], data['window_size'])
    spc = None
    if args.spc_reference:
        data = _read_json(args.spc_reference)
        spc = SPCReference(data['mean'], data['sigma'], data['limit'],
                           data['lambda'], data.get('dwell', 9),
                           data.get('sigma_floor', 1e-6))
    count = replay_csv(args.input, args.output, _load_pid(args.pid_profile),
                       residual, ood, spc, args.enable_spc_fallback)
    print(f'replayed {count} rows; saved {args.output}; residual=' + ('enabled' if residual else 'PID-only'))
    print(f'SPC fallback={args.enable_spc_fallback}; OOD fallback={ood is not None}; this is offline replay only')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())