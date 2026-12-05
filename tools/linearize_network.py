#!/usr/bin/env python3
"""Export the actor's full-window incremental-control Jacobian for frequency analysis.

The output contains one FIR row per independent channel, with every input-window
tap, the derivative with respect to the previous command, and exact/active
deadzone branches. ``freq_analysis`` combines both command-state derivatives
with the accumulated-action dynamics.
If the checkpoint is unavailable or incompatible, this command fails instead of
writing fabricated unit gains.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                                         # запуск как скрипта из любого каталога
    sys.path.insert(0, ROOT)

import numpy as np
import torch

import config
import rl_core_ode as R

N = config.N_PARAMS
FD_STEP = 1e-3                                                   # шаг центральной конечной разности
DEFAULT_OUT = os.path.join(ROOT, 'tools', 'controller_freq.json')


def _load_actor(path):
    """Загрузить актора: rl_trainer.load, при неудаче - rl_control.load_controller."""
    import rl_trainer
    try:
        feat, ac = rl_trainer.load(path)
        return feat, ac, 'rl_trainer.load'
    except Exception as exc:                                     # нет файла / другая версия весов
        print(f"rl_trainer.load не сработал: {exc}")
        import rl_control
        ctrl = rl_control.load_controller(path)
        return ctrl.feat, ctrl.ac, 'rl_control.load_controller'


def linearize(ac, window, output_scale=None, deadzone=None):
    """Return full-window and previous-command Jacobians for active and point branches."""
    parameter = next(ac.parameters())
    dtype, device = parameter.dtype, parameter.device
    output_scale = float(R.RL['HEAD']['DU_MAX'] if output_scale is None else output_scale)
    deadzone = float(R.RL['HEAD']['DEADZONE_DU'] if deadzone is None else deadzone)
    if not np.isfinite(output_scale) or output_scale <= 0.0:
        raise ValueError('output_scale must be finite and positive')
    if not np.isfinite(deadzone) or deadzone < 0.0:
        raise ValueError('deadzone must be finite and non-negative')
    extra = torch.zeros((1, 0), dtype=dtype, device=device)
    x = torch.zeros((1, N, int(window)), dtype=dtype, device=device, requires_grad=True)
    u_prev = (torch.zeros((1, N), dtype=dtype, device=device, requires_grad=True)
              if ac.use_u_prev else None)
    ac.eval()
    raw = ac.actor(x, extra, u_prev)
    du = output_scale * torch.tanh(raw)
    applied_du = R.soft_deadzone(du, deadzone)
    fir = np.zeros((N, int(window)), dtype=float)
    fir_at_point = np.zeros_like(fir)
    last = np.zeros((N, N), dtype=float)
    u_prev_active = np.zeros((N, N), dtype=float)
    u_prev_at_point = np.zeros_like(u_prev_active)
    for i in range(N):
        active_grad, = torch.autograd.grad(du[0, i], x, retain_graph=True)
        point_grad, = torch.autograd.grad(applied_du[0, i], x, retain_graph=True)
        active_full = active_grad[0].detach().cpu().numpy()
        point_full = point_grad[0].detach().cpu().numpy()
        fir[i] = active_full[i]
        fir_at_point[i] = point_full[i]
        last[i] = active_full[:, -1]
        if u_prev is not None:
            active_u, = torch.autograd.grad(du[0, i], u_prev, retain_graph=True)
            point_u, = torch.autograd.grad(applied_du[0, i], u_prev, retain_graph=True)
            u_prev_active[i] = active_u[0].detach().cpu().numpy()
            u_prev_at_point[i] = point_u[0].detach().cpu().numpy()
    arrays = (fir, fir_at_point, last, u_prev_active, u_prev_at_point)
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError('Линеаризация сети содержит NaN/Inf')
    active = (du.detach().abs() > deadzone)[0].cpu().numpy()
    base_du = applied_du.detach()[0].cpu().numpy()
    return fir, last, base_du, active, fir_at_point, u_prev_active, u_prev_at_point


def _write(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser(description='Линеаризация полного окна RL-регулятора для анализа частот')
    ap.add_argument('--weights', default=None, help='путь к controller_rl.pt (по умолчанию - из rl_trainer)')
    ap.add_argument('--out', default=DEFAULT_OUT, help='куда записать JSON controller_freq.json')
    ap.add_argument('--window', type=int, default=config.WINDOW, help='длина окна входа сети')
    args = ap.parse_args()

    weights = args.weights or os.path.join(ROOT, 'controller_rl.pt')
    created = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')

    feat, ac, loader = _load_actor(weights)
    ac.eval()
    head = getattr(ac, 'head', None)
    print(f"Загрузка: {loader}; найдено head={head!r}, feat={feat!r}")
    fir, last, base_du, active, fir_at_point, u_prev_active, u_prev_at_point = linearize(ac, args.window)
    notes = ("fir_du_dfeature — производная DU_MAX*tanh(actor) по всему окну на активной "
             "ветви deadzone; fir_at_operating_point и du_du_prev_at_operating_point содержат "
             "точные производные в feature=0. du_du_prev_active хранит поканальную зависимость "
             "приращения от предыдущей команды. Частотная модель учитывает обе производные и "
             "накопление команды; насыщение остаётся нелинейным и не описывается одной LTI-ветвью.")
    print('FIR shape:', fir.shape, 'active deadzones:', active.astype(int).tolist())
    print('Last-tick Jacobian diagonal:', np.round(np.diag(last), 6).tolist())
    print('max off-diagonal:', float(np.max(np.abs(last - np.diag(np.diag(last))))))

    payload = {
        'source': os.path.abspath(weights),
        'created': created,
        'head': head,
        'feat': feat,
        'window': int(args.window),
        'method': 'autograd-full-window-and-command-state',
        'fir_du_dfeature': fir.tolist(),
        'fir_at_operating_point': fir_at_point.tolist(),
        'last_tick_jacobian': last.tolist(),
        'du_du_prev_active': u_prev_active.tolist(),
        'du_du_prev_at_operating_point': u_prev_at_point.tolist(),
        'operating_du': base_du.tolist(),
        'deadzone_active': active.astype(bool).tolist(),
        'notes': notes,
    }
    out = _write(args.out, payload)
    print(f"Записано: {out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
