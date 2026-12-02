"""Check whether a scalar actor-output calibration can rescue a checkpoint.

This is a read-only diagnostic: it scales the actor only in memory and never
writes weights. Every candidate is evaluated using the production acceptance
metrics and the full-window frozen-time stability analysis.
"""

from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import closed_loop as CL
import ode_scenarios as Sc
import plant_equations as O
import rl_trainer
import tools.validate_graphs as V
from config_rl import RL
from config import N_PARAMS, T_TOTAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="controller_rl.pt")
    parser.add_argument("--scales", default="0.25,0.5,0.75,1,1.25,1.5,2")
    parser.add_argument("--deadzones", default="0.001,0.003,0.005,0.01,0.015")
    parser.add_argument("--channel", type=int, choices=range(N_PARAMS), default=None,
                        help="sweep only this output channel; all other outputs keep scale 1")
    parser.add_argument("--channel-scales", default=None,
                        help="optional comma-separated per-output factors, one for each of 8 channels")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    feat, actor_critic = rl_trainer.load(args.weights)
    actor = actor_critic.actor
    original_forward = actor.forward
    rng_noise = np.random.RandomState(args.seed).standard_normal(
        (1, T_TOTAL, N_PARAMS)
    )

    original_deadzone = RL["HEAD"]["DEADZONE_DU"]
    channel_scales = None
    if args.channel_scales:
        if args.channel is not None:
            parser.error("--channel and --channel-scales cannot be used together")
        channel_scales = np.asarray([float(value) for value in args.channel_scales.split(",")])
        if channel_scales.shape != (N_PARAMS,):
            parser.error(f"--channel-scales must contain exactly {N_PARAMS} values")
    try:
        for deadzone in (float(value) for value in args.deadzones.split(",")):
            RL["HEAD"]["DEADZONE_DU"] = deadzone
            scales = [float(value) for value in args.scales.split(",")]
            if channel_scales is not None:
                candidates = [('per-channel', channel_scales)]
            elif args.channel is not None:
                candidates = []
                for value in scales:
                    factors = np.ones(N_PARAMS)
                    factors[args.channel] = value
                    candidates.append((f"channel {args.channel + 1} x{value:g}", factors))
            else:
                candidates = [(str(value), value) for value in scales]
            for label, scale in candidates:
                if isinstance(scale, np.ndarray):
                    scale_tensor = torch.as_tensor(scale, dtype=next(actor.parameters()).dtype)
                    actor.forward = lambda x, extra, u_prev=None, s=scale_tensor: \
                        original_forward(x, extra, u_prev) * s.to(x.device)
                else:
                    actor.forward = lambda x, extra, u_prev=None, s=scale: \
                        original_forward(x, extra, u_prev) * s
                (fir_active, fir_point, base_du, active,
                 u_prev_active, u_prev_point) = V.linearize_controller(actor_critic)
                rows_point, point_ok = V.frequency_report(
                    ["shaft"], fir_point, u_prev_jac=u_prev_point)
                rows_active, active_ok = V.frequency_report(
                    ["shaft"], fir_active, u_prev_jac=u_prev_active)
                all_ok = point_ok and active_ok
                worst_point = max(rows_point, key=lambda row: row['radius'])
                worst_active = max(rows_active, key=lambda row: row['radius'])
                print(f"\nScale={label}, deadzone={deadzone:g}; worst point rho_out="
                      f"{worst_point['radius']:.8f} ({worst_point['stability']}) at t={worst_point['tick']}, "
                      f"worst active rho_out={worst_active['radius']:.8f} "
                      f"({worst_active['stability']}) at t={worst_active['tick']}")

                for scenario in ("S1", "S2", "S3", "S4"):
                    disturbance = Sc.scenario(scenario, 1.0)
                    env = CL.simulate_batch(
                        O.BASE_PRODUCT, disturbance, rng_noise.copy(),
                        rl_trainer.R.RLRegulator(actor_critic),
                    )
                    result = SimpleNamespace(N=env.N[0], u=env.U[0], Y_TRUE=env.Y_TRUE[0])
                    checks = V.gate(scenario, V.metrics(result, disturbance, "shaft"))
                    ok = all(check[3] for check in checks)
                    all_ok &= ok
                    details = ", ".join(
                        f"{name}={value:.4f}/{limit:g}"
                        for name, value, limit, _ in checks
                    )
                    print(f"  {scenario}: {'PASS' if ok else 'FAIL'} ({details})")
                print(f"  overall: {'PASS' if all_ok else 'FAIL'}; "
                      f"point du={np.round(base_du, 4).tolist()}, "
                      f"active={active.astype(int).tolist()}")
    finally:
        actor.forward = original_forward
        RL["HEAD"]["DEADZONE_DU"] = original_deadzone


if __name__ == "__main__":
    main()