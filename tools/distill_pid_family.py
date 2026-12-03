#!/usr/bin/env python3
"""Distill a fixed CNN actor from PID experts tuned across training-domain profiles."""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import hw

hw.prepare()

import numpy as np
import torch
import torch.optim as optim

import ode_regulators as Regulators
import ode_scenarios as Sc
from config import N_PARAMS, T_TOTAL, WINDOW
from config_rl import RL, RL_ARCH
from plant_batch import PlantBatch
from rl_env import TRAIN_PRODUCTS, make_params
from tools.validate_graphs import respond_mask
import rl_core as R
import rl_trainer

DEFAULT_OUTPUT = os.path.join(ROOT, 'controller_rl_pid_distill_candidate.pt')
SCENARIOS = ('S1', 'S2', 'S3', 'S4')
QUIET_REPLICATES = 8


def collect_pid_rollout(params, disturbance, noise, pid, active_mask):
    """Return CNN inputs, previous commands, and realizable teacher increments for one episode."""
    env = PlantBatch(params, disturbance, noise)
    pid.reset(1)
    inputs, previous_commands, targets = [], [], []
    for tick in range(T_TOTAL - 1):
        window = (env.window(WINDOW) - 0.5) * 2.0
        previous = env.u.copy()
        command = pid.act(env.N[:, tick], tick)
        command[:, ~active_mask] = 0.0
        pid.u = command.copy()
        increment = command - previous
        target = np.clip(increment, -0.999, 0.999)
        inputs.append(window[0])
        previous_commands.append(previous[0])
        targets.append(target[0])
        env.step(command)
    return (np.asarray(inputs, dtype=np.float32),
            np.asarray(previous_commands, dtype=np.float32),
            np.asarray(targets, dtype=np.float32))


def build_dataset(profile_count=24, candidates=384, seed=73000):
    if profile_count < 1 or candidates < 1:
        raise ValueError('profile_count и candidates должны быть положительными')
    rng = np.random.RandomState(seed)
    params = make_params(rng, profile_count, RL['DR']['STRENGTH'], products=TRAIN_PRODUCTS)
    x_rows, u_rows, y_rows = [], [], []
    tuning_seconds = []
    for index in range(profile_count):
        profile = {key: value[index:index + 1].copy() for key, value in params.items()}
        started = time.perf_counter()
        pid = Regulators.tune_pid_for_params(profile, n_cand=candidates, seed=seed + index)
        tuning_seconds.append(time.perf_counter() - started)
        scenario_runs = [(name, 0) for name in SCENARIOS[:-1]]
        scenario_runs += [('S4', replicate) for replicate in range(QUIET_REPLICATES)]
        for scenario_index, (name, replicate) in enumerate(scenario_runs):
            disturbance = Sc.scenario(name)
            noise_seed = seed + 100000 + 1000 * index + scenario_index
            noise = np.random.default_rng(noise_seed).standard_normal((1, T_TOTAL, N_PARAMS))
            active_mask = (np.zeros(N_PARAMS, dtype=bool) if name == 'S4'
                           else respond_mask(disturbance, 'shaft', P=profile)[0])
            x, u_prev, target = collect_pid_rollout(profile, disturbance, noise, pid, active_mask)
            x_rows.append(x)
            u_rows.append(u_prev)
            y_rows.append(target)
    return (np.concatenate(x_rows), np.concatenate(u_rows), np.concatenate(y_rows),
            {'profile_count': int(profile_count), 'pid_candidates': int(candidates),
             'profile_seed': int(seed), 'training_products': list(TRAIN_PRODUCTS),
             'scenarios': list(SCENARIOS), 'quiet_replicates_per_profile': QUIET_REPLICATES,
             'mean_pid_tuning_seconds': float(np.mean(tuning_seconds)),
             'total_pid_tuning_seconds': float(np.sum(tuning_seconds)),
             'stress_test_profile_used_for_training': False,
             'parameter_ranges': {key: list(value) for key, value in RL['DR']['RANGES'].items()}})


def predicted_increment(actor, features, previous_commands):
    empty = torch.zeros((len(features), 0), dtype=features.dtype, device=features.device)
    raw = actor(features, empty, previous_commands)
    return RL['HEAD']['DU_MAX'] * torch.tanh(raw)


def train_actor(x, u_prev, target, epochs=40, batch_size=512, seed=73001, log=print):
    if epochs < 1 or batch_size < 1:
        raise ValueError('epochs и batch_size должны быть положительными')
    torch.manual_seed(seed)
    device = torch.device(hw.pick_device())
    actor_critic = R.ActorCritic(RL_ARCH).to(device)
    optimizer = optim.Adam(actor_critic.actor.parameters(), lr=float(RL['IMIT']['LR']))
    features = torch.as_tensor(x, dtype=torch.float32, device=device)
    previous = torch.as_tensor(u_prev, dtype=torch.float32, device=device)
    labels = torch.as_tensor(target, dtype=torch.float32, device=device)
    batch_size = min(int(batch_size), len(features))
    for epoch in range(epochs):
        order = torch.randperm(len(features), device=device)
        loss_sum, batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            predicted = predicted_increment(actor_critic.actor, features[indices], previous[indices])
            loss = (((predicted - labels[indices]) / 0.02) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_critic.actor.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        if epoch == 0 or (epoch + 1) % 10 == 0:
            log(f'  PID-family distillation epoch {epoch + 1}: loss={loss_sum / max(1, batches):.5f}')
    with torch.no_grad():
        actor_critic.log_std.fill_(float(RL['IMIT']['LOG_STD_AFTER']))
    return actor_critic.cpu().eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', type=int, default=24)
    parser.add_argument('--candidates', type=int, default=384)
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--seed', type=int, default=73000)
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        x, u_prev, target, provenance = build_dataset(args.profiles, args.candidates, args.seed)
        actor = train_actor(x, u_prev, target, args.epochs, args.batch_size, args.seed + 1)
        report = rl_trainer._acceptance_report(actor, seed=args.seed + 2)
        output = os.path.abspath(args.output)
        checkpoint = {'schema': rl_trainer.MODEL_SCHEMA, 'arch': actor.hp, 'feat': RL['FEAT'],
                      'ref_mode': RL['REF']['MODE'], 'state_dict': actor.state_dict(),
                      'training_provenance': provenance, 'acceptance_report': report}
        torch.save(checkpoint, output)
    except Exception as exc:
        parser.exit(2, f'Не удалось выполнить PID-family distillation: {exc}\n')
    print(f"Данные: {len(x)} transitions; checkpoint: {output}")
    print(f"Official acceptance: {'PASS' if report['passed'] else 'FAIL'}, "
          f"failures={report['failures']}, worst/limit={report['worst_ratio']:.3f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())