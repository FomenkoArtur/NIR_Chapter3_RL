"""Единственная архитектурная попытка: обучаемое объединение трёх окон истории."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from step2_family import DT, SEED
from step3_data import STEPS, _load_train
from step5_adapt import (_infer_encoder, _load_encoder, _load_policy,
                         _simulate_adaptive, _transform_windows)
from step5b_switch import (INTEGRATOR_DECAY, VALB_SELECTION_SIZE,
                           _load_action_head, _load_or_create_val_b,
                           _make_pairs, _run_pairs)


WINDOWS = (64, 160, 640)
TRAIN_EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 3.0e-4
DEVICE = torch.device("cpu")


class TriWindowEncoder(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(2, 24, kernel_size=7, stride=2, padding=3),
                nn.GELU(),
                nn.Conv1d(24, 32, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
                nn.Linear(128, 64),
                nn.GELU(),
            )
            for _ in WINDOWS
        ])
        self.selector = nn.Sequential(nn.Linear(64 * len(WINDOWS), 64),
                                      nn.GELU(),
                                      nn.Linear(64, len(WINDOWS)))
        self.head = nn.Sequential(nn.Linear(64, 128), nn.GELU(),
                                  nn.Linear(128, output_size))

    def forward(self, history):
        features = torch.stack([
            branch(history[:, :, -width:])
            for branch, width in zip(self.branches, WINDOWS)
        ], dim=1)
        weights = torch.softmax(self.selector(features.flatten(start_dim=1)), dim=1)
        fused = torch.sum(features * weights.unsqueeze(-1), dim=1)
        return self.head(fused)

    def window_weights(self, history):
        features = torch.stack([
            branch(history[:, :, -width:])
            for branch, width in zip(self.branches, WINDOWS)
        ], dim=1)
        return torch.softmax(self.selector(features.flatten(start_dim=1)), dim=1)


def _train_encoder(windows, targets, input_scales, target_mean, target_scale):
    torch.manual_seed(SEED + 851)
    np.random.seed(SEED + 851)
    torch.set_num_threads(2)
    model = TriWindowEncoder(len(target_mean)).to(DEVICE)
    x = torch.from_numpy(_transform_windows(windows, input_scales))
    y = torch.from_numpy(((targets - target_mean) / target_scale).astype(np.float32))
    loader = DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE,
                        shuffle=True,
                        generator=torch.Generator().manual_seed(SEED + 852))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=1.0e-5)
    losses = []
    for _ in range(TRAIN_EPOCHS):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch_x), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_x)
            total_count += len(batch_x)
        losses.append(total_loss / total_count)
    model.eval()
    return model, losses


def _save_candidate(path, model, input_scales, target_mean, target_scale):
    values = {f"weight_{key}": value.detach().cpu().numpy()
              for key, value in model.state_dict().items()}
    np.savez_compressed(path, **values, input_scales=input_scales,
                        target_mean=target_mean, target_scale=target_scale,
                        windows=np.asarray(WINDOWS, dtype=np.int32))


def _save_selected(path, selection):
    path.write_text(json.dumps(selection, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _recovery_horizon(switch_ticks):
    ends = switch_ticks + 2 * (STEPS - switch_ticks)
    return ends.astype(np.int32), int(ends.max())


def _switch_metrics(network, oracle):
    oracle_returns = oracle["recovered"]
    network_returns = network["recovered"]
    speed_passes = (oracle_returns & network_returns
                    & (network["recovery"]
                       <= 2.0 * np.maximum(oracle["recovery"], DT)))
    return {
        "episodes": int(len(network_returns)),
        "network_actual_return_fraction": float(network_returns.mean()),
        "oracle_actual_return_fraction": float(oracle_returns.mean()),
        "network_to_oracle_return_fraction_ratio": (
            float(network_returns.mean() / oracle_returns.mean())
            if oracle_returns.any() else None),
        "network_within_2x_oracle_given_oracle_returns": (
            float(speed_passes.sum() / oracle_returns.sum())
            if oracle_returns.any() else None),
        "oracle_return_count": int(oracle_returns.sum()),
        "relative_speed_pass_count": int(speed_passes.sum()),
        "network_recovery_p50_seconds": (
            float(np.median(network["recovery"][network_returns]))
            if network_returns.any() else None),
        "oracle_recovery_p50_seconds": (
            float(np.median(oracle["recovery"][oracle_returns]))
            if oracle_returns.any() else None),
    }


def _run_switch(objects, sources, targets, switch_ticks, gains, model,
                input_scales, target_mean, target_scale, policy, action_model,
                action_scale, *, oracle_known_parameters=False):
    endpoints, steps = _recovery_horizon(switch_ticks)
    return _run_pairs(
        objects, sources, targets, switch_ticks, gains, model, input_scales,
        target_mean, target_scale, policy, integrator_decay=INTEGRATOR_DECAY,
        window_mode="long", action_model=action_model,
        action_scale=action_scale,
        oracle_known_parameters=oracle_known_parameters,
        steps=steps, recovery_ends=endpoints)


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    ideal_dir = Path(__file__).resolve().parent
    data_dir = ideal_dir / "data"
    results_dir = ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)

    train = _load_train(data_dir / "train.npz")
    val = _load_train(data_dir / "val.npz")
    val_b = _load_or_create_val_b(data_dir)
    mixed_path = data_dir / "step5b_mixed_replay.npz"
    with np.load(mixed_path, allow_pickle=False) as archive:
        replay_windows = archive["windows"].copy()
        replay_targets = archive["privileged"].copy()
        ordinary_fraction = float(archive["ordinary_fraction"])
        switch_fraction = float(archive["switch_fraction"])
        post_switch_fraction = float(archive["post_switch_fraction"])

    baseline_model, input_scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    policy = _load_policy(data_dir)
    selected_indices = np.arange(len(val["kind"]))
    base_val_settled, base_val_iae, _, _ = _simulate_adaptive(
        val, selected_indices, baseline_model, input_scales, target_mean,
        target_scale, policy, SEED + 853, do_switch=False,
        min_identification_ticks=300, freeze_after_start=True,
        probe_amplitude=0.08, probe_ticks=6)

    candidate, training_losses = _train_encoder(
        replay_windows, replay_targets, input_scales, target_mean, target_scale)
    candidate_path = data_dir / "step5c_multiscale_candidate.npz"
    _save_candidate(candidate_path, candidate, input_scales,
                    target_mean, target_scale)
    candidate_val_settled, candidate_val_iae, _, _ = _simulate_adaptive(
        val, selected_indices, candidate, input_scales, target_mean,
        target_scale, policy, SEED + 854, do_switch=False,
        min_identification_ticks=300, freeze_after_start=True,
        probe_amplitude=0.08, probe_ticks=6)

    cma_path = data_dir / "step5b_cma_valb.npz"
    with np.load(cma_path, allow_pickle=False) as archive:
        val_b_gains = archive["gains"].copy()
    if val_b_gains.shape != (len(val_b["kind"]), 3):
        raise ValueError("CMA-ES PID reference does not match val-b")
    action_model, action_scale = _load_action_head(
        data_dir / "step5b_action_head.npz")

    tuning_pool = np.arange(VALB_SELECTION_SIZE, dtype=np.int64)
    tuning_rng = np.random.default_rng(SEED + 855)
    tuning_sources, tuning_targets = _make_pairs(
        val_b, VALB_SELECTION_SIZE, tuning_rng, tuning_pool, tuning_pool)
    tuning_switch_ticks = tuning_rng.integers(
        int(0.38 * STEPS), int(0.62 * STEPS),
        size=len(tuning_sources), dtype=np.int32)
    tuning_oracle = _run_switch(
        val_b, tuning_sources, tuning_targets, tuning_switch_ticks,
        val_b_gains, baseline_model, input_scales, target_mean, target_scale,
        policy, action_model, action_scale, oracle_known_parameters=True)
    baseline_tuning_switch = _run_switch(
        val_b, tuning_sources, tuning_targets, tuning_switch_ticks,
        val_b_gains, baseline_model, input_scales, target_mean, target_scale,
        policy, action_model, action_scale)
    candidate_tuning_switch = _run_switch(
        val_b, tuning_sources, tuning_targets, tuning_switch_ticks,
        val_b_gains, candidate, input_scales, target_mean, target_scale,
        policy, action_model, action_scale)

    baseline_tuning_metrics = _switch_metrics(baseline_tuning_switch, tuning_oracle)
    candidate_tuning_metrics = _switch_metrics(candidate_tuning_switch, tuning_oracle)
    baseline_score = float(base_val_settled.mean()
                           + baseline_tuning_metrics["network_actual_return_fraction"])
    candidate_score = float(candidate_val_settled.mean()
                             + candidate_tuning_metrics["network_actual_return_fraction"])
    selected_candidate = candidate_score > baseline_score
    selected_model = candidate if selected_candidate else baseline_model
    selected_settled = candidate_val_settled if selected_candidate else base_val_settled
    selected_iae = candidate_val_iae if selected_candidate else base_val_iae
    selected_name = "tri_window" if selected_candidate else "baseline"
    selection = {
        "selected_model": selected_name,
        "candidate_checkpoint": str(candidate_path.relative_to(ideal_dir.parent)),
        "baseline_checkpoint": "ideal/data/adapt_encoder.npz",
        "checkpoint_selection_score": "val_stabilization + val-b tuning actual switch-return fraction",
        "baseline_sum_score": baseline_score,
        "tri_window_sum_score": candidate_score,
        "selected_val_stabilization_fraction": float(selected_settled.mean()),
        "test_accessed": False,
    }
    selection_path = data_dir / "step5c_selection.json"
    _save_selected(selection_path, selection)

    # The second half of val-b is held out from checkpoint selection.
    holdout_pool = np.arange(VALB_SELECTION_SIZE, len(val_b["kind"]), dtype=np.int64)
    holdout_rng = np.random.default_rng(SEED + 856)
    holdout_sources, holdout_targets = _make_pairs(
        val_b, len(holdout_pool), holdout_rng, holdout_pool, holdout_pool)
    holdout_switch_ticks = holdout_rng.integers(
        int(0.38 * STEPS), int(0.62 * STEPS),
        size=len(holdout_sources), dtype=np.int32)
    holdout_oracle = _run_switch(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        val_b_gains, baseline_model, input_scales, target_mean, target_scale,
        policy, action_model, action_scale, oracle_known_parameters=True)
    selected_holdout = _run_switch(
        val_b, holdout_sources, holdout_targets, holdout_switch_ticks,
        val_b_gains, selected_model, input_scales, target_mean, target_scale,
        policy, action_model, action_scale)

    tuning_oracle_metrics = {
        "actual_return_fraction": float(tuning_oracle["recovered"].mean()),
        "recovery_p50_seconds": (
            float(np.median(tuning_oracle["recovery"][tuning_oracle["recovered"]]))
            if tuning_oracle["recovered"].any() else None),
    }
    metrics = {
        "architecture": "learned weighted choice among trailing 64/160/640-step windows",
        "train_samples": int(len(replay_windows)),
        "ordinary_fraction": ordinary_fraction,
        "switch_fraction": switch_fraction,
        "post_switch_fraction": post_switch_fraction,
        "training_epochs": TRAIN_EPOCHS,
        "final_training_mse": float(training_losses[-1]),
        "baseline_val_stabilization_fraction": float(base_val_settled.mean()),
        "baseline_median_iae_stabilized": (
            float(np.median(base_val_iae[base_val_settled]))
            if base_val_settled.any() else None),
        "candidate_val_stabilization_fraction": float(candidate_val_settled.mean()),
        "candidate_median_iae_stabilized": (
            float(np.median(candidate_val_iae[candidate_val_settled]))
            if candidate_val_settled.any() else None),
        "checkpoint_selection": selection,
        "val_b_tuning": {
            "pool": "first 250 objects",
            "oracle": tuning_oracle_metrics,
            "baseline": baseline_tuning_metrics,
            "tri_window": candidate_tuning_metrics,
        },
        "val_b_holdout": {
            "pool": "last 250 objects; evaluated after selection",
            "selected_model": selected_name,
            **_switch_metrics(selected_holdout, holdout_oracle),
        },
        "extended_episode_horizon": "twice the original post-switch duration",
        "test_accessed": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "step5c_multiscale.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                      encoding="utf-8")

    holdout_ratio = metrics["val_b_holdout"]["network_to_oracle_return_fraction_ratio"]
    print("Этап 5в — единственная архитектурная попытка (val / val-b)")
    print(f"Окна={WINDOWS}; replay: обычные={ordinary_fraction:.1%}, "
          f"post-switch={post_switch_fraction:.1%}; обучение={TRAIN_EPOCHS} эпох")
    print(f"{'Модель':<22} {'val стаб.':>12} {'сумма для выбора':>18}")
    print(f"{'baseline':<22} {base_val_settled.mean():>11.1%} {baseline_score:>18.4f}")
    print(f"{'tri-window':<22} {candidate_val_settled.mean():>11.1%} {candidate_score:>18.4f}")
    print(f"Выбран: {selected_name}; val-b holdout: сеть вернулась "
          f"{metrics['val_b_holdout']['network_actual_return_fraction']:.1%}, "
          f"oracle {metrics['val_b_holdout']['oracle_actual_return_fraction']:.1%}, "
          f"сеть/oracle {holdout_ratio:.1%}; ≤2× oracle среди oracle-возвратов "
          f"{metrics['val_b_holdout']['network_within_2x_oracle_given_oracle_returns']:.1%}")
    print(f"Цель ≥85% от oracle: "
          f"{'PASS' if holdout_ratio >= 0.85 else 'FAIL — ограничение зафиксировано'}")
    print(f"Итоги: {output}; точка выбора: {selection_path}; "
          f"test_accessed={metrics['test_accessed']}")


if __name__ == "__main__":
    main()