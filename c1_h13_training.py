"""H13 gain-labelled C1 rollout collection, replay sampling and supervised updates."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import c1_training as C1
import c1_rollouts as Rollouts
import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_policy import N_CLASSES


def collect_expert_sequences(profiles, switch_profiles, gains, noise_seeds, *,
                             switch_gains=None, behavior_controller=None,
                             horizon=Rollouts.HORIZON, stride=4):
    """Return the standard C1 sequence dataset and the teacher's active gain labels."""
    Plant.validate_params(profiles)
    Plant.validate_params(switch_profiles)
    if profiles["K"].shape != switch_profiles["K"].shape:
        raise ValueError("switch profiles must match source profiles")
    if int(stride) != stride or stride < 1:
        raise ValueError("stride must be a positive integer")
    batch = C1.Tuning.build_rollout_batch(profiles, noise_seeds, switch_params=switch_profiles)
    episode_gains = C1._expand_gains(gains, batch.profile_indices)
    switch_episode_gains = (episode_gains.copy() if switch_gains is None
                            else C1._expand_gains(switch_gains, batch.profile_indices))
    teacher = C1IncrementalPID({name: episode_gains[:, index, :]
                                for index, name in enumerate(("kp", "ki", "kd"))})
    teacher.reset(len(batch.scenarios))
    if behavior_controller is not None:
        behavior_controller.reset(len(batch.scenarios))
    env = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                 horizon=horizon, switch_params=batch.switch_params)
    source_targets, source_masks, classes = C1.normalized_parameter_targets(batch.params)
    if batch.switch_params is not None:
        switch_targets, switch_masks, switch_classes = C1.normalized_parameter_targets(batch.switch_params)
    else:
        switch_targets, switch_masks, switch_classes = source_targets, source_masks, classes
    switched = np.asarray([scenario == "S5" for scenario in batch.scenarios])
    scenario_labels = np.asarray([Rollouts.SCENARIOS.index(name) for name in batch.scenarios], dtype=np.int64)
    history = np.zeros((env.batch, C1.INPUT_CHANNELS, C1.HISTORY), dtype=np.float32)
    histories, actions, parameters, masks, class_rows = [], [], [], [], []
    quiet_masks, profile_rows, scenario_rows, gain_targets = [], [], [], []
    for tick in range(env.horizon - 1):
        if tick == Rollouts.SWITCH_TICK and switched.any():
            for index, name in enumerate(("kp", "ki", "kd")):
                teacher.gains[name][switched] = switch_episode_gains[switched, index, :]
        measured = env.measured[:, tick]
        reference = env.reference[:, tick]
        applied_before = env.applied_input.copy()
        error = measured - reference
        features = np.concatenate((measured, error, applied_before), axis=1).astype(np.float32)
        history = np.roll(history, shift=-1, axis=2)
        history[:, :, -1] = features
        teacher_request = teacher.act(measured, reference, applied_before, tick)
        behavior_request = (teacher_request if behavior_controller is None
                            else behavior_controller.act(measured, reference, applied_before, tick))
        env.step(behavior_request)
        action_target = np.clip(teacher_request - applied_before,
                                -Plant.DU_MAX, Plant.DU_MAX) / Plant.DU_MAX
        if tick >= C1.HISTORY - 1 and tick % int(stride) == 0:
            after_switch = switched if tick >= Rollouts.SWITCH_TICK else np.zeros_like(switched)
            parameter_target = np.where(after_switch[:, None, None], switch_targets, source_targets)
            parameter_mask = np.where(after_switch[:, None, None], switch_masks, source_masks)
            class_target = np.where(after_switch[:, None], switch_classes, classes)
            active_gains = np.stack([teacher.gains[name] for name in ("kp", "ki", "kd")], axis=-1)
            histories.append(history.copy())
            actions.append(action_target.astype(np.float32))
            parameters.append(parameter_target.astype(np.float32))
            masks.append(parameter_mask.astype(np.float32))
            class_rows.append(class_target.astype(np.int64))
            quiet = ((np.asarray([scenario == "S4" for scenario in batch.scenarios])[:, None])
                     & (np.abs(error) <= 0.03))
            quiet_masks.append(quiet.astype(np.float32))
            profile_rows.append(batch.profile_indices.copy())
            scenario_rows.append(scenario_labels.copy())
            gain_targets.append(active_gains.astype(np.float32))
    dataset = C1.C1SequenceDataset(
        history=np.concatenate(histories, axis=0),
        action_target=np.concatenate(actions, axis=0),
        parameter_target=np.concatenate(parameters, axis=0),
        parameter_mask=np.concatenate(masks, axis=0),
        class_target=np.concatenate(class_rows, axis=0),
        quiet_mask=np.concatenate(quiet_masks, axis=0),
        profile_index=np.concatenate(profile_rows, axis=0),
        scenario_id=np.concatenate(scenario_rows, axis=0))
    dataset.validate()
    gain_targets = np.concatenate(gain_targets, axis=0)
    validate_gain_targets(dataset, gain_targets)
    return dataset, gain_targets


def collect_dagger_sequences(profiles, switch_profiles, gains, switch_gains, noise_seeds,
                             policy, *, horizon=Rollouts.HORIZON, stride=4):
    if not hasattr(policy, "reset") or not hasattr(policy, "act"):
        raise TypeError("policy must implement reset(batch_size) and act(measured, reference, applied, tick)")
    return collect_expert_sequences(profiles, switch_profiles, gains, noise_seeds,
                                    switch_gains=switch_gains, behavior_controller=policy,
                                    horizon=horizon, stride=stride)


def validate_gain_targets(dataset, gain_targets):
    dataset.validate()
    gains = np.asarray(gain_targets, dtype=np.float32)
    expected = (len(dataset), Plant.N_X, 3)
    if gains.shape != expected or not np.isfinite(gains).all() or np.any(gains < 0.0):
        raise ValueError(f"gain_targets must be finite nonnegative values with shape {expected}")
    return gains


def concatenate_gain_datasets(*items):
    if not items:
        raise ValueError("at least one (dataset, gain_targets) pair is required")
    datasets, gains = zip(*items)
    for dataset, target in items:
        validate_gain_targets(dataset, target)
    return C1.concatenate_datasets(*datasets), np.concatenate(gains, axis=0)


def _sample_source(dataset, gain_targets, rows_per_source, rng, source_name):
    gains = validate_gain_targets(dataset, gain_targets)
    if dataset.scenario_id is None:
        raise ValueError(f"{source_name} replay requires scenario_id metadata")
    scenario_id = np.asarray(dataset.scenario_id, dtype=np.int64)
    s4 = np.flatnonzero(scenario_id == Rollouts.SCENARIOS.index("S4"))
    other = np.flatnonzero(scenario_id != Rollouts.SCENARIOS.index("S4"))
    if not len(s4) or not len(other):
        raise ValueError(f"{source_name} requires S4 and non-S4 rows")
    s4_count = rows_per_source // 2
    other_count = rows_per_source - s4_count
    selected_s4 = rng.choice(s4, size=s4_count, replace=len(s4) < s4_count)
    selected_other = rng.choice(other, size=other_count, replace=len(other) < other_count)
    indices = np.concatenate((selected_s4, selected_other))
    rng.shuffle(indices)
    sampled = C1.C1SequenceDataset(**{
        field: np.asarray(getattr(dataset, field))[indices].copy()
        for field in ("history", "action_target", "parameter_target", "parameter_mask",
                      "class_target", "quiet_mask", "profile_index", "scenario_id")})
    sampled.validate()
    return sampled, gains[indices].copy(), {
        "source_name": source_name, "source_rows": len(dataset),
        "sample_rows": len(indices), "sample_s4_rows": s4_count,
        "sample_non_s4_rows": other_count,
        "all_channel_quiet_rows": int(np.asarray(sampled.quiet_mask, dtype=bool).all(axis=1).sum()),
        "sampled_with_replacement": bool(len(s4) < s4_count or len(other) < other_count),
    }


def scenario_balanced_replay(expert_dataset, expert_gains, dagger_dataset, dagger_gains,
                             *, seed, rows_per_source=None):
    rows = len(expert_dataset) if rows_per_source is None else int(rows_per_source)
    if rows < 2:
        raise ValueError("rows_per_source must be at least two")
    rng = np.random.default_rng(int(seed))
    expert, expert_target, expert_stats = _sample_source(expert_dataset, expert_gains, rows, rng, "expert")
    dagger, dagger_target, dagger_stats = _sample_source(dagger_dataset, dagger_gains, rows, rng, "dagger")
    combined = C1.concatenate_datasets(expert, dagger)
    combined_gains = np.concatenate((expert_target, dagger_target), axis=0)
    validate_gain_targets(combined, combined_gains)
    return combined, combined_gains, {
        "sampler_seed": int(seed), "expert": expert_stats, "dagger": dagger_stats,
        "combined_rows": len(combined), "expert_fraction": len(expert) / len(combined),
        "scenario_labels_present": True,
    }


def gain_target_hash(gain_targets):
    gains = np.ascontiguousarray(np.asarray(gain_targets, dtype="<f4"))
    digest = hashlib.sha256()
    digest.update(np.asarray(gains.shape, dtype="<i8").tobytes())
    digest.update(gains.tobytes())
    return digest.hexdigest()


def _combined_dataset_hash(dataset, gain_targets):
    return hashlib.sha256((C1.sequence_dataset_sha256(dataset) + gain_target_hash(gain_targets))
                          .encode("ascii")).hexdigest()


def _atomic_json(path, payload):
    return C1._atomic_json(path, payload)


def _atomic_checkpoint(path, payload):
    return C1._atomic_checkpoint(path, payload)


def h13_multitask_loss(model, batch, gain_target, gain_loss_weight=1.0):
    history, action_target, parameter_target, parameter_mask, class_target, quiet_mask = batch
    output = model.forward_all(history)
    if len(output) != 4:
        raise ValueError("H13 policy forward_all must return action, params, class logits, and gains")
    action, parameter_prediction, class_logits, gain_prediction = output
    if gain_prediction.shape != gain_target.shape:
        raise ValueError("H13 gain prediction/target dimensions differ")
    action_loss = F.mse_loss(action, action_target)
    parameter_error = (parameter_prediction - parameter_target).square() * parameter_mask
    parameter_loss = parameter_error.sum() / parameter_mask.sum().clamp_min(1.0)
    class_loss = F.cross_entropy(class_logits.reshape(-1, N_CLASSES), class_target.reshape(-1))
    gain_loss = F.mse_loss(torch.log1p(gain_prediction), torch.log1p(gain_target))
    applied = history[:, 2 * Plant.N_X:, -1]
    next_action = applied + Plant.DU_MAX * action
    excess = F.relu(next_action.abs() - C1.FALSE_ACTION_LIMIT) / C1.FALSE_ACTION_LIMIT
    false_action_loss = ((excess.square() * quiet_mask).sum()
                         / quiet_mask.sum().clamp_min(1.0))
    total = (C1.ACTION_LOSS_WEIGHT * action_loss + C1.PARAMETER_LOSS_WEIGHT * parameter_loss
             + C1.CLASS_LOSS_WEIGHT * class_loss + C1.FALSE_ACTION_LOSS_WEIGHT * false_action_loss
             + gain_loss_weight * gain_loss)
    return total, {"action": action_loss, "parameter": parameter_loss,
                   "class": class_loss, "false_action": false_action_loss, "gain": gain_loss}


def train_h13_updates(model, dataset, gain_targets, *, updates, seed, run_directory, stage,
                      batch_size=128, learning_rate=1e-3, gain_loss_weight=1.0,
                      source_hashes=None, resume=False, checkpoint_every=100):
    dataset.validate()
    gains = validate_gain_targets(dataset, gain_targets)
    if int(updates) != updates or updates < 1 or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("H13 update/batch counts must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0 or not np.isfinite(gain_loss_weight) or gain_loss_weight < 0:
        raise ValueError("H13 learning rate/loss weight invalid")
    device = torch.device("cpu")
    model.to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    rng = np.random.default_rng(int(seed))
    dataset_sha = _combined_dataset_hash(dataset, gains)
    gain_sha = gain_target_hash(gains)
    source_hashes = source_hashes or {}
    run_directory = Path(run_directory)
    update_directory = run_directory / f"{stage}_updates"
    update_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_directory / f"{stage}_latest.pt"
    start_update = 0
    if resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (checkpoint.get("seed") != int(seed)
                or checkpoint.get("dataset_sha256") != dataset_sha
                or checkpoint.get("gain_target_sha256") != gain_sha
                or checkpoint.get("source_hashes") != source_hashes):
            raise ValueError("H13 resume checkpoint/source/gain-target hashes do not match")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        start_update = int(checkpoint["update"])
        if start_update > updates:
            raise ValueError("H13 resume update exceeds registered stage budget")
    model.train()
    started = time.perf_counter()
    for update in range(start_update + 1, int(updates) + 1):
        indices = rng.integers(0, len(dataset), size=int(batch_size))
        batch = C1._batch_tensors(dataset, indices, device)
        gain_batch = torch.as_tensor(gains[indices], dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = h13_multitask_loss(model, batch, gain_batch, gain_loss_weight)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite H13 loss at {stage} update {update}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        record = {
            "stage": str(stage), "update": update, "seed": int(seed),
            "train_loss": float(loss.detach().item()),
            "action_loss": float(parts["action"].detach().item()),
            "parameter_loss": float(parts["parameter"].detach().item()),
            "class_loss": float(parts["class"].detach().item()),
            "false_action_loss": float(parts["false_action"].detach().item()),
            "gain_loss": float(parts["gain"].detach().item()),
            "elapsed_seconds": time.perf_counter() - started,
            "process_rss_bytes": C1._process_memory_bytes(),
            "gain_target_sha256": gain_sha, "dataset_sha256": dataset_sha,
        }
        _atomic_json(update_directory / f"update_{update:06d}.json", record)
        if update % checkpoint_every == 0 or update == updates:
            _atomic_checkpoint(checkpoint_path, {
                "stage": str(stage), "update": update, "seed": int(seed),
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "numpy_rng_state": rng.bit_generator.state, "dataset_sha256": dataset_sha,
                "gain_target_sha256": gain_sha, "source_hashes": source_hashes,
            })
    return {"stage": str(stage), "seed": int(seed), "start_update": start_update,
            "final_update": int(updates), "checkpoint": str(checkpoint_path),
            "dataset_sha256": dataset_sha, "gain_target_sha256": gain_sha}
