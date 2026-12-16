"""H16 activity-gate supervised objectives and training helpers."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import c1_training as C1
import c1_h13_training as H13Training
import c1_h14_training as H14Training
import c1_h16_protocol as H16
import plant_c1 as Plant
from c1_policy import N_CLASSES

collect_expert_repeatwise = H14Training.collect_expert_repeatwise
collect_dagger_repeatwise = H14Training.collect_dagger_repeatwise
scenario_balanced_replay = H14Training.scenario_balanced_replay
validate_gain_targets = H13Training.validate_gain_targets
gain_target_hash = H13Training.gain_target_hash
combined_dataset_sha256 = H13Training._combined_dataset_hash


def h16_multitask_loss(model, batch, gain_target):
    history, action_target, parameter_target, parameter_mask, class_target, quiet_mask = batch
    output = model.forward_all(history)
    if len(output) != 5:
        raise ValueError("H16 forward_all must return action, params, class logits, gains, quiet logits")
    action, parameter_prediction, class_logits, gain_prediction, quiet_logits = output
    if gain_prediction.shape != gain_target.shape or quiet_logits.shape != quiet_mask.shape:
        raise ValueError("H16 gain/activity prediction and target shapes differ")
    action_loss = F.mse_loss(action, action_target)
    parameter_error = (parameter_prediction - parameter_target).square() * parameter_mask
    parameter_loss = parameter_error.sum() / parameter_mask.sum().clamp_min(1.0)
    class_loss = F.cross_entropy(class_logits.reshape(-1, N_CLASSES), class_target.reshape(-1))
    gain_loss = F.mse_loss(torch.log1p(gain_prediction), torch.log1p(gain_target))
    activity_loss = F.binary_cross_entropy_with_logits(quiet_logits, quiet_mask)
    applied = history[:, 2 * Plant.N_X:, -1]
    next_action = applied + Plant.DU_MAX * action
    excess = F.relu(next_action.abs() - C1.FALSE_ACTION_LIMIT) / C1.FALSE_ACTION_LIMIT
    false_action_loss = ((excess.square() * quiet_mask).sum()
                         / quiet_mask.sum().clamp_min(1.0))
    total = (C1.ACTION_LOSS_WEIGHT * action_loss + C1.PARAMETER_LOSS_WEIGHT * parameter_loss
             + C1.CLASS_LOSS_WEIGHT * class_loss + C1.FALSE_ACTION_LOSS_WEIGHT * false_action_loss
             + H16.GAIN_LOSS_WEIGHT * gain_loss + H16.ACTIVITY_LOSS_WEIGHT * activity_loss)
    return total, {"action": action_loss, "parameter": parameter_loss,
                   "class": class_loss, "false_action": false_action_loss,
                   "gain": gain_loss, "activity": activity_loss}


def train_h16_updates(model, dataset, gain_targets, *, updates, seed, run_directory, stage,
                      batch_size=128, learning_rate=1e-3, source_hashes=None,
                      resume=False, checkpoint_every=100):
    dataset.validate()
    gains = validate_gain_targets(dataset, gain_targets)
    if int(updates) != updates or updates < 1 or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("H16 update/batch counts must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("H16 learning rate must be finite and positive")
    device = torch.device("cpu")
    model.to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("H16 optimizer has no trainable parameters")
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    rng = np.random.default_rng(int(seed))
    dataset_sha = combined_dataset_sha256(dataset, gains)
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
            raise ValueError("H16 checkpoint/source/gain-target hashes do not match")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        start_update = int(checkpoint["update"])
        if start_update > updates:
            raise ValueError("H16 resume update exceeds registered stage budget")
    model.train()
    started = time.perf_counter()
    for update in range(start_update + 1, int(updates) + 1):
        indices = rng.integers(0, len(dataset), size=int(batch_size))
        batch = C1._batch_tensors(dataset, indices, device)
        gain_batch = torch.as_tensor(gains[indices], dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = h16_multitask_loss(model, batch, gain_batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite H16 loss at {stage} update {update}")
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
            "activity_loss": float(parts["activity"].detach().item()),
            "elapsed_seconds": time.perf_counter() - started,
            "process_rss_bytes": C1._process_memory_bytes(),
            "gain_target_sha256": gain_sha, "dataset_sha256": dataset_sha,
        }
        C1._atomic_json(update_directory / f"update_{update:06d}.json", record)
        if update % checkpoint_every == 0 or update == updates:
            C1._atomic_checkpoint(checkpoint_path, {
                "stage": str(stage), "update": update, "seed": int(seed),
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "numpy_rng_state": rng.bit_generator.state, "dataset_sha256": dataset_sha,
                "gain_target_sha256": gain_sha, "source_hashes": source_hashes,
            })
    return {"stage": str(stage), "seed": int(seed), "start_update": start_update,
            "final_update": int(updates), "checkpoint": str(checkpoint_path),
            "dataset_sha256": dataset_sha, "gain_target_sha256": gain_sha}
