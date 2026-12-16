"""Training-only data and losses for the C1 history-based CNN."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import c1_rollouts as Rollouts
import c1_tuning as Tuning
import plant_c1 as Plant
from c1_controllers import C1IncrementalPID
from c1_policy import AUX_PARAMETER_DIM, HISTORY, INPUT_CHANNELS, N_CLASSES

ACTION_LOSS_WEIGHT = 1.0
PARAMETER_LOSS_WEIGHT = 0.10
CLASS_LOSS_WEIGHT = 0.10
FALSE_ACTION_LOSS_WEIGHT = 1.0
FALSE_ACTION_LIMIT = 0.10


@dataclass
class C1SequenceDataset:
    history: np.ndarray
    action_target: np.ndarray
    parameter_target: np.ndarray
    parameter_mask: np.ndarray
    class_target: np.ndarray
    quiet_mask: np.ndarray
    profile_index: np.ndarray
    scenario_id: np.ndarray | None = None

    def __len__(self):
        return int(self.history.shape[0])

    def validate(self):
        size = len(self)
        expected = {
            "history": (size, INPUT_CHANNELS, HISTORY),
            "action_target": (size, Plant.N_X),
            "parameter_target": (size, Plant.N_X, AUX_PARAMETER_DIM),
            "parameter_mask": (size, Plant.N_X, AUX_PARAMETER_DIM),
            "class_target": (size, Plant.N_X),
            "quiet_mask": (size, Plant.N_X),
            "profile_index": (size,),
        }
        for key, shape in expected.items():
            array = np.asarray(getattr(self, key))
            if array.shape != shape:
                raise ValueError(f"{key} has shape {array.shape}, expected {shape}")
            if key != "class_target" and not np.isfinite(array).all():
                raise ValueError(f"{key} contains non-finite values")
        if np.any(np.abs(self.action_target) > 1.0 + 1e-6):
            raise ValueError("normalized action target exceeds the registered action range")
        if np.any((self.quiet_mask < 0.0) | (self.quiet_mask > 1.0)):
            raise ValueError("quiet_mask must contain values in [0, 1]")
        if np.any((self.class_target < 0) | (self.class_target >= N_CLASSES)):
            raise ValueError("class labels are outside C1 classes 0..3")
        if self.scenario_id is not None:
            scenario_id = np.asarray(self.scenario_id)
            if (scenario_id.shape != (size,) or not np.isfinite(scenario_id).all()
                    or np.any(scenario_id != np.floor(scenario_id))
                    or np.any((scenario_id < 0) | (scenario_id >= len(Rollouts.SCENARIOS)))):
                raise ValueError("scenario_id must contain one registered scenario index per sequence")
        if size == 0:
            raise ValueError("C1 sequence dataset is empty")
        return True


def concatenate_datasets(*datasets):
    if not datasets or any(not isinstance(dataset, C1SequenceDataset) for dataset in datasets):
        raise ValueError("concatenate_datasets requires one or more C1SequenceDataset objects")
    for dataset in datasets:
        dataset.validate()
    values = {
        name: np.concatenate([getattr(dataset, name) for dataset in datasets], axis=0)
        for name in ("history", "action_target", "parameter_target", "parameter_mask",
                     "class_target", "quiet_mask", "profile_index")
    }
    scenario_ids = [dataset.scenario_id for dataset in datasets]
    if any(value is None for value in scenario_ids) and not all(value is None for value in scenario_ids):
        raise ValueError("scenario_id must be present in all concatenated datasets or none")
    if scenario_ids[0] is not None:
        values["scenario_id"] = np.concatenate(scenario_ids, axis=0)
    combined = C1SequenceDataset(**values)
    combined.validate()
    return combined


def _log_normalize(value, bounds):
    lo, hi = bounds
    return 2.0 * (np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo)) - 1.0


def normalized_parameter_targets(params):
    """Return masked normalized per-channel parameter targets and class IDs."""
    Plant.validate_params(params)
    batch = params["K"].shape[0]
    targets = np.zeros((batch, Plant.N_X, AUX_PARAMETER_DIM), dtype=np.float32)
    mask = np.zeros_like(targets)
    classes = np.asarray(params["class_id"], dtype=np.int64).copy()
    for row in range(batch):
        for channel, class_id in enumerate(classes[row]):
            class_id = int(class_id)
            ranges = Plant.RANGES[class_id]
            targets[row, channel, 0] = _log_normalize(
                float(params["K"][row, channel]), ranges["K"])
            mask[row, channel, 0] = 1.0
            theta = float(params["theta"][row, channel])
            if class_id in (0, 1):
                time_constant = float(params["T"][row, channel])
                targets[row, channel, 1] = _log_normalize(time_constant, ranges["T"])
                mask[row, channel, 1] = 1.0
                if class_id == 0:
                    normalized_delay = theta / (0.10 * time_constant)
                else:
                    theta_ratio = theta / time_constant
                    normalized_delay = (theta_ratio - 1.5) / (12.0 / time_constant - 1.5)
                targets[row, channel, 3] = np.clip(normalized_delay, 0.0, 1.0)
                mask[row, channel, 3] = 1.0
            elif class_id == 2:
                time_constant_1 = float(params["T1"][row, channel])
                ratio = float(params["T2"][row, channel]) / time_constant_1
                targets[row, channel, 1] = _log_normalize(time_constant_1, ranges["T1"])
                targets[row, channel, 2] = _log_normalize(ratio, ranges["T2_ratio"])
                targets[row, channel, 3] = np.clip(theta / (0.20 * time_constant_1), 0.0, 1.0)
                mask[row, channel, 1:4] = 1.0
            else:
                wn = float(params["wn"][row, channel])
                zeta = float(params["zeta"][row, channel])
                targets[row, channel, 4] = _log_normalize(zeta, ranges["zeta"])
                targets[row, channel, 5] = _log_normalize(wn, ranges["wn"])
                targets[row, channel, 3] = np.clip(theta / 2.0, 0.0, 1.0)
                mask[row, channel, 3:6] = 1.0
    return targets, mask, classes


def _expand_gains(gains, profile_indices):
    gains = np.asarray(gains, dtype=float)
    if gains.ndim != 3 or gains.shape[1:] != (3, Plant.N_X):
        raise ValueError("gains must have shape (profiles, 3, 8)")
    return gains[profile_indices]


def collect_expert_sequences(profiles, switch_profiles, gains, noise_seeds,
                             *, switch_gains=None, behavior_controller=None,
                             horizon=Rollouts.HORIZON, stride=4):
    """Collect BC/DAgger histories; expert labels follow a privileged S5 gain schedule."""
    Plant.validate_params(profiles)
    Plant.validate_params(switch_profiles)
    if profiles["K"].shape != switch_profiles["K"].shape:
        raise ValueError("switch profiles must match source profiles")
    if int(stride) != stride or stride < 1:
        raise ValueError("stride must be a positive integer")
    batch = Tuning.build_rollout_batch(profiles, noise_seeds, switch_params=switch_profiles)
    episode_gains = _expand_gains(gains, batch.profile_indices)
    if switch_gains is None:
        switch_episode_gains = episode_gains.copy()
    else:
        switch_episode_gains = _expand_gains(switch_gains, batch.profile_indices)
    teacher = C1IncrementalPID({name: episode_gains[:, index, :]
                                for index, name in enumerate(("kp", "ki", "kd"))})
    teacher.reset(len(batch.scenarios))
    if behavior_controller is not None:
        behavior_controller.reset(len(batch.scenarios))
    env = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                 horizon=horizon, switch_params=batch.switch_params)
    source_targets, source_masks, class_targets = normalized_parameter_targets(batch.params)
    if batch.switch_params is not None:
        switch_targets, switch_masks, switch_classes = normalized_parameter_targets(batch.switch_params)
    else:
        switch_targets, switch_masks, switch_classes = source_targets, source_masks, class_targets
    switched_episode = np.asarray([scenario == "S5" for scenario in batch.scenarios])
    history = np.zeros((env.batch, INPUT_CHANNELS, HISTORY), dtype=np.float32)
    histories, action_targets, parameter_targets, parameter_masks = [], [], [], []
    labels, quiet_masks, profile_indices, scenario_ids = [], [], [], []
    scenario_labels = np.asarray([Rollouts.SCENARIOS.index(name) for name in batch.scenarios], dtype=np.int64)
    for tick in range(env.horizon - 1):
        if tick == Rollouts.SWITCH_TICK and switched_episode.any():
            for index, name in enumerate(("kp", "ki", "kd")):
                teacher.gains[name][switched_episode] = switch_episode_gains[switched_episode, index, :]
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
        target = np.clip(teacher_request - applied_before,
                         -Plant.DU_MAX, Plant.DU_MAX) / Plant.DU_MAX
        if tick >= HISTORY - 1 and tick % int(stride) == 0:
            after_switch = (switched_episode if tick >= Rollouts.SWITCH_TICK
                            else np.zeros_like(switched_episode))
            params_target = np.where(after_switch[:, None, None], switch_targets, source_targets)
            params_mask = np.where(after_switch[:, None, None], switch_masks, source_masks)
            class_target = np.where(after_switch[:, None], switch_classes, class_targets)
            histories.append(history.copy())
            action_targets.append(target.astype(np.float32))
            parameter_targets.append(params_target.astype(np.float32))
            parameter_masks.append(params_mask.astype(np.float32))
            labels.append(class_target.astype(np.int64))
            quiet = ((np.asarray([scenario == "S4" for scenario in batch.scenarios])[:, None])
                     & (np.abs(error) <= 0.03))
            quiet_masks.append(quiet.astype(np.float32))
            profile_indices.append(batch.profile_indices.copy())
            scenario_ids.append(scenario_labels.copy())
    dataset = C1SequenceDataset(
        history=np.concatenate(histories, axis=0),
        action_target=np.concatenate(action_targets, axis=0),
        parameter_target=np.concatenate(parameter_targets, axis=0),
        parameter_mask=np.concatenate(parameter_masks, axis=0),
        class_target=np.concatenate(labels, axis=0),
        quiet_mask=np.concatenate(quiet_masks, axis=0),
        profile_index=np.concatenate(profile_indices, axis=0),
        scenario_id=np.concatenate(scenario_ids, axis=0),
    )
    dataset.validate()
    return dataset


def collect_dagger_sequences(profiles, switch_profiles, gains, switch_gains,
                             noise_seeds, policy, *, horizon=Rollouts.HORIZON,
                             stride=4):
    """Collect teacher labels on trajectories generated by the student policy."""
    if not hasattr(policy, "reset") or not hasattr(policy, "act"):
        raise TypeError("policy must implement reset(batch_size) and act(measured, reference, applied, tick)")
    return collect_expert_sequences(
        profiles, switch_profiles, gains, noise_seeds, switch_gains=switch_gains,
        behavior_controller=policy, horizon=horizon, stride=stride)


def sequence_dataset_sha256(dataset):
    dataset.validate()
    digest = hashlib.sha256()
    names = ("history", "action_target", "parameter_target", "parameter_mask",
             "class_target", "quiet_mask", "profile_index")
    if dataset.scenario_id is not None:
        names += ("scenario_id",)
    for name in names:
        value = np.ascontiguousarray(getattr(dataset, name))
        digest.update(name.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        with open(temporary, "r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _batch_tensors(dataset, indices, device):
    return (
        torch.as_tensor(dataset.history[indices], dtype=torch.float32, device=device),
        torch.as_tensor(dataset.action_target[indices], dtype=torch.float32, device=device),
        torch.as_tensor(dataset.parameter_target[indices], dtype=torch.float32, device=device),
        torch.as_tensor(dataset.parameter_mask[indices], dtype=torch.float32, device=device),
        torch.as_tensor(dataset.class_target[indices], dtype=torch.long, device=device),
        torch.as_tensor(dataset.quiet_mask[indices], dtype=torch.float32, device=device),
    )


def _dataset_loss(model, dataset, device, chunk_size=1024):
    model.eval()
    total = np.zeros(5, dtype=float)
    count = 0
    with torch.no_grad():
        for start in range(0, len(dataset), chunk_size):
            indices = np.arange(start, min(start + chunk_size, len(dataset)))
            batch = _batch_tensors(dataset, indices, device)
            loss, parts = c1_multitask_loss(model, *batch)
            weight = len(indices)
            total += weight * np.asarray([loss.item(), parts["action"].item(),
                                          parts["parameter"].item(), parts["class"].item(),
                                          parts["false_action"].item()])
            count += weight
    model.train()
    return (total / max(count, 1)).tolist()


def _process_memory_bytes():
    if os.name != "nt":
        return None
    try:
        import ctypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_bool
        process = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if ok else None
    except Exception:
        return None


def train_updates(model, dataset, *, updates, seed, run_directory, stage,
                  device="cpu", batch_size=128, learning_rate=1e-3,
                  validation_dataset=None, validation_every=100,
                  checkpoint_every=100, source_hashes=None, resume=False):
    """Run fixed supervised updates with atomic per-update telemetry and resumable checkpoints."""
    dataset.validate()
    if validation_dataset is not None:
        validation_dataset.validate()
    if int(updates) != updates or updates < 1 or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("updates and batch_size must be positive integers")
    if int(validation_every) != validation_every or validation_every < 1:
        raise ValueError("validation_every must be a positive integer")
    if int(checkpoint_every) != checkpoint_every or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
    if not np.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive and finite")
    device = torch.device(device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    rng = np.random.default_rng(int(seed))
    dataset_hash = sequence_dataset_sha256(dataset)
    source_hashes = source_hashes or {}
    source_manifest_hash = hashlib.sha256(
        json.dumps(source_hashes, sort_keys=True).encode("utf-8")).hexdigest()
    run_directory = Path(run_directory)
    update_directory = run_directory / f"{stage}_updates"
    update_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_directory / f"{stage}_latest.pt"
    start_update = 0
    if resume and checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if (checkpoint.get("seed") != int(seed)
                or checkpoint.get("dataset_sha256") != dataset_hash
                or checkpoint.get("source_hashes") != source_hashes):
            raise ValueError("resume checkpoint provenance does not match the requested run")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        start_update = int(checkpoint["update"])
        if start_update > updates:
            raise ValueError("resume checkpoint update exceeds the frozen training budget")
    model.train()
    started = time.perf_counter()
    latest = None
    for update in range(start_update + 1, int(updates) + 1):
        indices = rng.integers(0, len(dataset), size=int(batch_size))
        batch = _batch_tensors(dataset, indices, device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = c1_multitask_loss(model, *batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite C1 training loss at {stage} update {update}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        validation = None
        if validation_dataset is not None and update % validation_every == 0:
            validation = _dataset_loss(model, validation_dataset, device)
        record = {
            "stage": str(stage),
            "update": update,
            "seed": int(seed),
            "train_loss": float(loss.detach().item()),
            "action_loss": float(parts["action"].detach().item()),
            "parameter_loss": float(parts["parameter"].detach().item()),
            "class_loss": float(parts["class"].detach().item()),
            "false_action_loss": float(parts["false_action"].detach().item()),
            "validation_losses": validation,
            "elapsed_seconds": time.perf_counter() - started,
            "process_rss_bytes": _process_memory_bytes(),
            "cuda_allocated_bytes": (int(torch.cuda.memory_allocated(device))
                                     if device.type == "cuda" else 0),
            "dataset_sha256": dataset_hash,
            "source_manifest_sha256": source_manifest_hash,
        }
        _atomic_json(update_directory / f"update_{update:06d}.json", record)
        latest = record
        if update % checkpoint_every == 0 or update == updates:
            checkpoint = {
                "stage": str(stage),
                "update": update,
                "seed": int(seed),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "numpy_rng_state": rng.bit_generator.state,
                "dataset_sha256": dataset_hash,
                "source_hashes": source_hashes,
            }
            _atomic_checkpoint(checkpoint_path, checkpoint)
    return {"stage": str(stage), "seed": int(seed), "start_update": start_update,
            "final_update": int(updates), "latest_summary": latest,
            "checkpoint": str(checkpoint_path), "dataset_sha256": dataset_hash,
            "source_manifest_sha256": source_manifest_hash}


def c1_multitask_loss(model, history, action_target, parameter_target,
                      parameter_mask, class_target, quiet_mask) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Normalized BC, masked identification, class CE, and S4 quiet-action loss."""
    expected = (history.shape[0], Plant.N_X)
    if quiet_mask.shape != expected:
        raise ValueError(f"quiet_mask must have shape {expected}")
    action, parameter_prediction, class_logits = model.forward_all(history)
    action_loss = F.mse_loss(action, action_target)
    parameter_error = (parameter_prediction - parameter_target).square() * parameter_mask
    parameter_loss = parameter_error.sum() / parameter_mask.sum().clamp_min(1.0)
    class_loss = F.cross_entropy(class_logits.reshape(-1, N_CLASSES), class_target.reshape(-1))
    applied = history[:, 2 * Plant.N_X:, -1]
    next_action = applied + Plant.DU_MAX * action
    excess = F.relu(next_action.abs() - FALSE_ACTION_LIMIT) / FALSE_ACTION_LIMIT
    false_action_loss = ((excess.square() * quiet_mask).sum()
                         / quiet_mask.sum().clamp_min(1.0))
    total = (ACTION_LOSS_WEIGHT * action_loss
             + PARAMETER_LOSS_WEIGHT * parameter_loss
             + CLASS_LOSS_WEIGHT * class_loss
             + FALSE_ACTION_LOSS_WEIGHT * false_action_loss)
    return total, {"action": action_loss, "parameter": parameter_loss,
                   "class": class_loss, "false_action": false_action_loss}


def incremental_pid_parity(params, switch_params, gains, switch_gains, noise_seeds,
                           *, horizon=Rollouts.HORIZON, tolerance=1e-6):
    """Verify PID object and direct incremental equation under the same bounded rollout."""
    Plant.validate_params(params)
    Plant.validate_params(switch_params)
    gains = np.asarray(gains, dtype=float)
    switch_gains = np.asarray(switch_gains, dtype=float)
    if (gains.shape != (1, 3, Plant.N_X) or switch_gains.shape != gains.shape
            or not np.isfinite(gains).all() or not np.isfinite(switch_gains).all()):
        raise ValueError("parity gains must have finite shape (1, 3, 8)")
    batch = Tuning.build_rollout_batch(params, noise_seeds, switch_params=switch_params)
    env_pid = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                     horizon=horizon, switch_params=batch.switch_params)
    env_direct = Rollouts.C1Environment(batch.params, batch.scenarios, batch.noise_seeds,
                                        horizon=horizon, switch_params=batch.switch_params)
    episode_gains = _expand_gains(gains, batch.profile_indices)
    episode_switch_gains = _expand_gains(switch_gains, batch.profile_indices)
    controller = C1IncrementalPID({name: episode_gains[:, index, :]
                                   for index, name in enumerate(("kp", "ki", "kd"))})
    controller.reset(env_pid.batch)
    previous_error = np.zeros((env_pid.batch, Plant.N_X), dtype=float)
    previous_previous_error = np.zeros_like(previous_error)
    switched = np.asarray([scenario == "S5" for scenario in batch.scenarios])
    max_command_difference = 0.0
    for tick in range(env_pid.horizon - 1):
        if tick == Rollouts.SWITCH_TICK and switched.any():
            for index, name in enumerate(("kp", "ki", "kd")):
                controller.gains[name][switched] = episode_switch_gains[switched, index, :]
        measured = env_pid.measured[:, tick]
        reference = env_pid.reference[:, tick]
        applied = env_pid.applied_input.copy()
        error = measured - reference
        after_switch = (switched if tick >= Rollouts.SWITCH_TICK else np.zeros_like(switched))
        active_gains = {name: np.where(after_switch[:, None],
                                       episode_switch_gains[:, index, :],
                                       episode_gains[:, index, :])
                        for index, name in enumerate(("kp", "ki", "kd"))}
        direct_delta = (active_gains["kp"] * (error - previous_error)
                        + active_gains["ki"] * error
                        + active_gains["kd"] * (error - 2.0 * previous_error
                                                 + previous_previous_error))
        direct_request = applied + direct_delta
        pid_request = controller.act(measured, reference, applied, tick)
        max_command_difference = max(max_command_difference,
                                     float(np.max(np.abs(pid_request - direct_request))))
        env_pid.step(pid_request)
        env_direct.step(direct_request)
        previous_previous_error = previous_error.copy()
        previous_error = error.copy()
    iae_difference = float(np.abs(env_pid.true_error - env_direct.true_error).sum())
    passed = max_command_difference <= tolerance and iae_difference <= tolerance
    return {"status": "PASS" if passed else "FAIL",
            "max_command_difference": max_command_difference,
            "iae_difference": iae_difference,
            "tolerance": float(tolerance),
            "horizon": int(horizon)}
