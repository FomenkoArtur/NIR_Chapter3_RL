"""Train and validate the direct-gain history student from Part 5."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from step2_family import KINDS
from step3_data import STEPS

from . import evalkit
from .baselines import load_individual_reference, load_split, load_step5c_selected_cnn
from .evalkit import DT, PIDRegulator
from .part4c_core import bootstrap_summary, probe_candidates
from .run_part3b import SCENARIOS
from .student_v2 import (DirectGainEncoder, StudentController,
                         decode_signed_log_gains, encode_signed_log_gains,
                         history_windows, transform_windows)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
LEGACY_DATA_DIR = ROOT.parent / "ideal" / "data"
LABELS_PATH = RESULTS_DIR / "part_4a_cma_labels.npz"
PROBE_NAMES = ("current_probe", "stairs_a1_l20")
PROBE_SEEDS = (51_205_101, 51_205_102)
MODEL_SEEDS = (51_205_001, 51_205_002, 51_205_003)
BASE_SEED = 51_205_000
NOISE_SEED = 51_205_100
BOOTSTRAP_SEED = 20_261_217
NOISES = (0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
P3_THRESHOLDS = {0.005: 0.95, 0.01: 0.90, 0.02: 0.85}
UNCERTAINTY_GRID = (0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
SNAPSHOT_TICKS = np.asarray(
    [300, 550, 800, 1050, 1300, 1550, 1800, 2050, 2300, 2550, 2800, 2950],
    dtype=np.int32)
WARM_EPOCHS = 6
DAGGER_EPOCHS = 3
DAGGER_ROUNDS = 2
BATCH_SIZE = 256
LEARNING_RATE = 1.0e-3
MAX_LOG_STEP = 0.10
MAX_U_TRAIN = float(evalkit.MAX_U)
CHECKPOINT_BATCH_INTERVAL = 200


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(payload), ensure_ascii=False,
                                    indent=2), encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probe_signal(name: str) -> np.ndarray:
    signal = np.zeros(300, dtype=np.float32)
    if name == "current_probe":
        signal[:6] = 0.08
        return signal
    for candidate in probe_candidates():
        if candidate["name"] == name:
            if candidate["family"] != "stairs":
                raise ValueError(f"unexpected Part 5 probe family: {name}")
            return np.asarray(candidate["signal"], dtype=np.float32)
    raise KeyError(f"unknown fixed Part 5 probe: {name}")


def _load_train_and_labels() -> tuple[dict, np.ndarray, dict]:
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"individual CMA-ES labels missing: {LABELS_PATH}")
    objects = load_split(DATA_DIR / "v2_train.npz")
    with np.load(LABELS_PATH, allow_pickle=False) as archive:
        rows = archive["source_rows"].copy()
        gains = archive["gains"].astype(np.float64, copy=True)
        for field in ("kind", "K", "T", "omega_n", "zeta", "delay"):
            saved = archive[f"object_{field}"].copy()
            actual = np.asarray(objects[field])
            equal = (np.array_equal(saved, actual, equal_nan=True)
                     if np.issubdtype(actual.dtype, np.number)
                     else np.array_equal(saved, actual))
            if not equal:
                raise ValueError(f"CMA label object field mismatch: {field}")
        details = json.loads(str(archive["details_json"].item()))
    expected_rows = np.arange(len(objects["kind"]), dtype=np.int64)
    if not np.array_equal(rows, expected_rows):
        raise ValueError("CMA label order does not match v2_train row order")
    if gains.shape != (len(expected_rows), 3) or not np.isfinite(gains).all():
        raise ValueError("invalid or non-finite per-object CMA-ES gains")
    if not np.all(np.sign(gains) == np.sign(objects["K"][:, None])):
        raise ValueError("CMA-ES gain polarity disagrees with plant polarity")
    return objects, gains, details


def _episode_noise(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(count)
    noisy_count = count // 2
    sigma = np.zeros(count, dtype=np.float32)
    sigma[permutation[:noisy_count]] = rng.uniform(
        0.0, 0.03, size=noisy_count).astype(np.float32)
    noise = rng.normal(0.0, sigma[:, None], size=(count, STEPS)).astype(np.float32)
    return sigma, noise


def _collect_dataset(objects: dict, gains: np.ndarray, probe_name: str,
                     *, seed: int, models: list[nn.Module] | None = None,
                     input_scales: np.ndarray | None = None,
                     target_mean: np.ndarray | None = None,
                     target_scale: np.ndarray | None = None,
                     code_bounds: np.ndarray | None = None,
                     smoke: bool = False) -> dict:
    """Simulate shared-start plant batches and collect supervised history windows."""
    count = len(objects["kind"])
    probe = _probe_signal(probe_name)
    windows_parts, row_parts, tick_parts, profile_parts = [], [], [], []
    sigma_rows = []
    failed_episodes = 0
    started = time.perf_counter()

    for profile_index, profile in enumerate(SCENARIOS):
        sigma, noise = _episode_noise(count, seed + profile_index * 1009)
        sigma_rows.append(sigma)
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            if smoke:
                take = max(1, int(math.ceil(len(rows) * 0.05)))
                selected_rng = np.random.default_rng(seed + profile_index * 1009
                                                      + kind_index * 97)
                rows = np.sort(selected_rng.choice(rows, min(take, len(rows)),
                                                   replace=False))
            if not len(rows):
                continue
            plant = evalkit._make_plant(objects, rows, kind)
            local_count = len(rows)
            y_history = np.zeros((local_count, STEPS), dtype=np.float32)
            u_history = np.zeros_like(y_history)
            previous_error = np.zeros(local_count, dtype=float)
            derivative = np.zeros(local_count, dtype=float)
            integral = np.zeros(local_count, dtype=float)
            previous_command = np.zeros(local_count, dtype=float)
            gain_state = gains[rows].copy()
            encoded_state = encode_signed_log_gains(gain_state)
            initialized = models is None
            failed_at = np.full(local_count, STEPS + 1, dtype=np.int32)
            local_noise = noise[rows]

            for tick in range(STEPS):
                measured = plant.output() + local_noise[:, tick]
                y_history[:, tick] = measured
                reference, disturbance = evalkit.reference_signals(profile, tick)
                error = np.asarray(reference, dtype=float) - measured
                derivative = (0.90 * derivative
                              + 0.10 * (error - previous_error) / DT)
                previous_error = error.copy()
                integral += np.clip(error, -1.0e4, 1.0e4) * DT

                if tick < 300:
                    command = np.full(local_count, probe[tick], dtype=float)
                else:
                    if models is not None and (tick == 300 or tick % 50 == 0):
                        local_windows = history_windows(y_history, u_history, tick)
                        predicted, _ = _predict_normalized(
                            models, local_windows, input_scales, target_mean,
                            target_scale, code_bounds)
                        encoded = encode_signed_log_gains(predicted)
                        if not initialized:
                            gain_state = predicted
                            encoded_state = encoded
                            initialized = True
                        elif tick % 50 == 0:
                            limited = encoded_state + np.clip(
                                encoded - encoded_state, -MAX_LOG_STEP, MAX_LOG_STEP)
                            proposed = decode_signed_log_gains(limited)
                            old_command = (gain_state[:, 0] * error
                                           + gain_state[:, 1] * integral
                                           + gain_state[:, 2] * derivative)
                            valid = np.abs(proposed[:, 1]) > 1.0e-10
                            integral[valid] = np.clip(
                                (old_command[valid] - proposed[valid, 0] * error[valid]
                                 - proposed[valid, 2] * derivative[valid])
                                / proposed[valid, 1], -1.0e5, 1.0e5)
                            gain_state[valid] = proposed[valid]
                            encoded_state[valid] = limited[valid]
                    command = (gain_state[:, 0] * error
                               + gain_state[:, 1] * integral
                               + gain_state[:, 2] * derivative)
                    command = np.clip(command, -MAX_U_TRAIN, MAX_U_TRAIN)

                u_history[:, tick] = command
                previous_command = command.copy()
                next_y = plant.step(command + disturbance)
                catastrophic = (~np.isfinite(next_y) | (np.abs(next_y) > 1.0e4))
                new_failures = catastrophic & (failed_at > tick)
                if new_failures.any():
                    failed_at[new_failures] = tick
                    failed_episodes += int(new_failures.sum())
                    plant.state[new_failures] = 0.0
                    plant._u_history[new_failures] = 0.0

                if tick in SNAPSHOT_TICKS:
                    valid_rows = failed_at > tick
                    if valid_rows.any():
                        current = history_windows(y_history, u_history, tick)
                        windows_parts.append(current[valid_rows].astype(np.float16))
                        row_parts.append(rows[valid_rows].astype(np.int32))
                        tick_parts.append(np.full(int(valid_rows.sum()), tick,
                                                  dtype=np.int16))
                        profile_parts.append(np.full(int(valid_rows.sum()),
                                                     profile_index, dtype=np.int8))

    if not windows_parts:
        raise RuntimeError("no valid training windows were collected")
    windows = np.concatenate(windows_parts, axis=0)
    object_rows = np.concatenate(row_parts)
    result = {
        "windows": windows,
        "object_rows": object_rows,
        "ticks": np.concatenate(tick_parts),
        "profiles": np.concatenate(profile_parts),
        "noise_sigma_by_profile": np.stack(sigma_rows, axis=0),
        "failed_episodes": int(failed_episodes),
        "elapsed_seconds": float(time.perf_counter() - started),
        "window_count": int(len(windows)),
    }
    return result


def _predict_normalized(models: list[nn.Module], windows: np.ndarray,
                        input_scales: np.ndarray, target_mean: np.ndarray,
                        target_scale: np.ndarray,
                        code_bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transformed = transform_windows(windows, input_scales)
    device = next(models[0].parameters()).device
    batch = torch.as_tensor(transformed, dtype=torch.float32, device=device)
    predictions = []
    for model in models:
        model.eval()
        with torch.no_grad():
            outputs = model(batch).detach().cpu().numpy()
        predictions.append(outputs * target_scale + target_mean)
    encoded = np.stack(predictions, axis=0)
    uncertainty = np.max(np.std(encoded, axis=0), axis=1)
    encoded = np.clip(encoded, code_bounds[0][None, None, :],
                      code_bounds[1][None, None, :])
    physical = decode_signed_log_gains(encoded).mean(axis=0)
    return physical.astype(np.float64), uncertainty.astype(np.float32)


def _normalization(warm: dict, gains: np.ndarray) -> tuple:
    windows = warm["windows"].astype(np.float32)
    input_scales = np.quantile(np.abs(windows), 0.90, axis=(0, 2)).astype(np.float32)
    input_scales = np.maximum(input_scales, 1.0e-4)
    encoded = encode_signed_log_gains(gains)
    target_mean = encoded.mean(axis=0).astype(np.float32)
    target_scale = np.maximum(encoded.std(axis=0), 1.0e-3).astype(np.float32)
    code_bounds = np.stack((np.quantile(encoded, 0.005, axis=0),
                            np.quantile(encoded, 0.995, axis=0))).astype(np.float32)
    return input_scales, target_mean, target_scale, code_bounds


def _dataset_targets(dataset: dict, encoded_labels: np.ndarray) -> np.ndarray:
    return encoded_labels[dataset["object_rows"]]


def _train_epoch(model: nn.Module, optimizer, windows: np.ndarray,
                 object_rows: np.ndarray, encoded_labels: np.ndarray,
                 input_scales: np.ndarray, target_mean: np.ndarray,
                 target_scale: np.ndarray, *, seed: int,
                 device: torch.device, batch_size: int = BATCH_SIZE,
                 max_batches: int | None = None, start_batch: int = 0,
                 checkpoint_callback=None) -> dict:
    model.train()
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(windows))
    losses = []
    for batch_number, start in enumerate(range(0, len(order), batch_size)):
        if batch_number < start_batch:
            continue
        if max_batches is not None and batch_number >= max_batches:
            break
        indices = order[start:start + batch_size]
        x = windows[indices].astype(np.float32)
        x = np.arcsinh(x / input_scales[None, :, None])
        x_tensor = torch.as_tensor(x, dtype=torch.float32, device=device)
        y = (encoded_labels[object_rows[indices]] - target_mean) / target_scale
        y_tensor = torch.as_tensor(y, dtype=torch.float32, device=device)
        prediction = model(x_tensor)
        loss = nn.functional.smooth_l1_loss(prediction, y_tensor)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (checkpoint_callback is not None
                and (batch_number + 1) % CHECKPOINT_BATCH_INTERVAL == 0):
            checkpoint_callback(batch_number + 1)
    return {"mean_loss": float(np.mean(losses)) if losses else 0.0,
            "batches": len(losses), "start_batch": int(start_batch)}


def _model_parameter_report() -> dict:
    model = DirectGainEncoder()
    return {"trainable_parameters": int(sum(p.numel() for p in model.parameters()
                                               if p.requires_grad)),
            "architecture": "same 3-convolution / 128-hidden HistoryEncoder topology; 3 outputs"}


def _save_dataset(path: Path, dataset: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, windows=dataset["windows"], object_rows=dataset["object_rows"],
        ticks=dataset["ticks"], profiles=dataset["profiles"],
        noise_sigma_by_profile=dataset["noise_sigma_by_profile"],
        failed_episodes=np.asarray(dataset["failed_episodes"], dtype=np.int64),
        elapsed_seconds=np.asarray(dataset["elapsed_seconds"], dtype=np.float64))


def _load_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def _train_probe(objects: dict, gains: np.ndarray, probe_name: str, *,
                 smoke: bool = False, device: torch.device,
                 resume: bool = True) -> dict:
    probe_index = PROBE_NAMES.index(probe_name)
    output_dir = RESULTS_DIR / "part5" / probe_name
    output_dir.mkdir(parents=True, exist_ok=True)
    warm_path = output_dir / "warm_windows.npz"
    if warm_path.exists() and not smoke:
        warm = _load_dataset(warm_path)
    else:
        warm = _collect_dataset(objects, gains, probe_name,
                                seed=PROBE_SEEDS[probe_index],
                                smoke=smoke)
        _save_dataset(warm_path if not smoke else
                      RESULTS_DIR / f"part_5_smoke_{probe_name}.npz", warm)
    scales, target_mean, target_scale, code_bounds = _normalization(warm, gains)
    encoded_labels = encode_signed_log_gains(gains)
    count_full = len(warm["windows"])
    training_started = time.perf_counter()
    phase_epochs = (1,) if smoke else (WARM_EPOCHS,) + (DAGGER_EPOCHS,) * DAGGER_ROUNDS
    models = []
    optimizers = []
    for member_seed in MODEL_SEEDS:
        torch.manual_seed(member_seed)
        model = DirectGainEncoder().to(device)
        models.append(model)
        optimizers.append(torch.optim.Adam(model.parameters(), lr=LEARNING_RATE))

    resume_path = output_dir / "resume.pt"
    next_phase = next_member = next_epoch = next_batch = 0
    model_rows = [{"seed": seed, "epochs": []} for seed in MODEL_SEEDS]
    if resume and not smoke and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        scales = state["input_scales"]
        target_mean = state["target_mean"]
        target_scale = state["target_scale"]
        code_bounds = state["code_bounds"]
        next_phase = int(state["next_phase"])
        next_member = int(state["next_member"])
        next_epoch = int(state["next_epoch"])
        model_rows = state.get("model_rows", model_rows)
        for index, model in enumerate(models):
            model.load_state_dict(state["models"][index])
            optimizers[index].load_state_dict(state["optimizers"][index])

    batch_resume_path = output_dir / "resume_batch.pt"

    def save_resume(phase: int, member: int, epoch: int,
                    batch: int = 0) -> None:
        torch.save({"models": [model.state_dict() for model in models],
                    "optimizers": [optimizer.state_dict()
                                   for optimizer in optimizers],
                    "next_phase": phase, "next_member": member,
                    "next_epoch": epoch, "next_batch": batch,
                    "input_scales": scales,
                    "target_mean": target_mean, "target_scale": target_scale,
                    "code_bounds": code_bounds, "model_rows": model_rows},
                   resume_path)

    if resume and not smoke and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        batch_state = (torch.load(batch_resume_path, map_location=device,
                                  weights_only=False)
                       if batch_resume_path.exists() else None)
        if (batch_state is not None
                and (batch_state["phase"], batch_state["member"], batch_state["epoch"])
                == (next_phase, next_member, next_epoch)):
            models[next_member].load_state_dict(batch_state["model"])
            optimizers[next_member].load_state_dict(batch_state["optimizer"])
            next_batch = int(batch_state["next_batch"])
        elif batch_resume_path.exists():
            batch_resume_path.unlink()
    elif not smoke:
        save_resume(0, 0, 0, 0)

    previous_datasets = [warm]
    for phase_index in range(next_phase, len(phase_epochs)):
        if phase_index == 0:
            dataset = warm
        else:
            dagger_index = phase_index
            previous_datasets = [warm]
            for completed_round in range(1, dagger_index):
                previous_path = output_dir / f"dagger_{completed_round}_windows.npz"
                if not previous_path.exists():
                    raise FileNotFoundError(
                        f"missing replay source required to resume: {previous_path}")
                previous_datasets.append(_load_dataset(previous_path))
            dagger_path = output_dir / f"dagger_{dagger_index}_windows.npz"
            if dagger_path.exists():
                dagger_data = _load_dataset(dagger_path)
            else:
                dagger_data = _collect_dataset(
                    objects, gains, probe_name,
                    seed=PROBE_SEEDS[probe_index] + dagger_index * 100_000,
                    models=models, input_scales=scales,
                    target_mean=target_mean, target_scale=target_scale,
                    code_bounds=code_bounds)
                _save_dataset(dagger_path, dagger_data)
            previous_datasets.append(dagger_data)
            mixed_path = output_dir / f"dagger_{dagger_index}_replay.npz"
            if mixed_path.exists():
                dataset = _load_dataset(mixed_path)
            else:
                rng = np.random.default_rng(
                    PROBE_SEEDS[probe_index] + dagger_index * 1000)
                prior_windows = np.concatenate(
                    [item["windows"] for item in previous_datasets[:-1]], axis=0)
                prior_rows = np.concatenate(
                    [item["object_rows"] for item in previous_datasets[:-1]])
                replay_count = min(len(dagger_data["windows"]),
                                   len(prior_windows))
                selected_rows = rng.choice(len(prior_windows), replay_count,
                                           replace=False)
                dataset = {
                    "windows": np.concatenate((dagger_data["windows"],
                                                prior_windows[selected_rows]), axis=0),
                    "object_rows": np.concatenate((dagger_data["object_rows"],
                                                    prior_rows[selected_rows])),
                }
                np.savez_compressed(mixed_path, windows=dataset["windows"],
                                    object_rows=dataset["object_rows"])

        start_member = next_member if phase_index == next_phase else 0
        for member_index in range(start_member, len(models)):
            start_epoch = (next_epoch if phase_index == next_phase
                           and member_index == start_member else 0)
            for epoch in range(start_epoch, phase_epochs[phase_index]):
                member_seed = MODEL_SEEDS[member_index]
                started = time.perf_counter()

                def save_batch_checkpoint(next_batch_index: int) -> None:
                    torch.save({"model": models[member_index].state_dict(),
                                "optimizer": optimizers[member_index].state_dict(),
                                "phase": phase_index, "member": member_index,
                                "epoch": epoch,
                                "next_batch": next_batch_index},
                               batch_resume_path)

                resume_batch = (next_batch if phase_index == next_phase
                                and member_index == start_member
                                and epoch == start_epoch else 0)
                metrics = _train_epoch(
                    models[member_index], optimizers[member_index],
                    dataset["windows"], dataset["object_rows"], encoded_labels,
                    scales, target_mean, target_scale,
                    seed=member_seed + phase_index * 1000 + epoch,
                    device=device, start_batch=resume_batch,
                    checkpoint_callback=(save_batch_checkpoint
                                         if not smoke else None))
                metrics.update({"seconds": float(time.perf_counter() - started),
                                "phase": phase_index, "epoch": epoch + 1})
                model_rows[member_index]["epochs"].append(metrics)
                checkpoint = output_dir / (
                    f"member_{member_index + 1}_phase_{phase_index}_epoch_{epoch + 1}.pt")
                torch.save({"model": models[member_index].state_dict(),
                            "optimizer": optimizers[member_index].state_dict(),
                            "model_seed": member_seed, "phase": phase_index,
                            "epoch": epoch + 1, "input_scales": scales,
                            "target_mean": target_mean,
                            "target_scale": target_scale,
                            "code_bounds": code_bounds}, checkpoint)
                if epoch + 1 < phase_epochs[phase_index]:
                    resume_position = (phase_index, member_index, epoch + 1, 0)
                elif member_index + 1 < len(models):
                    resume_position = (phase_index, member_index + 1, 0, 0)
                else:
                    resume_position = (phase_index + 1, 0, 0, 0)
                save_resume(*resume_position)
                if batch_resume_path.exists():
                    batch_resume_path.unlink()
                _write_json(RESULTS_DIR / "part_5_progress.json", {
                    "probe": probe_name, "member": member_index + 1,
                    "phase": phase_index, "epoch": epoch + 1,
                    "loss": metrics["mean_loss"],
                    "elapsed_seconds": time.perf_counter() - training_started,
                    "v2_test_opened": False,
                })
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        next_member = 0
        next_epoch = 0
        next_batch = 0

    ensemble_path = output_dir / "ensemble.pt"
    torch.save({"models": [model.cpu().state_dict() for model in models],
                "model_seeds": MODEL_SEEDS,
                "input_scales": scales, "target_mean": target_mean,
                "target_scale": target_scale, "code_bounds": code_bounds,
                "probe_name": probe_name}, ensemble_path)
    training_record = {
        "probe": probe_name,
        "training_seconds": float(time.perf_counter() - training_started),
        "warm_window_count": int(count_full),
        "model_rows": model_rows,
        "model_seeds": list(MODEL_SEEDS),
        "checkpoint": str(ensemble_path.relative_to(ROOT)),
        "training_complete": not smoke,
        "device": str(device),
    }
    _write_json(output_dir / "training.json", training_record)
    return {
        "probe": probe_name, "models": models,
        "input_scales": scales, "target_mean": target_mean,
        "target_scale": target_scale, "code_bounds": code_bounds,
        "checkpoint": str(ensemble_path.relative_to(ROOT)),
        "model_rows": model_rows,
        "warm_window_count": int(count_full),
        "training_seconds": training_record["training_seconds"],
        "smoke": bool(smoke),
        "device": str(device),
    }


def _load_ensemble(probe_name: str, *, device: torch.device) -> dict:
    path = RESULTS_DIR / "part5" / probe_name / "ensemble.pt"
    if not path.exists():
        raise FileNotFoundError(f"trained checkpoint missing: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    models = []
    for state in payload["models"]:
        model = DirectGainEncoder().to(device)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    payload["models"] = models
    payload["checkpoint"] = path
    return payload


def _cluster_fraction(values: np.ndarray, objects: dict,
                      rows: np.ndarray | None = None) -> dict:
    return bootstrap_summary(np.asarray(values, dtype=float), objects,
                             statistic="fraction", seed=BOOTSTRAP_SEED,
                             rows=rows)


def _noise_seed(split_index: int, noise_index: int,
                profile_index: int) -> int:
    return NOISE_SEED + split_index * 10_000 + noise_index * 100 + profile_index


def _stratified_smoke_subset(objects: dict, seed: int) -> tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    selected = []
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if kind == "sign":
            for polarity in (-1, 1):
                polarity_rows = rows[np.sign(objects["K"][rows]) == polarity]
                if polarity_rows.size:
                    selected.append(int(rng.choice(polarity_rows)))
        elif rows.size:
            take = max(1, int(math.ceil(0.05 * len(rows))))
            selected.extend(rng.choice(rows, min(take, len(rows)),
                                       replace=False).tolist())
    selected_rows = np.asarray(sorted(selected), dtype=np.int64)
    subset = {key: (value[selected_rows] if isinstance(value, np.ndarray)
                    and value.ndim > 0 and len(value) == len(objects["kind"])
                    else value)
              for key, value in objects.items()}
    return subset, selected_rows


def _evaluate_controller(controller, objects: dict, split: str,
                         noise: float, noise_index: int, probe_signal: np.ndarray,
                         *, controller_name: str) -> dict:
    split_index = ("v2_val", "v2_valb").index(split)
    by_profile = {}
    for profile_index, profile in enumerate(SCENARIOS):
        result = evalkit.evaluate_profile(
            controller, objects, profile, noise_std=noise,
            seed=_noise_seed(split_index, noise_index, profile_index),
            probe_signal=probe_signal)
        by_profile[profile] = {"settled": result["settled"], "iae": result["iae"]}
    return by_profile


def _summarize_success(profile_results: dict, objects: dict) -> dict:
    profile_names = tuple(SCENARIOS)
    settled_matrix = np.column_stack([profile_results[name]["settled"]
                                      for name in profile_names])
    summary = {"by_kind": {},
               "overall": _cluster_fraction(settled_matrix.mean(axis=1), objects)}
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        summary["by_kind"][kind] = _cluster_fraction(
            settled_matrix[rows].mean(axis=1), objects, rows)
    summary["profile_settled"] = settled_matrix
    summary["profile_iae"] = {
        name: profile_results[name]["iae"] for name in profile_names}
    return summary


def _p2_cells(student_results: dict, pid_results: dict,
              objects: dict) -> list[dict]:
    cells = []
    for profile in SCENARIOS:
        student = student_results[profile]
        pid = pid_results[profile]
        common = np.asarray(student["settled"] & pid["settled"], dtype=bool)
        for kind in KINDS:
            rows = np.flatnonzero(objects["kind"] == kind)
            eligible = rows[common[rows]]
            ratios = (student["iae"][eligible] / np.maximum(pid["iae"][eligible], 1e-12))
            result = bootstrap_summary(ratios, objects, statistic="median",
                                       seed=BOOTSTRAP_SEED + len(cells),
                                       rows=eligible)
            cells.append({"profile": profile, "kind": kind,
                          "common_stabilized_objects": int(len(eligible)),
                          "ratio": result,
                          "passes_p2": bool(result["estimate"] is not None
                                            and result["estimate"] <= 1.30
                                            and result["ci95"][1] <= 1.50)})
    return cells


def _legacy_source_curves() -> dict:
    source_path = RESULTS_DIR / "part_4c.json"
    if not source_path.exists():
        return {"source": str(source_path), "available": False}
    source = json.loads(source_path.read_text(encoding="utf-8"))
    curves = source.get("stabilization_curve")
    return {"source": str(source_path.relative_to(ROOT)),
            "sha256": _sha256(source_path), "available": curves is not None,
            "curves": curves}


def _select_threshold(validation_results: dict, threshold_order: list[float],
                      canonical_clean: dict) -> dict:
    baseline = canonical_clean["v2_val"]
    candidates = []
    for threshold in threshold_order:
        result = validation_results[threshold]
        clean_ok = True
        for kind in KINDS:
            candidate_rate = result["clean"]["by_kind"][kind]["estimate"]
            base_rate = baseline["by_kind"][kind]["estimate"]
            if candidate_rate is None or base_rate is None or candidate_rate < base_rate - 0.01:
                clean_ok = False
        if result["clean"]["overall"]["estimate"] < baseline["overall"]["estimate"] - 0.01:
            clean_ok = False
        one_percent = result["noise_1"]["by_kind"]
        score = min(one_percent[kind]["estimate"] for kind in KINDS)
        candidates.append({"threshold": float(threshold), "clean_ok": clean_ok,
                           "minimum_kind_rate_at_1pct": float(score),
                           "fallback_fraction": result["noise_1"]["fallback_fraction"]["estimate"]})
    admissible = [row for row in candidates if row["clean_ok"]]
    pool = admissible or candidates
    selected = max(pool, key=lambda row: (
        row["minimum_kind_rate_at_1pct"], -row["fallback_fraction"],
        -row["threshold"]))
    return {"selected_threshold": selected["threshold"],
            "selection_rule": "v2_val only; clean floor then max min-kind 1% rate; lower fallback share tie-break",
            "clean_floor_met": selected["clean_ok"], "scores": candidates}


def _evaluate_student(validation: dict, ensemble: dict, *, split: str,
                      probe_name: str, threshold: float,
                      mode: str, noise: float, noise_index: int,
                      device: torch.device) -> dict:
    objects = validation[split]
    controller = StudentController(
        ensemble["models"], ensemble["input_scales"], ensemble["target_mean"],
        ensemble["target_scale"], ensemble["code_bounds"], mode=mode,
        uncertainty_threshold=threshold, use_fallback=True,
        max_log_step=MAX_LOG_STEP, device=device)
    results = _evaluate_controller(controller, objects, split, noise,
                                   noise_index, _probe_signal(probe_name),
                                   controller_name=probe_name)
    summary = _summarize_success(results, objects)
    controller_stats = controller.summary()
    fallback_by_object = controller_stats.pop(
        "fallback_episode_fraction_by_object")
    summary["fallback_fraction"] = _cluster_fraction(
        fallback_by_object, objects)
    summary["controller_stats"] = controller_stats
    summary["raw"] = results
    return summary


def _validation_thresholds(validation: dict, ensembles: dict,
                           device: torch.device) -> dict:
    result = {}
    canonical, canonical_details = load_step5c_selected_cnn(LEGACY_DATA_DIR)
    for probe_name, ensemble in ensembles.items():
        canonical_clean = {}
        for split, objects in validation.items():
            canonical_results = _evaluate_controller(
                canonical, objects, split, 0.0, NOISES.index(0.0),
                _probe_signal(probe_name), controller_name="canonical_cnn")
            canonical_clean[split] = _summarize_success(canonical_results, objects)
        result[probe_name] = {"canonical_clean": canonical_clean,
                              "canonical_details": canonical_details}
        threshold_results = {}
        for threshold in UNCERTAINTY_GRID:
            threshold_results[threshold] = {}
            for label, noise, noise_index in (("clean", 0.0, NOISES.index(0.0)),
                                              ("noise_1", 0.01, NOISES.index(0.01))):
                evaluated = _evaluate_student(
                    validation, ensemble, split="v2_val", probe_name=probe_name,
                    threshold=threshold, mode="adaptive", noise=noise,
                    noise_index=noise_index, device=device)
                threshold_results[threshold][label] = evaluated
        result[probe_name]["threshold_selection"] = _select_threshold(
            threshold_results, list(UNCERTAINTY_GRID), canonical_clean)
        result[probe_name]["threshold_validation_metrics"] = threshold_results
    return result


def _run_validation(*, device: torch.device, smoke: bool = False) -> dict:
    validation_full = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")}
    validation_rows = {}
    validation = {}
    for split_index, (split, objects) in enumerate(validation_full.items()):
        if smoke:
            validation[split], validation_rows[split] = _stratified_smoke_subset(
                objects, BASE_SEED + 9000 + split_index)
        else:
            validation[split] = objects
            validation_rows[split] = np.arange(len(objects["kind"]), dtype=np.int64)
    ensembles = {name: _load_ensemble(name, device=device)
                 for name in PROBE_NAMES}
    threshold_results = _validation_thresholds(validation, ensembles, device)
    selected_thresholds = {
        name: threshold_results[name]["threshold_selection"]["selected_threshold"]
        for name in PROBE_NAMES}
    pid_by_split = {
        split: load_individual_reference(DATA_DIR / f"{split}_pid_reference.npz")[0]
        [validation_rows[split]]
        for split in validation}
    outcomes = {}
    all_started = time.perf_counter()
    noises = (0.0, 0.005, 0.01, 0.02) if smoke else NOISES
    for probe_name, ensemble in ensembles.items():
        outcomes[probe_name] = {}
        threshold = selected_thresholds[probe_name]
        for mode in ("frozen", "adaptive"):
            outcomes[probe_name][mode] = {}
            for split in validation:
                outcomes[probe_name][mode][split] = {}
                for noise in noises:
                    noise_index = NOISES.index(noise)
                    student = _evaluate_student(
                        validation, ensemble, split=split, probe_name=probe_name,
                        threshold=threshold, mode=mode, noise=noise,
                        noise_index=noise_index, device=device)
                    outcomes[probe_name][mode][split][noise] = student
                    if noise == 0.0:
                        pid_controller = PIDRegulator(pid_by_split[split])
                        pid_raw = _evaluate_controller(
                            pid_controller, validation[split], split, 0.0,
                            noise_index, _probe_signal(probe_name),
                            controller_name="individual_pid")
                        student["p2_cells"] = _p2_cells(
                            student["raw"], pid_raw, validation[split])
                        student["pid_clean"] = _summarize_success(
                            pid_raw, validation[split])
                    del student["raw"]

    selected = _choose_final_candidate(outcomes, threshold_results)
    return {
        "threshold_selection": {
            name: threshold_results[name]["threshold_selection"]
            for name in PROBE_NAMES},
        "threshold_search_detail": {
            name: {str(key): {
                label: {k: v for k, v in summary.items() if k != "raw"}
                for label, summary in val.items()}
                for key, val in threshold_results[name]["threshold_validation_metrics"].items()}
            for name in PROBE_NAMES},
        "outcomes": outcomes,
        "canonical_cnn": {
            "details": threshold_results[PROBE_NAMES[0]]["canonical_details"],
            "selection_sha256": _sha256(LEGACY_DATA_DIR / "step5c_selection.json"),
        },
        "selected": selected,
        "elapsed_seconds": time.perf_counter() - all_started,
        "smoke": smoke,
        "v2_test_opened": False,
        "prereg_changed": False,
        "amendment_2_changed": False,
    }


def _choose_final_candidate(outcomes: dict, threshold_results: dict) -> dict:
    candidates = []
    for probe_name, modes in outcomes.items():
        threshold = threshold_results[probe_name]["threshold_selection"]["selected_threshold"]
        for mode, splits in modes.items():
            clean_pass = True
            rates_at_one = []
            fallback = []
            p2_worst = 0.0
            for split, noise_rows in splits.items():
                clean = noise_rows[0.0]
                canonical = threshold_results[probe_name]["canonical_clean"][split]
                for kind in KINDS:
                    rate = clean["by_kind"][kind]["estimate"]
                    reference = canonical["by_kind"][kind]["estimate"]
                    clean_pass &= (rate is not None and reference is not None
                                   and rate >= reference - 0.01)
                clean_pass &= (clean["overall"]["estimate"]
                               >= canonical["overall"]["estimate"] - 0.01)
                one_percent = noise_rows[0.01]
                rates_at_one.extend(one_percent["by_kind"][kind]["estimate"]
                                    for kind in KINDS)
                fallback.append(one_percent["fallback_fraction"]["estimate"])
                p2_worst = max(p2_worst, max(
                    (cell["ratio"]["estimate"] or 0.0
                     for cell in clean.get("p2_cells", [])), default=0.0))
            candidates.append({
                "probe": probe_name, "mode": mode, "threshold": threshold,
                "clean_floor_met": bool(clean_pass),
                "minimum_kind_stabilization_1pct": float(min(rates_at_one)),
                "fallback_fraction_1pct_mean": float(np.mean(fallback)),
                "worst_cell_p2_ratio": float(p2_worst),
            })
    feasible = [row for row in candidates if row["clean_floor_met"]]
    pool = feasible or candidates
    winner = max(pool, key=lambda row: (
        row["minimum_kind_stabilization_1pct"],
        -row["fallback_fraction_1pct_mean"], -row["worst_cell_p2_ratio"]))
    winner["selection_note"] = ("clean floor satisfied" if feasible
                                else "no candidate satisfied clean floor; report best observed, no valid winner")
    return {"winner": winner, "all_candidates": candidates,
            "valid_winner": bool(feasible)}


def _extract_report_section(markdown: str, heading: str) -> str:
    lines = markdown.splitlines()
    try:
        start = lines.index(heading)
    except ValueError:
        return f"{heading}\n\nРаздел отсутствует в исходном отчёте Части 4в."
    level = len(heading) - len(heading.lstrip("#"))
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if lines[index].startswith("#" * level + " "):
            end = index
            break
    return "\n".join(lines[start:end]).strip()


def _save_report(result: dict, train_details: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = result["outcomes"]
    training_seconds = train_details.get("training_seconds")
    training_time_text = (f"{training_seconds:.1f} с" if training_seconds is not None
                          else "не установлен по всем probe")
    recorded_epoch_seconds = train_details.get("recorded_epoch_seconds")
    epoch_time_text = (f"{recorded_epoch_seconds:.1f} с"
                       if recorded_epoch_seconds is not None else "не измерено")
    lines = [
        "# Отчёт Части 5",
        "",
        "## Простыми словами",
        "",
        "Выполнена оценка прямой CNN-регрессии трёх подписанных log-gains PID по истории входа и выхода. Обучение использовало индивидуальные CMA-ES метки для объектов `v2_train`, истории нескольких моментов эпизода и шумовые траектории; затем два DAgger-раунда собрали данные под управлением ансамбля учеников. Сравнены замороженная настройка на такте 300 и обновления каждые 50 тактов с ограничением шага и переносом интегратора без скачка. Резервный ПИ включается только по disagreement и сигнальному признаку истории, без доступа к метке типа объекта. Все приведённые результаты относятся к `v2_val` и `v2_valb`, а не к запечатанному тесту. Провалы prereg-критериев отражены без изменения порогов.",
        "",
        "## Правило выбора и обучение",
        "",
        f"- Выбранный вариант: `{result['selected']['winner']['probe']}`, режим `{result['selected']['winner']['mode']}`, порог disagreement `{result['selected']['winner']['threshold']:.2f}`; допустимый победитель: **{result['selected']['valid_winner']}**.",
        f"- Условие чистого validation floor: {result['selected']['winner']['clean_floor_met']}; минимум стабилизации по типам при шуме 1%: {result['selected']['winner']['minimum_kind_stabilization_1pct']:.3f}.",
        f"- Тренировочные данные: CMA labels `{train_details['label_source']}`, shape `{train_details['label_shape']}`, signed-log1p targets; использованы probe seeds `{train_details['probe_seeds']}` и ensemble seeds `{train_details['model_seeds']}`.",
        f"- Обучение: wall-clock {training_time_text}; сумма записанных секунд эпох {epoch_time_text} (не включает генерацию rollouts); validation занял {result.get('elapsed_seconds', 0.0):.1f} с. Все checkpoint-этапы подтверждены: {train_details.get('training_complete', False)}.",
        "",
        "## Сравнение P1/P3 по split, конфигурации и шуму",
        "",
        "| Проба | Режим | Split | Шум σy | Overall [95% ДИ] | unstable | oscillatory | sign | PI резерв |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    part4c_path = REPORTS_DIR / "part_4c.md"
    if part4c_path.exists():
        source = part4c_path.read_text(encoding="utf-8")
        excerpts = [
            "## Перенесённые исходные таблицы Части 4в",
            "",
            "Следующие таблицы дословно взяты из отчёта Части 4в; они являются ранее полученными диагностическими данными, а не переоценкой в Части 5.",
            "",
        ]
        for heading in (
                "## 0. Исходная стабилизация по типам и резервный ПИ",
                "## Дополнительная шумовая кривая",
                "## 1. Ошибка идентификации: медиана, p90 и допуск",
                "## 2. Fisher/CRLB текущей пробы",
                "## 3б. Полный sweep пробных сигналов",
                "## 5б. Полный замкнутый контур: P1/P3 и сравнение"):
            excerpts.extend([_extract_report_section(source, heading), ""])
        lines[5:5] = excerpts
    for probe_name, modes in rows.items():
        for mode, splits in modes.items():
            for split, noises in splits.items():
                for noise, summary in noises.items():
                    def fmt(row):
                        if row["estimate"] is None:
                            return "не измерено"
                        return f"{100*row['estimate']:.1f}% [{100*row['ci95'][0]:.1f}; {100*row['ci95'][1]:.1f}]"
                    by_kind = summary["by_kind"]
                    lines.append(
                        f"| `{probe_name}` | `{mode}` | `{split}` | {100*noise:.2f}% | "
                        f"{fmt(summary['overall'])} | {fmt(by_kind['unstable'])} | "
                        f"{fmt(by_kind['oscillatory'])} | {fmt(by_kind['sign'])} | "
                        f"{fmt(summary['fallback_fraction'])} |")
    lines.extend(["", "### Проверка prereg-порогов P1 и P3", "",
                  "| Проба | Режим | Split | Критерий | Результат с 95% ДИ | Порог | Статус |",
                  "|---|---|---|---|---:|---:|---|"])
    for probe_name, modes in rows.items():
        for mode, splits in modes.items():
            for split, noises in splits.items():
                clean = noises[0.0]
                p1_ok = (clean["overall"]["estimate"] is not None
                         and clean["overall"]["estimate"] >= 0.97
                         and all(clean["by_kind"][kind]["estimate"] is not None
                                 and clean["by_kind"][kind]["estimate"] >= 0.95
                                 for kind in KINDS))
                p1_rows = [("P1 total", clean["overall"], 0.97)]
                p1_rows.extend((f"P1 {kind}", clean["by_kind"][kind], 0.95)
                               for kind in KINDS)
                for label, summary, threshold in p1_rows:
                    value = summary["estimate"]
                    interval = summary["ci95"]
                    status = ("выполнен" if value is not None and value >= threshold
                              else "не выполнен")
                    lines.append(
                        f"| `{probe_name}` | `{mode}` | `{split}` | {label} | "
                        f"{100*value:.1f}% [{100*interval[0]:.1f}; {100*interval[1]:.1f}] | "
                        f"≥{100*threshold:.0f}% | {status} |")
                for noise, threshold in P3_THRESHOLDS.items():
                    summary = noises[noise]["overall"]
                    value, interval = summary["estimate"], summary["ci95"]
                    status = "выполнен" if value >= threshold else "не выполнен"
                    lines.append(
                        f"| `{probe_name}` | `{mode}` | `{split}` | P3 при σy={100*noise:.1f}% | "
                        f"{100*value:.1f}% [{100*interval[0]:.1f}; {100*interval[1]:.1f}] | "
                        f"≥{100*threshold:.0f}% | {status} |")
    lines.extend(["", "## P2: отношение IAE к индивидуальному PID при нулевом шуме", "",
                  "| Проба | Режим | Split | Профиль | Тип | N общих settled | Медиана [95% ДИ] | P2 |",
                  "|---|---|---|---|---|---:|---:|---|"])
    for probe_name, modes in rows.items():
        for mode, splits in modes.items():
            for split, noises in splits.items():
                for cell in noises[0.0].get("p2_cells", []):
                    ratio = cell["ratio"]
                    interval = ("не измерено" if ratio["estimate"] is None else
                                f"{ratio['estimate']:.3f} [{ratio['ci95'][0]:.3f}; {ratio['ci95'][1]:.3f}]")
                    lines.append(
                        f"| `{probe_name}` | `{mode}` | `{split}` | `{cell['profile']}` | "
                        f"`{cell['kind']}` | {cell['common_stabilized_objects']} | {interval} | "
                        f"{'да' if cell['passes_p2'] else 'нет'} |")
    lines.extend(["", "## Неопределённость, ограничения и вывод", "",
                  "- Порог disagreement выбран на `v2_val` по сетке из протокола; `v2_valb` использован только как подтверждающий split.",
                  "- Доля PI-резерва включает только переключения по measured-history detector; это не oracle-распознавание типа.",
                  "- P1: исходный порог — суммарно ≥97% и ≥95% в каждом типе при чистом сигнале. P3: ≥95/90/85% при σy=0.5/1/2%. Точные итоги по таблице validation не являются результатом на финальном тесте.",
                  "- Максимальный остаток applied-command при bumpless-переходе, число пропусков обновлений и maximum log step записаны в JSON по каждому условию.",
                  "", "## Источники и команды", "",
                  "- Исходные диагностические таблицы Части 4в: `ideal_v2/reports/part_4c.md`; итоговые машиночитаемые результаты — `ideal_v2/results/part_5.json`.",
                  "- Протокол до эксперимента: `ideal_v2/reports/part_5_protocol.md`.",
                  "- `v2_test_opened=false`; `PREREG.md` и `PREREG_AMENDMENT_2.md` не изменялись.", ""])
    (REPORTS_DIR / "part_5.md").write_text("\n".join(lines), encoding="utf-8")


def _smoke(objects: dict, gains: np.ndarray, details: dict,
           *, device: torch.device) -> dict:
    started = time.perf_counter()
    probe_name = PROBE_NAMES[0]
    warm = _collect_dataset(objects, gains, probe_name,
                            seed=BASE_SEED, smoke=True)
    scales, target_mean, target_scale, code_bounds = _normalization(warm, gains)
    encoded = encode_signed_log_gains(gains)
    model = DirectGainEncoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    before = time.perf_counter()
    train_metrics = _train_epoch(
        model, optimizer, warm["windows"], warm["object_rows"], encoded,
        scales, target_mean, target_scale, seed=MODEL_SEEDS[0],
        device=device)
    epoch_seconds = time.perf_counter() - before
    full_windows_per_epoch = len(gains) * len(SCENARIOS) * len(SNAPSHOT_TICKS)
    smoke_batches = max(1, math.ceil(len(warm["windows"]) / BATCH_SIZE))
    projected_full_epoch = epoch_seconds * full_windows_per_epoch / max(1, len(warm["windows"]))
    projected_training = projected_full_epoch * 3 * (
        WARM_EPOCHS + DAGGER_EPOCHS * DAGGER_ROUNDS) * 2.7 * 2
    # 2.7 estimates the two replay-mixed rounds' average sample multiplier.
    result = {
        "task": "Part 5 direct-gain student smoke and CPU budget",
        "smoke": True, "probe": probe_name,
        "train_objects_smoke": int(len(np.unique(warm["object_rows"]))),
        "smoke_windows": int(len(warm["windows"])),
        "full_warm_windows_per_probe": int(full_windows_per_epoch),
        "smoke_train_epoch_seconds": float(epoch_seconds),
        "smoke_batches_full": int(smoke_batches),
        "estimated_full_warm_epoch_seconds": float(projected_full_epoch),
        "estimated_total_training_seconds_both_probes_three_members": float(projected_training),
        "estimated_training_under_two_hours": bool(projected_training < 7200),
        "dataset_generation_seconds_smoke": float(warm["elapsed_seconds"]),
        "dataset_generation_estimate_both_probes_seconds": float(
            warm["elapsed_seconds"] * (len(gains) / max(1, len(np.unique(warm["object_rows"]))))
            * 2 * (1 + DAGGER_ROUNDS)),
        "train_metrics": train_metrics,
        "failed_episodes_smoke": warm["failed_episodes"],
        "label_details": details,
        "model_parameters": _model_parameter_report(),
        "device": str(device), "elapsed_seconds": time.perf_counter() - started,
        "v2_test_opened": False, "prereg_changed": False,
        "amendment_2_changed": False,
    }
    _write_json(RESULTS_DIR / "part_5_smoke.json", result)
    return result


def _inspect_training_artifacts() -> dict:
    report = {}
    for probe_name in PROBE_NAMES:
        directory = RESULTS_DIR / "part5" / probe_name
        resume_path = directory / "resume.pt"
        artifact = {
            "ensemble_exists": (directory / "ensemble.pt").exists(),
            "resume_exists": resume_path.exists(),
            "member_checkpoint_count": len(list(directory.glob("member_*_phase_*_epoch_*.pt"))),
            "warm_dataset_exists": (directory / "warm_windows.npz").exists(),
            "dagger_datasets_exist": [
                (directory / f"dagger_{index}_windows.npz").exists()
                for index in range(1, DAGGER_ROUNDS + 1)],
            "saved_training_record_exists": (directory / "training.json").exists(),
        }
        if resume_path.exists():
            state = torch.load(resume_path, map_location="cpu", weights_only=False)
            artifact["resume_keys"] = sorted(state.keys())
            artifact["resume_position"] = {
                key: state.get(key) for key in
                ("next_phase", "next_member", "next_epoch", "next_batch")}
            model_rows = state.get("model_rows", [])
            artifact["model_rows"] = [
                {"seed": row.get("seed"),
                 "epoch_count": len(row.get("epochs", [])),
                 "recorded_epoch_seconds": sum(
                     epoch.get("seconds", 0.0) for epoch in row.get("epochs", [])),
                 "last_mean_loss": (row.get("epochs", [{}])[-1].get("mean_loss")
                                    if row.get("epochs") else None)}
                for row in model_rows]
        report[probe_name] = artifact
    result = {"artifacts": report, "v2_test_opened": False,
              "prereg_changed": False, "amendment_2_changed": False}
    _write_json(RESULTS_DIR / "part_5_artifact_inspection.json", result)
    return result


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "inspect", "train", "evaluate", "all"),
                        default="smoke")
    parser.add_argument("--probe", choices=("current_probe", "stairs_a1_l20", "both"),
                        default="both")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, or cuda (e.g. Colab GPU)")
    parser.add_argument("--smoke", action="store_true",
                        help="use a stratified 5%% training sample")
    args = parser.parse_args(argv)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "inspect":
        result = _inspect_training_artifacts()
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
        return result
    objects, gains, label_details = _load_train_and_labels()
    if args.stage == "smoke":
        result = _smoke(objects, gains, label_details, device=device)
        print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
        return result

    probes = PROBE_NAMES if args.probe == "both" else (args.probe,)
    train_results = {}
    if args.stage in ("train", "all"):
        for probe_name in probes:
            train_results[probe_name] = _train_probe(
                objects, gains, probe_name, smoke=args.smoke, device=device)
        summary = {
            "task": "Part 5 direct history-to-PID training",
            "training_complete": not args.smoke,
            "label_source": str(LABELS_PATH.relative_to(ROOT)),
            "label_shape": list(gains.shape),
            "label_details": label_details,
            "probe_seeds": list(PROBE_SEEDS), "model_seeds": list(MODEL_SEEDS),
            "training_seconds": float(sum(item["training_seconds"]
                                           for item in train_results.values())),
            "probes": {name: {key: value for key, value in item.items()
                              if key not in ("models", "input_scales", "target_mean",
                                             "target_scale", "code_bounds")}
                       for name, item in train_results.items()},
            "model_parameters": _model_parameter_report(),
            "v2_test_opened": False, "prereg_changed": False,
            "amendment_2_changed": False,
        }
        for name, item in train_results.items():
            per_probe_path = RESULTS_DIR / "part5" / name / "training.json"
            _write_json(per_probe_path, {
                "probe": name,
                "training_seconds": item["training_seconds"],
                "warm_window_count": item["warm_window_count"],
                "model_rows": item["model_rows"],
                "model_seeds": list(MODEL_SEEDS),
                "checkpoint": item["checkpoint"],
                "training_complete": not args.smoke,
                "device": item["device"],
            })
        saved_probes = {}
        duration_values = []
        recorded_epoch_seconds = 0.0
        for name in PROBE_NAMES:
            per_probe_path = RESULTS_DIR / "part5" / name / "training.json"
            if per_probe_path.exists():
                record = json.loads(per_probe_path.read_text(encoding="utf-8"))
                saved_probes[name] = record
                duration_values.append(record.get("training_seconds"))
                recorded_epoch_seconds += float(
                    record.get("recorded_epoch_seconds", 0.0) or 0.0)
        summary["training_seconds"] = (
            float(sum(duration_values)) if duration_values
            and all(value is not None for value in duration_values) else None)
        summary["recorded_epoch_seconds"] = recorded_epoch_seconds
        summary["probes"] = saved_probes
        _write_json(RESULTS_DIR / "part_5_training.json", summary)
        if args.stage == "train":
            print(json.dumps(_jsonable(summary), ensure_ascii=False, indent=2))
            return summary
    result = _run_validation(device=device, smoke=args.smoke)
    training_path = RESULTS_DIR / "part_5_training.json"
    saved_training = (json.loads(training_path.read_text(encoding="utf-8"))
                      if training_path.exists() else {})
    saved_probes = saved_training.get("probes", {})
    duration_by_probe = {name: saved_probes.get(name, {}).get("training_seconds")
                         for name in PROBE_NAMES}
    complete_training = all(saved_probes.get(name, {}).get(
        "training_complete", False) for name in PROBE_NAMES)
    aggregate_training_seconds = (
        float(sum(duration_by_probe.values()))
        if complete_training and all(value is not None
                                     for value in duration_by_probe.values())
        else None)
    recorded_epoch_seconds = sum(
        float(saved_probes.get(name, {}).get("recorded_epoch_seconds", 0.0) or 0.0)
        for name in PROBE_NAMES)
    train_summary = {
        "label_source": str(LABELS_PATH.relative_to(ROOT)),
        "label_shape": list(gains.shape),
        "probe_seeds": list(PROBE_SEEDS), "model_seeds": list(MODEL_SEEDS),
        "training_seconds": aggregate_training_seconds,
        "training_seconds_by_probe": duration_by_probe,
        "recorded_epoch_seconds": recorded_epoch_seconds,
        "training_complete": complete_training,
    }
    result["legacy_curves_from_part4c"] = _legacy_source_curves()
    result["source_hashes"] = {
        str(path.relative_to(ROOT)): _sha256(path)
        for path in (LABELS_PATH, DATA_DIR / "v2_train.npz",
                     DATA_DIR / "v2_val.npz", DATA_DIR / "v2_valb.npz")}
    selected_checkpoint = LEGACY_DATA_DIR / Path(
        result["canonical_cnn"]["details"]["checkpoint"]).name
    result["source_hashes"][str(selected_checkpoint.relative_to(ROOT.parent))] = \
        _sha256(selected_checkpoint)
    result["source_hashes"][str((LEGACY_DATA_DIR / "step5c_selection.json").relative_to(
        ROOT.parent))] = result["canonical_cnn"]["selection_sha256"]
    _write_json(RESULTS_DIR / "part_5.json", result)
    _save_report(result, train_summary)
    print(json.dumps(_jsonable({"selected": result["selected"],
                                "elapsed_seconds": result["elapsed_seconds"],
                                "v2_test_opened": False}),
                     ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()