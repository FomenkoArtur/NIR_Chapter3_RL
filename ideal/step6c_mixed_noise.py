"""Clean-mode diagnosis and one mixed-noise encoder training run."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from step2_family import KINDS, SEED
from step3_data import _load_train
from step4_rung0 import privileged_features
from step5_adapt import (DEVICE, _load_encoder, _load_policy, _transform_windows)
from step6b_noise import (ACTUATOR_LIMIT, IDENTIFICATION_TICK, _aggregate,
                          _pid_reference, _scenario_set, _simulate)
from step8_final import (_aggregate as _final_aggregate, _cold_start_object_report,
                         _simulate as _final_simulate)


MIXED_NOISE = (0.0, 0.005, 0.01, 0.02)
DIAGNOSTIC_ALPHAS = (0.90, 0.95, 0.98)
DIAGNOSTIC_SCALES = (0.50, 1.00, 1.50, 2.00)
TRAIN_EPOCHS = 3
SAMPLES_PER_TEACHER = 3
EARLY_START_TICK = 64
EARLY_START_SCALE = 0.50


def _save_encoder(path, model, scales, target_mean, target_scale, metrics):
    payload = {f"weight_{key}": value.detach().cpu().numpy()
               for key, value in model.state_dict().items()}
    payload.update(input_scales=scales, target_mean=target_mean,
                   target_scale=target_scale, window=np.asarray(640),
                   metrics_json=np.asarray(json.dumps(metrics, ensure_ascii=False)))
    np.savez_compressed(path, **payload)


def _mixed_training_data(data_dir, train, rng):
    teacher = _load_train(data_dir / "teacher_train.npz")
    source_rows = teacher["source_index"].astype(np.int64)
    teacher_y, teacher_u = teacher["y"], teacher["u"]
    teacher_windows = np.zeros(
        (len(source_rows) * SAMPLES_PER_TEACHER, 2, 640), dtype=np.float32)
    teacher_clean_windows = np.zeros_like(teacher_windows)
    teacher_levels = np.empty(len(teacher_windows), dtype=np.float32)
    for row in range(len(source_rows)):
        for sample in range(SAMPLES_PER_TEACHER):
            end = int(rng.integers(64, teacher_y.shape[1] + 1))
            start = max(0, end - 640)
            length = end - start
            destination = row * SAMPLES_PER_TEACHER + sample
            level = float(rng.choice(MIXED_NOISE))
            teacher_levels[destination] = level
            teacher_clean_windows[destination, 0, 640 - length:] = teacher_y[
                row, start:end]
            teacher_windows[destination, 0, 640 - length:] = (
                teacher_clean_windows[destination, 0, 640 - length:]
                + rng.normal(0.0, level, length))
            teacher_clean_windows[destination, 1, 640 - length:] = \
                teacher_u[row, start:end]
            teacher_windows[destination, 1, 640 - length:] = \
                teacher_u[row, start:end]

    teacher_targets = privileged_features(
        train, np.repeat(source_rows, SAMPLES_PER_TEACHER))
    teacher_iae = np.repeat(
        teacher["teacher_tuning_iae"], SAMPLES_PER_TEACHER).astype(float)
    weights = np.sqrt(np.median(teacher_iae) / np.maximum(teacher_iae, 1e-8))
    weights = np.clip(weights, 0.5, 2.0)
    weights /= weights.mean()

    with np.load(data_dir / "step5b_mixed_replay.npz", allow_pickle=False) as replay:
        dagger_windows = replay["windows"].copy()
        dagger_targets = replay["privileged"].copy()
    dagger_clean_windows = dagger_windows.copy()
    dagger_levels = rng.choice(MIXED_NOISE, size=len(dagger_windows)).astype(np.float32)
    for row, level in enumerate(dagger_levels):
        dagger_windows[row, 0] += rng.normal(0.0, float(level), 640)

    windows = np.concatenate((teacher_windows, dagger_windows)).astype(np.float32)
    clean_windows = np.concatenate((teacher_clean_windows,
                                    dagger_clean_windows)).astype(np.float32)
    targets = np.concatenate((teacher_targets, dagger_targets)).astype(np.float32)
    sample_weights = np.concatenate((weights, np.ones(len(dagger_windows)))).astype(
        np.float32)
    levels = np.concatenate((teacher_levels, dagger_levels))
    return (windows, clean_windows, targets, sample_weights, levels,
            len(teacher_windows), len(dagger_windows))


def _train_epoch(model, baseline_model, loader, target_mean, target_scale,
                 scales, optimizer, anchor_weight=2.0):
    model.train()
    losses = []
    for batch_x, batch_clean, batch_y, batch_weights in loader:
        transformed = torch.from_numpy(_transform_windows(batch_x.numpy(), scales))
        clean_transformed = torch.from_numpy(
            _transform_windows(batch_clean.numpy(), scales))
        normalized_target = (batch_y - torch.from_numpy(target_mean)) / torch.from_numpy(
            target_scale)
        optimizer.zero_grad(set_to_none=True)
        residual = (model(transformed) - normalized_target).square().mean(dim=1)
        with torch.no_grad():
            baseline_prediction = baseline_model(clean_transformed)
        clean_prediction = model(clean_transformed)
        anchor_loss = (clean_prediction - baseline_prediction).square().mean()
        loss = (0.5 * residual.mean() + 0.5 * (residual * batch_weights).mean()
                + anchor_weight * anchor_loss)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return float(np.mean(losses))


def _simulate_for(objects, references, split, controller, model, scales,
                  target_mean, target_scale, policy, *, noise=0.0, alpha=0.90,
                  gain_scale=1.0, saturation=False, slew=False, delay=0,
                  actuator_limit=ACTUATOR_LIMIT,
                  identification_tick=IDENTIFICATION_TICK, seed_offset=0):
    return _simulate(
        objects, references[split], controller, model, scales, target_mean,
        target_scale, policy, noise_std=noise, saturation=saturation,
        slew=slew, delay=delay, derivative_alpha=alpha, gain_scale=gain_scale,
        actuator_limit=actuator_limit, identification_tick=identification_tick,
        seed=SEED + 680 + seed_offset)


def _relative_fraction(network, reference):
    return (network["stabilized_fraction"] / reference["stabilized_fraction"]
            if reference["stabilized_fraction"] > 0 else None)


def _common_iae(objects, cnn_outcome, pid_outcome):
    common = cnn_outcome["settled"] & pid_outcome["settled"]
    result = {"common_stabilized_count": int(common.sum())}
    for kind in KINDS:
        selected = common & (objects["kind"] == kind)
        result[kind] = {
            "count": int(selected.sum()),
            "cnn_median_iae": (float(np.median(cnn_outcome["iae"][selected]))
                               if selected.any() else None),
            "retuned_pid_median_iae": (float(np.median(pid_outcome["iae"][selected]))
                                       if selected.any() else None),
        }
        cnn_value = result[kind]["cnn_median_iae"]
        pid_value = result[kind]["retuned_pid_median_iae"]
        result[kind]["cnn_to_pid_ratio"] = (
            cnn_value / pid_value if cnn_value is not None and pid_value else None)
    result["all_types"] = {
        "cnn_median_iae": (float(np.median(cnn_outcome["iae"][common]))
                           if common.any() else None),
        "retuned_pid_median_iae": (float(np.median(pid_outcome["iae"][common]))
                                   if common.any() else None),
    }
    cnn_value = result["all_types"]["cnn_median_iae"]
    pid_value = result["all_types"]["retuned_pid_median_iae"]
    result["all_types"]["cnn_to_pid_ratio"] = (
        cnn_value / pid_value if cnn_value is not None and pid_value else None)
    return result


def _diagnose_test2(data_dir, baseline, scales, target_mean, target_scale, policy):
    objects = _load_train(data_dir / "test-2.npz")
    indices = np.arange(len(objects["kind"]))
    results = {}
    cold = None
    profiles = ("setpoint_step", "input_disturbance", "linear_trend")
    for scenario in profiles:
        outcome = _final_simulate(
            objects, indices, None, "cnn", scenario, model=baseline,
            input_scales=scales, target_mean=target_mean,
            target_scale=target_scale, policy=policy, derivative_alpha=0.90,
            gain_scale=1.0)
        results[scenario] = _final_aggregate(objects, indices, outcome)
        if scenario == "setpoint_step":
            cold = outcome["cold_peak"].copy()

    if cold is None:
        raise RuntimeError("test-2 diagnostic did not produce cold-start peaks")
    order = np.argsort(cold)[::-1][:10]
    top_objects = []
    for index in order:
        row = _cold_start_object_report(objects, np.where(
            np.arange(len(cold)) == index, cold, -1.0))
        top_objects.append(row)
    # Keep the actual split index and parameters for the previously reported object 234.
    cold_234 = _cold_start_object_report(objects, np.where(
        np.arange(len(cold)) == 234, cold, -1.0))
    return {
        "split": "test-2", "purpose": "single baseline-checkpoint diagnostic only",
        "used_for_selection": False, "checkpoint": "ideal/data/adapt_encoder.npz",
        "derivative_alpha": 0.90, "gain_scale": 1.0,
        "profiles": results,
        "overall_stabilized_fraction": float(np.mean([
            results[name]["stabilized_fraction"] for name in results])),
        "cold_start_before_tick_300": {
            "p95": float(np.quantile(cold, 0.95)),
            "maximum": float(np.max(cold)),
            "object_234": cold_234,
            "top_10_objects": top_objects,
        },
    }


def _load_test_refs(data_dir, splits):
    return {name: _pid_reference(data_dir, name, objects)
            for name, objects in splits.items()}


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(SEED + 6_660)
    ideal_dir = Path(__file__).resolve().parent
    data_dir, results_dir = ideal_dir / "data", ideal_dir / "results"
    results_dir.mkdir(exist_ok=True)
    train = _load_train(data_dir / "train.npz")
    splits = {name: _load_train(data_dir / f"{name}.npz")
              for name in ("val", "val-b")}
    references = _load_test_refs(data_dir, splits)
    baseline, scales, target_mean, target_scale = _load_encoder(
        data_dir / "adapt_encoder.npz")
    noisy, _, _, _ = _load_encoder(data_dir / "adapt_encoder_noisy.npz")
    policy = _load_policy(data_dir)

    # The clean-mode grid is validation-only; scale 2.0 is diagnostic, never trained.
    clean_grid = {}
    for model_name, model in (("baseline", baseline), ("noise_augmented", noisy)):
        for split, objects in splits.items():
            for alpha in DIAGNOSTIC_ALPHAS:
                for gain_scale in DIAGNOSTIC_SCALES:
                    outcome = _simulate_for(
                        objects, references, split, "cnn", model, scales,
                        target_mean, target_scale, policy, alpha=alpha,
                        gain_scale=gain_scale,
                        seed_offset=1_000 + int(alpha * 100) + int(gain_scale * 10))
                    clean_grid[f"{model_name}|{split}|{alpha:.2f}|{gain_scale:.2f}"] = {
                        "model": model_name, "split": split,
                        "derivative_alpha": alpha, "gain_scale": gain_scale,
                        **_aggregate(outcome),
                    }

    previous_result = results_dir / "step6c_mixed_noise.json"
    if previous_result.exists():
        previous_metrics = json.loads(previous_result.read_text(encoding="utf-8"))
        test2_diagnostic = previous_metrics["test2_baseline_diagnostic"]
    else:
        test2_diagnostic = _diagnose_test2(
            data_dir, baseline, scales, target_mean, target_scale, policy)

    # Train exactly one fine-tuned network, with the four requested noise levels mixed.
    rng = np.random.default_rng(SEED + 6_661)
    windows, clean_windows, targets, weights, noise_levels, teacher_count, dagger_count = \
        _mixed_training_data(data_dir, train, rng)
    train_x = torch.from_numpy(windows)
    train_x_clean = torch.from_numpy(clean_windows)
    train_y = torch.from_numpy(targets.astype(np.float32))
    train_weights = torch.from_numpy(weights)
    loader = DataLoader(
        TensorDataset(train_x, train_x_clean, train_y, train_weights),
        batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(SEED + 6_662))
    candidate = copy.deepcopy(baseline).to(DEVICE)
    baseline_model = copy.deepcopy(baseline).to(DEVICE).eval()
    for parameter in baseline_model.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=2e-5, weight_decay=1e-5)

    pid_noise_reference = {}
    for split, objects in splits.items():
        pid_outcome = _simulate_for(
            objects, references, split, "pid", baseline, scales, target_mean,
            target_scale, policy, noise=0.01, seed_offset=2_000)
        pid_noise_reference[split] = _aggregate(pid_outcome)

    epoch_records = []
    best_key = None
    best_state = {key: value.detach().cpu().clone()
                  for key, value in baseline.state_dict().items()}
    best_epoch = 0
    baseline_record = {"epoch": 0, "training_loss": None, "validation": {}}
    baseline_clean, baseline_noise_ratios = [], []
    for split, objects in splits.items():
        clean_outcome = _simulate_for(
            objects, references, split, "cnn", baseline, scales,
            target_mean, target_scale, policy, seed_offset=2_100)
        noise_outcome = _simulate_for(
            objects, references, split, "cnn", baseline, scales,
            target_mean, target_scale, policy, noise=0.01, seed_offset=2_000)
        clean_metric, noise_metric = _aggregate(clean_outcome), _aggregate(noise_outcome)
        baseline_clean.append(clean_metric["stabilized_fraction"])
        baseline_noise_ratios.append(_relative_fraction(
            noise_metric, pid_noise_reference[split]) or 0.0)
        baseline_record["validation"][split] = {
            "clean": clean_metric, "noise_1pct": noise_metric,
            "noise_1pct_relative_to_pid": baseline_noise_ratios[-1],
        }
    baseline_clean_pass = min(baseline_clean) >= 0.90
    best_key = (int(baseline_clean_pass),
                float(np.mean(baseline_noise_ratios)) if baseline_clean_pass
                else float(min(baseline_clean)), float(np.mean(baseline_clean)))
    baseline_record["clean_90pct_both_splits"] = bool(baseline_clean_pass)
    baseline_record["noise_1pct_mean_relative_score"] = float(
        np.mean(baseline_noise_ratios))
    epoch_records.append(baseline_record)
    for epoch in range(1, TRAIN_EPOCHS + 1):
        loss = _train_epoch(candidate, baseline_model, loader, target_mean,
                            target_scale, scales, optimizer, anchor_weight=2.0)
        state = {key: value.detach().cpu().clone()
                 for key, value in candidate.state_dict().items()}
        record = {"epoch": epoch, "training_loss": loss, "validation": {}}
        clean_fractions, noise_ratios = [], []
        for split, objects in splits.items():
            clean_outcome = _simulate_for(
                objects, references, split, "cnn", candidate, scales,
                target_mean, target_scale, policy, seed_offset=2_100)
            noise_outcome = _simulate_for(
                objects, references, split, "cnn", candidate, scales,
                target_mean, target_scale, policy, noise=0.01,
                seed_offset=2_000)
            clean_metric = _aggregate(clean_outcome)
            noise_metric = _aggregate(noise_outcome)
            clean_fractions.append(clean_metric["stabilized_fraction"])
            noise_ratios.append(_relative_fraction(
                noise_metric, pid_noise_reference[split]) or 0.0)
            record["validation"][split] = {
                "clean": clean_metric, "noise_1pct": noise_metric,
                "noise_1pct_relative_to_pid": noise_ratios[-1],
            }
        clean_pass = min(clean_fractions) >= 0.90
        key = (int(clean_pass), float(np.mean(noise_ratios)) if clean_pass
               else float(min(clean_fractions)), float(np.mean(clean_fractions)))
        record["clean_90pct_both_splits"] = bool(clean_pass)
        record["noise_1pct_mean_relative_score"] = float(np.mean(noise_ratios))
        epoch_records.append(record)
        if best_key is None or key > best_key:
            best_key, best_state = key, state
            best_epoch = epoch

    if best_state is None:
        raise RuntimeError("mixed-noise training did not produce a checkpoint")
    candidate.load_state_dict(best_state)
    candidate.eval()

    # Tune only a modest derivative/gain grid on val and val-b, constrained first by clean mode.
    tuning_grid = {}
    for alpha in (0.90, 0.95, 0.98):
        for gain_scale in (0.75, 1.00, 1.25, 1.50):
            key = f"alpha={alpha:.2f}|gain={gain_scale:.2f}"
            tuning_grid[key] = {"alpha": alpha, "gain_scale": gain_scale,
                                "validation": {}}
            for split, objects in splits.items():
                clean_outcome = _simulate_for(
                    objects, references, split, "cnn", candidate, scales,
                    target_mean, target_scale, policy, alpha=alpha,
                    gain_scale=gain_scale, seed_offset=3_000)
                noise_outcome = _simulate_for(
                    objects, references, split, "cnn", candidate, scales,
                    target_mean, target_scale, policy, noise=0.01, alpha=alpha,
                    gain_scale=gain_scale, seed_offset=3_100)
                clean_metric, noise_metric = (_aggregate(clean_outcome),
                                              _aggregate(noise_outcome))
                tuning_grid[key]["validation"][split] = {
                    "clean": clean_metric, "noise_1pct": noise_metric,
                    "noise_1pct_relative_to_pid": _relative_fraction(
                        noise_metric, pid_noise_reference[split]),
                }

    def tuning_score(item):
        config = item[1]
        clean = [config["validation"][split]["clean"]["stabilized_fraction"]
                 for split in splits]
        noise_relative = [config["validation"][split][
            "noise_1pct_relative_to_pid"] or 0.0 for split in splits]
        is_clean = min(clean) >= 0.90
        return (int(is_clean), float(np.mean(noise_relative)) if is_clean
                else float(min(clean)), float(np.mean(clean)))

    selected_key, selected_tuning = max(tuning_grid.items(), key=tuning_score)
    selected_alpha = float(selected_tuning["alpha"])
    selected_gain_scale = float(selected_tuning["gain_scale"])
    selected_clean_pass = all(
        selected_tuning["validation"][split]["clean"]["stabilized_fraction"] >= 0.90
        for split in splits)

    # Test one cautious early-start configuration on validation only; keep it only if
    # it preserves the clean/noisy validation checkpoint's performance.
    early_start_results = {}
    early_ratios = []
    early_clean = []
    for split, objects in splits.items():
        for noise in (0.0, 0.01):
            outcome = _simulate_for(
                objects, references, split, "cnn", candidate, scales,
                target_mean, target_scale, policy, noise=noise,
                alpha=selected_alpha, gain_scale=EARLY_START_SCALE,
                identification_tick=EARLY_START_TICK,
                seed_offset=4_000 + int(noise * 100_000))
            metric = _aggregate(outcome)
            metric["startup_peak_300"] = {
                "p95": float(np.quantile(outcome["startup_peak_300"], 0.95)),
                "maximum": float(np.max(outcome["startup_peak_300"])),
            }
            name = "clean" if noise == 0 else "noise_1pct"
            early_start_results.setdefault(split, {})[name] = metric
            if noise == 0:
                early_clean.append(metric["stabilized_fraction"])
            else:
                early_ratios.append(_relative_fraction(
                    metric, pid_noise_reference[split]) or 0.0)
    selected_noise_relative = [
        selected_tuning["validation"][split]["noise_1pct_relative_to_pid"] or 0.0
        for split in splits]
    early_start_adopted = (
        min(early_clean) >= 0.90
        and float(np.mean(early_ratios)) >= float(np.mean(selected_noise_relative)))
    if early_start_adopted:
        selected_start_tick = EARLY_START_TICK
        selected_gain_scale = EARLY_START_SCALE
        selected_clean_pass = min(early_clean) >= 0.90
    else:
        selected_start_tick = IDENTIFICATION_TICK

    # Examine whether |u| <= 1 is the bottleneck by relaxing only the saturation limit.
    saturation_sweep = {}
    val_objects = splits["val"]
    for limit in (0.25, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 100.0):
        saturation_sweep[str(limit)] = {}
        for controller in ("pid", "cnn"):
            outcome = _simulate_for(
                val_objects, references, "val", controller, candidate, scales,
                target_mean, target_scale, policy, saturation=True,
                actuator_limit=limit, alpha=selected_alpha,
                gain_scale=selected_gain_scale, identification_tick=selected_start_tick,
                seed_offset=5_000)
            saturation_sweep[str(limit)][controller] = {
                **_aggregate(outcome),
                "settled_mask": outcome["settled"].tolist(),
            }
    at_one_pid = np.asarray(saturation_sweep["1.0"]["pid"]["settled_mask"])
    at_one_cnn = np.asarray(saturation_sweep["1.0"]["cnn"]["settled_mask"])
    saturation_equal_mask = bool(np.array_equal(at_one_pid, at_one_cnn))
    for limit_data in saturation_sweep.values():
        for controller_data in limit_data.values():
            controller_data.pop("settled_mask")

    # Evaluate every pre-existing factor scenario on both validation splits with the selected model.
    factor_results = {}
    factor_outcomes = {}
    for split, objects in splits.items():
        factor_results[split], factor_outcomes[split] = {}, {}
        for name, (noise, saturation, slew, delay) in _scenario_set().items():
            pid = _simulate_for(
                objects, references, split, "pid", candidate, scales,
                target_mean, target_scale, policy, noise=noise,
                saturation=saturation, slew=slew, delay=delay,
                actuator_limit=ACTUATOR_LIMIT, seed_offset=6_000)
            cnn = _simulate_for(
                objects, references, split, "cnn", candidate, scales,
                target_mean, target_scale, policy, noise=noise,
                saturation=saturation, slew=slew, delay=delay,
                alpha=selected_alpha, gain_scale=selected_gain_scale,
                identification_tick=selected_start_tick,
                actuator_limit=ACTUATOR_LIMIT, seed_offset=6_000)
            pid_metric, cnn_metric = _aggregate(pid), _aggregate(cnn)
            relative = _relative_fraction(cnn_metric, pid_metric)
            factor_results[split][name] = {
                "retuned_pid": pid_metric, "mixed_noise_cnn": cnn_metric,
                "cnn_to_pid_stabilization_ratio": relative,
                "relative_85pct_pass": bool(relative is not None and relative >= 0.85),
            }
            factor_outcomes[split][name] = {"pid": pid, "cnn": cnn}

    # Recalculate IAE on exactly the objects stabilized by both controllers.
    iae_common = {}
    for split, objects in splits.items():
        iae_common[split] = {}
        for scenario_name in ("baseline", "noise_1pct"):
            outcomes = factor_outcomes[split][scenario_name]
            iae_common[split][scenario_name] = _common_iae(
                objects, outcomes["cnn"], outcomes["pid"])

    # Compare pre-300 cold-start peaks on val/val-b for the normal and early controller.
    cold_start = {"baseline_tick": IDENTIFICATION_TICK,
                  "early_candidate_tick": EARLY_START_TICK,
                  "early_candidate_gain_scale": EARLY_START_SCALE,
                  "early_candidate_adopted": bool(early_start_adopted),
                  "early_candidate_validation": early_start_results,
                  "selected_tick": int(selected_start_tick),
                  "selected_gain_scale": float(selected_gain_scale)}
    cold_start["baseline_validation_startup_peak_300"] = {}
    for split, objects in splits.items():
        base_outcome = _simulate_for(
            objects, references, split, "cnn", candidate, scales,
            target_mean, target_scale, policy, alpha=selected_alpha,
            gain_scale=(float(selected_tuning["gain_scale"])),
            identification_tick=IDENTIFICATION_TICK, seed_offset=7_000)
        cold_start["baseline_validation_startup_peak_300"][split] = {
            "p95": float(np.quantile(base_outcome["startup_peak_300"], 0.95)),
            "maximum": float(np.max(base_outcome["startup_peak_300"])),
        }

    selected_checkpoint = data_dir / "adapt_encoder_mixed.npz"
    training_summary = {
        "noise_levels": list(MIXED_NOISE),
        "teacher_windows": int(teacher_count), "dagger_windows": int(dagger_count),
        "mixture_counts": {str(level): int(np.sum(noise_levels == level))
                           for level in MIXED_NOISE},
        "sample_weights": "teacher IAE weights retained; DAgger samples have unit weight",
        "fine_tune_objective": "privileged regression plus clean-window distillation to baseline",
        "epochs": epoch_records,
        "selected_epoch": int(best_epoch),
        "selected_from_mixed_fine_tune": bool(best_epoch > 0),
        "fallback_reason": (None if best_epoch > 0 else
                            "No fine-tuned epoch preserved at least 90% clean stabilization on val and val-b."),
        "checkpoint": str(selected_checkpoint.relative_to(ideal_dir.parent)),
    }
    _save_encoder(selected_checkpoint, candidate, scales, target_mean, target_scale,
                  training_summary)

    # Summarize which clean diagnostic variants performed best, retaining every grid row.
    clean_best = {}
    for model_name in ("baseline", "noise_augmented"):
        for split in splits:
            rows = [row for row in clean_grid.values()
                    if row["model"] == model_name and row["split"] == split]
            clean_best[f"{model_name}|{split}"] = max(
                rows, key=lambda row: row["stabilized_fraction"])

    relative_all_pass = all(
        row["relative_85pct_pass"]
        for split_result in factor_results.values()
        for row in split_result.values())
    selected_model_name = "mixed_noise" if best_epoch > 0 else "baseline_fallback"
    metrics = {
        "validation_splits_used_for_selection": ["val", "val-b"],
        "test_split_used_for_selection": False,
        "test2_baseline_diagnostic": test2_diagnostic,
        "test2_diagnostic_used_for_selection": False,
        "clean_checkpoint_grid": {
            "alphas": list(DIAGNOSTIC_ALPHAS), "gain_scales": list(DIAGNOSTIC_SCALES),
            "rows": list(clean_grid.values()), "best_by_checkpoint_and_split": clean_best,
        },
        "training": training_summary,
        "selected_model": selected_model_name,
        "selected_derivative_alpha": selected_alpha,
        "selected_gain_scale": selected_gain_scale,
        "selected_identification_tick": int(selected_start_tick),
        "selected_clean_90pct_both_splits": bool(selected_clean_pass),
        "selected_tuning_grid": tuning_grid,
        "early_start_check": cold_start,
        "actuator_saturation_limit_sweep_val": {
            "limits": saturation_sweep,
            "at_limit_1_pid_and_cnn_identical_stable_object_mask": saturation_equal_mask,
            "note": "Only the absolute saturation cap changed; no slew limit or noise.",
        },
        "factorial_results": factor_results,
        "factorial_relative_85pct_all_scenarios_pass": bool(relative_all_pass),
        "iae_common_stabilized": {
            "definition": "sum(abs(r-y))*dt over 3,000 ticks (60 s); settling requires error <0.05 over final 15% and peak |y|<20",
            "selection": "objects stabilized by both CNN and per-object CMA-ES PID under the same condition",
            "conditions": iae_common,
        },
        "limitations": ["measurement noise", "actuator saturation/slew", "in-run product switching"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = results_dir / "step6c_mixed_noise.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    selection = {
        "checkpoint": str(selected_checkpoint.relative_to(ideal_dir.parent)),
        "model": selected_model_name, "derivative_alpha": selected_alpha,
        "gain_scale": selected_gain_scale,
        "identification_tick": int(selected_start_tick),
        "clean_90pct_both_splits": bool(selected_clean_pass),
        "mixed_fine_tune_selected": bool(best_epoch > 0),
        "training_split": "train only", "selection_splits": ["val", "val-b"],
        "test2_used_for_selection": False,
    }
    (data_dir / "step6c_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Чистый режим: CNN baseline/noise checkpoint, val и val-b")
    print(f"{'Модель':<16} {'Split':<7} {'alpha':>7} {'scale':>7} {'Стаб.':>9} {'IAE*':>12}")
    for row in clean_grid.values():
        iae = row["median_iae_stabilized"]
        print(f"{row['model']:<16} {row['split']:<7} {row['derivative_alpha']:>7.2f} "
              f"{row['gain_scale']:>7.2f} {row['stabilized_fraction']:>8.1%} "
              f"{iae if iae is not None else float('nan'):>12.5g}")
    print("\nДиагностика baseline checkpoint на test-2 (не использовалась для выбора)")
    for name, row in test2_diagnostic["profiles"].items():
        print(f"{name:<20} {row['stabilized_fraction']:>7.1%} "
              f"IAE*={row['median_iae_stabilized']}")
    print(f"test-2 object 234 cold peak={test2_diagnostic['cold_start_before_tick_300']['object_234']['peak_abs_y']:.4g}; "
          f"p95/max={test2_diagnostic['cold_start_before_tick_300']['p95']:.4g}/"
          f"{test2_diagnostic['cold_start_before_tick_300']['maximum']:.4g}")
    print(f"\nСмесь шумов {MIXED_NOISE} обучена; выбран checkpoint "
          f"{selected_model_name} (epoch={training_summary['selected_epoch']}), "
          f"alpha={selected_alpha:.2f}, "
          f"gain scale={selected_gain_scale:.2f}, start={selected_start_tick}; "
          f"чистый критерий val/val-b={'PASS' if selected_clean_pass else 'FAIL'}")
    print("\nОтносительная проверка по факторным сценариям (CNN/PID; обе validation выборки)")
    print(f"{'Сценарий':<43} {'val PID/CNN':>19} {'ratio':>8} {'val-b PID/CNN':>20} {'ratio':>8}")
    for name in _scenario_set():
        left, right = factor_results["val"][name], factor_results["val-b"][name]
        print(f"{name:<43} {left['retuned_pid']['stabilized_fraction']:.1%}/"
              f"{left['mixed_noise_cnn']['stabilized_fraction']:.1%}"
              f"{'':>7} {left['cnn_to_pid_stabilization_ratio'] or 0:>7.3f} "
              f"{right['retuned_pid']['stabilized_fraction']:.1%}/"
              f"{right['mixed_noise_cnn']['stabilized_fraction']:.1%}"
              f"{'':>7} {right['cnn_to_pid_stabilization_ratio'] or 0:>7.3f}")
    print("\nПредел насыщения |u|: PID/CNN stabilization on val")
    for limit, row in saturation_sweep.items():
        print(f"{limit:>6}: {row['pid']['stabilized_fraction']:.1%}/"
              f"{row['cnn']['stabilized_fraction']:.1%}")
    print(f"Маски стабилизации при |u|≤1 совпали: {saturation_equal_mask}")
    print(f"IAE: sum(|r-y|)*dt, 60 s; разбивка типов и общих стабилизированных объектов — {output}")
    print(f"Факторная цель ≥0.85 от PID для каждой строки: "
          f"{'PASS' if relative_all_pass else 'FAIL'}; results: {output}")
    print(f"Runtime {metrics['elapsed_seconds']:.1f} s")


if __name__ == "__main__":
    main()