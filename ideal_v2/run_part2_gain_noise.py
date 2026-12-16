"""Дополнительный sweep gain_scale и шумовой проверочный прогон Части 2."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from plants import PlantBatch
from step2_family import DT, KINDS
from step5_adapt import _load_encoder, _load_policy
from step8_final import SCENARIOS

from .baselines import (load_individual_reference, load_split,
                        load_step5c_selected_cnn)
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED,
                      LegacyCNNRegulator, _cluster_mean_ci,
                      _cluster_quantile_ci, evaluate_profile)


ROOT = Path(__file__).resolve().parent
IDEAL_DATA_DIR = ROOT.parent / "ideal" / "data"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

GAIN_SCALES = (0.5, 0.7, 1.0, 1.4, 2.0)
NOISE_LEVELS = (0.0, 0.005, 0.01, 0.02)
NOISY_GAIN_SCALES = (1.0, 2.0)
NOISE_SEED = BOOTSTRAP_SEED + 500
FREQUENCY_POINTS = 16_385
FREQUENCY_MIN_RAD_PER_TICK = 1.0e-5


def _fingerprint(path: Path) -> dict:
    payload = path.read_bytes()
    return {
        "path": str(path.relative_to(ROOT.parent)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _safe_json(value):
    if isinstance(value, dict):
        return {str(key): _safe_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return "NaN"
        if math.isinf(number):
            return "Infinity" if number > 0 else "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _profile_seed(profile_index: int) -> int:
    return NOISE_SEED + profile_index


def _evaluate(objects, regulator, *, noise_std: float) -> tuple[dict, dict]:
    outcomes = {}
    signatures = {}
    for profile_index, profile in enumerate(SCENARIOS):
        result = evaluate_profile(
            regulator, objects, profile, noise_std=noise_std,
            seed=_profile_seed(profile_index))
        signatures[profile] = result.pop("common_start_signature_by_kind")
        result.pop("traces", None)
        outcomes[profile] = result
    return outcomes, signatures


def _save_cache(path: Path, outcomes: dict, signatures: dict) -> None:
    arrays = {"signatures_json": np.asarray(
        json.dumps(signatures, ensure_ascii=False))}
    for profile, metrics in outcomes.items():
        for key in ("settled", "iae", "peak_y", "cold_peak"):
            arrays[f"{profile}__{key}"] = metrics[key]
    np.savez_compressed(path, **arrays)


def _load_cache(path: Path) -> tuple[dict, dict]:
    outcomes = {}
    with np.load(path, allow_pickle=False) as archive:
        signatures = json.loads(str(archive["signatures_json"].item()))
        for profile in SCENARIOS:
            outcomes[profile] = {"profile": profile}
            for key in ("settled", "iae", "peak_y", "cold_peak"):
                outcomes[profile][key] = archive[f"{profile}__{key}"].copy()
    return outcomes, signatures


def _stability_summary(objects, outcomes: dict, *, seed: int) -> dict:
    flags = np.column_stack([outcomes[profile]["settled"]
                             for profile in SCENARIOS])
    result = {
        "objects": int(len(objects["kind"])),
        "episodes": int(flags.size),
        "stabilized_fraction": float(flags.mean()),
        "stabilized_ci95": _cluster_mean_ci(flags, seed=seed),
        "by_kind": {},
    }
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        selected = flags[rows]
        result["by_kind"][kind] = {
            "objects": int(len(rows)),
            "stabilized_fraction": float(selected.mean()),
            "stabilized_ci95": _cluster_mean_ci(
                selected, seed=seed + kind_index + 1),
        }
    return result


def _plant_for_kind(objects: dict, rows: np.ndarray) -> PlantBatch:
    kind = str(objects["kind"][rows[0]])
    plant_kind = "unstable" if kind == "sign" else kind
    kwargs = {
        "kind": plant_kind,
        "K": objects["K"][rows],
        "dt": DT,
        "delay": objects["delay"][rows],
    }
    if plant_kind == "unstable":
        kwargs["T"] = objects["T"][rows]
    else:
        kwargs["omega_n"] = objects["omega_n"][rows]
        kwargs["zeta"] = objects["zeta"][rows]
    return PlantBatch(**kwargs)


def _gain_margin_for_loop(loop: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Минимальный множитель усиления до неустойчивой фазовой точки -1."""
    phase = np.unwrap(np.angle(loop), axis=1)
    log_magnitude = np.log(np.maximum(np.abs(loop), np.finfo(float).tiny))
    margins = np.full(loop.shape[0], np.inf, dtype=float)
    for row in range(loop.shape[0]):
        local_phase = phase[row]
        low_turn = int(math.ceil((local_phase.min() / math.pi - 1.0) / 2.0))
        high_turn = int(math.floor((local_phase.max() / math.pi - 1.0) / 2.0))
        for turn in range(low_turn, high_turn + 1):
            target = (2 * turn + 1) * math.pi
            left = local_phase[:-1] - target
            right = local_phase[1:] - target
            crossings = np.flatnonzero(left * right <= 0.0)
            for index in crossings:
                phase_delta = local_phase[index + 1] - local_phase[index]
                if phase_delta == 0.0:
                    continue
                fraction = (target - local_phase[index]) / phase_delta
                log_mag = (log_magnitude[row, index]
                           + fraction * (log_magnitude[row, index + 1]
                                         - log_magnitude[row, index]))
                log_margin = -float(log_mag)
                candidate = (math.inf if log_margin > math.log(np.finfo(float).max)
                             else math.exp(log_margin))
                margins[row] = min(margins[row], candidate)
    return margins


def frequency_margins(objects: dict, gains: np.ndarray, *, alpha=0.90,
                      points=FREQUENCY_POINTS) -> dict:
    """Оценивает Ms и gain margin частотной сеткой дискретного PID-контура."""
    gains = np.asarray(gains, dtype=float)
    if gains.shape != (len(objects["kind"]), 3):
        raise ValueError("gains must have shape (number of objects, 3)")
    frequencies = np.linspace(
        FREQUENCY_MIN_RAD_PER_TICK, math.pi, points, dtype=float)
    z = np.exp(1j * frequencies)
    z_inverse = 1.0 / z
    dt_controller = DT
    controller_derivative = ((1.0 - alpha) / dt_controller
                             * (1.0 - z_inverse)
                             / (1.0 - alpha * z_inverse))
    ms = np.zeros(len(gains), dtype=float)
    gain_margin = np.full(len(gains), np.inf, dtype=float)

    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        if not rows.size:
            continue
        plant = _plant_for_kind(objects, rows)
        delay_factor = np.exp(-1j * objects["delay"][rows, None]
                              * frequencies[None, :])
        if plant.order == 1:
            transfer = (plant._Bd[:, 0, None]
                        / (z[None, :] - plant._Ad[:, 0, 0, None]))
        else:
            a = plant._Ad
            b = plant._Bd
            numerator = ((z[None, :] - a[:, 1, 1, None]) * b[:, 0, None]
                         + a[:, 0, 1, None] * b[:, 1, None])
            denominator = (
                (z[None, :] - a[:, 0, 0, None])
                * (z[None, :] - a[:, 1, 1, None])
                - a[:, 0, 1, None] * a[:, 1, 0, None])
            transfer = numerator / denominator
        transfer *= delay_factor

        kp, ki, kd = gains[rows].T
        controller = (
            kp[:, None]
            + ki[:, None] * dt_controller / (1.0 - z_inverse[None, :])
            + kd[:, None] * controller_derivative[None, :])
        loop = transfer * controller
        ms[rows] = np.max(np.abs(1.0 / (1.0 + loop)), axis=1)
        gain_margin[rows] = _gain_margin_for_loop(loop, frequencies)

    return {"ms": ms, "gain_margin_factor": gain_margin}


def _margin_summary(objects: dict, margins: dict, *, seed: int) -> dict:
    result = {"frequency_points": FREQUENCY_POINTS, "by_kind": {}}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        local_ms = margins["ms"][rows]
        local_gm = margins["gain_margin_factor"][rows]
        result["by_kind"][kind] = {
            "objects": int(len(rows)),
            "median_ms": float(np.median(local_ms)),
            "median_ms_ci95": _cluster_quantile_ci(
                local_ms, 0.50, seed=seed + kind_index),
            "median_gain_margin_factor": float(np.median(local_gm)),
            "median_gain_margin_factor_ci95": _cluster_quantile_ci(
                local_gm, 0.50, seed=seed + 10 + kind_index),
            "no_phase_crossover_fraction": float(np.isinf(local_gm).mean()),
            "no_phase_crossover_ci95": _cluster_mean_ci(
                np.isinf(local_gm)[:, None], seed=seed + 20 + kind_index),
            "finite_margin_objects": int(np.isfinite(local_gm).sum()),
        }
    return result


def _condition_cache(name: str) -> Path:
    return RESULTS_DIR / f"part_2_gain_noise_{name}.npz"


def _run_condition(objects: dict, regulator, *, noise_std: float,
                   name: str, completed: list[str], progress_path: Path) -> tuple[dict, dict]:
    cache_path = _condition_cache(name)
    if cache_path.exists():
        outcomes, signatures = _load_cache(cache_path)
    else:
        outcomes, signatures = _evaluate(objects, regulator, noise_std=noise_std)
        _save_cache(cache_path, outcomes, signatures)
    progress_path.write_text(json.dumps({
        "phase": "condition_complete",
        "last_condition": name,
        "completed_conditions": completed + [name],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return outcomes, signatures


def _write_gain_plot(gain_results: dict, path: Path) -> None:
    width, height = 1000, 540
    colors = {"unstable": "#c23b22", "oscillatory": "#2364aa", "sign": "#238636"}
    labels = {"unstable": "Нестабильные", "oscillatory": "Колебательные",
              "sign": "Разнознаковые"}
    x_min, x_max = min(GAIN_SCALES), max(GAIN_SCALES)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}</style>',
             '<text x="500" y="28" text-anchor="middle" font-size="20">'
             'Стабилизация vs gain_scale; whiskers — 95% кластерный ДИ</text>']
    panels = (("v2_val", 70), ("v2_valb", 540))
    for split, left in panels:
        top, plot_width, plot_height = 75, 390, 350
        right, bottom = left + plot_width, top + plot_height
        parts.append(f'<text x="{left + plot_width / 2}" y="58" text-anchor="middle" '
                     f'font-size="16">{split}</text>')
        for percent in (0, 20, 40, 60, 80, 100):
            y = bottom - percent / 100.0 * plot_height
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{right}" '
                         f'y2="{y:.1f}" stroke="#ddd"/>')
            parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" '
                         f'font-size="11">{percent}%</text>')
        parts.extend((f'<line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" '
                      'stroke="#333"/>',
                      f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" '
                      'stroke="#333"/>'))
        for scale in GAIN_SCALES:
            x = left + (scale - x_min) / (x_max - x_min) * plot_width
            parts.append(f'<line x1="{x:.1f}" y1="{bottom}" x2="{x:.1f}" '
                         f'y2="{bottom + 5}" stroke="#333"/>')
            parts.append(f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" '
                         f'font-size="11">{scale:g}</text>')
        for kind in ("unstable", "oscillatory", "sign"):
            points = []
            for scale in GAIN_SCALES:
                row = gain_results[split][f"{scale:g}"]["summary"]["by_kind"][kind]
                x = left + (scale - x_min) / (x_max - x_min) * plot_width
                fraction = row["stabilized_fraction"]
                y = bottom - fraction * plot_height
                points.append(f"{x:.1f},{y:.1f}")
                interval = row["stabilized_ci95"]
                low_y = bottom - interval[0] * plot_height
                high_y = bottom - interval[1] * plot_height
                parts.append(f'<line x1="{x:.1f}" y1="{high_y:.1f}" '
                             f'x2="{x:.1f}" y2="{low_y:.1f}" '
                             f'stroke="{colors[kind]}" stroke-width="1.5"/>')
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
                             f'fill="{colors[kind]}"/>')
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" '
                         f'stroke="{colors[kind]}" stroke-width="2"/>')
        parts.append(f'<text x="{left + plot_width / 2}" y="{bottom + 40}" '
                     'text-anchor="middle" font-size="12">gain_scale</text>')
    legend_y = 500
    for i, kind in enumerate(("unstable", "oscillatory", "sign")):
        x = 340 + i * 150
        parts.append(f'<line x1="{x}" y1="{legend_y}" x2="{x + 25}" '
                     f'y2="{legend_y}" stroke="{colors[kind]}" stroke-width="3"/>')
        parts.append(f'<text x="{x + 30}" y="{legend_y + 4}" font-size="12">'
                     f'{labels[kind]}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def _run_smoke() -> None:
    torch.set_num_threads(2)
    objects = load_split(DATA_DIR / "v2_val.npz")
    selected = np.concatenate([
        np.flatnonzero(objects["kind"] == kind)[:8] for kind in KINDS])
    small = {key: value[selected] for key, value in objects.items()}
    canonical, _ = load_step5c_selected_cnn(IDEAL_DATA_DIR)
    noisy_model, scales, mean, scale = _load_encoder(
        IDEAL_DATA_DIR / "adapt_encoder_noisy.npz")
    policy = _load_policy(IDEAL_DATA_DIR)
    noisy = LegacyCNNRegulator(noisy_model, scales, mean, scale, policy,
                               gain_scale=1.0, derivative_alpha=0.90)
    reference_gains = load_individual_reference(
        DATA_DIR / "v2_val_pid_reference.npz")[0][selected]
    started = time.perf_counter()
    for regulator, noise in ((canonical, 0.0), (noisy, 0.01)):
        evaluate_profile(regulator, small, SCENARIOS[0], noise_std=noise,
                         seed=NOISE_SEED)
    margins = frequency_margins(small, reference_gains, points=2_049)
    elapsed = time.perf_counter() - started
    projected_seconds = elapsed * (500 / len(selected)) * (18 * len(SCENARIOS) / 2)
    print(json.dumps({
        "smoke_objects": int(len(selected)),
        "smoke_profile": SCENARIOS[0],
        "smoke_conditions": 2,
        "elapsed_seconds": elapsed,
        "pid_margin_smoke_objects": int(len(reference_gains)),
        "pid_margin_smoke_ms_median": float(np.median(margins["ms"])),
        "pid_margin_smoke_finite_gm_count": int(
            np.isfinite(margins["gain_margin_factor"]).sum()),
        "linear_full_run_estimate_seconds": projected_seconds,
        "linear_full_run_estimate_minutes": projected_seconds / 60.0,
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))


def run() -> dict:
    torch.set_num_threads(2)
    started = time.perf_counter()
    result_path = RESULTS_DIR / "part_2_gain_noise.json"
    progress_path = RESULTS_DIR / "part_2_gain_noise_progress.json"
    plot_path = REPORTS_DIR / "part_2_gain_scale.svg"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")

    noisy_selection = json.loads(
        (IDEAL_DATA_DIR / "step6b_selection.json").read_text(encoding="utf-8"))
    noisy_checkpoint = IDEAL_DATA_DIR / "adapt_encoder_noisy.npz"
    if (Path(noisy_selection["checkpoint"]).name != noisy_checkpoint.name
            or float(noisy_selection["gain_scale"]) != 2.0):
        raise ValueError("runtime selection no longer identifies noisy checkpoint at scale 2")

    split_names = ("v2_val", "v2_valb")
    splits = {name: load_split(DATA_DIR / f"{name}.npz") for name in split_names}
    references = {
        name: load_individual_reference(DATA_DIR / f"{name}_pid_reference.npz")[0]
        for name in split_names
    }
    canonical, canonical_details = load_step5c_selected_cnn(IDEAL_DATA_DIR)
    noisy_model, noisy_scales, noisy_mean, noisy_target_scale = \
        _load_encoder(noisy_checkpoint)
    policy = _load_policy(IDEAL_DATA_DIR)
    noisy_regulators = {
        f"{scale:g}": LegacyCNNRegulator(
            noisy_model, noisy_scales, noisy_mean, noisy_target_scale, policy,
            gain_scale=scale, derivative_alpha=0.90)
        for scale in NOISY_GAIN_SCALES
    }

    progress_path.write_text(json.dumps({
        "phase": "started", "completed_conditions": [],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    completed = []
    gain_results = {name: {} for name in split_names}
    total_conditions = len(split_names) * len(GAIN_SCALES) + len(NOISE_LEVELS) * len(NOISY_GAIN_SCALES)

    for split_index, split_name in enumerate(split_names):
        objects = splits[split_name]
        for scale_index, gain_scale in enumerate(GAIN_SCALES):
            name = f"gain_{split_name}_{gain_scale:g}".replace(".", "p")
            regulator = LegacyCNNRegulator(
                canonical.model, canonical.input_scales, canonical.target_mean,
                canonical.target_scale, canonical.policy,
                gain_scale=gain_scale, derivative_alpha=0.90)
            outcomes, signatures = _run_condition(
                objects, regulator, noise_std=0.0, name=name,
                completed=completed, progress_path=progress_path)
            summary = _stability_summary(
                objects, outcomes, seed=BOOTSTRAP_SEED)
            gain_results[split_name][f"{gain_scale:g}"] = {
                "summary": summary,
                "shared_start_consistent": len(set(
                    json.dumps(signatures[profile], sort_keys=True)
                    for profile in SCENARIOS)) == 1,
            }
            completed.append(name)
            progress_path.write_text(json.dumps({
                "phase": "gain_scale_sweep",
                "completed_conditions": completed,
                "total_conditions": total_conditions,
                "active_split": split_name,
                "active_gain_scale": gain_scale,
                "v2_test_opened": False,
            }, ensure_ascii=False, indent=2), encoding="utf-8")

    noise_results = {}
    val_objects = splits["v2_val"]
    for noise_index, noise_std in enumerate(NOISE_LEVELS):
        noise_results[f"{noise_std:g}"] = {}
        for scale_index, gain_scale in enumerate(NOISY_GAIN_SCALES):
            name = f"noisy_v2_val_noise_{noise_std:g}_gain_{gain_scale:g}".replace(".", "p")
            outcomes, signatures = _run_condition(
                val_objects, noisy_regulators[f"{gain_scale:g}"],
                noise_std=noise_std, name=name, completed=completed,
                progress_path=progress_path)
            noise_results[f"{noise_std:g}"][f"{gain_scale:g}"] = {
                "summary": _stability_summary(
                    val_objects, outcomes, seed=BOOTSTRAP_SEED),
                "shared_start_consistent": len(set(
                    json.dumps(signatures[profile], sort_keys=True)
                    for profile in SCENARIOS)) == 1,
            }
            completed.append(name)
            progress_path.write_text(json.dumps({
                "phase": "noisy_checkpoint_noise_sweep",
                "completed_conditions": completed,
                "total_conditions": total_conditions,
                "active_noise_std": noise_std,
                "active_gain_scale": gain_scale,
                "v2_test_opened": False,
            }, ensure_ascii=False, indent=2), encoding="utf-8")

    pid_margins = {}
    for split_index, split_name in enumerate(split_names):
        margins = frequency_margins(splits[split_name], references[split_name])
        pid_margins[split_name] = _margin_summary(
            splits[split_name], margins,
            seed=BOOTSTRAP_SEED + 100 + split_index * 100)

    _write_gain_plot(gain_results, plot_path)
    results = {
        "task": "Part 2 addendum: CNN gain_scale margin and noisy checkpoint factors",
        "validation_splits_only": list(split_names),
        "profiles": list(SCENARIOS),
        "criterion": "canonical evalkit stabilization mask: tail max error < 0.05 and max |y| < 20",
        "noise_definition": "Independent additive Gaussian measurement noise N(0, noise_std^2), absolute output units; same seed per profile across variants",
        "noise_seed_base": NOISE_SEED,
        "gain_scales": list(GAIN_SCALES),
        "gain_scale_sweep": gain_results,
        "noisy_checkpoint_noise_sweep": {
            "split": "v2_val",
            "noise_std": list(NOISE_LEVELS),
            "gain_scales": list(NOISY_GAIN_SCALES),
            "results": noise_results,
        },
        "retuned_pid_frequency_margins": {
            "method": (
                "Exact ZOH discrete plant response with integer input delay; discrete PID includes "
                "the step5_adapt integral and alpha=0.90 filtered-derivative recurrences. "
                "Ms=max|1/(1+L)|; gain margin is the minimum positive uniform gain multiplier "
                "at a sampled/interpolated odd-pi phase crossover."),
            "frequency_interval_rad_per_tick": [FREQUENCY_MIN_RAD_PER_TICK, math.pi],
            "frequency_points": FREQUENCY_POINTS,
            "splits": pid_margins,
            "caveat": (
                "Frequency-domain margins describe the frozen retuned PID loop, not a stability "
                "certificate for the history-dependent CNN controller."),
        },
        "checkpoints": {
            "canonical_cnn": {
                **canonical_details,
                "file": _fingerprint(IDEAL_DATA_DIR / "adapt_encoder.npz"),
            },
            "runtime_noisy_cnn": {
                "checkpoint": "ideal/data/adapt_encoder_noisy.npz",
                "runtime_gain_scale": float(noisy_selection["gain_scale"]),
                "derivative_alpha": float(noisy_selection["derivative_alpha"]),
                "file": _fingerprint(noisy_checkpoint),
            },
            "shared_pid_policy": _fingerprint(IDEAL_DATA_DIR / "rung0_model.npz"),
        },
        "bootstrap": {
            "method": "percentile cluster bootstrap by object; all three profiles kept together",
            "repeats": BOOTSTRAP_REPEATS,
            "seed": BOOTSTRAP_SEED,
        },
        "plot": str(plot_path.relative_to(ROOT.parent)),
        "v2_test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    result_path.write_text(json.dumps(
        _safe_json(results), ensure_ascii=False, indent=2), encoding="utf-8")
    progress_path.write_text(json.dumps({
        "phase": "complete", "completed_conditions": completed,
        "total_conditions": total_conditions,
        "result": result_path.name, "v2_test_opened": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "gain_scale_stabilization": {
            split: {
                scale: row["summary"]["stabilized_fraction"]
                for scale, row in values.items()
            }
            for split, values in gain_results.items()
        },
        "noisy_cnn_noise_stabilization": {
            noise: {
                scale: row["summary"]["stabilized_fraction"]
                for scale, row in values.items()
            }
            for noise, values in noise_results.items()
        },
        "result": str(result_path),
        "elapsed_seconds": results["elapsed_seconds"],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        _run_smoke()
    else:
        run()