"""Эталонные PID и загрузка старого checkpoint без изменения поведения."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from step2_family import KINDS, SEED, _indices, find_common_pid
from step5b_switch import _tune_val_cma
from step8_final import _load_selected_encoder
from step5_adapt import _load_encoder, _load_policy
from step9_baselines_ci import PID_SEARCH_SEED, _fit_group_pid

from .evalkit import LegacyCNNRegulator, PIDRegulator


def all_train_groups(train: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    groups = {kind: np.flatnonzero(train["kind"] == kind) for kind in KINDS}
    groups["sign_positive"] = np.flatnonzero(
        (train["kind"] == "sign") & (train["K"] > 0))
    groups["sign_negative"] = np.flatnonzero(
        (train["kind"] == "sign") & (train["K"] < 0))
    expected = {"unstable": 800, "oscillatory": 800, "sign": 400}
    for kind, size in expected.items():
        if len(groups[kind]) != size:
            raise ValueError(f"expected {size} train objects for {kind}, got {len(groups[kind])}")
    if not groups["sign_positive"].size or not groups["sign_negative"].size:
        raise ValueError("train must contain both signs for the sign-change family")
    if len(groups["sign_positive"]) + len(groups["sign_negative"]) != expected["sign"]:
        raise ValueError("sign groups do not partition the train sign objects")
    return groups


def load_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def fit_fixed_and_type_pid(train: dict[str, np.ndarray], progress_callback=None
                           ) -> tuple[dict, dict]:
    """Подбор только на train с правилами исторического step9."""
    if progress_callback is not None:
        progress_callback({"phase": "common_pid_search", "state": "started"})
    common_started = time.perf_counter()
    design_rows = np.concatenate([_indices(train, kind)[:24] for kind in KINDS])
    design = {key: value[design_rows] for key, value in train.items()}
    fixed_pid, search_info = find_common_pid(design)
    if progress_callback is not None:
        progress_callback({
            "phase": "common_pid_search",
            "state": "complete",
            "elapsed_seconds": time.perf_counter() - common_started,
        })
    groups = all_train_groups(train)
    fit_specs = {
        "pid_a": {"unstable": "unstable", "oscillatory": "oscillatory",
                  "sign": "sign"},
        "pid_b": {"unstable": "unstable", "oscillatory": "oscillatory",
                  "sign_positive": "sign_positive", "sign_negative": "sign_negative"},
    }
    fitted = {"pid_a": {}, "pid_b": {}}
    metadata = {"pid_a": {}, "pid_b": {}}
    cache = {}
    for baseline, components in fit_specs.items():
        for component, group_name in components.items():
            indices = groups[group_name]
            cache_key = tuple(int(index) for index in indices)
            if cache_key not in cache:
                if progress_callback is not None:
                    progress_callback({
                        "phase": "type_pid_fit",
                        "completed_groups": len(cache),
                        "total_groups": 5,
                        "active_group": group_name,
                        "group_state": "started",
                    })
                group_started = time.perf_counter()
                cache[cache_key] = _fit_group_pid(
                    train, indices, indices, fixed_pid)
                if progress_callback is not None:
                    progress_callback({
                        "phase": "type_pid_fit",
                        "completed_groups": len(cache),
                        "total_groups": 5,
                        "last_group": group_name,
                        "group_state": "complete",
                        "group_elapsed_seconds": time.perf_counter() - group_started,
                    })
            coefficients, fit_info = cache[cache_key]
            fitted[baseline][component] = coefficients
            metadata[baseline][component] = {
                "fit_objects": int(len(indices)),
                "full_train_component_objects": int(len(indices)),
                "gains_kp_ki_kd": [float(value) for value in coefficients],
                **fit_info,
            }

    count = len(train["kind"])
    pid_a = np.zeros((count, 3), dtype=float)
    pid_b = np.zeros_like(pid_a)
    for kind in KINDS:
        mask = train["kind"] == kind
        pid_a[mask] = fitted["pid_a"][kind]
        if kind != "sign":
            pid_b[mask] = fitted["pid_b"][kind]
    positive = (train["kind"] == "sign") & (train["K"] > 0)
    negative = (train["kind"] == "sign") & (train["K"] < 0)
    pid_b[positive] = fitted["pid_b"]["sign_positive"]
    pid_b[negative] = fitted["pid_b"]["sign_negative"]

    pid_a_by_kind = {
        kind: np.asarray(fitted["pid_a"][kind], dtype=float).copy()
        for kind in KINDS
    }
    pid_b_by_kind = {
        kind: np.asarray(fitted["pid_b"][kind], dtype=float).copy()
        for kind in KINDS if kind != "sign"
    }
    pid_b_by_kind["sign_positive"] = np.asarray(
        fitted["pid_b"]["sign_positive"], dtype=float).copy()
    pid_b_by_kind["sign_negative"] = np.asarray(
        fitted["pid_b"]["sign_negative"], dtype=float).copy()
    gains = {
        "fixed_pid": np.asarray(fixed_pid, dtype=float),
        "pid_a": pid_a,
        "pid_b": pid_b,
        "pid_a_by_kind": pid_a_by_kind,
        "pid_b_by_kind": pid_b_by_kind,
    }
    details = {
        "common_pid_search": search_info,
        "common_pid_seed": SEED,
        "type_pid_variant": "all_train",
        "type_pid_seed": PID_SEARCH_SEED,
        "type_pid_group_counts": {
            name: int(len(indices)) for name, indices in groups.items()},
        "type_pid_fit": {
            baseline: {
                component: row
                for component, row in components.items()
            }
            for baseline, components in metadata.items()
        },
    }
    return gains, details


def expand_type_gains(objects: dict[str, np.ndarray], fitted: dict,
                      baseline: str) -> np.ndarray:
    """Разворачивает train-fit коэффициенты на объекты оцениваемого split."""
    count = len(objects["kind"])
    gains = np.empty((count, 3), dtype=float)
    if baseline == "fixed_pid":
        gains[:] = np.asarray(fitted["fixed_pid"], dtype=float)
        return gains
    if baseline == "pid_a":
        for kind, coefficients in fitted["pid_a_by_kind"].items():
            gains[objects["kind"] == kind] = coefficients
        return gains
    if baseline == "pid_b":
        for kind, coefficients in fitted["pid_b_by_kind"].items():
            if kind in ("sign_positive", "sign_negative"):
                continue
            gains[objects["kind"] == kind] = coefficients
        positive = (objects["kind"] == "sign") & (objects["K"] > 0)
        negative = (objects["kind"] == "sign") & (objects["K"] < 0)
        gains[positive] = fitted["pid_b_by_kind"]["sign_positive"]
        gains[negative] = fitted["pid_b_by_kind"]["sign_negative"]
        return gains
    raise ValueError(f"unknown baseline: {baseline}")


def tune_individual_pid(objects: dict[str, np.ndarray], *, seed: int) -> tuple[np.ndarray, dict]:
    indices = np.arange(len(objects["kind"]), dtype=np.int64)
    gains, settled, iae = _tune_val_cma(objects, indices, seed=seed)
    return gains, {
        "algorithm": "ideal.step5b_switch._tune_val_cma (used by step8_test3)",
        "population": 10,
        "iterations": 18,
        "evaluations_per_object_max": 180,
        "seed": int(seed),
        "tuned_objects": int(len(indices)),
        "search_stabilized_fraction": float(np.mean(settled)),
        "median_search_iae_stabilized": (
            float(np.median(iae[settled])) if settled.any() else None),
    }


def save_individual_reference(path: Path, gains: np.ndarray, details: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, gains=np.asarray(gains, dtype=np.float32),
        details_json=np.asarray(json.dumps(details, ensure_ascii=False)))


def load_individual_reference(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as archive:
        return archive["gains"].copy(), json.loads(str(archive["details_json"].item()))


def save_baseline_fit(path: Path, gains: dict, details: dict) -> None:
    values = {
        "fixed_pid": gains["fixed_pid"],
        "pid_a_train": gains["pid_a"],
        "pid_b_train": gains["pid_b"],
    }
    values.update({f"pid_a_{kind}": row
                   for kind, row in gains["pid_a_by_kind"].items()})
    values.update({f"pid_b_{kind}": row
                   for kind, row in gains["pid_b_by_kind"].items()})
    values["details_json"] = np.asarray(json.dumps(details, ensure_ascii=False))
    np.savez_compressed(path, **values)


def load_baseline_fit(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as archive:
        gains = {
            "fixed_pid": archive["fixed_pid"].copy(),
            "pid_a": archive["pid_a_train"].copy(),
            "pid_b": archive["pid_b_train"].copy(),
            "pid_a_by_kind": {
                kind: archive[f"pid_a_{kind}"].copy()
                for kind in KINDS
            },
            "pid_b_by_kind": {
                kind: archive[f"pid_b_{kind}"].copy()
                for kind in ("unstable", "oscillatory", "sign_positive", "sign_negative")
            },
        }
        details = json.loads(str(archive["details_json"].item()))
    return gains, details


def load_current_cnn(data_dir: Path):
    """Читает выбранный step8_final checkpoint и его закреплённые настройки."""
    model, scales, target_mean, target_scale, selected_architecture = \
        _load_selected_encoder(data_dir)
    policy = _load_policy(data_dir)
    selection_path = data_dir / "step6b_selection.json"
    selection = (json.loads(selection_path.read_text(encoding="utf-8"))
                 if selection_path.exists() else {})
    derivative_alpha = float(selection.get("derivative_alpha", 0.90))
    gain_scale = float(selection.get("gain_scale", 1.0))
    regulator = LegacyCNNRegulator(
        model, scales, target_mean, target_scale, policy,
        gain_scale=gain_scale, derivative_alpha=derivative_alpha)
    details = {
        "selected_architecture": selected_architecture,
        "checkpoint": (selection.get("checkpoint")
                       or "ideal/data/adapt_encoder.npz via step8_final loader"),
        "derivative_alpha": derivative_alpha,
        "gain_scale": gain_scale,
        "selection_source": "ideal/step8_final._load_selected_encoder",
    }
    return regulator, details


def load_report_selected_cnn(data_dir: Path):
    """Загружает baseline fallback, который использует step8_report.py."""
    selection_path = data_dir / "step6c_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    checkpoint = data_dir / Path(selection["checkpoint"]).name
    model, scales, target_mean, target_scale = _load_encoder(checkpoint)
    policy = _load_policy(data_dir)
    regulator = LegacyCNNRegulator(
        model, scales, target_mean, target_scale, policy,
        gain_scale=float(selection["gain_scale"]),
        derivative_alpha=float(selection["derivative_alpha"]))
    return regulator, {
        "selected_architecture": selection["model"],
        "checkpoint": str(checkpoint),
        "derivative_alpha": float(selection["derivative_alpha"]),
        "gain_scale": float(selection["gain_scale"]),
        "selection_source": "ideal/step8_report.py via step6c_selection.json",
    }


def load_step5c_selected_cnn(data_dir: Path):
    """Загружает именно вариант, чья val-метрика записана в step5c_selection."""
    selection_path = data_dir / "step5c_selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["selected_model"] != "baseline":
        raise ValueError("step5c selected checkpoint is not the baseline encoder")
    checkpoint = data_dir / Path(selection["baseline_checkpoint"]).name
    model, scales, target_mean, target_scale = _load_encoder(checkpoint)
    policy = _load_policy(data_dir)
    regulator = LegacyCNNRegulator(
        model, scales, target_mean, target_scale, policy,
        gain_scale=1.0, derivative_alpha=0.90)
    return regulator, {
        "selected_architecture": selection["selected_model"],
        "checkpoint": str(checkpoint),
        "derivative_alpha": 0.90,
        "gain_scale": 1.0,
        "selection_source": "ideal/data/step5c_selection.json",
    }


__all__ = ["PIDRegulator", "fit_fixed_and_type_pid", "load_current_cnn",
           "load_baseline_fit", "load_individual_reference",
           "load_report_selected_cnn", "load_split", "load_step5c_selected_cnn",
           "save_baseline_fit", "save_individual_reference", "tune_individual_pid"]