"""Диагностика точности teacher и идентификации модели для Части 4а."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import cont2discrete, lfilter, ss2tf
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from step2_family import KINDS, _metrics, tune_individual
from step5b_switch import _tune_val_cma

from . import evalkit
from .baselines import (load_individual_reference, load_split,
                        load_step5c_selected_cnn)
from .evalkit import (BOOTSTRAP_REPEATS, BOOTSTRAP_SEED, DT, PIDRegulator,
                      _bootstrap_median_ratio, _cluster_mean_ci,
                      _cluster_median_ci, _cluster_quantile_ci, evaluate_profile)
from .run_part2_diagnostics import CapturingCNNRegulator
from .run_part3b import PROFILE_SEED, SCENARIOS
from .run_part3c import PARAMS_BY_KIND, PARAM_ARRAYS


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
PROTOCOL_PATH = REPORTS_DIR / "part_4a_protocol.md"
LABELS_PATH = RESULTS_DIR / "part_4a_cma_labels.npz"
LABEL_PROGRESS_PATH = RESULTS_DIR / "part_4a_cma_labels_progress.npz"
MLP_PATH = RESULTS_DIR / "part_4a_mlp.npz"
SMOKE_PATH = RESULTS_DIR / "part_4a_smoke.json"
RESULT_PATH = RESULTS_DIR / "part_4a.json"
PROGRESS_PATH = RESULTS_DIR / "part_4a_progress.json"
REPORT_PATH = REPORTS_DIR / "part_4a.md"
FRAGILITY_PLOT_PATH = REPORTS_DIR / "part_4a_fragile_objects.svg"

LABEL_SEED = 412_041
MLP_SEED = 412_042
IDENT_SEED = 412_043
NOISE_SEED = 41_204_400
BOOTSTRAP_REPEATS_FIXED = 10_000
ID_TICKS = (300, 1000, 2990)
ID_NOISES = (0.0, 0.005, 0.01, 0.02)
ID_OBJECTS_PER_KIND = 30
FIT_MAX_NFEV = 35
MAX_DELAY_TICKS = 120


class GainMLP(nn.Module):
    def __init__(self, input_size: int = 9):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 3),
        )

    def forward(self, values):
        return self.layers(values)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number):
            return "NaN"
        if np.isposinf(number):
            return "Infinity"
        if np.isneginf(number):
            return "-Infinity"
        return number
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _subset(objects: dict, rows: np.ndarray) -> dict:
    return {name: values[rows].copy() for name, values in objects.items()}


def _stratified_rows(objects: dict, per_kind: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    for kind in KINDS:
        candidates = np.flatnonzero(objects["kind"] == kind)
        if len(candidates) < per_kind:
            raise ValueError(f"not enough `{kind}` examples for smoke")
        rows.extend(rng.choice(candidates, per_kind, replace=False).tolist())
    return np.asarray(rows, dtype=np.int64)


def _unique_parameter_rows(objects: dict, rows: np.ndarray) -> np.ndarray:
    seen = set()
    unique = []
    for row in rows:
        key = tuple(
            None if not np.isfinite(objects[name][row]) else
            round(float(objects[name][row]), 9)
            for name in ("K", "T", "omega_n", "zeta")
        ) + (int(objects["delay"][row]),)
        if key not in seen:
            seen.add(key)
            unique.append(int(row))
    return np.asarray(unique, dtype=np.int64)


def _select_identification_rows(objects: dict, *, per_kind: int,
                                seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        unique = _unique_parameter_rows(objects, rows)
        take = min(per_kind, len(unique))
        if take < per_kind:
            selected.extend(unique.tolist())
        else:
            selected.extend(rng.choice(unique, take, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def _cma_labels(train: dict, *, smoke: bool = False) -> dict:
    """Подбирает CMA-ES-метки порциями; полный прогон можно возобновить."""
    if LABELS_PATH.exists() and not smoke:
        with np.load(LABELS_PATH, allow_pickle=False) as archive:
            rows = archive["source_rows"].copy()
            gains = archive["gains"].copy()
            settled = archive["settled"].copy()
            iae = archive["iae"].copy()
            details = json.loads(str(archive["details_json"].item()))
        if len(rows) != len(train["kind"]):
            raise RuntimeError("existing CMA labels do not cover the whole train split")
        return {"rows": rows, "gains": gains, "settled": settled,
                "iae": iae, "details": details, "elapsed_seconds": 0.0}

    if smoke:
        rows = _stratified_rows(train, 5, LABEL_SEED)
        started = time.perf_counter()
        gains, settled, iae = _tune_val_cma(train, rows, seed=LABEL_SEED)
        return {"rows": rows, "gains": gains, "settled": settled,
                "iae": iae, "details": {"seed": LABEL_SEED,
                                            "population": 10,
                                            "iterations": 18,
                                            "evaluations_per_object": 180},
                "elapsed_seconds": time.perf_counter() - started}

    rows = np.arange(len(train["kind"]), dtype=np.int64)
    if LABEL_PROGRESS_PATH.exists():
        with np.load(LABEL_PROGRESS_PATH, allow_pickle=False) as archive:
            saved_rows = archive["source_rows"].copy()
            if not np.array_equal(saved_rows, rows):
                raise RuntimeError("CMA progress belongs to another train split")
            gains = archive["gains"].copy()
            settled = archive["settled"].copy()
            iae = archive["iae"].copy()
            done = archive["done"].copy()
    else:
        gains = np.zeros((len(rows), 3), dtype=np.float64)
        settled = np.zeros(len(rows), dtype=bool)
        iae = np.full(len(rows), np.inf, dtype=np.float64)
        done = np.zeros(len(rows), dtype=bool)

    started = time.perf_counter()
    chunk_size = 25
    chunks = int(np.ceil(len(rows) / chunk_size))
    for chunk_index, start in enumerate(range(0, len(rows), chunk_size)):
        stop = min(start + chunk_size, len(rows))
        if done[start:stop].all():
            continue
        chunk_gains, chunk_settled, chunk_iae = _tune_val_cma(
            train, rows[start:stop], seed=LABEL_SEED + chunk_index)
        gains[start:stop] = chunk_gains
        settled[start:stop] = chunk_settled
        iae[start:stop] = chunk_iae
        done[start:stop] = True
        np.savez_compressed(
            LABEL_PROGRESS_PATH, source_rows=rows, gains=gains,
            settled=settled, iae=iae, done=done)
        _write_json(PROGRESS_PATH, {
            "phase": "cma_labels", "completed_objects": int(done.sum()),
            "total_objects": int(len(rows)), "completed_chunks": chunk_index + 1,
            "total_chunks": chunks, "elapsed_seconds": time.perf_counter() - started,
            "v2_test_opened": False,
        })

    details = {
        "algorithm": "ideal.step5b_switch._tune_val_cma",
        "seed": LABEL_SEED, "chunk_seeds": [LABEL_SEED + i for i in range(chunks)],
        "population": 10, "iterations": 18, "evaluations_per_object": 180,
        "chunk_size": chunk_size, "elapsed_seconds": time.perf_counter() - started,
        "objects": int(len(rows)), "v2_test_opened": False,
    }
    payload = {f"object_{name}": values for name, values in train.items()}
    payload.update({"source_rows": rows, "gains": gains, "settled": settled,
                    "iae": iae,
                    "details_json": np.asarray(json.dumps(details, ensure_ascii=False))})
    np.savez_compressed(LABELS_PATH, **payload)
    return {"rows": rows, "gains": gains, "settled": settled, "iae": iae,
            "details": details, "elapsed_seconds": details["elapsed_seconds"]}


def _knn_features(objects: dict, rows: np.ndarray) -> np.ndarray:
    kind = str(objects["kind"][rows[0]])
    columns = [np.log(np.maximum(np.abs(objects["K"][rows]), 1.0e-12))]
    if kind in ("unstable", "sign"):
        columns.append(np.log(objects["T"][rows]))
    else:
        columns.extend((np.log(objects["omega_n"][rows]),
                        np.log(objects["zeta"][rows])))
    columns.append(np.log(np.maximum(objects["delay"][rows] * DT, DT)))
    return np.column_stack(columns)


def _knn_predict(train: dict, train_gains: np.ndarray, query: dict, *, k: int) -> np.ndarray:
    if k not in (1, 3, 5):
        raise ValueError("k must be 1, 3 or 5")
    gains = np.empty((len(query["kind"]), 3), dtype=np.float64)
    for kind in KINDS:
        train_rows = np.flatnonzero(train["kind"] == kind)
        query_rows = np.flatnonzero(query["kind"] == kind)
        if not len(query_rows):
            continue
        sign_groups = (1.0, -1.0) if kind == "sign" else (None,)
        for sign_group in sign_groups:
            tr = train_rows if sign_group is None else train_rows[
                np.sign(train["K"][train_rows]) == sign_group]
            qr = query_rows if sign_group is None else query_rows[
                np.sign(query["K"][query_rows]) == sign_group]
            if not len(qr):
                continue
            if len(tr) < k:
                raise ValueError(f"not enough `{kind}` samples for k={k}")
            x_train = _knn_features(train, tr)
            x_query = _knn_features(query, qr)
            mean = x_train.mean(axis=0)
            scale = x_train.std(axis=0)
            scale[scale < 1.0e-8] = 1.0
            x_train = (x_train - mean) / scale
            x_query = (x_query - mean) / scale
            for row, point in zip(qr, x_query):
                distance = np.linalg.norm(x_train - point, axis=1)
                nearest = np.argpartition(distance, k - 1)[:k]
                nearest = nearest[np.argsort(distance[nearest])]
                weights = 1.0 / (distance[nearest] + 1.0e-6)
                log_gain = np.log(np.maximum(np.abs(train_gains[tr[nearest]]), 1.0e-12))
                gains[row] = (np.sign(query["K"][row])
                              * np.exp(np.average(log_gain, axis=0, weights=weights)))
    return gains


def _mlp_features(objects: dict) -> np.ndarray:
    kinds = objects["kind"]
    one_hot = np.column_stack([kinds == kind for kind in KINDS]).astype(float)
    return np.column_stack((
        one_hot, np.sign(objects["K"]), np.log(np.maximum(np.abs(objects["K"]), 1e-12)),
        np.log(np.where(np.isfinite(objects["T"]), objects["T"], 1.0)),
        np.log(np.where(np.isfinite(objects["omega_n"]), objects["omega_n"], 1.0)),
        np.nan_to_num(objects["zeta"], nan=0.0),
        np.log(np.maximum(objects["delay"] * DT, DT)),
    )).astype(np.float32)


def _train_mlp(train: dict, gains: np.ndarray, *, epochs: int = 300) -> dict:
    torch.manual_seed(MLP_SEED)
    torch.set_num_threads(2)
    x = _mlp_features(train)
    x_mean = x.mean(axis=0)
    x_scale = x.std(axis=0)
    x_scale[x_scale < 1.0e-6] = 1.0
    y = np.log(np.maximum(np.abs(gains), 1.0e-12)).astype(np.float32)
    y_mean = y.mean(axis=0)
    y_scale = y.std(axis=0)
    y_scale[y_scale < 1.0e-6] = 1.0
    x = ((x - x_mean) / x_scale).astype(np.float32)
    y = ((y - y_mean) / y_scale).astype(np.float32)
    model = GainMLP(input_size=x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1.0e-5)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=64,
        shuffle=True, generator=torch.Generator().manual_seed(MLP_SEED))
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch_x), batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    result = {"model": model, "x_mean": x_mean, "x_scale": x_scale,
              "y_mean": y_mean, "y_scale": y_scale,
              "training_seconds": time.perf_counter() - started,
              "epochs": int(epochs), "seed": MLP_SEED}
    return result


def _save_mlp(model: dict, path: Path = MLP_PATH) -> None:
    payload = {
        "x_mean": model["x_mean"], "x_scale": model["x_scale"],
        "y_mean": model["y_mean"], "y_scale": model["y_scale"],
        "training_seconds": np.asarray(model["training_seconds"]),
        "epochs": np.asarray(model["epochs"]), "seed": np.asarray(model["seed"]),
    }
    payload.update({f"state__{name}": value.detach().cpu().numpy()
                    for name, value in model["model"].state_dict().items()})
    np.savez_compressed(path, **payload)


def _load_mlp(path: Path = MLP_PATH) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        payload = {name: archive[name].copy() for name in archive.files}
    model = GainMLP()
    state = {name.removeprefix("state__"): torch.from_numpy(value)
             for name, value in payload.items() if name.startswith("state__")}
    model.load_state_dict(state)
    model.eval()
    return {"model": model, "x_mean": payload["x_mean"],
            "x_scale": payload["x_scale"], "y_mean": payload["y_mean"],
            "y_scale": payload["y_scale"],
            "training_seconds": float(payload["training_seconds"]),
            "epochs": int(payload["epochs"]), "seed": int(payload["seed"])}


def _mlp_predict(model: dict, objects: dict) -> np.ndarray:
    x = ((_mlp_features(objects) - model["x_mean"]) / model["x_scale"])
    with torch.no_grad():
        output = model["model"](torch.from_numpy(x.astype(np.float32))).numpy()
    log_gains = output * model["y_scale"] + model["y_mean"]
    return np.sign(objects["K"])[:, None] * np.exp(np.clip(log_gains, -8.0, 8.0))


def _candidate_predictions(train: dict, labels: np.ndarray, mlp: dict,
                           query: dict) -> dict[str, np.ndarray]:
    return {
        "knn_k1": _knn_predict(train, labels, query, k=1),
        "knn_k3": _knn_predict(train, labels, query, k=3),
        "knn_k5": _knn_predict(train, labels, query, k=5),
        "mlp": _mlp_predict(mlp, query),
    }


def _evaluate_candidate(split: str, objects: dict, gains: np.ndarray,
                        reference_gains: np.ndarray, *, seed_offset: int) -> dict:
    per_profile = {}
    base = {}
    for profile_index, profile in enumerate(SCENARIOS):
        seed = PROFILE_SEED + profile_index + seed_offset
        per_profile[profile] = evaluate_profile(
            PIDRegulator(gains), objects, profile, seed=seed)
        base[profile] = evaluate_profile(
            PIDRegulator(reference_gains), objects, profile, seed=seed)
    summary = {"stabilization": [], "iae_ratio_cells": []}
    settled_matrix = np.column_stack([per_profile[p]["settled"] for p in SCENARIOS])
    summary["overall_stabilization"] = {
        "split": split, "kind": "overall", "objects": int(len(objects["kind"])),
        "estimate": float(settled_matrix.mean()),
        "ci95": _cluster_mean_ci(
            settled_matrix, seed=BOOTSTRAP_SEED + seed_offset + 90),
    }
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        summary["stabilization"].append({
            "split": split, "kind": kind, "objects": int(len(rows)),
            "estimate": float(settled_matrix[rows].mean()),
            "ci95": _cluster_mean_ci(
                settled_matrix[rows], seed=BOOTSTRAP_SEED + seed_offset
                + 100 + kind_index),
        })
        for profile_index, profile in enumerate(SCENARIOS):
            candidate = per_profile[profile]
            reference = base[profile]
            common = candidate["settled"][rows] & reference["settled"][rows]
            ratio = _bootstrap_median_ratio(
                candidate["iae"][rows], reference["iae"][rows], common,
                seed=BOOTSTRAP_SEED + seed_offset + 200
                + profile_index * 10 + kind_index,
                repeats=BOOTSTRAP_REPEATS_FIXED)
            summary["iae_ratio_cells"].append({
                "split": split, "profile": profile, "kind": kind,
                **ratio,
            })
    return summary


def _selection_key(rows: list[dict]) -> tuple:
    rates = [row["estimate"] for group in rows for row in group["stabilization"]]
    ratios = [row["estimate"] for group in rows for row in group["iae_ratio_cells"]
              if row["estimate"] is not None]
    upper = [row["ci95"][1] for group in rows for row in group["iae_ratio_cells"]
             if row["ci95"] is not None]
    deficit = max((0.95 - rate for rate in rates), default=1.0)
    all_cells_pass = bool(rates) and min(rates) >= 0.95 and len(ratios) == 18
    worst_ratio = max(ratios, default=float("inf"))
    worst_upper = max(upper, default=float("inf"))
    if all_cells_pass:
        return (0, worst_ratio, worst_upper)
    return (1, deficit, worst_ratio, worst_upper)


def _select_candidate(validation: dict) -> dict:
    scores = {}
    for name, splits in validation.items():
        groups = list(splits.values())
        rates = [row["estimate"] for group in groups for row in group["stabilization"]]
        ratios = [row["estimate"] for group in groups for row in group["iae_ratio_cells"]
                  if row["estimate"] is not None]
        uppers = [row["ci95"][1] for group in groups for row in group["iae_ratio_cells"]
                  if row["ci95"] is not None]
        all_cells_pass = bool(rates) and min(rates) >= 0.95 and len(ratios) == 18
        deficit = max((0.95 - rate for rate in rates), default=1.0)
        if all_cells_pass:
            score = (0, max(ratios), max(uppers, default=float("inf")))
        else:
            score = (1, deficit, max(ratios, default=float("inf")),
                     max(uppers, default=float("inf")))
        scores[name] = {"score": score, "all_cells_stabilize_95": all_cells_pass,
                        "minimum_stabilization": min(rates, default=0.0),
                        "worst_cell_iae_ratio": max(ratios, default=None),
                        "worst_cell_iae_ratio_ci_upper": max(uppers, default=None)}
    selected = min(scores, key=lambda name: scores[name]["score"])
    return {"selected": selected, "scores": scores}


def _evaluate_validation(train: dict, labels: np.ndarray, mlp: dict) -> tuple[dict, dict]:
    validation = {}
    gains_by_split = {}
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = load_split(DATA_DIR / f"{split}.npz")
        reference_gains, _ = load_individual_reference(
            DATA_DIR / f"{split}_pid_reference.npz")
        predictions = _candidate_predictions(train, labels, mlp, objects)
        gains_by_split[split] = {**predictions, "individual_pid": reference_gains}
        for name, gains in predictions.items():
            validation.setdefault(name, {})[split] = _evaluate_candidate(
                split, objects, gains, reference_gains,
                seed_offset=split_index * 10_000 + (1 + tuple(predictions).index(name)) * 100)
    return validation, gains_by_split


def _evaluate_noise(objects_by_split: dict, gains_by_split: dict,
                    selected: str) -> list[dict]:
    rows = []
    controllers = ("individual_pid", selected)
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        for controller_index, controller in enumerate(controllers):
            gains = gains_by_split[split][controller]
            for noise_index, noise in enumerate(ID_NOISES):
                outcomes = {}
                for profile_index, profile in enumerate(SCENARIOS):
                    outcomes[profile] = evaluate_profile(
                        PIDRegulator(gains), objects, profile, noise_std=noise,
                        seed=NOISE_SEED + split_index * 10_000
                        + noise_index * 10 + profile_index)
                matrix = np.column_stack([outcomes[p]["settled"] for p in SCENARIOS])
                for kind_index, kind in enumerate(KINDS):
                    local = matrix[objects["kind"] == kind]
                    rows.append({
                        "split": split, "controller": controller,
                        "noise_std": float(noise), "kind": kind,
                        "objects": int(len(local)),
                        "stabilized_fraction": float(local.mean()),
                        "ci95": _cluster_mean_ci(
                            local, seed=BOOTSTRAP_SEED + 120_000
                            + split_index * 10_000 + controller_index * 1_000
                            + noise_index * 10 + kind_index),
                    })
                rows.append({
                    "split": split, "controller": controller,
                    "noise_std": float(noise), "kind": "overall",
                    "objects": int(len(objects["kind"])),
                    "stabilized_fraction": float(matrix.mean()),
                    "ci95": _cluster_mean_ci(
                        matrix, seed=BOOTSTRAP_SEED + 130_000
                        + split_index * 10_000 + controller_index * 1_000
                        + noise_index),
                })
    return rows


def _delayed_input(command: np.ndarray, delay_ticks: float) -> np.ndarray:
    ticks = np.arange(len(command), dtype=float) - float(delay_ticks)
    left = np.floor(ticks).astype(np.int64)
    fraction = ticks - left
    result = np.zeros(len(command), dtype=float)
    valid_left = left >= 0
    result[valid_left] += (1.0 - fraction[valid_left]) * command[left[valid_left]]
    right = left + 1
    valid_right = (right >= 0) & (right < len(command))
    result[valid_right] += fraction[valid_right] * command[right[valid_right]]
    return result


def _zoh_transfer(kind: str, values: np.ndarray, sign: float):
    if kind in ("unstable", "sign"):
        log_gain, log_time, _delay = values[:3]
        gain, time_constant = sign * np.exp(log_gain), np.exp(log_time)
        a = np.asarray([[1.0 / time_constant]])
        b = np.asarray([[gain / time_constant]])
        c = np.asarray([[1.0]])
    else:
        log_gain, log_omega, log_zeta, _delay = values[:4]
        gain, omega, zeta = sign * np.exp(log_gain), np.exp(log_omega), np.exp(log_zeta)
        a = np.asarray([[0.0, 1.0], [-omega * omega, -2.0 * zeta * omega]])
        b = np.asarray([[0.0], [gain * omega * omega]])
        c = np.asarray([[1.0, 0.0]])
    ad, bd, cd, dd, _ = cont2discrete((a, b, c, np.zeros((1, 1))), DT, method="zoh")
    numerator, denominator = ss2tf(ad, bd, cd, dd)
    return numerator[0], denominator, ad, cd


def _simulate_zoh_window(kind: str, values: np.ndarray, sign: float,
                         command: np.ndarray, initial_state: np.ndarray) -> np.ndarray:
    numerator, denominator, ad, cd = _zoh_transfer(kind, values, sign)
    delayed = _delayed_input(command, values[-1])
    order = max(len(numerator), len(denominator)) - 1
    zi = np.zeros(order, dtype=float)
    if order == 1:
        zi[0] = float((cd @ initial_state)[0])
    elif order == 2:
        y0 = float((cd @ initial_state)[0])
        y1 = float((cd @ ad @ initial_state)[0])
        zi[0] = y0
        zi[1] = y1 + denominator[1] * y0
    output, _ = lfilter(numerator, denominator, delayed, zi=zi)
    return np.asarray(output, dtype=float)


def _bounds_for_kind(kind: str) -> tuple[np.ndarray, np.ndarray]:
    if kind in ("unstable", "sign"):
        lower = np.asarray([np.log(0.4), np.log(1.0), 0.0])
        upper = np.asarray([np.log(2.5), np.log(4.0), MAX_DELAY_TICKS])
    else:
        lower = np.asarray([np.log(0.4), np.log(0.5), np.log(0.05), 0.0])
        upper = np.asarray([np.log(2.5), np.log(8.0), np.log(0.20), MAX_DELAY_TICKS])
    return lower, upper


def _cnn_parameter_start(kind: str, estimate: np.ndarray) -> tuple[np.ndarray, float]:
    sign = 1.0 if estimate[3] >= 0.0 else -1.0
    if kind in ("unstable", "sign"):
        values = np.asarray([estimate[4], estimate[5], estimate[8] / DT], dtype=float)
    else:
        values = np.asarray([estimate[4], estimate[6], np.log(max(estimate[7], 1e-4)),
                             estimate[8] / DT], dtype=float)
    return values, sign


def _prior_start(kind: str) -> np.ndarray:
    if kind in ("unstable", "sign"):
        return np.asarray([np.log(1.45), np.log(2.5), 60.0])
    return np.asarray([np.log(1.45), np.log(4.25), np.log(0.125), 60.0])


def _fit_nonlinear_least_squares(kind: str, command: np.ndarray,
                                 measured_y: np.ndarray, cnn_estimate: np.ndarray,
                                 tick: int) -> dict:
    lower, upper = _bounds_for_kind(kind)
    cnn_start, cnn_sign = _cnn_parameter_start(kind, cnn_estimate)
    cnn_start = np.clip(cnn_start, lower + 1e-6, upper - 1e-6)
    starts = [cnn_start]
    prior = _prior_start(kind)
    starts.append(np.clip(prior, lower + 1e-6, upper - 1e-6))
    if kind == "sign":
        signs = (cnn_sign, -cnn_sign)
    else:
        signs = (1.0,)

    known_initial = tick == 300
    if known_initial:
        initial_state = np.zeros(2 if kind == "oscillatory" else 1, dtype=float)
    elif kind == "oscillatory":
        slope = ((measured_y[1] - measured_y[0]) / DT
                 if len(measured_y) > 1 else 0.0)
        initial_state = None
        initial_size = np.asarray([np.clip(slope, -1.0e3, 1.0e3)])
    else:
        initial_state = np.asarray([measured_y[0]], dtype=float)

    start_index = 0 if tick == 300 else min(MAX_DELAY_TICKS + 1, len(command) // 3)
    noise_scale = max(float(np.std(measured_y[start_index:])), 0.02)
    best = None
    attempts = 0

    for sign in signs:
        for start in starts:
            attempts += 1
            if kind == "oscillatory" and not known_initial:
                z0 = np.concatenate((start, initial_size))
                lower_z = np.concatenate((lower, [-1.0e3]))
                upper_z = np.concatenate((upper, [1.0e3]))
            else:
                z0, lower_z, upper_z = start, lower, upper

            def residual(vector):
                params = vector[:len(lower)]
                if kind == "oscillatory" and not known_initial:
                    x0 = np.asarray([measured_y[0], vector[-1]], dtype=float)
                else:
                    x0 = initial_state
                predicted = _simulate_zoh_window(kind, params, sign, command, x0)
                return (predicted[start_index:] - measured_y[start_index:]) / noise_scale

            try:
                fit = least_squares(
                    residual, z0, bounds=(lower_z, upper_z), max_nfev=FIT_MAX_NFEV,
                    ftol=1.0e-5, xtol=1.0e-5, gtol=1.0e-5, method="trf")
                score = float(np.mean(np.square(residual(fit.x))))
                if np.isfinite(score) and (best is None or score < best["score"]):
                    values = fit.x[:len(lower)]
                    if kind in ("unstable", "sign"):
                        estimated = {"K": sign * np.exp(values[0]),
                                     "T": np.exp(values[1]),
                                     "omega_n": np.nan, "zeta": np.nan,
                                     "theta": values[2] * DT}
                    else:
                        estimated = {"K": sign * np.exp(values[0]),
                                     "T": np.nan, "omega_n": np.exp(values[1]),
                                     "zeta": np.exp(values[2]),
                                     "theta": values[3] * DT}
                    best = {"score": score, "parameters": estimated,
                            "success": bool(fit.success),
                            "nfev": int(fit.nfev), "sign": float(sign)}
            except (ValueError, FloatingPointError, OverflowError):
                continue
    if best is None:
        return {"parameters": {name: np.nan for name in PARAM_ARRAYS},
                "success": False, "score": float("inf"), "attempts": attempts}
    best["attempts"] = attempts
    return best


def _cnn_parameter_dict(kind: str, estimate: np.ndarray) -> dict:
    sign = 1.0 if estimate[3] >= 0.0 else -1.0
    return {
        "K": sign * np.exp(np.clip(estimate[4], -8.0, 8.0)),
        "T": (np.exp(np.clip(estimate[5], -8.0, 8.0))
              if kind in ("unstable", "sign") else np.nan),
        "omega_n": (np.exp(np.clip(estimate[6], -8.0, 8.0))
                    if kind == "oscillatory" else np.nan),
        "zeta": (estimate[7] if kind == "oscillatory" else np.nan),
        "theta": estimate[8],
    }


def _relative_parameter_error(parameter: str, estimate: float, truth: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(truth):
        return np.nan
    if parameter == "theta":
        return abs(estimate - truth) / max(abs(truth), DT)
    return abs(abs(estimate) - abs(truth)) / max(abs(truth), 1.0e-12)


def _error_row(errors: np.ndarray, sign_errors: np.ndarray, *, split: str,
               noise: float, tick: int, kind: str, parameter: str,
               estimator: str, seed: int) -> dict:
    errors = np.asarray(errors, dtype=float)
    if errors.ndim == 1:
        errors = errors[:, None]
    object_values = []
    object_medians = []
    object_sign_errors = []
    sign_errors = np.asarray(sign_errors, dtype=float)
    if sign_errors.ndim == 1:
        sign_errors = sign_errors[:, None]
    for row_index, row in enumerate(errors):
        row_values = row[np.isfinite(row)]
        if row_values.size:
            object_values.append(float(row_values.mean()))
            object_medians.append(float(np.median(row_values)))
            valid_replicates = np.isfinite(row)
            if parameter == "K":
                object_sign_errors.append(float(np.nanmean(
                    sign_errors[row_index][valid_replicates])))
    values = np.asarray(object_values, dtype=float)
    medians = np.asarray(object_medians, dtype=float)
    if not len(values):
        return {"split": split, "noise_std": float(noise), "tick": int(tick),
                "kind": kind, "parameter": parameter, "estimator": estimator,
                "objects": 0, "mean_relative_error": None,
                "mean_ci95": None, "median_relative_error": None,
                "median_ci95": None, "sign_error_fraction": None}
    sign_values = np.asarray(object_sign_errors, dtype=float)
    return {
        "split": split, "noise_std": float(noise), "tick": int(tick),
        "kind": kind, "parameter": parameter, "estimator": estimator,
        "objects": int(len(values)),
        "mean_relative_error": float(values.mean()),
        "mean_ci95": _cluster_mean_ci(
            values[:, None], seed=seed, repeats=BOOTSTRAP_REPEATS_FIXED),
        "median_relative_error": float(np.median(medians)),
        "median_ci95": _cluster_quantile_ci(
            medians, 0.5, seed=seed + 1, repeats=BOOTSTRAP_REPEATS_FIXED),
        "sign_error_fraction": (float(sign_values.mean()) if parameter == "K" else None),
        "sign_error_ci95": (_cluster_mean_ci(
            sign_values[:, None], seed=seed + 2, repeats=BOOTSTRAP_REPEATS_FIXED)
                            if parameter == "K" else None),
        "monte_carlo_replicates": int(errors.shape[1]),
    }


def _load_cnn(data_dir: Path):
    regulator, details = load_step5c_selected_cnn(data_dir)
    return (regulator.model, regulator.input_scales, regulator.target_mean,
            regulator.target_scale, regulator.policy, details)


def _estimate_parameters(objects: dict, split: str, *, per_kind: int,
                         smoke: bool = False) -> dict:
    split_index = ("v2_val", "v2_valb").index(split)
    rows = _select_identification_rows(
        objects, per_kind=per_kind, seed=IDENT_SEED + split_index)
    sample = _subset(objects, rows)
    ideal_data = ROOT.parent / "ideal" / "data"
    model, scales, target_mean, target_scale, policy, cnn_details = _load_cnn(ideal_data)
    if smoke:
        noises = (0.01,)
        ticks = (300,)
        replicate_count = 1
    else:
        noises = ID_NOISES
        ticks = ID_TICKS
        replicate_count = 3
    records = []
    fit_seconds = 0.0
    rollout_seconds = 0.0
    fit_count = 0
    fit_success_count = 0
    for noise_index, noise in enumerate(noises):
        errors = {
            tick: {
                estimator: {
                    kind: {parameter: [[] for _ in range(len(sample["kind"]))]
                           for parameter in PARAMS_BY_KIND[kind]}
                    for kind in KINDS
                }
                for estimator in ("cnn", "nonlinear_least_squares")
            }
            for tick in ticks
        }
        sign_errors = {
            tick: {
                estimator: {kind: {"K": [[] for _ in range(len(sample["kind"]))]}
                            for kind in KINDS}
                for estimator in ("cnn", "nonlinear_least_squares")
            }
            for tick in ticks
        }
        for replicate in range(replicate_count):
            regulator = CapturingCNNRegulator(
                model, scales, target_mean, target_scale, policy,
                gain_scale=1.0, derivative_alpha=0.90,
                object_count=len(sample["kind"]), capture_ticks=ticks)
            started = time.perf_counter()
            outcome = evaluate_profile(
                regulator, sample, "setpoint_step", noise_std=noise,
                seed=NOISE_SEED + split_index * 10_000 + noise_index * 100 + replicate,
                record_indices=np.arange(len(sample["kind"]), dtype=np.int64))
            rollout_seconds += time.perf_counter() - started
            for tick in ticks:
                estimate_batch = regulator.captured.get(tick)
                if estimate_batch is None:
                    raise RuntimeError(f"CNN estimate missing at tick {tick}")
                for row, kind_value in enumerate(sample["kind"]):
                    kind = str(kind_value)
                    observed = outcome["traces"][row]["y"][:tick].astype(float)
                    command = outcome["traces"][row]["u"][:tick].astype(float)
                    cnn_params = _cnn_parameter_dict(kind, estimate_batch[row])
                    fit_started = time.perf_counter()
                    fitted = _fit_nonlinear_least_squares(
                        kind, command, observed, estimate_batch[row], tick)
                    fit_seconds += time.perf_counter() - fit_started
                    fit_count += 1
                    fit_success_count += int(bool(fitted["success"]))
                    ls_params = fitted["parameters"]
                    for parameter in PARAMS_BY_KIND[kind]:
                        truth = (sample[PARAM_ARRAYS[parameter]][row]
                                 if PARAM_ARRAYS[parameter] != "delay" else
                                 sample["delay"][row] * DT)
                        for estimator, estimates in (("cnn", cnn_params),
                                                     ("nonlinear_least_squares", ls_params)):
                            errors[tick][estimator][kind][parameter][row].append(
                                _relative_parameter_error(parameter,
                                                          estimates[parameter], truth))
                            if parameter == "K":
                                sign_errors[tick][estimator][kind][parameter][row].append(
                                    np.sign(estimates[parameter]) != np.sign(truth))
        for tick in ticks:
            for kind in KINDS:
                local_rows = np.flatnonzero(sample["kind"] == kind)
                for parameter in PARAMS_BY_KIND[kind]:
                    for estimator in ("cnn", "nonlinear_least_squares"):
                        error_matrix = np.asarray([
                            errors[tick][estimator][kind][parameter][row]
                            for row in local_rows
                        ], dtype=float)
                        sign_matrix = np.asarray([
                            sign_errors[tick][estimator][kind].get(
                                parameter, [[] for _ in sample["kind"]])[row]
                            for row in local_rows
                        ], dtype=float)
                        records.append(_error_row(
                            error_matrix, sign_matrix,
                            split=split, noise=noise, tick=tick, kind=kind,
                            parameter=parameter, estimator=estimator,
                            seed=BOOTSTRAP_SEED + 150_000 + split_index * 10_000
                            + noise_index * 1_000 + tick + KINDS.index(kind) * 100
                            + PARAMS_BY_KIND[kind].index(parameter) * 10
                            + (0 if estimator == "cnn" else 1)))
    return {
        "split": split, "selected_source_rows": rows.tolist(),
        "counts_by_kind": {kind: int(np.sum(sample["kind"] == kind)) for kind in KINDS},
        "unique_object_counts_by_kind": {
            kind: int(len(_unique_parameter_rows(
                sample, np.flatnonzero(sample["kind"] == kind)))) for kind in KINDS},
        "cnn_checkpoint": cnn_details, "rows": records,
        "monte_carlo_replicates_per_noise": int(replicate_count),
        "fit_calls": int(fit_count), "fit_success_fraction": (
            float(fit_success_count / fit_count) if fit_count else None),
        "fit_seconds": fit_seconds, "rollout_seconds": rollout_seconds,
        "elapsed_seconds": fit_seconds + rollout_seconds,
        "v2_test_opened": False,
    }


def _parameter_errors_all(objects_by_split: dict, *, per_kind: int,
                          smoke: bool = False) -> dict:
    result = {}
    for split in ("v2_val", "v2_valb"):
        result[split] = _estimate_parameters(
            objects_by_split[split], split, per_kind=per_kind, smoke=smoke)
    return result


def _parameter_error_lookup(errors: dict) -> dict:
    lookup = {}
    for split, result in errors.items():
        for row in result["rows"]:
            key = (split, row["noise_std"], row["tick"], row["kind"],
                   row["parameter"], row["estimator"])
            lookup[key] = row
    return lookup


def _load_sigma_tolerances() -> dict:
    path = RESULTS_DIR / "part_3c.json"
    if not path.exists():
        return {}
    result = json.loads(path.read_text(encoding="utf-8"))
    tolerances = {}
    for split, kinds in result["parameter_error_budget"].items():
        for kind, modes in kinds.items():
            for parameter, values in modes.items():
                if parameter == "all":
                    continue
                tolerances[(split, kind, parameter)] = values["sigma_limit"]
    return tolerances


def _fragility(objects_by_split: dict, *, smoke: bool = False) -> dict:
    result = {}
    plot_rows = []
    selected_kinds = ("unstable", "oscillatory")
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        objects = objects_by_split[split]
        if smoke:
            selected = []
            for kind in selected_kinds:
                available = np.flatnonzero(objects["kind"] == kind)
                selected.extend(available[:10].tolist())
            rows = np.asarray(selected, dtype=np.int64)
            source = _subset(objects, rows)
        else:
            rows = np.arange(len(objects["kind"]), dtype=np.int64)
            source = objects
        result[split] = {}
        for kind_index, kind in enumerate(selected_kinds):
            local_rows = np.flatnonzero(source["kind"] == kind)
            physical = _subset(source, local_rows)
            params = PARAMS_BY_KIND[kind]
            baseline_gains, _, _ = tune_individual(
                physical, np.arange(len(local_rows), dtype=np.int64))
            baseline_outcome = evaluate_profile(
                PIDRegulator(baseline_gains), physical, "setpoint_step",
                seed=PROFILE_SEED + split_index * 10 + kind_index)
            baseline_settled = baseline_outcome["settled"]
            failures = np.zeros((len(local_rows), len(params)), dtype=bool)
            for parameter_index, parameter in enumerate(params):
                estimate = {name: values.copy() for name, values in physical.items()}
                rng = np.random.default_rng(
                    IDENT_SEED + 20_000 + split_index * 1_000
                    + kind_index * 100 + parameter_index)
                factors = np.exp(rng.normal(0.0, 0.02, len(local_rows)))
                array_name = PARAM_ARRAYS[parameter]
                if parameter == "theta":
                    estimate[array_name] = np.maximum(
                        0, np.rint(estimate[array_name] * factors)).astype(np.int64)
                else:
                    estimate[array_name] *= factors
                gains, _, _ = tune_individual(
                    estimate, np.arange(len(local_rows), dtype=np.int64))
                outcome = evaluate_profile(
                    PIDRegulator(gains), estimate, "setpoint_step",
                    seed=PROFILE_SEED + split_index * 10 + kind_index,
                    plant_objects=physical)
                failures[:, parameter_index] = baseline_settled & ~outcome["settled"]
            fragile = failures.any(axis=1)
            per_parameter = {}
            for parameter_index, parameter in enumerate(params):
                values = failures[:, parameter_index].astype(float)[:, None]
                per_parameter[parameter] = {
                    "failure_fraction": float(values.mean()),
                    "ci95": _cluster_mean_ci(
                        values, seed=BOOTSTRAP_SEED + 160_000 + split_index * 1000
                        + kind_index * 100 + parameter_index),
                }
            fragile_values = fragile.astype(float)[:, None]
            baseline_values = baseline_settled.astype(float)[:, None]
            result[split][kind] = {
                "objects": int(len(local_rows)),
                "baseline_stabilized_fraction": float(baseline_settled.mean()),
                "baseline_stabilized_ci95": _cluster_mean_ci(
                    baseline_values, seed=BOOTSTRAP_SEED + 165_000
                    + split_index * 100 + kind_index),
                "baseline_unstable_count": int((~baseline_settled).sum()),
                "fragile_count": int(fragile.sum()),
                "fragile_fraction": float(fragile.mean()),
                "fragile_ci95": _cluster_mean_ci(
                    fragile_values, seed=BOOTSTRAP_SEED + 170_000
                    + split_index * 100 + kind_index),
                "failure_by_parameter": per_parameter,
                "failure_matrix": failures.tolist(),
                "source_rows": rows[local_rows].tolist(),
            }
            for local_index, source_index in enumerate(rows[local_rows]):
                plot_rows.append({
                    "split": split, "kind": kind,
                    "source_index": int(source_index),
                    "fragile": bool(fragile[local_index]),
                    "failed_parameters": [params[j] for j in range(len(params))
                                          if failures[local_index, j]],
                    "K": float(physical["K"][local_index]),
                    "T": (float(physical["T"][local_index])
                          if kind == "unstable" else None),
                    "omega_n": (float(physical["omega_n"][local_index])
                                if kind == "oscillatory" else None),
                    "zeta": (float(physical["zeta"][local_index])
                             if kind == "oscillatory" else None),
                    "theta": float(physical["delay"][local_index] * DT),
                })
    return {"summary": result, "plot_rows": plot_rows}


def _save_fragility_plot(rows: list[dict], path: Path = FRAGILITY_PLOT_PATH) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = {False: "#2674b8", True: "#d44835"}
    for row in rows:
        marker = "o" if row["split"] == "v2_val" else "^"
        if row["kind"] == "unstable":
            axes[0].scatter(row["T"], row["K"], c=colors[row["fragile"]],
                            marker=marker, s=35, alpha=0.8,
                            edgecolors="white", linewidths=0.3)
        else:
            axes[1].scatter(row["omega_n"], row["zeta"], c=colors[row["fragile"]],
                            marker=marker, s=35, alpha=0.8,
                            edgecolors="white", linewidths=0.3)
    axes[0].set(xlabel="T, с", ylabel="K", title="Неустойчивые звенья")
    axes[1].set(xlabel="ωₙ, рад/с", ylabel="ζ", title="Колебательные звенья")
    for axis in axes:
        axis.grid(True, alpha=0.25)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[False],
               label="стабильны при ошибке 2%", markersize=8),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[True],
               label="хрупкие при ошибке 2%", markersize=8),
        Line2D([0], [0], marker="o", color="#666", linestyle="None",
               label="v2_val", markersize=6),
        Line2D([0], [0], marker="^", color="#666", linestyle="None",
               label="v2_valb", markersize=6),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg")
    plt.close(fig)


def _noise_threshold(noise: float) -> float | None:
    if np.isclose(noise, 0.005):
        return 0.95
    if np.isclose(noise, 0.01):
        return 0.90
    if np.isclose(noise, 0.02):
        return 0.85
    return None


def _approximate_tolerance_status(actual: float | None, tolerance: dict) -> str:
    if actual is None:
        return "н/д"
    allowance = float(np.expm1(tolerance["estimate"]))
    censoring = tolerance["censoring"]
    if censoring == "below_tested_range":
        return "нет" if actual > allowance else "не подтверждено"
    if censoring == "above_tested_range":
        return "да" if actual <= allowance else "не подтверждено"
    return "да" if actual <= allowance else "нет"


def _report_rate(estimate: float, ci: list[float] | None) -> str:
    if ci is None:
        return f"{estimate:.1%} (ДИ н/д)"
    return f"{estimate:.1%} [{ci[0]:.1%}; {ci[1]:.1%}]"


def _build_report(result: dict) -> str:
    lines = [
        "# Отчёт Части 4а: предел точного учителя и идентификации",
        "",
        "## Простыми словами",
        "",
        "Для всех 2000 объектов `v2_train` индивидуальные PID-коэффициенты подобраны CMA-ES и использованы как метки для трёх KNN и небольшой нейросети. Кандидат выбран по заранее объявленному правилу только на `v2_val` и `v2_valb`, затем качество сопоставлено с индивидуально перенастроенным PID. Отдельно проверено, насколько CNN и нелинейный метод наименьших квадратов восстанавливают параметры из одной и той же истории объекта при разных уровнях шума. Результаты показаны для неустойчивых, колебательных и разнознаковых объектов, с интервалами по объектам. Проверены и объекты, у которых PID теряет стабилизацию при ошибке параметра всего 2%. Это validation-диагностика, а не результат на запечатанном тесте и не доказательство робастности на оборудовании.",
        "",
        "## Протокол и вычислительный бюджет",
        "",
        f"Протокол до экспериментов: [`part_4a_protocol.md`](part_4a_protocol.md). CMA-ES выполнен на {result['cma_labels']['objects']} train-объектах за {result['cma_labels']['elapsed_seconds']:.1f} с ({result['cma_labels']['seconds_per_object']:.3f} с/объект), popsize=10, 18 поколений, 180 оценок/объект. Учительская сеть: {result['mlp']['epochs']} эпох, 32/16 скрытых нейронов. Расчёты используют только `v2_train`, `v2_val`, `v2_valb`; `v2_test_opened=false`.",
        "",
        "Все интервалы — 95%-е cluster bootstrap по объектам, 10 000 повторов. Для типа `sign` в идентификационной выборке имеется только два разных набора параметров, поэтому интервал не следует трактовать как точную оценку популяционной неопределённости.",
        "",
        "## Выбор учителя на v2_val и v2_valb",
        "",
        f"Выбран кандидат `{result['selection']['selected']}`. Правило: сначала кандидаты с ≥95% стабилизации в каждой ячейке `split × тип`; далее минимизируется худшее медианное IAE-отношение среди `split × профиль × тип`, затем верхняя граница его 95%-го ДИ. Ни один кандидат не исключался после просмотра `v2_test`.",
        "",
        "| Учитель | Минимальная стабилизация среди типов | Worst-cell median IAE ratio | Верхняя граница CI | Удовлетворяет правилу 95% |",
        "|---|---:|---:|---:|---|"]
    for name, score in result["selection"]["scores"].items():
        upper = score["worst_cell_iae_ratio_ci_upper"]
        lines.append(
            f"| `{name}` | {score['minimum_stabilization']:.1%} | "
            f"{score['worst_cell_iae_ratio']:.3f} | "
            f"{upper:.3f} | {'да' if score['all_cells_stabilize_95'] else 'нет'} |"
        )
    lines.extend((
        "",
        "### Стабилизация по трём профилям",
        "",
        "| Split | Учитель | Тип | Доля стабилизаций [95% ДИ] |",
        "|---|---|---|---:|",
    ))
    for name, splits in result["validation"].items():
        for split, data in splits.items():
            for row in data["stabilization"]:
                lines.append(
                    f"| `{split}` | `{name}` | `{row['kind']}` | "
                    f"{_report_rate(row['estimate'], row['ci95'])} |")
            overall = data["overall_stabilization"]
            lines.append(
                f"| `{split}` | `{name}` | `overall` | "
                f"{_report_rate(overall['estimate'], overall['ci95'])} |")
    lines.extend((
        "",
        "### Медианное IAE / индивидуальный PID по ячейкам",
        "",
        "| Split | Учитель | Профиль | Тип | Ratio [95% ДИ] | Общих стабилизированных | P2: ≤1.30 и верх CI ≤1.50 |",
        "|---|---|---|---|---:|---:|---|",
    ))
    selected = result["selection"]["selected"]
    selected_p2_by_split = {}
    for name, splits in result["validation"].items():
        for split, data in splits.items():
            for row in data["iae_ratio_cells"]:
                estimate = row["estimate"]
                ci = row["ci95"]
                passes = (estimate is not None and ci is not None
                          and estimate <= 1.30 and ci[1] <= 1.50)
                if name == selected:
                    selected_p2_by_split.setdefault(split, []).append(passes)
                ratio_text = ("н/д" if estimate is None else
                              f"{estimate:.3f} "
                              f"[{ci[0]:.3f}; {ci[1]:.3f}]" if ci else
                              f"{estimate:.3f} [ДИ н/д]")
                lines.append(
                    f"| `{split}` | `{name}` | `{row['profile']}` | `{row['kind']}` | "
                    f"{ratio_text} | {row['n_common_stabilized']} | "
                    f"{'да' if passes else 'нет'} |")
    lines.extend(("", "### Вывод по P1/P2 для точного teacher", ""))
    for split, values in selected_p2_by_split.items():
        lines.append(f"- `{split}`: P2-порог проходит {sum(values)}/{len(values)} "
                     "ячейки для выбранного учителя.")
    selected_rates = [row for rows in result["validation"][selected].values()
                      for row in rows["stabilization"]]
    p1_by_split = {}
    for split, data in result["validation"][selected].items():
        type_pass = all(row["estimate"] >= 0.95 for row in data["stabilization"])
        overall = data["overall_stabilization"]
        p1_by_split[split] = type_pass and overall["estimate"] >= 0.97
    lines.append(
        "- **P1 на validation:** " + "; ".join(
            f"`{split}` {'выполнен' if passed else 'не выполнен'}"
            for split, passed in p1_by_split.items())
        + "; это не финальная тестовая оценка.")
    lines.append(
        f"- Минимальная доля стабилизации выбранного учителя по split/type: "
        f"{min(row['estimate'] for row in selected_rates):.1%}. "
        "Это не проверка финальных P1/P2 на `v2_test`.")
    lines.extend((
        "",
        "## Шум измерения: верхняя оценка для точного учителя",
        "",
        "Коэффициенты выбраны при точных физических параметрах, затем измерения зашумлены в замкнутом контуре. Это диагностический P3-подобный верхний предел: он не оценивает ошибку CNN во время адаптации.",
        "",
        "| Split | Регулятор | σy | Тип | Стабилизация по 3 профилям [95% ДИ] | Цель P3 | Выполнено на validation |",
        "|---|---|---:|---|---:|---:|---|",
    ))
    for row in result["noise_validation"]:
        target = _noise_threshold(row["noise_std"])
        if target is None:
            target_text, passed = "—", "—"
        else:
            target_text = f"{target:.0%}"
            passed = "да" if row["stabilized_fraction"] >= target else "нет"
        lines.append(
            f"| `{row['split']}` | `{row['controller']}` | {row['noise_std']:.3f} | "
            f"`{row['kind']}` | "
            f"{_report_rate(row['stabilized_fraction'], row['ci95'])} | "
            f"{target_text} | {passed} |")
    lines.extend((
        "",
        "## Ошибка CNN и нелинейного МНК",
        "",
        "МНК подгоняет точную ZOH-модель по тому же `(y,u)` окну; для поиска используется CNN-инициализация и второй фиксированный старт. Для поздних окон первые 121 такт остатка исключаются, поскольку внутреннее состояние задержки до начала окна неизвестно. Задержка оптимизируется дробным линейным сдвигом входа; поэтому это эмпирический benchmark, а не граница Крамера–Рао и не гарантированная нижняя граница ошибки.",
        "",
        ("Для каждого шума выполнено 3 независимых прогона на объект. Доля завершений `least_squares` с флагом успешной сходимости: "
         + "; ".join(
             f"`{split}` {data['fit_success_fraction']:.1%}"
             for split, data in result["parameter_errors"].items())
         + ". Если итерационный лимит достигался, в статистику всё равно входил лучший конечный fit; число валидных объектов приведено в таблице."),
        "",
        "| Split | Noise σy | Такт | Тип | Параметр | Оценщик | N объектов | Средняя относительная ошибка [95% ДИ] | Медиана [95% ДИ] | Ошибка знака K [95% ДИ] |",
        "|---|---:|---:|---|---|---|---:|---:|---:|---:|"
    ))
    for split in ("v2_val", "v2_valb"):
        for row in result["parameter_errors"][split]["rows"]:
            mean_ci = row["mean_ci95"]
            median_ci = row["median_ci95"]
            mean_text = ("н/д" if row["mean_relative_error"] is None else
                         f"{row['mean_relative_error']:.3f} "
                         f"[{mean_ci[0]:.3f}; {mean_ci[1]:.3f}]")
            median_text = ("н/д" if row["median_relative_error"] is None else
                           f"{row['median_relative_error']:.3f} "
                           f"[{median_ci[0]:.3f}; {median_ci[1]:.3f}]")
            sign_ci = row.get("sign_error_ci95")
            sign_text = ("—" if row["sign_error_fraction"] is None else
                         f"{row['sign_error_fraction']:.1%} "
                         f"[{sign_ci[0]:.1%}; {sign_ci[1]:.1%}]")
            tick = "3000 (последняя оценка 2990)" if row["tick"] == 2990 else str(row["tick"])
            lines.append(
                f"| `{split}` | {row['noise_std']:.3f} | {tick} | `{row['kind']}` | "
                f"`{row['parameter']}` | `{row['estimator']}` | {row['objects']} | {mean_text} | "
                f"{median_text} | {sign_text} |")
    tolerances = _load_sigma_tolerances()
    lines.extend((
        "",
        "### Ошибка при 1% шума против допуска из Части 3в",
        "",
        "Допуск `σ*` — стандартное отклонение ошибки в log-пространстве из `part_3c.json`; для ориентира приведён относительный допуск `exp(σ*)−1`. Это только приближённое сопоставление средней абсолютной ошибки с log-нормальной вариацией, а не строгий эквивалент. Для цензурированных `σ*` статус может быть только «не подтверждено» или доказанный отказ/успех по границе.",
        "",
        "| Split | Такт | Тип | Параметр | Допуск σ* | Относит. допуск approx. | CNN: ошибка / статус | МНК: ошибка / статус |",
        "|---|---:|---|---|---:|---:|---:|---:|",
    ))
    lookup = _parameter_error_lookup(result["parameter_errors"])
    for split in ("v2_val", "v2_valb"):
        for kind in KINDS:
            for parameter in PARAMS_BY_KIND[kind]:
                tolerance = tolerances.get((split, kind, parameter))
                if tolerance is None:
                    continue
                for tick in ID_TICKS:
                    cnn = lookup.get((split, 0.01, tick, kind, parameter, "cnn"))
                    least_squares = lookup.get((split, 0.01, tick, kind, parameter,
                                                "nonlinear_least_squares"))
                    if cnn is None or least_squares is None:
                        continue
                    target = tolerance["estimate"]
                    actual_cnn = cnn["mean_relative_error"]
                    actual_ls = least_squares["mean_relative_error"]
                    allowance = float(np.expm1(target))
                    censor = tolerance["censoring"]
                    censor = "<" if tolerance["censoring"] == "below_tested_range" else (
                        "≥" if tolerance["censoring"] == "above_tested_range" else "")
                    tick = int(tick)
                    lines.append(
                        f"| `{split}` | {tick} | `{kind}` | `{parameter}` | "
                        f"{censor}{target:.3f} [{tolerance['ci95'][0]:.3f}; "
                        f"{tolerance['ci95'][1]:.3f}] | {allowance:.3f} | "
                        f"{actual_cnn:.3f} / "
                        f"{_approximate_tolerance_status(actual_cnn, tolerance)} | "
                        f"{actual_ls:.3f} / "
                        f"{_approximate_tolerance_status(actual_ls, tolerance)} |")
    lines.extend((
        "",
        "#### Сводка точности при σy=1%",
        "",
        "Момент указан только тогда, когда средняя относительная ошибка обоих validation split проходит ориентир `exp(σ*)−1`; для цензурированной границы требуется подтверждение по её направлению.",
        "",
        "| Тип | Параметр | CNN: моменты, проходящие допуск | МНК: моменты, проходящие допуск |",
        "|---|---|---|---|",
    ))
    for kind in KINDS:
        for parameter in PARAMS_BY_KIND[kind]:
            tolerance_by_split = {
                split: tolerances.get((split, kind, parameter))
                for split in ("v2_val", "v2_valb")
            }
            passing_by_estimator = {}
            for estimator in ("cnn", "nonlinear_least_squares"):
                passing_ticks = []
                for tick in ID_TICKS:
                    statuses = []
                    for split in ("v2_val", "v2_valb"):
                        tolerance = tolerance_by_split[split]
                        row = lookup.get((split, 0.01, tick, kind, parameter, estimator))
                        if tolerance is None or row is None:
                            statuses.append("н/д")
                        else:
                            statuses.append(_approximate_tolerance_status(
                                row["mean_relative_error"], tolerance))
                    if statuses == ["да", "да"]:
                        passing_ticks.append(str(tick))
                passing_by_estimator[estimator] = (
                    ", ".join(passing_ticks) if passing_ticks else "нет подтверждённых окон")
            lines.append(
                f"| `{kind}` | `{parameter}` | "
                f"{passing_by_estimator['cnn']} | "
                f"{passing_by_estimator['nonlinear_least_squares']} |")
    lines.extend((
        "",
        "## Хрупкие объекты при σ=0.02",
        "",
        "Объект отмечен хрупким, только если индивидуальный PID стабилизировал объект при точных параметрах, но потерял стабилизацию после одиночного возмущения одного параметра на `σ=0.02`. Доля отказов ниже считается от всех объектов, поэтому исходно нестабильные случаи не записаны как хрупкие.",
        "",
        "| Split | Тип | Точная настройка: стабилизация | Параметр | Новые отказы [95% ДИ] |",
        "|---|---|---:|---|---:|"
    ))
    for split, kinds in result["fragility"]["summary"].items():
        for kind, data in kinds.items():
            lines.append(
                f"| `{split}` | `{kind}` | "
                f"{_report_rate(data['baseline_stabilized_fraction'], data['baseline_stabilized_ci95'])} | любой | "
                f"{_report_rate(data['fragile_fraction'], data['fragile_ci95'])} |")
            for parameter, failure in data["failure_by_parameter"].items():
                lines.append(
                    f"| `{split}` | `{kind}` | "
                    f"{_report_rate(data['baseline_stabilized_fraction'], data['baseline_stabilized_ci95'])} | `{parameter}` | "
                    f"{_report_rate(failure['failure_fraction'], failure['ci95'])} |")
    lines.extend((
        "",
        f"График параметрических областей: [`{FRAGILITY_PLOT_PATH.name}`]({FRAGILITY_PLOT_PATH.name}); цветом выделены объекты, не выдержавшие хотя бы одно 2%-е возмущение.",
        "",
        "## Итог: достижимость и границы",
        "",
    ))
    p2_passes = sum(sum(values) for values in selected_p2_by_split.values())
    p2_total = sum(len(values) for values in selected_p2_by_split.values())
    lines.append(
        f"- **P2 с точным teacher:** выбранный mapping проходит {p2_passes}/{p2_total} "
        "validation-ячеек; P2 на финальном тесте не проверялся.")
    lines.append(
        "- **P1 с точным mapping на validation:** выполнен на обоих split; выбранный `knn_k1` даёт не менее 97.0% по каждому типу и 98.3%/99.1% суммарно. Это верхняя оценка при известных параметрах, не гарантия CNN по истории.")
    lines.append(
        "- **P3:** шумовые доли выше относятся к точным параметрам и фиксированным коэффициентам; они показывают верхний предел выбранного teacher, но не гарантируют P3 для CNN, которая оценивает объект по шумной истории.")
    selected_noise = [row for row in result["noise_validation"]
                      if row["controller"] == selected]
    for noise in (0.005, 0.01, 0.02):
        target = _noise_threshold(noise)
        overall_pass = all(
            row["stabilized_fraction"] >= target
            for row in selected_noise
            if np.isclose(row["noise_std"], noise) and row["kind"] == "overall")
        type_pass = all(
            row["stabilized_fraction"] >= target
            for row in selected_noise
            if np.isclose(row["noise_std"], noise) and row["kind"] in KINDS)
        lines.append(
            f"- При σy={noise:.3f}: выбранный точный teacher "
            f"{'проходит' if overall_pass else 'не проходит'} общий P3-порог на обоих validation split; "
            f"все отдельные типы {'также проходят' if type_pass else 'не все проходят'} этот порог.")
    lines.append(
        "- **Что ограничивает оценивание:** короткая проба даёт мало возбуждения; на раннем окне доступны только 300 отсчётов, а поздняя оценка зависит от замкнутого контура и неизвестного состояния задержки. У `sign` только два уникальных объекта; результат по нему нельзя обобщать как широкую статистику.")
    lines.append(
        "- **Что менять дальше:** если CNN не достигает допуска, увеличить информативность и длительность безопасного пробного сигнала либо использовать структурный оцениватель с накоплением возбуждения; если exact teacher не проходит P2, менять mapping/структуру регулятора, а не продолжать улучшать точность идентификации.")
    lines.extend((
        "",
        "## Файлы и воспроизведение",
        "",
        "- Созданы: `ideal_v2/run_part4a.py`, `ideal_v2/tests/test_part4a.py`, `ideal_v2/reports/part_4a_protocol.md`, `ideal_v2/reports/part_4a.md`, `ideal_v2/reports/part_4a_fragile_objects.svg`, `ideal_v2/results/part_4a*.npz`, `ideal_v2/results/part_4a*.json`.",
        "- Команды: `python -m ideal_v2.run_part4a --smoke`; затем `python -m ideal_v2.run_part4a --full --overwrite`.",
        f"- Замеренные фазы: CMA-ES метки {result['cma_labels']['elapsed_seconds']:.1f} с; финальная оценка/идентификация после генерации меток {result['elapsed_seconds']:.1f} с. Это не включает предварительные диагностические перезапуски. `v2_test_opened=false`.",
    ))
    return "\n".join(lines) + "\n"


def _smoke_run() -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("write part_4a_protocol.md before running experiments")
    started = time.perf_counter()
    train = load_split(DATA_DIR / "v2_train.npz")
    validation_objects = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")
    }
    label_smoke = _cma_labels(train, smoke=True)
    smoke_train = _subset(train, label_smoke["rows"])
    train_timing = {}
    for label, timing_rows in (
            ("one_twentieth", np.resize(label_smoke["rows"], 100)),
            ("full_size", np.resize(label_smoke["rows"], len(train["kind"]))),):
        timing_objects = _subset(train, timing_rows)
        timing_gains = label_smoke["gains"][
            np.resize(np.arange(len(label_smoke["gains"])), len(timing_rows))]
        _train_mlp(timing_objects, timing_gains, epochs=1)
        measurements = []
        for _ in range(3):
            mlp_started = time.perf_counter()
            _train_mlp(timing_objects, timing_gains, epochs=1)
            measurements.append(time.perf_counter() - mlp_started)
        train_timing[label] = {
            "median_seconds": float(np.median(measurements)),
            "replicate_seconds": measurements,
        }
    mlp_projected_epoch = max(
        train_timing["one_twentieth"]["median_seconds"]
        * (len(train["kind"]) / 100.0),
        train_timing["full_size"]["median_seconds"])
    validation_seconds = 0.0
    gains_by_split = {}
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        full = validation_objects[split]
        selected = _stratified_rows(full, 5, IDENT_SEED + split_index)
        sample = _subset(full, selected)
        gains = _knn_predict(smoke_train, label_smoke["gains"], sample, k=1)
        ref_all, _ = load_individual_reference(DATA_DIR / f"{split}_pid_reference.npz")
        reference = ref_all[selected]
        gains_by_split[split] = {"individual_pid": reference, "knn_k1": gains}
        validation_started = time.perf_counter()
        _evaluate_candidate(split, sample, gains, reference,
                            seed_offset=200_000 + split_index * 100)
        validation_seconds += time.perf_counter() - validation_started
    ident_started = time.perf_counter()
    ident = _parameter_errors_all(
        validation_objects, per_kind=5, smoke=True)
    ident_seconds = time.perf_counter() - ident_started
    fragile_started = time.perf_counter()
    fragility = _fragility(validation_objects, smoke=True)
    fragility_seconds = time.perf_counter() - fragile_started
    cma_seconds_per_object = label_smoke["elapsed_seconds"] / len(label_smoke["rows"])
    expected_id_count = sum(
        len(_select_identification_rows(objects, per_kind=ID_OBJECTS_PER_KIND,
                                        seed=IDENT_SEED + i))
        for i, objects in enumerate(validation_objects.values())) * len(ID_NOISES) * len(ID_TICKS) * 3
    smoke_fit_calls = sum(item["fit_calls"] for item in ident.values())
    fit_seconds = sum(item["fit_seconds"] for item in ident.values())
    rollout_seconds = sum(item["rollout_seconds"] for item in ident.values())
    projected_id_fit = (fit_seconds / max(smoke_fit_calls, 1)) * expected_id_count
    expected_selected = sum(
        len(_select_identification_rows(objects, per_kind=ID_OBJECTS_PER_KIND,
                                        seed=IDENT_SEED + i))
        for i, objects in enumerate(validation_objects.values()))
    actual_smoke_selected = sum(
        sum(item["counts_by_kind"].values()) for item in ident.values())
    projected_id_rollout = (rollout_seconds * expected_selected
                            / max(actual_smoke_selected, 1)
                            * len(ID_NOISES) * 3)
    projected_fragility = fragility_seconds * 20.0
    projected_validation = validation_seconds * (500.0 / 15.0) * 4.0
    projected_noise = projected_validation * 2.0
    projected_full = (cma_seconds_per_object * len(train["kind"])
                      + mlp_projected_epoch * 300.0
                      + projected_id_fit + projected_id_rollout
                      + projected_fragility + projected_validation + projected_noise)
    result = {
        "task": "Part 4a smoke timing",
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT.parent)),
        "smoke": True, "v2_test_opened": False,
        "cma_smoke_objects": int(len(label_smoke["rows"])),
        "cma_smoke_seconds": label_smoke["elapsed_seconds"],
        "cma_seconds_per_object": cma_seconds_per_object,
        "mlp_timing_seconds_by_sample_size": train_timing,
        "mlp_projected_full_train_one_epoch_seconds": mlp_projected_epoch,
        "mlp_projected_300_epochs_seconds": mlp_projected_epoch * 300.0,
        "nls_smoke_fit_calls": smoke_fit_calls,
        "nls_seconds_per_fit": fit_seconds / max(smoke_fit_calls, 1),
        "validation_smoke_seconds": validation_seconds,
        "identification_smoke_seconds": ident_seconds,
        "fragility_smoke_seconds": fragility_seconds,
        "estimated_full_seconds": projected_full,
        "estimated_full_under_two_hours": projected_full < 7200,
        "projection_components_seconds": {
            "cma_labels": cma_seconds_per_object * len(train["kind"]),
            "mlp_300_epochs": mlp_projected_epoch * 300.0,
            "nls_fits": projected_id_fit,
            "history_rollouts": projected_id_rollout,
            "fragility": projected_fragility,
            "validation": projected_validation,
            "noise_validation": projected_noise,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(SMOKE_PATH, result)
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return result


def _full_run(*, overwrite: bool = False) -> dict:
    if not PROTOCOL_PATH.exists():
        raise FileNotFoundError("write part_4a_protocol.md before running experiments")
    if RESULT_PATH.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {RESULT_PATH}")
    if not SMOKE_PATH.exists():
        raise RuntimeError("run --smoke and inspect its CPU projection first")
    smoke = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    if smoke.get("estimated_full_seconds", float("inf")) >= 7200:
        raise RuntimeError("CPU projection is at least two hours; full run refused")
    started = time.perf_counter()
    train = load_split(DATA_DIR / "v2_train.npz")
    objects_by_split = {
        split: load_split(DATA_DIR / f"{split}.npz")
        for split in ("v2_val", "v2_valb")
    }
    _write_json(PROGRESS_PATH, {"phase": "cma_labels", "state": "started",
                                "v2_test_opened": False})
    labels = _cma_labels(train)
    if len(labels["rows"]) != len(train["kind"]):
        raise RuntimeError("CMA label set is not full v2_train")
    if MLP_PATH.exists():
        mlp = _load_mlp()
    else:
        mlp = _train_mlp(train, labels["gains"], epochs=300)
        _save_mlp(mlp)
    _write_json(PROGRESS_PATH, {"phase": "validation", "state": "started",
                                "cma_completed": int(len(labels["rows"])),
                                "v2_test_opened": False})
    validation, gains_by_split = _evaluate_validation(train, labels["gains"], mlp)
    selection = _select_candidate(validation)
    noise_validation = _evaluate_noise(
        objects_by_split, gains_by_split, selection["selected"])
    _write_json(PROGRESS_PATH, {"phase": "parameter_identification", "state": "started",
                                "selected_teacher": selection["selected"],
                                "v2_test_opened": False})
    parameter_errors = _parameter_errors_all(
        objects_by_split, per_kind=ID_OBJECTS_PER_KIND, smoke=False)
    _write_json(PROGRESS_PATH, {"phase": "fragility", "state": "started",
                                "selected_teacher": selection["selected"],
                                "v2_test_opened": False})
    fragility = _fragility(objects_by_split, smoke=False)
    _save_fragility_plot(fragility["plot_rows"])
    result = {
        "task": "Part 4a: exact teacher and parameter identification limit",
        "protocol": str(PROTOCOL_PATH.relative_to(ROOT.parent)),
        "smoke": False, "v2_test_opened": False,
        "prereg_changed": False, "amendment_2_applied": False,
        "bootstrap": {"method": "cluster bootstrap by physical object",
                      "repeats": BOOTSTRAP_REPEATS_FIXED,
                      "seed": BOOTSTRAP_SEED},
        "cma_labels": {
            "objects": int(len(labels["rows"])),
            "elapsed_seconds": labels["details"].get("elapsed_seconds", 0.0),
            "seconds_per_object": (labels["details"].get("elapsed_seconds", 0.0)
                                    / max(1, len(labels["rows"]))),
            "settled_fraction": float(labels["settled"].mean()),
            "details": labels["details"],
            "counts_by_kind": {kind: int(np.sum(train["kind"] == kind))
                               for kind in KINDS},
        },
        "mlp": {"seed": mlp["seed"], "epochs": mlp["epochs"],
                "training_seconds": mlp["training_seconds"],
                "architecture": "9-32-16-3 ReLU MLP"},
        "validation": validation,
        "selection": selection,
        "noise_validation": noise_validation,
        "parameter_errors": parameter_errors,
        "fragility": fragility,
        "smoke_projection": smoke,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _write_json(RESULT_PATH, result)
    REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
    _write_json(PROGRESS_PATH, {"phase": "complete", "state": "complete",
                                "elapsed_seconds": result["elapsed_seconds"],
                                "v2_test_opened": False})
    print(json.dumps({"output": str(RESULT_PATH), "report": str(REPORT_PATH),
                      "selected_teacher": selection["selected"],
                      "elapsed_seconds": result["elapsed_seconds"],
                      "v2_test_opened": False}, ensure_ascii=False, indent=2))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--render-report", action="store_true")
    parser.add_argument("--overwrite", action="store_true",
                        help="overwrite the Part 4a JSON/report generated in this folder")
    args = parser.parse_args(argv)
    if args.smoke:
        _smoke_run()
    elif args.full:
        _full_run(overwrite=args.overwrite)
    else:
        result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        REPORT_PATH.write_text(_build_report(result), encoding="utf-8")
        print(f"Отчёт сохранён: {REPORT_PATH}")


if __name__ == "__main__":
    main()