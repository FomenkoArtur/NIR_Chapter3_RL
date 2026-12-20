"""Единственный финальный прогон восьми систем на запечатанном v2_test."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from step2_family import KINDS
from step3_data import STEPS
from step5_adapt import _infer_encoder, _window

from . import run_part4a, run_part4b, run_part5, run_part6b
from .baselines import (expand_type_gains, load_baseline_fit, load_split,
                        load_step5c_selected_cnn, tune_individual_pid)
from .evalkit import (BOOTSTRAP_REPEATS, ControllerContext, LegacyCNNRegulator,
                      PIDRegulator, evaluate_profile)
from .final_eval import (acquire_final_test_lock, load_v2_test_once,
                         mark_final_test_lock)
from .hybrid_v2 import select_robust_gains
from .student_v2 import StudentController


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = Path(__file__).resolve().parent
DATA_DIR = MODULE_DIR / "data"
RESULTS_DIR = MODULE_DIR / "results"
IDEAL_DATA_DIR = PROJECT_ROOT / "ideal" / "data"
CONFIG_PATH = MODULE_DIR / "final_config.json"
LOCK_PATH = RESULTS_DIR / "v2_test.lock"
PROGRESS_DIR = RESULTS_DIR / "final_eval_progress"
PROGRESS_PATH = PROGRESS_DIR / "manifest.json"
FINAL_JSON_PATH = RESULTS_DIR / "final_ideal_v2.json"
FINAL_REPORT_PATH = MODULE_DIR / "reports" / "FINAL.md"
INDIVIDUAL_PATH = RESULTS_DIR / "final_individual_pid.npz"
PREFLIGHT_TAG = "final-ideal-v2-preflight"
KIND_WEIGHTS = {"unstable": 0.4, "oscillatory": 0.4, "sign": 0.2}
OUTCOME_FIELDS = (
    "settled", "iae", "peak_y", "cold_peak", "max_abs_u", "max_delta_u",
    "saturated_ticks", "rate_limited_ticks",
)
SYSTEM_LABELS = {
    "common_pid": "Общий ПИД",
    "pid_a": "PID-A",
    "pid_b": "PID-B",
    "individual_pid": "Индивидуальный ПИД",
    "canonical_cnn": "Каноническая CNN",
    "hybrid_b": "Гибрид ветки B",
    "student_part5": "Ученик Части 5",
    "exact_teacher_oracle": "Точный teacher (oracle)",
}
FINAL_BATCH_REGULATORS = 4
KIND_LABELS = {
    "unstable": "неустойчивые",
    "oscillatory": "колебательные",
    "sign": "разнознаковые",
    "overall": "все типы",
}
PROFILE_LABELS = {
    "setpoint_step": "скачок задания",
    "input_disturbance": "входное возмущение",
    "linear_trend": "линейный тренд",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_tree_sha256() -> str:
    paths = []
    for folder in (PROJECT_ROOT / "ideal", MODULE_DIR):
        paths.extend(path for path in folder.rglob("*.py")
                     if "__pycache__" not in path.parts)
    digest = hashlib.sha256()
    for path in sorted(set(paths), key=lambda item: item.relative_to(PROJECT_ROOT).as_posix()):
        relative = path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8")
        digest.update(relative + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True,
        encoding="utf-8", errors="replace").strip()


def _git_diff_is_empty(*arguments: str) -> bool:
    completed = subprocess.run(
        ["git", "diff", "--quiet", *arguments], cwd=PROJECT_ROOT,
        text=True, capture_output=True, check=False)
    if completed.returncode not in (0, 1):
        raise RuntimeError(f"git diff failed: {completed.stderr.strip()}")
    return completed.returncode == 0


def _git_status_except_idea() -> list[str]:
    output = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=PROJECT_ROOT, text=True, encoding="utf-8", errors="replace")
    return [line for line in output.splitlines()
            if line[3:].replace("\\", "/").split(" -> ")[-1].strip().strip('"')
            and not line[3:].replace("\\", "/").split(" -> ")[-1]
            .strip().strip('"').startswith(".idea/")]


def _test_seal(path: Path) -> str:
    text = path.read_text(encoding="ascii").strip()
    token = text.split()[0]
    if len(token) != 64 or any(char not in "0123456789abcdefABCDEF" for char in token):
        raise RuntimeError(f"invalid v2_test seal file: {path}")
    return token.lower()


def _input_paths(config: dict) -> dict[str, Path]:
    return {
        "v2_test": DATA_DIR / "v2_test.npz",
        "v2_test_seal": DATA_DIR / "v2_test.sha256",
        "v2_train": DATA_DIR / "v2_train.npz",
        "train_baselines": DATA_DIR / "v2_train_pid_baselines.npz",
        "cma_labels": RESULTS_DIR / "part_4a_cma_labels.npz",
        "canonical_encoder": IDEAL_DATA_DIR / "adapt_encoder.npz",
        "canonical_policy": IDEAL_DATA_DIR / "rung0_model.npz",
        "canonical_selection": IDEAL_DATA_DIR / "step5c_selection.json",
        "student_checkpoint": PROJECT_ROOT / config["student_part5"]["checkpoint"],
    }


def _verify_prereg() -> dict:
    prereg = MODULE_DIR / "PREREG.md"
    if not _git_diff_is_empty("prereg-ideal-v2", "--", "ideal_v2/PREREG.md"):
        raise RuntimeError("PREREG.md отличается от prereg-ideal-v2")
    text = prereg.read_text(encoding="utf-8")
    required = ("97%", "95%", "1.30", "1.50", "90%", "85%", "0.5%")
    missing = [value for value in required if value not in text]
    if missing:
        raise RuntimeError(f"пороги PREREG.md не совпали с протоколом: {missing}")
    amendment_paths = [
        MODULE_DIR / "PREREG_AMENDMENT_1.md",
        MODULE_DIR / "PREREG_AMENDMENT_2.md",
        MODULE_DIR / "PREREG_AMENDMENT_3.md",
    ]
    for path in amendment_paths:
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        if not _git_diff_is_empty("HEAD", "--", rel):
            raise RuntimeError(f"незакоммиченная поправка prereg: {rel}")
    amendment_text = [path.read_text(encoding="utf-8").lower().replace("**", "")
                      for path in amendment_paths]
    if ("не меняет пороги p1, p2 или p3" not in amendment_text[0]
            or "исходный p2" not in amendment_text[1]
            or "p2′ не заменяет и не отменяет p2" not in amendment_text[1]
            or "не меняет p1, p3" not in amendment_text[1]
            or "не меняет критерии" not in amendment_text[2]
            or "сохранить исходные пороги p1, p2 и p3" not in amendment_text[2]):
        raise RuntimeError("одна из поправок не подтверждает сохранение P1–P3")
    return {
        "prereg_tag_diff_empty": True,
        "amendments_committed": True,
        "p1_p2_p3_source": "ideal_v2/PREREG.md; amendments only register systems/clarifications",
        "prereg_sha256": _sha256(prereg),
        "amendment_sha256": {
            path.name: _sha256(path) for path in amendment_paths
        },
    }


def _build_identity(*, require_clean_tree: bool) -> tuple[dict, dict]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["systems"] != list(SYSTEM_LABELS):
        raise RuntimeError("порядок/состав систем final_config.json изменился")
    expected_criteria = (
        config["p1"] == {"overall": 0.97, "each_kind": 0.95}
        and config["p2"] == {"median_ratio": 1.30, "ci95_upper": 1.50}
        and config["p3"] == {"0.005": 0.95, "0.01": 0.90, "0.02": 0.85}
        and config["bootstrap"]["repeats"] == 10_000
        and config["bootstrap"]["seed"] == 20_261_215
        and config["noise_std"] == [0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02]
    )
    if not expected_criteria:
        raise RuntimeError("final_config.json не сохраняет пороги P1–P3/CI")
    branch = _git("branch", "--show-current")
    if branch != "ideal-v2":
        raise RuntimeError(f"финальная оценка требует ветку ideal-v2, получена {branch}")
    commit = _git("rev-parse", "HEAD")
    tag_commit = _git("rev-parse", f"refs/tags/{PREFLIGHT_TAG}")
    if tag_commit != commit:
        raise RuntimeError(f"{PREFLIGHT_TAG} не указывает на текущий коммит")
    dirty = _git_status_except_idea()
    if require_clean_tree and dirty:
        raise RuntimeError(f"рабочее дерево не чистое (кроме .idea): {dirty[:12]}")
    prereg_info = _verify_prereg()
    artifacts = {}
    for name, path in _input_paths(config).items():
        if not path.is_file():
            raise FileNotFoundError(f"required final input is missing: {path}")
        artifacts[name] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    expected_test = config["v2_test_sha256"].lower()
    sealed_test = _test_seal(_input_paths(config)["v2_test_seal"])
    if artifacts["v2_test"]["sha256"] != expected_test or sealed_test != expected_test:
        raise RuntimeError("хэш v2_test.npz не совпадает с запечатанной конфигурацией")
    expected_student = config["student_part5"]["checkpoint_sha256"].lower()
    if artifacts["student_checkpoint"]["sha256"] != expected_student:
        raise RuntimeError("checkpoint выбранного ученика не совпадает с зарегистрированным SHA-256")
    lock_exists = LOCK_PATH.exists()
    identity = {
        "commit": commit,
        "branch": branch,
        "preflight_tag": PREFLIGHT_TAG,
        "source_tree_sha256": _source_tree_sha256(),
        "config_sha256": _sha256(CONFIG_PATH),
        "artifacts": artifacts,
        "prereg": prereg_info,
    }
    evidence = {
        "working_tree": "clean except .idea" if not dirty else "dirty (resume only)",
        "dirty_paths": dirty,
        "tag_commit": tag_commit,
        "lock_exists": lock_exists,
        "hashes": {
            "code": identity["source_tree_sha256"],
            "configuration": identity["config_sha256"],
            "student_checkpoint": artifacts["student_checkpoint"]["sha256"],
            "v2_test": artifacts["v2_test"]["sha256"],
        },
    }
    return identity, {"config": config, "evidence": evidence}


def preflight() -> dict:
    identity, details = _build_identity(require_clean_tree=True)
    if LOCK_PATH.exists():
        raise RuntimeError("lock уже существует; preflight для первого запуска прекращён")
    if PROGRESS_DIR.exists() or FINAL_JSON_PATH.exists() or FINAL_REPORT_PATH.exists():
        raise RuntimeError("финальные артефакты уже существуют; повторная оценка запрещена")
    with tempfile.TemporaryDirectory(
            prefix="final-lock-copy-", dir=MODULE_DIR / "tests") as temporary_dir:
        copied_lock = Path(temporary_dir) / "v2_test.lock"
        identity_copy = {"preflight_copy": "do-not-open-test"}
        acquire_final_test_lock(copied_lock, identity=identity_copy)
        try:
            acquire_final_test_lock(copied_lock, identity=identity_copy)
        except RuntimeError:
            lock_copy_result = "PASS: второй захват временной копии отклонён"
        else:
            raise RuntimeError("lock copy accepted a second run")
    result = {
        "preflight": "PASS",
        "commit": identity["commit"],
        "branch": identity["branch"],
        "tag": identity["preflight_tag"],
        **details["evidence"],
        "prereg": identity["prereg"],
        "input_artifacts": identity["artifacts"],
        "lock_second_acquire_test": lock_copy_result,
        "v2_test_npz_loaded": False,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


class HybridBController:
    """Гибрид CNN→KNN с safety-фильтром и зафиксированным PI-резервом."""

    def __init__(self, total_objects: int, model, input_scales, target_mean,
                 target_scale, policy, train: dict, labels: np.ndarray,
                 gain_limits: dict, uncertainty_threshold: float,
                 pi_gains: np.ndarray):
        self.total_objects = int(total_objects)
        self.model = model
        self.input_scales = input_scales
        self.target_mean = target_mean
        self.target_scale = target_scale
        self.policy = policy
        self.train = train
        self.labels = labels
        self.gain_limits = gain_limits
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.pi_gains = np.asarray(pi_gains, dtype=float)
        self.reserve_by_index = np.zeros(self.total_objects, dtype=bool)
        self.feasible_by_index = np.zeros(self.total_objects, dtype=bool)
        self.uncertainty_by_index = np.full(self.total_objects, np.nan)
        self.pid = None

    def reset(self, context: ControllerContext) -> None:
        count = len(context.indices)
        window = _window(context.y_history, context.u_history,
                         context.activation_tick)
        cnn_estimates = _infer_encoder(
            self.model, window, self.input_scales,
            self.target_mean, self.target_scale)
        cnn_parameters = np.vstack([
            run_part4b._parameter_dict_to_arrays(
                run_part4a._cnn_parameter_dict(context.kind, estimate))
            for estimate in cnn_estimates
        ])
        uncertainty = np.empty(count, dtype=float)
        for row in range(count):
            fitted = run_part4b._fit_nls_with_covariance(
                context.kind,
                context.u_history[row, :context.activation_tick].astype(float),
                context.y_history[row, :context.activation_tick].astype(float),
                cnn_estimates[row])
            uncertainty[row] = fitted["uncertainty_score"]
        query = run_part4b._estimate_to_object(context.objects, cnn_parameters)
        query, _ = run_part4b._project_query_to_train(self.train, query)
        knn_gains = run_part4a._knn_predict(self.train, self.labels, query, k=1)
        filtered = select_robust_gains(
            query, knn_gains, uncertainty, limits=self.gain_limits)
        gains = filtered["gains"].copy()
        reserve = ((context.kind == "oscillatory")
                   & (~np.isfinite(uncertainty)
                      | (uncertainty > self.uncertainty_threshold)))
        if np.any(reserve):
            gains[reserve] = self.pi_gains
        self.reserve_by_index[context.indices] = reserve
        self.feasible_by_index[context.indices] = filtered["robust_feasible"]
        self.uncertainty_by_index[context.indices] = uncertainty
        self.pid = PIDRegulator(gains)
        local_context = replace(context, indices=np.arange(count, dtype=np.int64))
        self.pid.reset(local_context)

    def step(self, measurement, reference, tick):
        if self.pid is None:
            raise RuntimeError("HybridBController.step called before reset")
        return self.pid.step(measurement, reference, tick)


def _new_student(payload: dict, config: dict) -> StudentController:
    settings = config["student_part5"]
    return StudentController(
        payload["models"], payload["input_scales"], payload["target_mean"],
        payload["target_scale"], payload["code_bounds"], mode=settings["mode"],
        uncertainty_threshold=settings["uncertainty_threshold"], use_fallback=True,
        device=torch.device("cpu"))


def _make_regulators(objects: dict, *, fitted_baselines: dict,
                     individual_gains: np.ndarray, exact_gains: np.ndarray,
                     canonical, student_payload: dict, train: dict,
                     labels: np.ndarray, gain_limits: dict,
                     config: dict) -> tuple[dict, dict]:
    count = len(objects["kind"])
    controllers = {
        "common_pid": PIDRegulator(fitted_baselines["fixed_pid"]),
        "pid_a": PIDRegulator(expand_type_gains(objects, fitted_baselines, "pid_a")),
        "pid_b": PIDRegulator(expand_type_gains(objects, fitted_baselines, "pid_b")),
        "individual_pid": PIDRegulator(individual_gains),
        "canonical_cnn": LegacyCNNRegulator(
            canonical.model, canonical.input_scales, canonical.target_mean,
            canonical.target_scale, canonical.policy, gain_scale=1.0,
            derivative_alpha=0.90),
        "hybrid_b": HybridBController(
            count, canonical.model, canonical.input_scales,
            canonical.target_mean, canonical.target_scale, canonical.policy,
            train, labels, gain_limits,
            config["hybrid_b"]["uncertainty_threshold"],
            np.asarray(config["hybrid_b"]["pi_reserve_gains"], dtype=float)),
        "student_part5": _new_student(student_payload, config),
        "exact_teacher_oracle": PIDRegulator(exact_gains),
    }
    return controllers, controllers


def _repeat_objects(objects: dict, blocks: int) -> dict:
    return {name: np.concatenate([values] * blocks, axis=0)
            for name, values in objects.items()}


def _evaluate_all(objects: dict, *, profile: str, noise_std: float, seed: int,
                  probe: np.ndarray, fitted_baselines: dict,
                  individual_gains: np.ndarray, exact_gains: np.ndarray,
                  canonical, student_payload: dict, train: dict,
                  labels: np.ndarray, gain_limits: dict, config: dict,
                  actuator_limit: float | None = None,
                  slew_limit: float | None = None,
                  switch_objects: dict | None = None,
                  switch_tick: int | None = None) -> tuple[dict, dict, dict]:
    names = config["systems"]
    outcomes = {}
    diagnostics = {}
    signatures = None
    count = len(objects["kind"])
    noise = run_part4b._measurement_noise(count, noise_std, seed)
    for start in range(0, len(names), FINAL_BATCH_REGULATORS):
        batch_names = names[start:start + FINAL_BATCH_REGULATORS]
        controllers, _ = _make_regulators(
            objects, fitted_baselines=fitted_baselines,
            individual_gains=individual_gains, exact_gains=exact_gains,
            canonical=canonical, student_payload=student_payload, train=train,
            labels=labels, gain_limits=gain_limits, config=config)
        batch_controllers = [controllers[name] for name in batch_names]
        stacked_objects = _repeat_objects(objects, len(batch_names))
        stacked_switch = (None if switch_objects is None else
                          _repeat_objects(switch_objects, len(batch_names)))
        stacked_noise = None if noise is None else np.tile(noise, (len(batch_names), 1))
        routed = run_part4b._StackedRegulator(batch_controllers, count)
        result = evaluate_profile(
            routed, stacked_objects, profile, noise_std=noise_std, seed=seed,
            noise_samples=stacked_noise, probe_signal=probe,
            actuator_limit=actuator_limit, slew_limit=slew_limit,
            switch_objects=stacked_switch, switch_tick=switch_tick)
        current_signatures = result["common_start_signature_by_kind"]
        if signatures is None:
            signatures = current_signatures
        elif signatures != current_signatures:
            raise RuntimeError(
                f"controllers did not share identical initial plant states: "
                f"first={signatures}, next={current_signatures}")
        for local_index, name in enumerate(batch_names):
            block = slice(local_index * count, (local_index + 1) * count)
            outcomes[name] = {field: result[field][block].copy()
                              for field in OUTCOME_FIELDS}
            controller = batch_controllers[local_index]
            reserve = np.zeros(count, dtype=bool)
            feasible = np.zeros(count, dtype=bool)
            if isinstance(controller, HybridBController):
                reserve = controller.reserve_by_index.copy()
                feasible = controller.feasible_by_index.copy()
            elif isinstance(controller, StudentController):
                stats = controller.summary()
                fractions = np.asarray(
                    stats["fallback_episode_fraction_by_object"], dtype=float)
                reserve[:min(count, len(fractions))] = fractions[:count] > 0.0
            diagnostics[name] = {
                "reserve_activated": reserve,
                "robust_feasible": feasible,
            }
    return outcomes, diagnostics, signatures or {}


def _switch_objects(objects: dict) -> tuple[dict, dict]:
    switched = {name: values.copy() for name, values in objects.items()}
    mapping = {}
    plant_fields = ("K", "T", "omega_n", "zeta", "delay")
    for kind in KINDS:
        rows = np.flatnonzero(objects["kind"] == kind)
        unique = {}
        for row in rows:
            signature = tuple(
                None if not np.isfinite(objects[field][row]) else float(objects[field][row])
                for field in plant_fields)
            unique.setdefault(signature, []).append(int(row))
        groups = list(unique.values())
        if len(groups) < 2:
            raise RuntimeError(f"cannot switch within family {kind}: fewer than two plants")
        for group_index, group in enumerate(groups):
            source_group = groups[(group_index + 1) % len(groups)]
            source = source_group[0]
            for row in group:
                for field in plant_fields:
                    switched[field][row] = objects[field][source]
                mapping[str(row)] = int(source)
    return switched, {
        "mapping_rule": "cyclic next distinct physical object within family",
        "distinct_objects_by_kind": {
            kind: len({tuple(float(objects[field][row]) for field in plant_fields
                            if np.isfinite(objects[field][row]))
                       for row in np.flatnonzero(objects["kind"] == kind)})
            for kind in KINDS
        },
        "row_source_indices": mapping,
    }


def _condition_plan(config: dict) -> list[dict]:
    conditions = []
    for noise_index, noise in enumerate(config["noise_std"]):
        for profile_index, profile in enumerate(config["profiles"]):
            conditions.append({
                "key": f"main_n{noise_index}_{profile}",
                "category": "main", "noise_index": noise_index,
                "noise_std": float(noise), "profile": profile,
                "seed": int(config["evaluation_seed"] + noise_index * 1000
                             + profile_index * 10),
                "actuator_limit": None, "slew_limit": None,
                "switch": False,
            })
    for limiter_index, limiter in enumerate(config["supplementary_actuator_conditions"]):
        for profile_index, profile in enumerate(config["profiles"]):
            conditions.append({
                "key": f"{limiter['name']}_{profile}",
                "category": limiter["name"], "noise_index": 0,
                "noise_std": 0.0, "profile": profile,
                "seed": int(config["evaluation_seed"] + 100_000
                             + limiter_index * 100 + profile_index * 10),
                "actuator_limit": limiter.get("actuator_limit"),
                "slew_limit": limiter.get("slew_limit"),
                "switch": False,
            })
    switch = config["plant_switch"]
    conditions.append({
        "key": "plant_switch", "category": "plant_switch",
        "noise_index": 0, "noise_std": float(switch["noise_std"]),
        "profile": switch["profile"],
        "seed": int(config["evaluation_seed"] + 200_000),
        "actuator_limit": None, "slew_limit": None, "switch": True,
    })
    return conditions


def _write_npz_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(path)


def _condition_path(key: str) -> Path:
    return PROGRESS_DIR / f"{key}.npz"


def _save_condition(key: str, outcomes: dict, diagnostics: dict) -> None:
    payload = {}
    for system, values in outcomes.items():
        for field, array in values.items():
            payload[f"{system}__{field}"] = np.asarray(array)
    for system, values in diagnostics.items():
        for field, array in values.items():
            payload[f"{system}__diag__{field}"] = np.asarray(array)
    _write_npz_atomic(_condition_path(key), payload)


def _load_condition(key: str, systems: list[str]) -> tuple[dict, dict]:
    with np.load(_condition_path(key), allow_pickle=False) as archive:
        data = {name: archive[name].copy() for name in archive.files}
    outcomes = {system: {field: data[f"{system}__{field}"]
                         for field in OUTCOME_FIELDS}
                for system in systems}
    diagnostics = {system: {
        field: data[f"{system}__diag__{field}"]
        for field in ("reserve_activated", "robust_feasible")}
        for system in systems}
    return outcomes, diagnostics


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _resume_manifest(identity: dict, resume: bool) -> dict:
    if not resume:
        PROGRESS_DIR.mkdir(parents=True, exist_ok=False)
        manifest = {"identity": identity, "completed_conditions": []}
        _atomic_json(PROGRESS_PATH, manifest)
        return manifest
    if not PROGRESS_PATH.is_file():
        if PROGRESS_DIR.exists() and any(PROGRESS_DIR.iterdir()):
            raise RuntimeError("resume progress manifest is missing beside partial files")
        PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
        manifest = {"identity": identity, "completed_conditions": []}
        _atomic_json(PROGRESS_PATH, manifest)
        return manifest
    manifest = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    if manifest.get("identity") != identity:
        raise RuntimeError("progress identity differs from current hashes")
    return manifest


def _load_model_resources(config: dict):
    canonical, canonical_details = load_step5c_selected_cnn(IDEAL_DATA_DIR)
    student_payload = run_part5._load_ensemble(
        config["student_part5"]["probe"], device=torch.device("cpu"))
    return canonical, canonical_details, student_payload


def _shared_probe(config: dict) -> np.ndarray:
    settings = config["shared_probe"]
    probe = run_part5._probe_signal(settings["type"]).astype(np.float32, copy=False)
    if probe.shape != (run_part4b.evalkit.IDENTIFICATION_TICKS,):
        raise RuntimeError("registered shared probe has the wrong horizon")
    if (np.count_nonzero(probe) != settings["ticks"]
            or not np.isclose(np.max(np.abs(probe)), settings["peak_amplitude"])):
        raise RuntimeError("registered shared probe does not match final_config.json")
    return probe


def _physical_cluster_values(values: np.ndarray, objects: dict,
                              rows: np.ndarray) -> list[float]:
    groups = run_part4b._physical_groups(objects, rows)
    return [float(np.mean(np.asarray(values, dtype=float)[group])) for group in groups]


def _weighted_quantile(values_by_kind: dict, quantile: float) -> float:
    flattened, weights = [], []
    for kind in KINDS:
        values = np.asarray(values_by_kind[kind], dtype=float)
        if not values.size:
            continue
        flattened.extend(values.tolist())
        weights.extend([KIND_WEIGHTS[kind] / len(values)] * len(values))
    if not flattened:
        return float("nan")
    order = np.argsort(flattened)
    sorted_values = np.asarray(flattened)[order]
    sorted_weights = np.asarray(weights)[order]
    cutoff = float(quantile) * sorted_weights.sum()
    index = min(int(np.searchsorted(np.cumsum(sorted_weights), cutoff, side="left")),
                len(sorted_values) - 1)
    return float(sorted_values[index])


def _cluster_quantile_summary(values: np.ndarray, objects: dict, *,
                              quantile: float, seed: int,
                              kind: str | None = None) -> dict:
    values = np.asarray(values, dtype=float)
    rows_by_kind = {
        current: np.flatnonzero(objects["kind"] == current)
        for current in KINDS
    }
    clusters_by_kind = {
        current: _physical_cluster_values(values, objects, rows)
        for current, rows in rows_by_kind.items()
    }
    if kind is not None:
        clusters = np.asarray(clusters_by_kind[kind], dtype=float)
        estimate = float(np.quantile(clusters, quantile))
        rng = np.random.default_rng(seed)
        draws = np.empty(BOOTSTRAP_REPEATS, dtype=float)
        for start in range(0, BOOTSTRAP_REPEATS, 256):
            size = min(256, BOOTSTRAP_REPEATS - start)
            picks = rng.integers(0, len(clusters), size=(size, len(clusters)))
            draws[start:start + size] = np.quantile(clusters[picks], quantile, axis=1)
    else:
        estimate = _weighted_quantile(clusters_by_kind, quantile)
        rng = np.random.default_rng(seed)
        draws = np.empty(BOOTSTRAP_REPEATS, dtype=float)
        for start in range(0, BOOTSTRAP_REPEATS, 128):
            size = min(128, BOOTSTRAP_REPEATS - start)
            samples = {current: np.empty((size, len(values_for_kind)))
                       for current, values_for_kind in clusters_by_kind.items()}
            for current, clusters_values in clusters_by_kind.items():
                cluster_array = np.asarray(clusters_values, dtype=float)
                picks = rng.integers(0, len(cluster_array),
                                     size=(size, len(cluster_array)))
                samples[current] = cluster_array[picks]
            for local_index in range(size):
                draws[start + local_index] = _weighted_quantile(
                    {current: samples[current][local_index]
                     for current in KINDS}, quantile)
    return {
        "estimate": estimate,
        "ci95": [float(v) for v in np.quantile(draws, [0.025, 0.975])],
        "quantile": float(quantile),
        "clusters": (sum(len(values) for values in clusters_by_kind.values())
                     if kind is None else len(clusters_by_kind[kind])),
    }


def _success_summaries(objects: dict, outcomes: dict, systems: list[str],
                       config: dict) -> dict:
    profiles = config["profiles"]
    noises = config["noise_std"]
    result = {"p1": [], "p2": [], "p3": [], "noise_curve": []}
    bootstrap_seed = int(config["bootstrap"]["seed"])
    noise_outcomes = {}
    for noise_index, noise in enumerate(noises):
        for system_index, system in enumerate(systems):
            profile_rows = [outcomes[("main", noise_index, profile, system)]
                            for profile in profiles]
            flags = np.column_stack([row["settled"] for row in profile_rows])
            overall_estimate = float(flags.mean())
            overall_ci = run_part4b._cluster_stratified_overall_ci(
                flags, objects,
                seed=bootstrap_seed + noise_index * 10_000 + system_index * 100)
            overall = {"estimate": overall_estimate, "ci95": overall_ci}
            by_kind = {}
            for kind_index, kind in enumerate(KINDS):
                rows = np.flatnonzero(objects["kind"] == kind)
                by_kind[kind] = {
                    "estimate": float(flags[rows].mean()),
                    "ci95": run_part4b._cluster_mean_ci(
                        flags[rows], objects,
                        seed=bootstrap_seed + 1_000_000 + noise_index * 10_000
                        + system_index * 100 + kind_index,
                        rows=rows),
                }
            noise_outcomes[(noise_index, system)] = {
                "flags": flags, "overall": overall, "by_kind": by_kind,
                "profile_rows": profile_rows,
            }
            result["noise_curve"].append({
                "noise_std": float(noise), "system": system,
                "kind": "overall", **overall,
            })
            for kind in KINDS:
                result["noise_curve"].append({
                    "noise_std": float(noise), "system": system,
                    "kind": kind, **by_kind[kind],
                })
            if noise == 0.0:
                for kind, row in [("overall", overall), *by_kind.items()]:
                    threshold = (config["p1"]["overall"] if kind == "overall"
                                 else config["p1"]["each_kind"])
                    result["p1"].append({
                        "system": system, "kind": kind,
                        "threshold": threshold, **row,
                        "pass": bool(row["estimate"] >= threshold),
                        "ci_lower_above_threshold": bool(row["ci95"][0] >= threshold),
                    })
            if noise in (0.005, 0.01, 0.02):
                threshold = config["p3"][f"{noise:g}"]
                result["p3"].append({
                    "system": system, "noise_std": float(noise),
                    "threshold": threshold, **overall,
                    "pass": bool(overall["estimate"] >= threshold),
                    "ci_lower_above_threshold": bool(overall["ci95"][0] >= threshold),
                    "by_kind": by_kind,
                })
    individual_index = systems.index("individual_pid")
    clean_index = noises.index(0.0)
    individual_profiles = {
        profile: outcomes[("main", clean_index, profile, "individual_pid")]
        for profile in profiles
    }
    seed_offset = 0
    for system in systems:
        for profile in profiles:
            current = outcomes[("main", clean_index, profile, system)]
            baseline = individual_profiles[profile]
            common = current["settled"] & baseline["settled"]
            for kind_index, kind in enumerate(KINDS):
                rows = np.flatnonzero(objects["kind"] == kind)
                ratio = run_part4b._cluster_median_ratio(
                    current["iae"], baseline["iae"], common, objects,
                    seed=bootstrap_seed + 2_000_000 + seed_offset,
                    rows=rows)
                estimate = ratio["estimate"]
                interval = ratio["ci95"]
                result["p2"].append({
                    "system": system, "profile": profile, "kind": kind,
                    **ratio,
                    "threshold": config["p2"]["median_ratio"],
                    "ci95_upper_threshold": config["p2"]["ci95_upper"],
                    "pass": bool(estimate is not None and interval is not None
                                 and estimate <= config["p2"]["median_ratio"]
                                 and interval[1] <= config["p2"]["ci95_upper"]),
                })
                seed_offset += 1
    p2_by_system = {
        system: all(row["pass"] for row in result["p2"] if row["system"] == system)
        for system in systems
    }
    p1_by_system = {
        system: all(row["pass"] for row in result["p1"] if row["system"] == system)
        for system in systems
    }
    p3_by_system = {
        system: all(row["pass"] for row in result["p3"] if row["system"] == system)
        for system in systems
    }
    result["system_verdicts"] = {
        system: {"p1": p1_by_system[system], "p2": p2_by_system[system],
                 "p3": p3_by_system[system],
                 "all_preregistered_thresholds": bool(
                     p1_by_system[system] and p2_by_system[system]
                     and p3_by_system[system])}
        for system in systems
    }
    result["individual_pid_system_index"] = individual_index
    return result


def _mean_metrics(objects: dict, values_by_profile: list[np.ndarray], *,
                  seed: int) -> dict:
    matrix = np.column_stack(values_by_profile)
    overall = {
        "estimate": float(matrix.mean()),
        "ci95": run_part4b._cluster_stratified_overall_ci(
            matrix, objects, seed=seed),
    }
    by_kind = {}
    for kind_index, kind in enumerate(KINDS):
        rows = np.flatnonzero(objects["kind"] == kind)
        by_kind[kind] = {
            "estimate": float(matrix[rows].mean()),
            "ci95": run_part4b._cluster_mean_ci(
                matrix[rows], objects, rows=rows, seed=seed + kind_index + 1),
        }
    return {"overall": overall, "by_kind": by_kind}


def _supplementary_summaries(objects: dict, outcomes: dict,
                             diagnostics: dict, config: dict) -> dict:
    summaries = {"actuator_conditions": [], "cold_start": [],
                 "control_effort": [], "plant_switch": [], "reserve": []}
    systems = config["systems"]
    profiles = config["profiles"]
    seed = int(config["bootstrap"]["seed"]) + 3_000_000
    for limiter in config["supplementary_actuator_conditions"]:
        category = limiter["name"]
        for system_index, system in enumerate(systems):
            condition_rows = [outcomes[(category, 0, profile, system)]
                              for profile in profiles]
            settled = _mean_metrics(
                objects, [row["settled"].astype(float) for row in condition_rows],
                seed=seed + system_index * 100)
            sat = _mean_metrics(
                objects, [row["saturated_ticks"].astype(float) / STEPS
                          for row in condition_rows], seed=seed + 10_000
                          + system_index * 100)
            rate = _mean_metrics(
                objects, [row["rate_limited_ticks"].astype(float) / STEPS
                          for row in condition_rows], seed=seed + 20_000
                          + system_index * 100)
            summaries["actuator_conditions"].append({
                "condition": category, "system": system,
                "settled": settled, "saturated_tick_fraction": sat,
                "rate_limited_tick_fraction": rate,
            })
    clean_index = config["noise_std"].index(0.0)
    for system_index, system in enumerate(systems):
        clean_rows = [outcomes[("main", clean_index, profile, system)]
                      for profile in profiles]
        cold = np.max(np.column_stack([row["cold_peak"] for row in clean_rows]), axis=1)
        peak_u = np.max(np.column_stack([row["max_abs_u"] for row in clean_rows]), axis=1)
        delta_u = np.max(np.column_stack([row["max_delta_u"] for row in clean_rows]), axis=1)
        for metric, values, quantile in (
                ("cold_peak_p95", cold, 0.95), ("cold_peak_max", cold, 1.0),
                ("max_abs_u_p95", peak_u, 0.95), ("max_abs_u_max", peak_u, 1.0),
                ("max_delta_u_p95", delta_u, 0.95), ("max_delta_u_max", delta_u, 1.0)):
            overall = _cluster_quantile_summary(
                values, objects, quantile=quantile,
                seed=seed + 30_000 + system_index * 100 + len(summaries["control_effort"]))
            by_kind = {
                kind: _cluster_quantile_summary(
                    values, objects, quantile=quantile, kind=kind,
                    seed=seed + 40_000 + system_index * 100 + kind_index)
                for kind_index, kind in enumerate(KINDS)
            }
            summaries["control_effort"].append({
                "system": system, "metric": metric, "overall": overall,
                "by_kind": by_kind,
            })
        summaries["cold_start"].append({
            "system": system,
            "p95_abs_y_before_activation": _cluster_quantile_summary(
                cold, objects, quantile=0.95, seed=seed + 50_000 + system_index),
            "max_abs_y_before_activation": _cluster_quantile_summary(
                cold, objects, quantile=1.0, seed=seed + 60_000 + system_index),
        })
    switch_key = ("plant_switch", 0, config["plant_switch"]["profile"])
    for system_index, system in enumerate(systems):
        row = outcomes[(*switch_key, system)]
        flags = row["settled"][:, None]
        item = {
            "system": system,
            "switch_tick": int(config["plant_switch"]["tick"]),
            "overall": {"estimate": float(flags.mean()),
                        "ci95": run_part4b._cluster_stratified_overall_ci(
                            flags, objects, seed=seed + 70_000 + system_index)},
            "by_kind": {},
            "mean_iae": None,
        }
        for kind_index, kind in enumerate(KINDS):
            rows = np.flatnonzero(objects["kind"] == kind)
            finite_rows = rows[np.isfinite(row["iae"][rows])]
            mean_iae = None
            if finite_rows.size == rows.size:
                mean_iae = {
                    "estimate": float(np.mean(row["iae"][rows])),
                    "ci95": run_part4b._cluster_mean_ci(
                        row["iae"][rows], objects, rows=rows,
                        seed=seed + 85_000 + system_index * 10 + kind_index),
                }
            item["by_kind"][kind] = {
                "estimate": float(flags[rows].mean()),
                "ci95": run_part4b._cluster_mean_ci(
                    flags[rows], objects, rows=rows,
                    seed=seed + 80_000 + system_index * 10 + kind_index),
                "mean_iae": mean_iae,
            }
        if np.isfinite(row["iae"]).all():
            item["mean_iae"] = {
                "estimate": float(np.mean(row["iae"])),
                "ci95": run_part4b._cluster_stratified_overall_ci(
                    row["iae"][:, None], objects,
                    seed=seed + 86_000 + system_index),
            }
        summaries["plant_switch"].append(item)
    main_condition_keys = [
        ("main", noise_index, profile)
        for noise_index in range(len(config["noise_std"]))
        for profile in profiles
    ]
    for system_index, system in enumerate(systems):
        reserve_values = [diagnostics[(category, noise_index, profile, system)]
                          ["reserve_activated"]
                          for category, noise_index, profile in main_condition_keys]
        summary = _mean_metrics(
            objects, [value.astype(float) for value in reserve_values],
            seed=seed + 90_000 + system_index * 100)
        summaries["reserve"].append({"system": system, "activation_share": summary})
    return summaries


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
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _pct(value, digits: int = 1) -> str:
    return "н/д" if value is None else f"{100.0 * float(value):.{digits}f}%"


def _ci_text(row: dict, *, percent: bool = True, digits: int = 1) -> str:
    if row.get("estimate") is None or row.get("ci95") is None:
        return "н/д"
    scale = 100.0 if percent else 1.0
    suffix = "%" if percent else ""
    return (f"{float(row['estimate']) * scale:.{digits}f}{suffix} "
            f"[{float(row['ci95'][0]) * scale:.{digits}f}; "
            f"{float(row['ci95'][1]) * scale:.{digits}f}]{suffix}")


def _pass_text(value: bool) -> str:
    return "да" if value else "нет"


def _render_final_report(result: dict, config: dict, switch_details: dict) -> str:
    summaries = result["summaries"]
    lines = [
        "# Финальная оценка на запечатанном `v2_test`",
        "",
        "## Простыми словами",
        "",
        "Запечатанный набор был оценён один раз по заранее закреплённому протоколу и без последующей подгонки.",
        "Проверены все восемь зарегистрированных систем, включая неудачные validation-кандидаты и oracle-эталон.",
        "Для парных сравнений использовались одинаковые объекты, профиль, пробный сигнал и шумовые отсчёты.",
        "Критерии P1, P2 и P3 не изменялись; интервалы рассчитаны кластерным bootstrap по физическим объектам.",
        "Результаты показывают только поведение заданных идеализированных моделей, а не реального оборудования.",
        "Два sign-объекта дают особенно ограниченную статистическую опору для этого семейства.",
        "Точный teacher использует истинные параметры тестового объекта и является недостижимой в эксплуатации верхней оценкой.",
        "Ни один итог не является доказательством промышленной робастности или переносимости на реальные процессы.",
        "",
        "## Предполётная проверка и хэши",
        "",
        f"- Ветка/коммит: `{result['preflight']['branch']}` / `{result['preflight']['commit']}`.",
        f"- Тег: `{PREFLIGHT_TAG}` → `{result['preflight']['tag_commit']}`; дерево до запуска: {result['preflight']['working_tree']}.",
        f"- Lock: создан до загрузки архива; финальное состояние `{result['lock_state']}`; архив прочитан {result['test_archive_load_count']} раз(а) в рамках одного запуска/возобновления.",
        "- SHA-256 (код / конфигурация / checkpoint ученика / архив теста):",
        f"  `{result['identity']['source_tree_sha256']}` / `{result['identity']['config_sha256']}` / "
        f"`{result['identity']['artifacts']['student_checkpoint']['sha256']}` / "
        f"`{result['identity']['artifacts']['v2_test']['sha256']}`.",
        "- `git diff prereg-ideal-v2 -- ideal_v2/PREREG.md` пуст; все три поправки проверены, P1–P3 сохранены.",
        "",
        "## Критерии P1–P3",
        "",
        "P1/P3 в колонке «выполнено» означают, что точечная доля достигла prereg-порога; интервал показан отдельно и не меняет порог. "
        "Для P2 обязательны и точечный предел, и верхняя граница интервала.",
        "",
        "### P1 — чистые данные",
        "",
        "| Система | Группа | Порог | Результат [95% ДИ] | Выполнено | Нижняя граница ДИ ≥ порога |",
        "|---|---|---:|---:|:---:|:---:|",
    ]
    for row in summaries["success"]["p1"]:
        label = "совокупно" if row["kind"] == "overall" else KIND_LABELS[row["kind"]]
        lines.append(
            f"| {SYSTEM_LABELS[row['system']]} | {label} | {_pct(row['threshold'])} | "
            f"{_ci_text(row)} | {_pass_text(row['pass'])} | "
            f"{_pass_text(row['ci_lower_above_threshold'])} |")
    lines.extend(["", "### P2 — IAE относительно индивидуального ПИД на общих стабильных эпизодах", "",
                  "| Система | Профиль | Тип | Порог медианы | Медианное отношение [95% ДИ] | Верхний предел ДИ | Выполнено |",
                  "|---|---|---|---:|---:|---:|:---:|"])
    for row in summaries["success"]["p2"]:
        ratio = row["estimate"]
        ci = row["ci95"]
        ratio_text = ("н/д" if ratio is None else
                      f"{ratio:.3f} [{ci[0]:.3f}; {ci[1]:.3f}]")
        lines.append(
            f"| {SYSTEM_LABELS[row['system']]} | {PROFILE_LABELS[row['profile']]} | "
            f"{KIND_LABELS[row['kind']]} | {row['threshold']:.2f} | {ratio_text} | "
            f"{row['ci95_upper_threshold']:.2f} | {_pass_text(row['pass'])} |")
    lines.extend(["", "### P3 — шум измерения", "",
                  "| Система | σy | Порог | Стабилизация [95% ДИ] | Выполнено | Нижняя граница ДИ ≥ порога |",
                  "|---|---:|---:|---:|:---:|:---:|"])
    for row in summaries["success"]["p3"]:
        lines.append(
            f"| {SYSTEM_LABELS[row['system']]} | {100 * row['noise_std']:.2f}% | "
            f"{_pct(row['threshold'])} | {_ci_text(row)} | "
            f"{_pass_text(row['pass'])} | {_pass_text(row['ci_lower_above_threshold'])} |")
    lines.extend(["", "P3-разбивка по семействам (порог P3 применяется к совокупной доле):", "",
                  "| Система | σy | Неустойчивые | Колебательные | Разнознаковые |",
                  "|---|---:|---:|---:|---:|"])
    for row in summaries["success"]["p3"]:
        by_kind = row["by_kind"]
        lines.append(
            f"| {SYSTEM_LABELS[row['system']]} | {100 * row['noise_std']:.2f}% | "
            f"{_ci_text(by_kind['unstable'])} | {_ci_text(by_kind['oscillatory'])} | "
            f"{_ci_text(by_kind['sign'])} |")
    lines.extend(["", "### Сводка прохождения критериев по системам", "",
                  "| Система | P1 | P2 (все 9 ячеек) | P3 (0.5/1/2%) | Все P1–P3 |",
                  "|---|:---:|:---:|:---:|:---:|"])
    for system, verdict in summaries["success"]["system_verdicts"].items():
        lines.append(f"| {SYSTEM_LABELS[system]} | {_pass_text(verdict['p1'])} | "
                     f"{_pass_text(verdict['p2'])} | {_pass_text(verdict['p3'])} | "
                     f"{_pass_text(verdict['all_preregistered_thresholds'])} |")
    lines.extend(["", "## Сравнение по типам и шумовая кривая", "",
                  "Стабилизация агрегирует три профиля внутри объекта. Каждая ячейка показана как оценка [95% ДИ].", "",
                  "| Система | σy | Все типы | Неустойчивые | Колебательные | Разнознаковые |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row_index in range(0, len(summaries["success"]["noise_curve"]), 4):
        group = summaries["success"]["noise_curve"][row_index:row_index + 4]
        if len(group) < 4:
            continue
        by_kind = {item["kind"]: item for item in group}
        overall = by_kind["overall"]
        lines.append(
            f"| {SYSTEM_LABELS[overall['system']]} | {100 * overall['noise_std']:.2f}% | "
            f"{_ci_text(overall)} | {_ci_text(by_kind['unstable'])} | "
            f"{_ci_text(by_kind['oscillatory'])} | {_ci_text(by_kind['sign'])} |")
    lines.extend(["", "## Дополнительные ограничения и смена объекта", "",
                  "### Ограничение привода и скорости", "",
                  "| Условие | Система | Тип | Стабилизация [95% ДИ] | Доля ограниченных тактов [95% ДИ] |",
                  "|---|---|---|---:|---:|"])
    for row in summaries["supplementary"]["actuator_conditions"]:
        for kind in ("overall", *KINDS):
            settled = row["settled"]["overall"] if kind == "overall" else row["settled"]["by_kind"][kind]
            limited = row["saturated_tick_fraction"] if row["condition"].startswith("actuator") else row["rate_limited_tick_fraction"]
            limited_row = limited["overall"] if kind == "overall" else limited["by_kind"][kind]
            lines.append(
                f"| {row['condition']} | {SYSTEM_LABELS[row['system']]} | "
                f"{KIND_LABELS[kind]} | {_ci_text(settled)} | {_ci_text(limited_row)} |")
    lines.extend(["", "### Холодный старт и управляющее воздействие", "",
                  "| Система | Метрика | Оценка [95% кластерный ДИ] |",
                  "|---|---|---:|"])
    for row in summaries["supplementary"]["cold_start"]:
        lines.append(f"| {SYSTEM_LABELS[row['system']]} | p95 `max|y|` до включения | {_ci_text(row['p95_abs_y_before_activation'], percent=False)} |")
        lines.append(f"| {SYSTEM_LABELS[row['system']]} | максимум `max|y|` до включения | {_ci_text(row['max_abs_y_before_activation'], percent=False)} |")
    for row in summaries["supplementary"]["control_effort"]:
        lines.append(f"| {SYSTEM_LABELS[row['system']]} | {row['metric']} | {_ci_text(row['overall'], percent=False)} |")
    lines.extend(["", "### Смена объекта", "",
                  f"Параметры заменялись на такте {config['plant_switch']['tick']}; отображено число уникальных физических объектов: "
                  + ", ".join(f"{KIND_LABELS[k]} {v}" for k, v in switch_details["distinct_objects_by_kind"].items()) + ".",
                  "", "| Система | Тип | Стабилизация после/во время смены [95% ДИ] | Среднее IAE [95% ДИ] |",
                  "|---|---|---:|---:|"])
    for row in summaries["supplementary"]["plant_switch"]:
        lines.append(f"| {SYSTEM_LABELS[row['system']]} | все типы | {_ci_text(row['overall'])} | {_ci_text(row['mean_iae'], percent=False) if row['mean_iae'] else 'н/д'} |")
        for kind in KINDS:
            mean_iae = row["by_kind"][kind]["mean_iae"]
            lines.append(f"| {SYSTEM_LABELS[row['system']]} | {KIND_LABELS[kind]} | {_ci_text(row['by_kind'][kind])} | {_ci_text(mean_iae, percent=False) if mean_iae else 'н/д'} |")
    lines.extend(["", "### Доля включения резерва", "",
                  "| Система | Все типы | Неустойчивые | Колебательные | Разнознаковые |",
                  "|---|---:|---:|---:|---:|"])
    for row in summaries["supplementary"]["reserve"]:
        summary = row["activation_share"]
        lines.append(
            f"| {SYSTEM_LABELS[row['system']]} | {_ci_text(summary['overall'])} | "
            + " | ".join(_ci_text(summary["by_kind"][kind]) for kind in KINDS) + " |")
    lines.extend([
        "", "## Что доказано", "",
        "- На этой конечной тестовой выборке измерены заданные метрики восьми заранее зарегистрированных схем с фиксированными настройками и кластерными интервалами.",
        "- Приведены индивидуальные различия по трём идеализированным семействам, шумовым уровням, профилям и дополнительным ограничениям.",
        "- Результат индивидуального ПИД относится к benchmark, а oracle использует истинные параметры и не является реализуемым регулятором.",
        "", "## Что не доказано", "",
        "- Не доказана устойчивость для всех параметров/возмущений непрерывного пространства и не доказана робастность в математическом смысле.",
        "- Не доказан перенос на реальные процессы токарной, фрезерной обработки или закалки; не проверялось реальное оборудование.",
        "- Тип `sign` представлен двумя физическими объектами; его узкие интервалы не означают разнообразной независимой выборки.",
        "- Ученик выбирался по `v2_val`; `v2_val` и `v2_valb` были использованы в разработке и не являются независимой оценкой обобщения.",
        "- Это один заранее зарегистрированный запуск на одном семействе моделей; он не доказывает переносимость на другие семейства.",
        "", "## Что не проверялось", "",
        "- Не оценивались физические установки, неидеальности датчиков/приводов вне перечисленных уровней шума и задержек, и не проводилась проверка промышленной безопасности.",
        "- Точный teacher отмечен как `НЕ РЕАЛИЗУЕМ В ЭКСПЛУАТАЦИИ`; его результат — лишь верхняя оценка при известных параметрах.",
        "", "## Формулировки для РПЗ/НИР", "",
        "Можно написать: «На запечатанной выборке из 500 объектов трёх идеализированных семейств проведено одноразовое сравнение восьми заранее зафиксированных регуляторов. Для каждой схемы рассчитаны доли стабилизации, IAE-отношения и кластерные 95%-е интервалы при заданных профилях и уровнях шума; пороги P1–P3 выполнены только в случаях, отмеченных в таблицах».",
        "Можно добавить: «Полученные результаты характеризуют только заданную имитационную модель и не подтверждают эффективность на реальном технологическом оборудовании».",
        "", "Нельзя писать: «робастность доказана», «подходит для токарной/фрезерной обработки или закалки», «проверено на производстве», «результат гарантирует устойчивость для любых объектов», а также выдавать oracle за реализуемую систему.",
        "", "## Воспроизводимость и файлы", "",
        f"- Финальный JSON: `ideal_v2/results/final_ideal_v2.json`; lock: `ideal_v2/results/v2_test.lock`; частичные cache-файлы содержат только промежуточные метрики и не используются отдельно.",
        "- Команды preflight/smoke/final и правило возобновления приведены в `ideal_v2/reports/final_protocol.md`.",
        f"- Полный набор условий завершён: {result['completed_conditions']}/{result['total_conditions']}; оценка заняла {result['elapsed_seconds']:.1f} с.",
        "- Подтверждение: тестовый архив загружен для оценки ровно один раз; lock сохранён.",
        "",
    ])
    return "\n".join(lines)


def _prepare_final_inputs(objects: dict, identity: dict, resume: bool):
    train = load_split(DATA_DIR / "v2_train.npz")
    labels, gain_limits = run_part6b._load_label_table(train)
    fitted_baselines, baseline_details = load_baseline_fit(
        DATA_DIR / "v2_train_pid_baselines.npz")
    if resume and INDIVIDUAL_PATH.is_file():
        with np.load(INDIVIDUAL_PATH, allow_pickle=False) as archive:
            stored_identity = str(archive["identity_sha256"].item())
            if stored_identity != hashlib.sha256(
                    json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest():
                raise RuntimeError("individual PID cache does not match final run hashes")
            individual_gains = archive["gains"].copy()
            individual_details = json.loads(str(archive["details_json"].item()))
    else:
        individual_gains, individual_details = tune_individual_pid(
            objects, seed=412007)
        identity_sha = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        _write_npz_atomic(INDIVIDUAL_PATH, {
            "gains": individual_gains,
            "details_json": np.asarray(json.dumps(individual_details, ensure_ascii=False)),
            "identity_sha256": np.asarray(identity_sha),
        })
    exact_gains = run_part4a._knn_predict(train, labels, objects, k=1)
    canonical, canonical_details, student_payload = _load_model_resources(
        json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    return (train, labels, gain_limits, fitted_baselines, baseline_details,
            individual_gains, individual_details, exact_gains, canonical,
            canonical_details, student_payload)


def _run_smoke() -> dict:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    train = load_split(DATA_DIR / "v2_train.npz")
    labels, gain_limits = run_part6b._load_label_table(train)
    fitted_baselines, _ = load_baseline_fit(DATA_DIR / "v2_train_pid_baselines.npz")
    canonical, canonical_details, student_payload = _load_model_resources(config)
    probe = _shared_probe(config)
    smoke_rows = {}
    total_estimated = 0.0
    total_conditions = len(_condition_plan(config))
    validation_smoke = None
    for split_index, split in enumerate(("v2_val", "v2_valb")):
        full = load_split(DATA_DIR / f"{split}.npz")
        selected = []
        rng = np.random.default_rng(61_206_100 + split_index)
        for kind in KINDS:
            rows = np.flatnonzero(full["kind"] == kind)
            selected.extend(rng.choice(rows, min(8, len(rows)), replace=False).tolist())
        selected = np.asarray(sorted(selected), dtype=np.int64)
        objects = {name: values[selected].copy() for name, values in full.items()}
        started = time.perf_counter()
        individual, _ = tune_individual_pid(objects, seed=412007 + split_index)
        tune_elapsed = time.perf_counter() - started
        exact = run_part4a._knn_predict(train, labels, objects, k=1)
        standard_started = time.perf_counter()
        standard, standard_diag, signatures = _evaluate_all(
            objects, profile=config["profiles"][0], noise_std=0.0,
            seed=config["evaluation_seed"] + split_index, probe=probe,
            fitted_baselines=fitted_baselines, individual_gains=individual,
            exact_gains=exact, canonical=canonical,
            student_payload=student_payload, train=train, labels=labels,
            gain_limits=gain_limits, config=config)
        standard_elapsed = time.perf_counter() - standard_started
        switched, mapping = _switch_objects(objects)
        switch_started = time.perf_counter()
        switch_result, _, _ = _evaluate_all(
            objects, profile=config["plant_switch"]["profile"], noise_std=0.0,
            seed=config["evaluation_seed"] + 900_000 + split_index, probe=probe,
            fitted_baselines=fitted_baselines, individual_gains=individual,
            exact_gains=exact, canonical=canonical,
            student_payload=student_payload, train=train, labels=labels,
            gain_limits=gain_limits, config=config, switch_objects=switched,
            switch_tick=config["plant_switch"]["tick"])
        switch_elapsed = time.perf_counter() - switch_started
        elapsed = time.perf_counter() - started
        scale = 500.0 / len(selected)
        estimated_tune = tune_elapsed * scale
        estimated_per_condition = (standard_elapsed + switch_elapsed) * scale / 2.0
        estimated_analysis = 600.0
        estimated = estimated_tune + estimated_per_condition * total_conditions + estimated_analysis
        total_estimated = max(total_estimated, estimated)
        smoke_rows[split] = {
            "objects": int(len(selected)), "elapsed_seconds": elapsed,
            "individual_pid_tune_seconds": tune_elapsed,
            "one_standard_condition_seconds": standard_elapsed,
            "one_switch_condition_seconds": switch_elapsed,
            "estimated_full_tune_seconds": estimated_tune,
            "estimated_mean_evaluation_condition_seconds": estimated_per_condition,
            "estimated_analysis_overhead_seconds": estimated_analysis,
            "estimated_condition_count": total_conditions,
            "estimated_full_seconds": estimated,
            "shared_start_signatures": signatures,
            "standard_systems": list(standard),
            "switch_systems": list(switch_result),
            "hybrid_reserve_count": int(standard_diag["hybrid_b"]["reserve_activated"].sum()),
            "student_reserve_count": int(standard_diag["student_part5"]["reserve_activated"].sum()),
            "distinct_switch_plants": mapping["distinct_objects_by_kind"],
        }
        if split == "v2_val":
            validation_smoke = {
                "objects": objects, "individual_gains": individual,
                "exact_gains": exact, "switch_objects": switched,
                "switch_details": mapping,
            }
    if validation_smoke is None:
        raise RuntimeError("validation smoke subset was not prepared")
    sweep_started = time.perf_counter()
    sweep_outcomes, sweep_diagnostics = {}, {}
    for condition in _condition_plan(config):
        condition_outcomes, condition_diagnostics, _ = _evaluate_all(
            validation_smoke["objects"], profile=condition["profile"],
            noise_std=condition["noise_std"], seed=condition["seed"],
            probe=probe, fitted_baselines=fitted_baselines,
            individual_gains=validation_smoke["individual_gains"],
            exact_gains=validation_smoke["exact_gains"], canonical=canonical,
            student_payload=student_payload, train=train, labels=labels,
            gain_limits=gain_limits, config=config,
            actuator_limit=condition["actuator_limit"],
            slew_limit=condition["slew_limit"],
            switch_objects=(validation_smoke["switch_objects"]
                            if condition["switch"] else None),
            switch_tick=(config["plant_switch"]["tick"]
                         if condition["switch"] else None))
        _store_condition_data(condition, condition_outcomes, condition_diagnostics,
                              sweep_outcomes, sweep_diagnostics)
    sweep_elapsed = time.perf_counter() - sweep_started
    smoke_success = _success_summaries(
        validation_smoke["objects"], sweep_outcomes, config["systems"], config)
    smoke_supplementary = _supplementary_summaries(
        validation_smoke["objects"], sweep_outcomes, sweep_diagnostics, config)
    synthetic_identity = {
        "source_tree_sha256": "validation-smoke-only",
        "config_sha256": "validation-smoke-only",
        "artifacts": {
            "student_checkpoint": {"sha256": "validation-smoke-only"},
            "v2_test": {"sha256": "not-opened"},
        },
    }
    smoke_report = _render_final_report({
        "preflight": {"branch": "validation-smoke", "commit": "not-final",
                      "tag_commit": "not-final", "working_tree": "not applicable"},
        "identity": synthetic_identity, "lock_state": "not-created",
        "test_archive_load_count": 0,
        "summaries": {"success": smoke_success,
                      "supplementary": smoke_supplementary},
        "completed_conditions": total_conditions,
        "total_conditions": total_conditions, "elapsed_seconds": sweep_elapsed,
    }, config, validation_smoke["switch_details"])
    result = {
        "v2_test_opened": False,
        "systems_smoke_tested": list(config["systems"]),
        "split_results": smoke_rows,
        "estimated_full_runtime_seconds": total_estimated,
        "within_two_hour_cpu_budget": bool(total_estimated < 7200.0),
        "small_sample_all_conditions_seconds": sweep_elapsed,
        "small_sample_condition_count": total_conditions,
        "summary_aggregation_and_report_smoke": bool(
            len(smoke_success["p1"]) == 32 and len(smoke_success["p2"]) == 72
            and len(smoke_success["p3"]) == 24
            and len(smoke_success["noise_curve"]) == 224
            and smoke_report.startswith("# Финальная оценка")),
        "probe": config["shared_probe"],
        "canonical_details": canonical_details,
        "individual_cma_budget": config["individual_pid"],
    }
    _atomic_json(RESULTS_DIR / "part6_final_smoke.json", _jsonable(result))
    print(json.dumps(_jsonable(result), ensure_ascii=False, indent=2))
    return result


def _store_condition_data(condition: dict, outcomes: dict, diagnostics: dict,
                          data_outcomes: dict, data_diagnostics: dict) -> None:
    if condition["category"] == "main":
        key = ("main", condition["noise_index"], condition["profile"])
    elif condition["category"] == "plant_switch":
        key = ("plant_switch", 0, condition["profile"])
    else:
        key = (condition["category"], 0, condition["profile"])
    for system, values in outcomes.items():
        data_outcomes[(*key, system)] = values
        data_diagnostics[(*key, system)] = diagnostics[system]


def _render_final(objects: dict, identity: dict, resume: bool) -> dict:
    torch.set_num_threads(2)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    # Lock создаётся или сверяется до открытия архива NPZ.
    objects_test = load_v2_test_once(
        DATA_DIR, RESULTS_DIR, identity=identity, resume=resume)
    lock_payload = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    test_archive_load_count = int(lock_payload.get("test_archive_load_count", 0))
    (train, labels, gain_limits, fitted_baselines, baseline_details,
     individual_gains, individual_details, exact_gains, canonical,
     canonical_details, student_payload) = _prepare_final_inputs(
         objects_test, identity, resume)
    probe = _shared_probe(config)
    switch_objects, switch_details = _switch_objects(objects_test)
    conditions = _condition_plan(config)
    manifest = _resume_manifest(identity, resume)
    completed = set(manifest.get("completed_conditions", []))
    data_outcomes, data_diagnostics = {}, {}
    condition_seeds = {}
    started = time.perf_counter()
    for condition_index, condition in enumerate(conditions, start=1):
        key = condition["key"]
        condition_seeds[key] = condition["seed"]
        if key in completed:
            outcomes, diagnostics = _load_condition(key, config["systems"])
            _store_condition_data(condition, outcomes, diagnostics,
                                  data_outcomes, data_diagnostics)
            continue
        outcomes, diagnostics, signatures = _evaluate_all(
            objects_test, profile=condition["profile"],
            noise_std=condition["noise_std"], seed=condition["seed"],
            probe=probe, fitted_baselines=fitted_baselines,
            individual_gains=individual_gains, exact_gains=exact_gains,
            canonical=canonical, student_payload=student_payload,
            train=train, labels=labels, gain_limits=gain_limits, config=config,
            actuator_limit=condition["actuator_limit"],
            slew_limit=condition["slew_limit"],
            switch_objects=switch_objects if condition["switch"] else None,
            switch_tick=(config["plant_switch"]["tick"]
                         if condition["switch"] else None))
        _save_condition(key, outcomes, diagnostics)
        completed.add(key)
        manifest["completed_conditions"] = sorted(completed)
        manifest["last_condition_key"] = key
        _atomic_json(PROGRESS_PATH, manifest)
        _store_condition_data(condition, outcomes, diagnostics,
                              data_outcomes, data_diagnostics)
        print(f"Условие завершено {condition_index}/{len(conditions)}: {key}")
    elapsed = time.perf_counter() - started
    if len(completed) != len(conditions):
        raise RuntimeError("incomplete final condition set; no report is published")
    success = _success_summaries(objects_test, data_outcomes,
                                 config["systems"], config)
    supplementary = _supplementary_summaries(
        objects_test, data_outcomes, data_diagnostics, config)
    results = {
        "task": "Part 6 final sealed test evaluation",
        "v2_test_opened": True,
        "test_archive_load_count": test_archive_load_count,
        "lock_created_before_npz_load": True,
        "lock_state": "completed",
        "identity": identity,
        "preflight": {
            "branch": identity["branch"], "commit": identity["commit"],
            "tag_commit": identity["commit"],
            "working_tree": "clean except .idea before final run",
        },
        "configuration": config,
        "systems": config["systems"],
        "summaries": {"success": success, "supplementary": supplementary},
        "condition_seeds": condition_seeds,
        "individual_pid_tuning": individual_details,
        "individual_pid_baseline_fit": baseline_details,
        "canonical_cnn": canonical_details,
        "hybrid_definition": {
            "knn_k": 1, "robust_ms_max": 2.5,
            "uncertainty_threshold": 0.35,
            "pi_reserve_gains": [0.1, 0.1, 0.0],
            "reserved_objects": int(data_diagnostics[
                ("main", 0, config["profiles"][0], "hybrid_b")]
                ["reserve_activated"].sum()),
        },
        "student_definition": {
            "checkpoint": config["student_part5"]["checkpoint"],
            "checkpoint_sha256": identity["artifacts"]["student_checkpoint"]["sha256"],
            "probe": config["student_part5"]["probe"],
            "mode": config["student_part5"]["mode"],
            "uncertainty_threshold": config["student_part5"]["uncertainty_threshold"],
        },
        "plant_switch": switch_details,
        "completed_conditions": len(completed),
        "total_conditions": len(conditions),
        "elapsed_seconds": elapsed,
        "bootstrap": config["bootstrap"],
        "notes": [
            "P1/P3 pass flags use preregistered point estimates; confidence intervals are reported separately.",
            "P2 requires both median ratio <= 1.30 and upper 95% CI <= 1.50 in every profile-by-kind cell.",
            "Oracle uses exact test parameters and is not deployable.",
            "All systems used the same 20-tick probe and common-start simulation state.",
        ],
    }
    json_result = _jsonable(results)
    _atomic_json(FINAL_JSON_PATH, json_result)
    report = _render_final_report(results, config, switch_details)
    FINAL_REPORT_PATH.write_text(report, encoding="utf-8")
    mark_final_test_lock(LOCK_PATH, identity, "completed")
    print(json.dumps({
        "final": "completed", "v2_test_opened": True,
        "test_archive_load_count": test_archive_load_count, "lock": str(LOCK_PATH.relative_to(PROJECT_ROOT)),
        "report": str(FINAL_REPORT_PATH.relative_to(PROJECT_ROOT)),
        "json": str(FINAL_JSON_PATH.relative_to(PROJECT_ROOT)),
        "conditions": f"{len(completed)}/{len(conditions)}",
        "elapsed_seconds": elapsed,
        "verdicts": success["system_verdicts"],
    }, ensure_ascii=False, indent=2))
    return results


def run_final(*, resume: bool = False) -> dict:
    identity, details = _build_identity(require_clean_tree=not resume)
    if not resume and LOCK_PATH.exists():
        raise RuntimeError("финальная оценка уже запускалась: lock уже существует")
    if not resume and (PROGRESS_DIR.exists() or FINAL_JSON_PATH.exists()
                       or FINAL_REPORT_PATH.exists()):
        raise RuntimeError("финальные/частичные артефакты уже существуют; повторный запуск запрещён")
    if resume and not LOCK_PATH.exists():
        raise RuntimeError("--resume указан, но lock отсутствует")
    # Завершённый lock исключает повторную оценку.
    if LOCK_PATH.exists():
        lock_data = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        if lock_data.get("state") == "completed":
            raise RuntimeError("финальная оценка уже завершена; повторный запуск запрещён")
    return _render_final({}, identity, resume)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--smoke", action="store_true")
    actions.add_argument("--final", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.final:
        parser.error("--resume допускается только с --final")
    if args.preflight:
        preflight()
    elif args.smoke:
        _run_smoke()
    else:
        run_final(resume=args.resume)


if __name__ == "__main__":
    main()