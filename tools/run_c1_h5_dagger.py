"""Run the single frozen C1 H5 DAgger-rescue attempt on train profiles only."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h5_protocol as H5
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h5 as Freeze

RUN_DIR = Freeze.H5_RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h5_dagger_run3"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"
RESULT_PATH = DATA_DIR / "result.json"
REPORT_PATH = ROOT / "docs" / "C1_H5_DAGGER_RUN3_RESULT.md"


def _read(path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_registry(**fields):
    registry = _read(Freeze.REGISTRY_PATH)
    registry.update(fields)
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return registry


def _one_profile(index):
    rng = np.random.default_rng(G1.profile_seed(index))
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    return params, switch


def _stack(profiles):
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def _load_profiles_and_gains(screen):
    indices = screen["selected_hard_profiles"]
    profile_pairs, fits = [], []
    for index in indices:
        params, switch = _one_profile(index)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{index:03d}.json")
        profile_row = screen["profiles"][index]
        if (G0.profile_fingerprint(params) != profile_row["profile_sha256"]
                or G0.profile_fingerprint(switch) != profile_row["switch_sha256"]
                or fit["profile_sha256"] != profile_row["profile_sha256"]
                or fit["switch_sha256"] != profile_row["switch_sha256"]):
            raise ValueError(f"H5 profile/gain provenance mismatch at selected index {index}")
        profile_pairs.append((params, switch))
        fits.append(fit)
    profiles = _stack([pair[0] for pair in profile_pairs])
    switches = _stack([pair[1] for pair in profile_pairs])
    initial = np.asarray([fit["initial_gains"] for fit in fits], dtype=float)
    target = np.asarray([fit["switch_gains"] for fit in fits], dtype=float)
    return indices, profiles, switches, initial, target


def _atomic_dataset(path, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        with open(temporary, "wb") as stream:
            np.savez_compressed(
                stream, history=dataset.history, action_target=dataset.action_target,
                parameter_target=dataset.parameter_target, parameter_mask=dataset.parameter_mask,
                class_target=dataset.class_target, quiet_mask=dataset.quiet_mask,
                profile_index=dataset.profile_index)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return _sha256(path)


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    return dataset


def _collect_dagger_round(model, profiles, switches, initial, target, round_index):
    noise = H5.dagger_noise(round_index)
    controller = C1CNNController(model, device="cpu")
    datasets = []
    for repeat in range(noise.shape[2]):
        datasets.append(Training.collect_dagger_sequences(
            profiles, switches, initial, target, noise[:, :, repeat], controller,
            stride=4))
    return Training.concatenate_datasets(*datasets), noise


def _resume_guard(registry):
    if registry.get("run_status") == "NOT_STARTED":
        if registry.get("run_count") != 0:
            raise RuntimeError("reserved H5 run count is inconsistent")
        return False
    if registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("the single H5 run is not resumable from its current registry state")
    return True


def _fail_closed_technical(message, *, active_round=None, active_profile=None):
    payload = {
        "status": "NOT EVALUATED / TECHNICAL FAILURE",
        "error": str(message),
        "active_round": active_round,
        "active_profile": active_profile,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status="NOT EVALUATED / TECHNICAL FAILURE",
                     technical_failure=payload, validation_opened=False,
                     independent_test_opened=False)
    return payload


def _finite_metric(value: Any) -> bool:
    return value is not None and bool(np.isfinite(float(value)))


def _paired_profile_evaluation(index, params, switch, fixed_gains,
                                initial_gains, switch_gains, bc_model, dagger_model,
                                seeds):
    one = {key: value[index:index + 1].copy() for key, value in params.items()}
    one_switch = {key: value[index:index + 1].copy() for key, value in switch.items()}
    one_initial, one_target = initial_gains[index:index + 1], switch_gains[index:index + 1]
    one_noise = seeds[index:index + 1]
    bc = Evaluation.evaluate_paired(one, one_switch, fixed_gains,
                                    one_initial, one_target, one_noise, policy=bc_model)
    dagger = Evaluation.evaluate_paired(one, one_switch, fixed_gains,
                                       one_initial, one_target, one_noise, policy=dagger_model)
    return {
        "profile_index": int(index),
        "paired_noise_seeds": one_noise.reshape(-1).tolist(),
        "fixed": bc["fixed"][0],
        "profile_tuned": bc["profile_tuned"][0],
        "run2_bc": bc["cnn"][0],
        "run3_dagger": dagger["cnn"][0],
    }


load_profiles_and_gains = _load_profiles_and_gains
paired_profile_evaluation = _paired_profile_evaluation


def _evaluate_all_profiles(profiles, switches, initial, target, fixed_gains,
                           bc_model, dagger_model, manifest_hash) -> list[dict[str, Any]]:
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    seeds = H5.evaluation_noise()
    for index in range(H5.PROFILE_COUNT):
        result_path = EVALUATION_DIR / f"profile_{index:02d}.json"
        if result_path.is_file():
            row = _read(result_path)
            if (row.get("paired_noise_seeds") != seeds[index].reshape(-1).tolist()
                    or row.get("manifest_sha256") != manifest_hash):
                raise ValueError(f"saved H5 evaluation row {index} has mismatched provenance")
            registry = _read(Freeze.REGISTRY_PATH)
            if registry.get("evaluation_active_profile") == index:
                _update_registry(evaluation_active_profile=None,
                                 evaluation_profiles_completed=index + 1)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        active = registry.get("evaluation_active_profile")
        if active is not None:
            _fail_closed_technical(
                "an H5 profile evaluation was interrupted before its atomic row save; do not replay seeds",
                active_profile=active)
            raise RuntimeError("H5 evaluation stopped on an incomplete active-profile journal")
        _update_registry(evaluation_active_profile=index,
                         evaluation_seed_status="consumed",
                         stage="paired_train_evaluation")
        row = _paired_profile_evaluation(index, profiles, switches, fixed_gains,
                                         initial, target, bc_model, dagger_model, seeds)
        row["manifest_sha256"] = manifest_hash
        G0.atomic_write_json(result_path, row, create_only=True)
        _update_registry(evaluation_active_profile=None,
                         evaluation_profiles_completed=index + 1)
        _update_registry(evaluation_active_profile=None,
                         evaluation_profiles_completed=index + 1)
    rows: list[dict[str, Any]] = [
        _read(EVALUATION_DIR / f"profile_{index:02d}.json")
        for index in range(H5.PROFILE_COUNT)]
    return rows


def run_h5_dagger():
    freeze_result = Freeze.verify_h5()
    manifest = _read(Freeze.MANIFEST_PATH)
    if freeze_result.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H5 pre-run freeze result hash mismatch")
    registry = _read(Freeze.REGISTRY_PATH)
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    resumed = _resume_guard(registry)
    if not resumed:
        _update_registry(run_status="RUNNING", run_count=1,
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    screen = _read(Freeze.G1_SCREEN_PATH)
    indices, profiles, switches, initial, target = _load_profiles_and_gains(screen)
    fixed_gains = np.asarray(_read(Freeze.G0_RESULT_PATH)["robust_pid_gains"], dtype=float)
    run2_payload = torch.load(Freeze.RUN2_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    bc_model = C1CNN()
    bc_model.load_state_dict(run2_payload["model_state_dict"])
    dagger_model = C1CNN()
    dagger_model.load_state_dict(run2_payload["model_state_dict"])
    datasets = []
    try:
        for round_index in range(H5.DAGGER_ROUNDS):
            round_path = DATA_DIR / f"dagger_round_{round_index + 1}_dataset.npz"
            round_hash_key = f"dagger_round_{round_index + 1}_dataset_sha256"
            registry = _read(Freeze.REGISTRY_PATH)
            if round_path.is_file():
                dataset = _load_dataset(round_path)
                dataset_file_hash = _sha256(round_path)
                recorded_dataset_hash = registry.get(round_hash_key)
                if recorded_dataset_hash is None and registry.get("active_round") == round_index + 1:
                    _update_registry(**{round_hash_key: dataset_file_hash,
                                        f"dagger_round_{round_index + 1}_dataset_hash":
                                            Training.sequence_dataset_sha256(dataset),
                                        "active_round": None,
                                        "active_round_status": "DATASET_SAVED"})
                elif recorded_dataset_hash != dataset_file_hash:
                    raise ValueError(f"H5 round {round_index + 1} dataset hash mismatches registry")
            else:
                if registry.get("active_round") is not None:
                    return _fail_closed_technical(
                        "a DAgger rollout collection was interrupted without a saved dataset; do not replay the block",
                        active_round=registry["active_round"])
                _update_registry(active_round=round_index + 1,
                                 active_round_status="COLLECTING",
                                 active_rollout_seed_block=[
                                     H5.DAGGER_ROLLOUT_SEEDS[0]
                                     + round_index * H5.PROFILE_COUNT * H5.SCENARIO_COUNT * H5.REPEATS,
                                     H5.DAGGER_ROLLOUT_SEEDS[0]
                                     + (round_index + 1) * H5.PROFILE_COUNT * H5.SCENARIO_COUNT * H5.REPEATS - 1],
                                 rollout_seed_status="consumed")
                dataset, _ = _collect_dagger_round(
                    dagger_model, profiles, switches, initial, target, round_index)
                dataset_hash = Training.sequence_dataset_sha256(dataset)
                _atomic_dataset(round_path, dataset)
                _update_registry(**{round_hash_key: _sha256(round_path),
                                    f"dagger_round_{round_index + 1}_dataset_hash": dataset_hash,
                                    "active_round": None,
                                    "active_round_status": "DATASET_SAVED"})
            datasets.append(dataset)
            training_data = Training.concatenate_datasets(*datasets)
            _update_registry(active_round=round_index + 1,
                             active_round_status="TRAINING",
                             stage=f"dagger_round_{round_index + 1}")
            Training.train_updates(
                dagger_model, training_data, updates=H5.UPDATES_PER_ROUND,
                seed=H5.DAGGER_UPDATE_SEEDS[round_index], run_directory=RUN_DIR,
                stage=f"h5_dagger_{round_index + 1}", batch_size=H5.BATCH_SIZE,
                learning_rate=1e-3, source_hashes=manifest["files"], resume=True)
            _update_registry(active_round=None, active_round_status="COMPLETE",
                             completed_dagger_rounds=round_index + 1)
    except Exception as error:
        return _fail_closed_technical(error)
    try:
        rows = _evaluate_all_profiles(profiles, switches, initial, target,
                                      fixed_gains, bc_model, dagger_model,
                                      _sha256(Freeze.MANIFEST_PATH))
    except RuntimeError:
        if RESULT_PATH.is_file():
            return _read(RESULT_PATH)
        raise
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    run2_rows = [{"primary_iae": row["run2_bc"]["primary_iae"],
                  "divergence": row["run2_bc"]["divergence"],
                  "false_action_s4": row["run2_bc"]["false_action_s4"]} for row in rows]
    dagger_rows = [{"primary_iae": row["run3_dagger"]["primary_iae"],
                    "divergence": row["run3_dagger"]["divergence"],
                    "false_action_s4": row["run3_dagger"]["false_action_s4"]} for row in rows]
    overfit_closure = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], dagger_rows[:1])
    family_closure = Evaluation.gap_closure(fixed_rows, matched_rows, dagger_rows)
    improvement = H5.paired_iae_improvement(run2_rows, dagger_rows)
    divergence = any(row["divergence"] for row in dagger_rows)
    false_action_values = [row["false_action_s4"] for row in dagger_rows]
    max_fa_s4 = (max(float(value) for value in false_action_values)
                 if all(_finite_metric(value) for value in false_action_values) else None)
    status = H5.h5_gate_status(overfit_closure, family_closure, divergence,
                               max_fa_s4, improvement)
    result: dict[str, Any] = {
        "status": status,
        "run_id": H5.RUN_ID,
        "train_only": True,
        "validation_opened": False,
        "independent_test_opened": False,
        "gates": {"overfit": overfit_closure, "family": family_closure,
                  "paired_iae_improvement": improvement,
                  "dagger_divergence": divergence,
                  "max_s4_false_action": max_fa_s4},
        "profiles": rows,
        "dagger_rollout_seed_block": H5.DAGGER_ROLLOUT_SEEDS,
        "evaluation_seed_block": H5.EVALUATION_SEEDS,
        "checkpoint_sha256": _sha256(RUN_DIR / "h5_dagger_3_latest.pt"),
        "run2_checkpoint_sha256": _sha256(Freeze.RUN2_CHECKPOINT_PATH),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    report = _render_report(result)
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, report, create_only=True)
    _update_registry(run_status="COMPLETED", h5_gate_status=status,
                     validation_opened=False, independent_test_opened=False,
                     run_result_sha256=_sha256(RESULT_PATH), completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def _render_report(result: dict[str, Any]) -> str:
    gates = result["gates"]
    lines = [
        "# C1 H5 DAgger run 3 — train-only result",
        "",
        f"**Status:** `{result['status']}`. This is a train-only H5 result, not C1 validation or independent-test acceptance.",
        f"**G1 history:** run 1 technical failure; run 2 defined overfit FAIL. H5 run 3 warm-started from run-2 BC (`{result['run2_checkpoint_sha256']}`).",
        f"**Gates:** overfit closure `{gates['overfit'].get('closure_ratio_of_means')}`; family closure `{gates['family'].get('closure_ratio_of_means')}`; paired run-2-to-H5 IAE improvement LCB95 `{gates['paired_iae_improvement'].get('lcb95')}`; any divergence `{gates['dagger_divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        f"**Seed blocks:** DAgger `{result['dagger_rollout_seed_block']}`, paired train-only evaluation `{result['evaluation_seed_block']}`.",
        "Validation, independent-test, control/final and N=300 remain unopened.",
        "",
        "| Profile | Fixed IAE | Matched PID IAE | Run-2 BC IAE | H5 DAgger IAE | S4 FA | Diverged |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in result["profiles"]:
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {row['run2_bc']['primary_iae']} | "
            f"{row['run3_dagger']['primary_iae']} | {row['run3_dagger']['false_action_s4']} | "
            f"{row['run3_dagger']['divergence']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h5() if args.verify else run_h5_dagger()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
