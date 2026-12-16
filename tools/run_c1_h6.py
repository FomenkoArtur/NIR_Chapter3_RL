"""Run the single preregistered C1 H6 family-BC+DAgger learner on train profiles."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h6_protocol as H6
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h6_resume as Freeze

RUN_DIR = Freeze.RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6"
PREVIOUS_RESULT_PATH = Freeze.PREVIOUS_RESULT
RESULT_PATH = Freeze.RESUMED_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H6_RUN6_RESUME_RESULT.md"
BC_DATASET_PATH = DATA_DIR / "family_bc_dataset.npz"
H6_EVALUATION_DIR = DATA_DIR / "evaluation_profiles"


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


def _atomic_dataset(path, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(descriptor)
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


def _profile(index):
    rng = np.random.default_rng(G1.profile_seed(index))
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{index:03d}.json")
    screen = _read(ROOT / "diagnostics" / "c1_g1_train_profile_screen.json")
    row = screen["profiles"][index]
    if (G0.profile_fingerprint(params) != row["profile_sha256"]
            or G0.profile_fingerprint(switch) != row["switch_sha256"]
            or fit["profile_sha256"] != row["profile_sha256"]
            or fit["switch_sha256"] != row["switch_sha256"]):
        raise ValueError(f"H6 screen/profile-fit fingerprint mismatch at profile {index}")
    return params, switch, fit


def _stack(profiles):
    return {key: np.concatenate([profile[key] for profile in profiles], axis=0)
            for key in profiles[0]}


def _collect_bc_data(profiles, switches, initial, target, noise_seeds):
    datasets = [Training.collect_expert_sequences(
        profiles, switches, initial, noise_seeds[:, :, repeat], switch_gains=target,
        stride=4) for repeat in range(noise_seeds.shape[2])]
    return Training.concatenate_datasets(*datasets)


def _collect_dagger_data(model, profiles, switches, initial, target, noise_seeds):
    policy = C1CNNController(model, device="cpu")
    datasets = [Training.collect_dagger_sequences(
        profiles, switches, initial, target, noise_seeds[:, :, repeat], policy,
        stride=4) for repeat in range(noise_seeds.shape[2])]
    return Training.concatenate_datasets(*datasets)


def _profiles_and_teachers(screen):
    selected = screen["selected_hard_profiles"]
    pairs = [_profile(index) for index in selected]
    profiles = _stack([row[0] for row in pairs])
    switches = _stack([row[1] for row in pairs])
    initial = np.asarray([row[2]["initial_gains"] for row in pairs], dtype=float)
    target = np.asarray([row[2]["switch_gains"] for row in pairs], dtype=float)
    return selected, profiles, switches, initial, target


def _paired_profile_row(local_index, source_index, profiles, switches, initial,
                        target, fixed_gains, policies, seeds):
    params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
    switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
    noise = seeds[local_index:local_index + 1]
    initial_one, target_one = initial[local_index:local_index + 1], target[local_index:local_index + 1]
    row = {"profile_index": int(source_index), "noise_seeds": noise.reshape(-1).tolist()}
    for label, policy in policies.items():
        evaluation = Evaluation.evaluate_paired(
            params, switch, fixed_gains, initial_one, target_one, noise, policy=policy)
        row.setdefault("fixed", evaluation["fixed"][0])
        row.setdefault("profile_tuned", evaluation["profile_tuned"][0])
        row[label] = evaluation["cnn"][0]
    return row


def _fail_h6(message, *, stage, traceback_text=None):
    payload = {"status": "NOT EVALUATED / TECHNICAL FAILURE",
               "stage": stage, "error": str(message), "traceback": traceback_text,
               "validation_opened": False, "independent_test_opened": False,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status=payload["status"], technical_failure=payload,
                     validation_opened=False, independent_test_opened=False)
    return payload


def run_h6():
    freeze_result = Freeze.verify_resume()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    previous_result = _read(PREVIOUS_RESULT_PATH)
    if freeze_result.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("C1 H6 pre-run manifest verification hash mismatch")
    if previous_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE":
        raise ValueError("H6 run-6 technical failure history is missing or changed")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1,
                         run_started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    elif registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("C1 H6 permits exactly one run and resumptions within that run")
    try:
        screen = _read(Freeze.G1_SCREEN)
        selected, profiles, switches, initial, target = _profiles_and_teachers(screen)
        family_data = _load_dataset(BC_DATASET_PATH)
        if _sha256(BC_DATASET_PATH) != registry.get("family_bc_dataset_file_sha256"):
            raise ValueError("saved H6 family-BC dataset hash mismatches continuation registry")
        model = C1CNN()
        family_bc_checkpoint = RUN_DIR / "h6_family_bc_latest.pt"
        if not family_bc_checkpoint.is_file():
            raise FileNotFoundError("H6 family-BC checkpoint is missing from the completed stage")
        checkpoint = torch.load(family_bc_checkpoint, map_location="cpu", weights_only=False)
        base_manifest = _read(Freeze.BASE_MANIFEST)
        if (checkpoint.get("update") != H6.BC_UPDATES
                or checkpoint.get("seed") != H6.RUN_SEED
                or checkpoint.get("dataset_sha256") != Training.sequence_dataset_sha256(family_data)
                or checkpoint.get("source_hashes") != base_manifest.get("files")):
            raise ValueError("H6 family-BC checkpoint/hash provenance does not match the saved run state")
        model.load_state_dict(checkpoint["model_state_dict"])
        family_bc_state = copy.deepcopy(model.state_dict())
        dagger_datasets = []
        resume_state = _read(Freeze.REGISTRY_PATH)
        completed_rounds = int(resume_state.get("completed_dagger_rounds", 0))
        if completed_rounds == 1:
            dagger1_data = _load_dataset(DATA_DIR / "dagger_round_1_dataset.npz")
            dagger1_checkpoint = torch.load(RUN_DIR / "h6_dagger_1_latest.pt",
                                            map_location="cpu", weights_only=False)
            dagger1_training_data = Training.concatenate_datasets(family_data, dagger1_data)
            if (dagger1_checkpoint.get("update") != H6.DAGGER_UPDATES_PER_ROUND
                    or dagger1_checkpoint.get("seed") != H6.DAGGER_UPDATE_SEEDS[0]
                    or dagger1_checkpoint.get("dataset_sha256")
                    != Training.sequence_dataset_sha256(dagger1_training_data)
                    or dagger1_checkpoint.get("source_hashes")
                    != _read(Freeze.PREVIOUS_MANIFEST).get("files")):
                raise ValueError("H6 DAgger round-1 checkpoint/hash provenance mismatch")
            model.load_state_dict(dagger1_checkpoint["model_state_dict"])
            dagger_datasets.append(dagger1_data)
        elif completed_rounds != 0:
            raise RuntimeError(f"unsupported H6 completed DAgger round count: {completed_rounds}")
        for round_index in range(completed_rounds, H6.DAGGER_ROUNDS):
            path = DATA_DIR / f"dagger_round_{round_index + 1}_dataset.npz"
            hash_key = f"dagger_round_{round_index + 1}_dataset_file_sha256"
            registry = _read(Freeze.REGISTRY_PATH)
            if path.is_file():
                dataset = _load_dataset(path)
                if registry.get(hash_key) != _sha256(path):
                    raise ValueError(f"H6 DAgger dataset hash mismatch for round {round_index + 1}")
            else:
                if registry.get("active_dagger_round") is not None:
                    raise RuntimeError("H6 DAgger collection interrupted without a saved dataset; do not replay noise")
                noise = H6.dagger_noise(round_index)
                _update_registry(active_dagger_round=round_index + 1,
                                 active_dagger_noise_block=[int(noise.min()), int(noise.max())],
                                 dagger_rollout_seed_status="consumed")
                dataset = _collect_dagger_data(model, profiles, switches, initial, target, noise)
                content_hash = Training.sequence_dataset_sha256(dataset)
                file_hash = _atomic_dataset(path, dataset)
                _update_registry(**{hash_key: file_hash,
                                    f"dagger_round_{round_index + 1}_dataset_hash": content_hash,
                                    "active_dagger_round": None})
            dagger_datasets.append(dataset)
            aggregate = Training.concatenate_datasets(family_data, *dagger_datasets)
            _update_registry(active_dagger_round=round_index + 1,
                             active_dagger_round_status="TRAINING",
                             active_dagger_update_seed=H6.DAGGER_UPDATE_SEEDS[round_index],
                             learner_update_started=True,
                             dagger_optimizer_update_status="RUNNING",
                             stage=f"h6_dagger_{round_index + 1}_training_started")
            Training.train_updates(
                model, aggregate, updates=H6.DAGGER_UPDATES_PER_ROUND,
                seed=H6.DAGGER_UPDATE_SEEDS[round_index], run_directory=RUN_DIR,
                stage=f"h6_dagger_{round_index + 1}", batch_size=H6.BATCH_SIZE,
                learning_rate=H6.LEARNING_RATE, source_hashes=manifest["files"], resume=True)
            _update_registry(completed_dagger_rounds=round_index + 1,
                             active_dagger_round=None,
                             active_dagger_round_status="COMPLETE",
                             active_dagger_update_seed=None,
                             dagger_round_1_status=("COMPLETE" if round_index == 0
                                                    else _read(Freeze.REGISTRY_PATH).get(
                                                        "dagger_round_1_status")),
                             dagger_optimizer_update_status="COMPLETED")
        final_checkpoint = RUN_DIR / "h6_dagger_3_latest.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("H6 final DAgger checkpoint was not saved")
    except Exception as error:
        return _fail_h6(error, stage="family_bc_or_dagger_training", traceback_text=traceback.format_exc())

    try:
        selected, profiles, switches, initial, target = _profiles_and_teachers(screen)
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        run2_model = C1CNN()
        run2_model.load_state_dict(torch.load(Freeze.G1_RUN2_CHECKPOINT,
                                              map_location="cpu", weights_only=False)["model_state_dict"])
        h5_model = C1CNN()
        h5_model.load_state_dict(torch.load(Freeze.H5_RUN5_CHECKPOINT,
                                            map_location="cpu", weights_only=False)["model_state_dict"])
        bc_model = C1CNN()
        bc_model.load_state_dict(family_bc_state)
        h6_model = C1CNN()
        h6_model.load_state_dict(torch.load(final_checkpoint, map_location="cpu", weights_only=False)
                                 ["model_state_dict"])
        policies = {"run2_bc": run2_model, "h5_dagger": h5_model,
                    "h6_family_bc": bc_model, "h6_dagger": h6_model}
        evaluation_noise = H6.evaluation_noise()
        _update_registry(evaluation_seed_status="consumed", validation_opened=False,
                         independent_test_opened=False)
        rows = []
        for local_index, profile_index in enumerate(selected):
            rows.append(_paired_profile_row(local_index, profile_index, profiles, switches,
                                            initial, target, fixed_gains, policies, evaluation_noise))
        fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                       "divergence": row["fixed"]["divergence"],
                       "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
        matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                         "divergence": row["profile_tuned"]["divergence"],
                         "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
        dagger_rows = [{"primary_iae": row["h6_dagger"]["primary_iae"],
                        "divergence": row["h6_dagger"]["divergence"],
                        "false_action_s4": row["h6_dagger"]["false_action_s4"]} for row in rows]
        run2_rows = [{"primary_iae": row["run2_bc"]["primary_iae"],
                      "divergence": row["run2_bc"]["divergence"],
                      "false_action_s4": row["run2_bc"]["false_action_s4"]} for row in rows]
        overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], dagger_rows[:1])
        family = Evaluation.gap_closure(fixed_rows, matched_rows, dagger_rows)
        improvement = H6.paired_iae_improvement(run2_rows, dagger_rows)
        divergence = any(row["divergence"] for row in dagger_rows)
        fa_values = [row["false_action_s4"] for row in dagger_rows]
        max_fa = max(float(value) for value in fa_values) if all(
            value is not None and np.isfinite(float(value)) for value in fa_values) else None
        status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
        result = {
            "status": status, "run_id": "C1-H6-family-BC-DAgger-run6", "train_only": True,
            "validation_opened": False, "independent_test_opened": False,
            "gates": {"overfit": overfit, "family": family,
                      "paired_iae_improvement_vs_run2_BC": improvement,
                      "divergence": divergence, "max_s4_false_action": max_fa},
            "profiles": rows,
            "family_bc_dataset_sha256": Training.sequence_dataset_sha256(family_data),
            "final_checkpoint_sha256": _sha256(final_checkpoint),
            "run2_checkpoint_sha256": _sha256(Freeze.G1_RUN2_CHECKPOINT),
            "h5_run5_checkpoint_sha256": _sha256(Freeze.H5_RUN5_CHECKPOINT),
            "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
            "pre_run_verification_status": freeze_result["status"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        G0.atomic_write_json(RESULT_PATH, result, create_only=True)
        G0.atomic_write_text(REPORT_PATH, _render_report(result), create_only=True)
        _update_registry(run_status="COMPLETED", h6_gate_status=status,
                         run_result_sha256=_sha256(RESULT_PATH), completed_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
        return result
    except Exception as error:
        return _fail_h6(error, stage="train_only_paired_evaluation", traceback_text=traceback.format_exc())


def _render_report(result):
    gates = result["gates"]
    lines = [
        "# C1 H6 family-BC + DAgger run 6 — train-only result",
        "",
        f"**Status:** `{result['status']}`. Validation and independent-test blocks were not opened.",
        f"- Overfit closure: `{gates['overfit'].get('closure_ratio_of_means')}`; family closure: `{gates['family'].get('closure_ratio_of_means')}`.",
        f"- Paired improvement LCB95 versus run-2 BC: `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence: `{gates['divergence']}`; max S4 FA: `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed IAE | Matched PID | Run-2 BC | H5 DAgger | H6 BC | H6 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {row['run2_bc']['primary_iae']} | "
            f"{row['h5_dagger']['primary_iae']} | {row['h6_family_bc']['primary_iae']} | "
            f"{row['h6_dagger']['primary_iae']} | {row['h6_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h6() if args.verify else run_h6()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
