"""Run the single frozen C1 H7 family-BC + balanced-DAgger experiment."""

from __future__ import annotations

import argparse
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
import c1_h7_protocol as H7
import c1_h7_training as Balanced
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h7_resume as Freeze

RUN_DIR = Freeze.RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7"
PREVIOUS_RESULT_PATH = Freeze.PREVIOUS_RESULT
RESULT_PATH = Freeze.RESUMED_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H7_RUN7_RESUME_RESULT.md"
BC_DATASET_PATH = DATA_DIR / "family_bc_dataset.npz"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"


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


def _profiles_and_teachers(screen):
    indices = screen["selected_hard_profiles"]
    profiles, switches, gains = [], [], []
    for index in indices:
        rng = np.random.default_rng(G1.profile_seed(index))
        params = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, params)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{index:03d}.json")
        row = screen["profiles"][index]
        if (G0.profile_fingerprint(params) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H7 profile/gain fingerprints mismatch at {index}")
        profiles.append(params)
        switches.append(switch)
        gains.append(fit)
    stacked = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                            for key in rows[0]}
    return (indices, stacked(profiles), stacked(switches),
            np.asarray([row["initial_gains"] for row in gains], dtype=float),
            np.asarray([row["switch_gains"] for row in gains], dtype=float))


def _collect_expert_family(profiles, switches, initial, target):
    noise = H7.family_bc_noise()
    datasets = [Training.collect_expert_sequences(
        profiles, switches, initial, noise[:, :, repeat], switch_gains=target, stride=4)
        for repeat in range(H7.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _collect_dagger_round(model, profiles, switches, initial, target, noise):
    policy = C1CNNController(model, device="cpu")
    datasets = [Training.collect_dagger_sequences(
        profiles, switches, initial, target, noise[:, :, repeat], policy, stride=4)
        for repeat in range(H7.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _technical_failure(error, *, stage):
    payload = {"status": "NOT EVALUATED / TECHNICAL FAILURE",
               "stage": stage, "error": repr(error),
               "traceback": traceback.format_exc(),
               "validation_opened": False, "independent_test_opened": False,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status=payload["status"], technical_failure=payload,
                     validation_opened=False, independent_test_opened=False)
    return payload


def _paired_profile(local_index, profile_index, profiles, switches, initial, target,
                    fixed_gains, policies, noise, manifest_sha256):
    one = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
    switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
    one_noise = noise[local_index:local_index + 1]
    one_initial, one_target = initial[local_index:local_index + 1], target[local_index:local_index + 1]
    row: dict[str, Any] = {"profile_index": int(profile_index),
                           "noise_seeds": one_noise.reshape(-1).tolist(), "policies": {}}
    for name, model in policies.items():
        result = Evaluation.evaluate_paired(
            one, switch, fixed_gains, one_initial, one_target, one_noise, policy=model)
        if name == "run2_bc":
            row["fixed"], row["profile_tuned"] = result["fixed"][0], result["profile_tuned"][0]
        row["policies"][name] = result["cnn"][0]
    row["manifest_sha256"] = manifest_sha256
    return row


def _evaluate_train_profiles(indices, profiles, switches, initial, target,
                             fixed_gains, policies, manifest_sha256):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    noise = H7.evaluation_noise()
    for local_index, profile_index in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{local_index:02d}.json"
        seeds = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("noise_seeds") != seeds or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H7 saved evaluation row {local_index} has mismatched provenance")
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H7 profile evaluation interrupted; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local_index)
        row = _paired_profile(local_index, profile_index, profiles, switches, initial,
                              target, fixed_gains, policies, noise, manifest_sha256)
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
    return [_read(EVALUATION_DIR / f"profile_{i:02d}.json") for i in range(H7.PROFILE_COUNT)]


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H7 run 7 — train-only result",
        "",
        f"**Status:** `{result['status']}`. Validation and independent-test blocks remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed IAE | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H7 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h5_dagger']['primary_iae']} | {p['h6_dagger']['primary_iae']} | "
            f"{p['h7_family_bc']['primary_iae']} | {p['h7_dagger']['primary_iae']} | "
            f"{p['h7_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def run_h7():
    freeze_result = Freeze.verify_resume()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    previous_result = _read(PREVIOUS_RESULT_PATH)
    if freeze_result.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H7 resume manifest binding mismatch")
    if previous_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE":
        raise ValueError("H7 original technical-stop record is missing or changed")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1,
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    elif registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("H7 has a single scientific run; only in-run checkpoint resume is allowed")
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profiles_and_teachers(screen)
        if BC_DATASET_PATH.exists():
            family_data = _load_dataset(BC_DATASET_PATH)
            state = _read(Freeze.REGISTRY_PATH)
            if (_sha256(BC_DATASET_PATH) != state.get("family_bc_dataset_file_sha256")
                    or Training.sequence_dataset_sha256(family_data)
                    != state.get("family_bc_dataset_sha256")):
                raise ValueError("H7 family-BC dataset file hash differs from registry")
        else:
            state = _read(Freeze.REGISTRY_PATH)
            if state.get("family_bc_collection_status") == "COLLECTING":
                raise RuntimeError("H7 family-BC data collection interrupted; do not replay seeds")
            _update_registry(family_bc_collection_status="COLLECTING",
                             family_bc_seed_block=list(H7.BC_DEMO_SEEDS),
                             family_bc_seed_status="consumed")
            family_data = _collect_expert_family(profiles, switches, initial, target)
            content_hash = Training.sequence_dataset_sha256(family_data)
            file_hash = _atomic_dataset(BC_DATASET_PATH, family_data)
            _update_registry(family_bc_collection_status="SAVED",
                             family_bc_dataset_hash=content_hash,
                             family_bc_dataset_file_sha256=file_hash)
        model = C1CNN()
        bc_checkpoint = torch.load(Freeze.FAMILY_CHECKPOINT, map_location="cpu", weights_only=False)
        base_manifest = _read(Freeze.BASE_MANIFEST)
        if (bc_checkpoint.get("update") != H7.BC_UPDATES
                or bc_checkpoint.get("seed") != H7.RUN_SEED
                or bc_checkpoint.get("dataset_sha256") != Training.sequence_dataset_sha256(family_data)
                or bc_checkpoint.get("source_hashes") != base_manifest.get("files")):
            raise ValueError("H7 completed family-BC checkpoint provenance mismatch")
        model.load_state_dict(bc_checkpoint["model_state_dict"])
        family_bc_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        dagger_datasets = []
        replay_stats = []
        for round_index in range(H7.DAGGER_ROUNDS):
            dagger_path = DATA_DIR / f"dagger_round_{round_index + 1}_dataset.npz"
            dagger_key = f"dagger_round_{round_index + 1}_dataset_file_sha256"
            registry = _read(Freeze.REGISTRY_PATH)
            if dagger_path.is_file():
                dagger_data = _load_dataset(dagger_path)
                if registry.get(dagger_key) != _sha256(dagger_path):
                    raise ValueError(f"H7 DAgger round {round_index + 1} file hash mismatch")
            else:
                if registry.get("active_dagger_round") is not None:
                    raise RuntimeError("H7 DAgger collection interrupted without a saved dataset; do not replay seeds")
                noise = H7.dagger_noise(round_index)
                _update_registry(active_dagger_round=round_index + 1,
                                 active_rollout_seed_block=[int(noise.min()), int(noise.max())],
                                 rollout_seed_status="consumed")
                dagger_data = _collect_dagger_round(model, profiles, switches, initial, target, noise)
                content_hash = Training.sequence_dataset_sha256(dagger_data)
                file_hash = _atomic_dataset(dagger_path, dagger_data)
                _update_registry(**{dagger_key: file_hash,
                                    f"dagger_round_{round_index + 1}_dataset_hash": content_hash,
                                    "active_dagger_round": None})
            dagger_datasets.append(dagger_data)
            dagger_pool = Training.concatenate_datasets(*dagger_datasets)
            balanced_path = DATA_DIR / f"balanced_round_{round_index + 1}.npz"
            balanced_meta = DATA_DIR / f"balanced_round_{round_index + 1}.json"
            if balanced_path.is_file() and balanced_meta.is_file():
                balanced_data = _load_dataset(balanced_path)
                stats = _read(balanced_meta)
                if (stats.get("balanced_file_sha256") != _sha256(balanced_path)
                        or stats.get("balanced_dataset_sha256")
                        != Training.sequence_dataset_sha256(balanced_data)
                        or stats.get("expert_dataset_sha256")
                        != Training.sequence_dataset_sha256(family_data)
                        or stats.get("dagger_pool_dataset_sha256")
                        != Training.sequence_dataset_sha256(dagger_pool)
                        or stats.get("replay_seed") != H7.BALANCED_SAMPLER_SEEDS[round_index]):
                    raise ValueError(f"H7 balanced replay round {round_index + 1} provenance mismatch")
            else:
                balanced_data, stats = Balanced.balanced_replay_dataset(
                    family_data, dagger_pool, seed=H7.BALANCED_SAMPLER_SEEDS[round_index])
                file_hash = _atomic_dataset(balanced_path, balanced_data)
                stats.update({"balanced_file_sha256": file_hash,
                              "balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced_data),
                              "replay_seed": H7.BALANCED_SAMPLER_SEEDS[round_index],
                              "expert_dataset_sha256": Training.sequence_dataset_sha256(family_data),
                              "dagger_pool_dataset_sha256": Training.sequence_dataset_sha256(dagger_pool)})
                G0.atomic_write_json(balanced_meta, stats, create_only=True)
            replay_stats.append(stats)
            _update_registry(active_dagger_round=round_index + 1,
                             active_dagger_round_status="TRAINING",
                             active_dagger_update_seed=H7.DAGGER_UPDATE_SEEDS[round_index],
                             learner_update_started=True)
            Training.train_updates(
                model, balanced_data, updates=H7.DAGGER_UPDATES_PER_ROUND,
                seed=H7.DAGGER_UPDATE_SEEDS[round_index], run_directory=RUN_DIR,
                stage=f"h7_dagger_{round_index + 1}", batch_size=H7.BATCH_SIZE,
                learning_rate=H7.LEARNING_RATE, source_hashes=manifest["files"], resume=True)
            _update_registry(completed_dagger_rounds=round_index + 1,
                             active_dagger_round=None, active_dagger_round_status="COMPLETE",
                             active_dagger_update_seed=None)
        final_checkpoint = RUN_DIR / "h7_dagger_3_latest.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("H7 final DAgger checkpoint was not saved")
    except Exception as error:
        return _technical_failure(error, stage="family_bc_balanced_dagger_training")

    try:
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": _load_policy(Freeze.G1_RUN2_CHECKPOINT),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT),
            "h7_family_bc": _load_policy(RUN_DIR / "h7_family_bc_latest.pt"),
            "h7_dagger": _load_policy(final_checkpoint),
        }
        _update_registry(evaluation_seed_status="consumed", stage="paired_train_evaluation")
        rows = _evaluate_train_profiles(indices, profiles, switches, initial, target,
                                        fixed_gains, policies, _sha256(Freeze.MANIFEST_PATH))
    except Exception as error:
        return _technical_failure(error, stage="train_only_paired_evaluation")
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    h7_rows = _controller_rows(rows, "h7_dagger")
    run2_rows = _controller_rows(rows, "run2_bc")
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], h7_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, h7_rows)
    improvement = H7.paired_iae_improvement(run2_rows, h7_rows)
    divergence = any(row["divergence"] for row in h7_rows)
    fa_values = [row["false_action_s4"] for row in h7_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    result = {
        "status": status, "run_id": "C1-H7-balanced-family-BC-DAgger-run7",
        "train_only": True, "validation_opened": False, "independent_test_opened": False,
        "gates": {"overfit": overfit, "family": family,
                  "paired_iae_improvement_vs_run2_BC": improvement,
                  "divergence": divergence, "max_s4_false_action": max_fa},
        "balanced_replay_round_stats": replay_stats,
        "profiles": rows,
        "evaluation_seed_block": H7.EVALUATION_SEEDS,
        "candidate_checkpoint_sha256": _sha256(final_checkpoint),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    _update_registry(run_status="COMPLETED", h7_gate_status=status,
                     result_sha256=_sha256(RESULT_PATH), completed_utc=datetime.now(timezone.utc).isoformat(),
                     validation_opened=False, independent_test_opened=False)
    return result


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H7 run 7 — train-only result",
        "",
        f"**Status:** `{result['status']}`; validation/independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H7 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h5_dagger']['primary_iae']} | {p['h6_dagger']['primary_iae']} | "
            f"{p['h7_family_bc']['primary_iae']} | {p['h7_dagger']['primary_iae']} | "
            f"{p['h7_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def _load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    return dataset


def _evaluate_train_profiles(indices, profiles, switches, initial, target,
                             fixed_gains, policies, manifest_sha256):
    evaluation_dir = DATA_DIR / "evaluation_profiles"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    noise = H7.evaluation_noise()
    rows = []
    for local, profile_index in enumerate(indices):
        path = evaluation_dir / f"profile_{local:02d}.json"
        seed_row = noise[local].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("noise_seeds") != seed_row or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H7 saved evaluation profile {local} has mismatched provenance")
            rows.append(row)
            continue
        state = _read(Freeze.REGISTRY_PATH)
        if state.get("evaluation_active_profile") is not None:
            raise RuntimeError("H7 evaluation interrupted with an unsaved active profile; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local)
        one = {key: value[local:local + 1].copy() for key, value in profiles.items()}
        switch = {key: value[local:local + 1].copy() for key, value in switches.items()}
        one_initial, one_target = initial[local:local + 1], target[local:local + 1]
        one_noise = noise[local:local + 1]
        row = {"profile_index": int(profile_index),
               "noise_seeds": seed_row, "policies": {}}
        for name, policy in policies.items():
            result = Evaluation.evaluate_paired(
                one, switch, fixed_gains, one_initial, one_target, one_noise, policy=policy)
            if name == "run2_bc":
                row["fixed"], row["profile_tuned"] = result["fixed"][0], result["profile_tuned"][0]
            row["policies"][name] = result["cnn"][0]
        row["manifest_sha256"] = manifest_sha256
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local + 1)
        rows.append(row)
    return rows


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def _load_profile_data(screen):
    indices = screen["selected_hard_profiles"]
    profiles, switches, fits = [], [], []
    for index in indices:
        rng = np.random.default_rng(G1.profile_seed(index))
        profile = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, profile)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{index:03d}.json")
        row = screen["profiles"][index]
        if (G0.profile_fingerprint(profile) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H7 profile/gain hashes differ for selected profile {index}")
        profiles.append(profile)
        switches.append(switch)
        fits.append(fit)
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return (indices, stack(profiles), stack(switches),
            np.asarray([fit["initial_gains"] for fit in fits], dtype=float),
            np.asarray([fit["switch_gains"] for fit in fits], dtype=float))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h7() if args.verify else run_h7()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())