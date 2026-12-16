"""Run the single frozen C1 H8 scenario-aware DAgger learner/evaluation."""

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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h6_protocol as H6
import c1_h8_protocol as H8
import c1_h8_training as H8Training
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h8_resume as Freeze

RUN_DIR = Freeze.RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8"
PREVIOUS_RESULT_PATH = Freeze.PREVIOUS_RESULT
RESULT_PATH = Freeze.RESUMED_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H8_RUN8_RESULT.md"
BC_DATASET_PATH = DATA_DIR / "family_bc_scenario_dataset.npz"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"
G0_RESULT_PATH = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN_PATH = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"

_DATASET_FIELDS = ("history", "action_target", "parameter_target", "parameter_mask",
                   "class_target", "quiet_mask", "profile_index", "scenario_id")


def _read(path):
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
            np.savez_compressed(stream, **{name: getattr(dataset, name) for name in _DATASET_FIELDS})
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
        dataset = Training.C1SequenceDataset(**{name: data[name].copy() for name in _DATASET_FIELDS})
    dataset.validate()
    return dataset


def _profile_inputs(screen):
    indices, params, switches, gains = [], [], [], []
    for profile_index in screen["selected_hard_profiles"]:
        rng = np.random.default_rng(G1.profile_seed(profile_index))
        profile = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, profile)
        fitted = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                       / f"profile_{profile_index:03d}.json")
        row = screen["profiles"][profile_index]
        if (G0.profile_fingerprint(profile) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fitted["profile_sha256"] != row["profile_sha256"]
                or fitted["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H8 profile/gain registry mismatch at profile {profile_index}")
        indices.append(profile_index)
        params.append(profile)
        switches.append(switch)
        gains.append(fitted)
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return (indices, stack(params), stack(switches),
            np.asarray([fit["initial_gains"] for fit in gains], dtype=float),
            np.asarray([fit["switch_gains"] for fit in gains], dtype=float))


def _collect_family_bc(profiles, switches, initial, target):
    noise = H8.family_bc_noise()
    datasets = [Training.collect_expert_sequences(
        profiles, switches, initial, noise[:, :, repeat], switch_gains=target,
        stride=4) for repeat in range(H8.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _collect_dagger(model, profiles, switches, initial, target, noise):
    policy = C1CNNController(model, device="cpu")
    datasets = [Training.collect_dagger_sequences(
        profiles, switches, initial, target, noise[:, :, repeat], policy,
        stride=4) for repeat in range(H8.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _profile_eval(local_index, profile_index, profiles, switches, initial,
                  target, fixed_gains, policies, noise, manifest_sha256):
    params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
    switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
    one_noise = noise[local_index:local_index + 1]
    row = {"profile_index": int(profile_index),
           "scenario_seed_ids": one_noise.reshape(-1).tolist(), "policies": {}}
    for name, policy in policies.items():
        evaluated = Evaluation.evaluate_paired(
            params, switch, fixed_gains, initial[local_index:local_index + 1],
            target[local_index:local_index + 1], one_noise, policy=policy)
        if name == "run2_bc":
            row["fixed"], row["profile_tuned"] = evaluated["fixed"][0], evaluated["profile_tuned"][0]
        row["policies"][name] = evaluated["cnn"][0]
    row["manifest_sha256"] = manifest_sha256
    return row


def _technical_failure(error, stage):
    payload = {"status": "NOT EVALUATED / TECHNICAL FAILURE",
               "stage": stage, "error": repr(error), "traceback": traceback.format_exc(),
               "validation_opened": False, "independent_test_opened": False,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status=payload["status"], technical_failure=payload,
                     validation_opened=False, independent_test_opened=False)
    return payload


def _evaluate_train_profiles(indices, profiles, switches, initial, target, fixed_gains,
                             policies, manifest_sha256):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    noise = H8.evaluation_noise()
    rows = []
    for local_index, profile_index in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{local_index:02d}.json"
        seed_ids = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("scenario_seed_ids") != seed_ids or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H8 evaluation row {local_index} has mismatched seed/protocol provenance")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H8 evaluation interrupted inside a profile; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local_index)
        row = _profile_eval(local_index, profile_index, profiles, switches, initial, target,
                            fixed_gains, policies, noise, manifest_sha256)
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
        rows.append(row)
    return rows


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H8 scenario-aware DAgger run 8 — train-only result",
        "",
        f"**Status:** `{result['status']}`. Validation and independent-test blocks remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H8 BC | H8 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h5_dagger']['primary_iae']} | {p['h6_dagger']['primary_iae']} | "
            f"{p['h7_family_bc']['primary_iae']} | {p['h8_family_bc']['primary_iae']} | "
            f"{p['h8_dagger']['primary_iae']} | {p['h8_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def run_h8():
    freeze = Freeze.verify_resume()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    previous_result = _read(PREVIOUS_RESULT_PATH)
    if previous_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE":
        raise ValueError("H8 original technical-stop record is missing or changed")
    if freeze.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H8 frozen manifest hash mismatch")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1, seed_block_status="in_progress",
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    elif registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("H8 authorizes a single learner run")
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profile_inputs(screen)
        if BC_DATASET_PATH.is_file():
            family = _load_dataset(BC_DATASET_PATH)
            state = _read(Freeze.REGISTRY_PATH)
            if (_sha256(BC_DATASET_PATH) != state.get("family_bc_dataset_file_sha256")
                    or Training.sequence_dataset_sha256(family) != state.get("family_bc_dataset_sha256")):
                raise ValueError("H8 family-BC data hash mismatch")
        else:
            state = _read(Freeze.REGISTRY_PATH)
            if state.get("family_bc_collection_status") == "COLLECTING":
                raise RuntimeError("H8 BC data collection interrupted; do not replay fresh noise")
            _update_registry(family_bc_collection_status="COLLECTING",
                             family_bc_seed_status="consumed",
                             family_bc_seed_block=list(H8.BC_DEMO_SEEDS))
            family = _collect_family_bc(profiles, switches, initial, target)
            content_hash = Training.sequence_dataset_sha256(family)
            file_hash = _atomic_dataset(BC_DATASET_PATH, family)
            _update_registry(family_bc_collection_status="SAVED",
                             family_bc_dataset_sha256=content_hash,
                             family_bc_dataset_file_sha256=file_hash)
        torch.manual_seed(H8.RUN_SEED)
        model = C1CNN()
        Training.train_updates(model, family, updates=H8.BC_UPDATES, seed=H8.RUN_SEED,
                               run_directory=RUN_DIR, stage="h8_family_bc",
                               batch_size=H8.BATCH_SIZE, learning_rate=H8.LEARNING_RATE,
                               source_hashes=manifest["files"], resume=True)
        bc_model = C1CNN()
        bc_model.load_state_dict(model.state_dict())
        dagger_data = []
        replay_stats = []
        for round_index in range(H8.DAGGER_ROUNDS):
            dagger_path = DATA_DIR / f"dagger_round_{round_index + 1}_dataset.npz"
            dagger_hash_key = f"dagger_round_{round_index + 1}_dataset_file_sha256"
            state = _read(Freeze.REGISTRY_PATH)
            if dagger_path.is_file():
                labels = _load_dataset(dagger_path)
                if _sha256(dagger_path) != state.get(dagger_hash_key):
                    raise ValueError(f"H8 DAgger round {round_index + 1} file hash mismatch")
            else:
                if state.get("active_dagger_round") is not None:
                    raise RuntimeError("H8 DAgger collection interrupted without a saved dataset")
                noise = H8.dagger_noise(round_index)
                _update_registry(active_dagger_round=round_index + 1,
                                 active_rollout_seed_block=[int(noise.min()), int(noise.max())],
                                 dagger_rollout_seed_status="consumed")
                labels = _collect_dagger(model, profiles, switches, initial, target, noise)
                file_hash = _atomic_dataset(dagger_path, labels)
                _update_registry(**{dagger_hash_key: file_hash,
                                    f"dagger_round_{round_index + 1}_dataset_sha256":
                                        Training.sequence_dataset_sha256(labels),
                                    "active_dagger_round": None})
            dagger_data.append(labels)
            pool = Training.concatenate_datasets(*dagger_data)
            balanced_path = DATA_DIR / f"scenario_balanced_round_{round_index + 1}.npz"
            stats_path = DATA_DIR / f"scenario_balanced_round_{round_index + 1}.json"
            if balanced_path.is_file() and stats_path.is_file():
                balanced = _load_dataset(balanced_path)
                stats = _read(stats_path)
                if (_sha256(balanced_path) != stats.get("balanced_file_sha256")
                        or Training.sequence_dataset_sha256(balanced) != stats.get("balanced_dataset_sha256")
                        or stats.get("sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[round_index]):
                    raise ValueError("H8 scenario-balanced dataset hash mismatch")
            else:
                balanced, stats = H8Training.scenario_balanced_replay(
                    family, pool, seed=H8.BALANCED_SAMPLER_SEEDS[round_index])
                balanced_file_hash = _atomic_dataset(balanced_path, balanced)
                stats.update({"balanced_file_sha256": balanced_file_hash,
                              "balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced),
                              "sampler_seed": H8.BALANCED_SAMPLER_SEEDS[round_index],
                              "family_dataset_sha256": Training.sequence_dataset_sha256(family),
                              "dagger_pool_dataset_sha256": Training.sequence_dataset_sha256(pool)})
                G0.atomic_write_json(stats_path, stats, create_only=True)
            replay_stats.append(stats)
            _update_registry(active_dagger_round=round_index + 1,
                             active_dagger_update_seed=H8.DAGGER_UPDATE_SEEDS[round_index],
                             learner_update_started=True)
            Training.train_updates(model, balanced, updates=H8.DAGGER_UPDATES_PER_ROUND,
                                   seed=H8.DAGGER_UPDATE_SEEDS[round_index],
                                   run_directory=RUN_DIR, stage=f"h8_dagger_{round_index + 1}",
                                   batch_size=H8.BATCH_SIZE, learning_rate=H8.LEARNING_RATE,
                                   source_hashes=manifest["files"], resume=True)
            _update_registry(completed_dagger_rounds=round_index + 1,
                             active_dagger_round=None, active_dagger_update_seed=None)
        final_checkpoint = RUN_DIR / "h8_dagger_3_latest.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("H8 final DAgger checkpoint was not saved")
    except Exception as error:
        return _technical_failure(error, stage="scenario_aware_family_bc_dagger_training")
    try:
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": _load_policy(Freeze.G1_RUN2_CHECKPOINT),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT),
            "h7_family_bc": _load_policy(Freeze.H7_BC_CHECKPOINT),
            "h8_family_bc": bc_model,
            "h8_dagger": _load_policy(final_checkpoint),
        }
        _update_registry(evaluation_seed_status="consumed", stage="paired_h8_train_only_evaluation")
        rows = _evaluate_train_profiles(indices, profiles, switches, initial, target,
                                        fixed_gains, policies, _sha256(Freeze.MANIFEST_PATH))
    except Exception as error:
        return _technical_failure(error, stage="h8_train_only_paired_evaluation")
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    h8_rows = _controller_rows(rows, "h8_dagger")
    run2_rows = _controller_rows(rows, "run2_bc")
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], h8_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, h8_rows)
    improvement = H8.paired_iae_improvement(run2_rows, h8_rows)
    divergence = any(row["divergence"] for row in h8_rows)
    fa_values = [row["false_action_s4"] for row in h8_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    result = {
        "status": status, "run_id": "C1-H8-scenario-aware-DAgger-run8",
        "train_only": True, "validation_opened": False, "independent_test_opened": False,
        "gates": {"overfit": overfit, "family": family,
                  "paired_iae_improvement_vs_run2_BC": improvement,
                  "divergence": divergence, "max_s4_false_action": max_fa},
        "balanced_replay_round_stats": replay_stats,
        "profiles": rows, "evaluation_seed_block": H8.EVALUATION_SEEDS,
        "candidate_checkpoint_sha256": _sha256(final_checkpoint),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    _update_registry(run_status="COMPLETED", h8_gate_status=status,
                     result_sha256=_sha256(RESULT_PATH), completed_utc=datetime.now(timezone.utc).isoformat(),
                     validation_opened=False, independent_test_opened=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h8() if args.verify else run_h8()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())