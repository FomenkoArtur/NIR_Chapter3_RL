"""Run the single frozen C1 H9 history-inferred class-conditioned DAgger study."""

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
import c1_h9_protocol as H9
import c1_h8_training as H8Training
import c1_training as Training
import plant_c1 as Plant
from c1_h9_policy import C1H9CNN
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h9 as Freeze

RUN_DIR = Freeze.RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h9_class_conditioned_run9"
RESULT_PATH = Freeze.RESULT_PATH
REPORT_PATH = ROOT / "docs" / "C1_H9_RUN9_RESULT.md"
BC_DATASET_PATH = DATA_DIR / "family_bc_scenario_dataset.npz"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"
DATASET_FIELDS = ("history", "action_target", "parameter_target", "parameter_mask",
                  "class_target", "quiet_mask", "profile_index", "scenario_id")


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
            np.savez_compressed(stream, **{key: getattr(dataset, key) for key in DATASET_FIELDS})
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
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in DATASET_FIELDS})
    dataset.validate()
    return dataset


def _profile_inputs(screen):
    indices, params, switches, gains = [], [], [], []
    for profile_index in screen["selected_hard_profiles"]:
        rng = np.random.default_rng(G1.profile_seed(profile_index))
        profile = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, profile)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{profile_index:03d}.json")
        row = screen["profiles"][profile_index]
        if (G0.profile_fingerprint(profile) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H9 profile/gain registry mismatch at profile {profile_index}")
        indices.append(profile_index)
        params.append(profile)
        switches.append(switch)
        gains.append(fit)
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return (indices, stack(params), stack(switches),
            np.asarray([fit["initial_gains"] for fit in gains], dtype=float),
            np.asarray([fit["switch_gains"] for fit in gains], dtype=float))


def _collect_family_bc(profiles, switches, initial, target):
    noise = H9.family_bc_noise()
    datasets = [Training.collect_expert_sequences(
        profiles, switches, initial, noise[:, :, repeat], switch_gains=target,
        stride=4) for repeat in range(H9.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _collect_dagger(model, profiles, switches, initial, target, noise):
    policy = C1CNNController(model, device="cpu")
    datasets = [Training.collect_dagger_sequences(
        profiles, switches, initial, target, noise[:, :, repeat], policy,
        stride=4) for repeat in range(H9.NOISE_REPEATS)]
    return Training.concatenate_datasets(*datasets)


def _load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _collect_rows(indices, profiles, switches, initial, target, fixed_gains, policies, manifest_sha):
    noise = H9.evaluation_noise()
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for local_index, profile_index in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{local_index:02d}.json"
        seed_ids = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("seed_ids") != seed_ids or row.get("manifest_sha256") != manifest_sha:
                raise ValueError(f"H9 evaluation row {local_index} provenance mismatch")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H9 evaluation interrupted within a profile; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local_index)
        params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
        switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
        row = {"profile_index": int(profile_index), "seed_ids": seed_ids, "policies": {}}
        for name, policy in policies.items():
            evaluated = Evaluation.evaluate_paired(
                params, switch, fixed_gains, initial[local_index:local_index + 1],
                target[local_index:local_index + 1], noise[local_index:local_index + 1],
                policy=policy)
            if name == "run2_bc":
                row["fixed"], row["profile_tuned"] = evaluated["fixed"][0], evaluated["profile_tuned"][0]
            row["policies"][name] = evaluated["cnn"][0]
        row["manifest_sha256"] = manifest_sha
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
        rows.append(row)
    return rows


def _technical_failure(error, stage):
    result = {"status": "NOT EVALUATED / TECHNICAL FAILURE", "stage": stage,
              "error": repr(error), "traceback": traceback.format_exc(),
              "validation_opened": False, "independent_test_opened": False,
              "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    _update_registry(run_status=result["status"], technical_failure=result,
                     validation_opened=False, independent_test_opened=False)
    return result


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def run_h9():
    registry = _read(Freeze.REGISTRY_PATH)
    frozen = Freeze.verify_h9(allow_running=registry.get("run_status") == "RUNNING")
    manifest = _read(Freeze.MANIFEST_PATH)
    if frozen.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H9 source freeze hash mismatch")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1, seed_block_status="in_progress",
                         started_utc=datetime.now(timezone.utc).isoformat())
    elif registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("H9 has exactly one registered learner run")
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profile_inputs(screen)
        if BC_DATASET_PATH.exists():
            family = _load_dataset(BC_DATASET_PATH)
            state = _read(Freeze.REGISTRY_PATH)
            if (_sha256(BC_DATASET_PATH) != state.get("family_bc_dataset_file_sha256")
                    or Training.sequence_dataset_sha256(family) != state.get("family_bc_dataset_sha256")):
                raise ValueError("H9 family-BC dataset hash mismatch")
        else:
            state = _read(Freeze.REGISTRY_PATH)
            if state.get("family_bc_collection_status") == "COLLECTING":
                raise RuntimeError("H9 family-BC collection interrupted; do not replay noise")
            _update_registry(family_bc_collection_status="COLLECTING",
                             family_bc_seed_status="consumed",
                             family_bc_seed_block=list(H9.BC_DEMO_SEEDS))
            family = _collect_family_bc(profiles, switches, initial, target)
            family_hash = Training.sequence_dataset_sha256(family)
            family_file_hash = _atomic_dataset(BC_DATASET_PATH, family)
            _update_registry(family_bc_collection_status="SAVED",
                             family_bc_dataset_sha256=family_hash,
                             family_bc_dataset_file_sha256=family_file_hash)
        torch.manual_seed(H9.RUN_SEED)
        model = C1H9CNN()
        Training.train_updates(model, family, updates=H9.BC_UPDATES, seed=H9.RUN_SEED,
                               run_directory=RUN_DIR, stage="h9_family_bc", batch_size=H9.BATCH_SIZE,
                               learning_rate=H9.LEARNING_RATE, source_hashes=manifest["files"], resume=True)
        family_bc_model = C1H9CNN()
        family_bc_model.load_state_dict(model.state_dict())
        dagger_datasets = []
        replay_stats = []
        for round_index in range(H9.DAGGER_ROUNDS):
            data_path = DATA_DIR / f"dagger_round_{round_index + 1}_dataset.npz"
            file_key = f"dagger_round_{round_index + 1}_dataset_file_sha256"
            state = _read(Freeze.REGISTRY_PATH)
            if data_path.is_file():
                dagger_data = _load_dataset(data_path)
                if _sha256(data_path) != state.get(file_key):
                    raise ValueError(f"H9 DAgger round {round_index + 1} dataset hash mismatch")
            else:
                if state.get("active_dagger_round") is not None:
                    raise RuntimeError("H9 DAgger collection interrupted without a saved dataset")
                noise = H9.dagger_noise(round_index)
                _update_registry(active_dagger_round=round_index + 1,
                                 active_rollout_seed_block=[int(noise.min()), int(noise.max())],
                                 dagger_rollout_seed_status="consumed")
                dagger_data = _collect_dagger(model, profiles, switches, initial, target, noise)
                dataset_hash = Training.sequence_dataset_sha256(dagger_data)
                file_hash = _atomic_dataset(data_path, dagger_data)
                _update_registry(**{file_key: file_hash,
                                    f"dagger_round_{round_index + 1}_dataset_sha256": dataset_hash,
                                    "active_dagger_round": None})
            dagger_datasets.append(dagger_data)
            dagger_pool = Training.concatenate_datasets(*dagger_datasets)
            balanced_path = DATA_DIR / f"h9_balanced_round_{round_index + 1}.npz"
            stats_path = DATA_DIR / f"h9_balanced_round_{round_index + 1}.json"
            if balanced_path.is_file() and stats_path.is_file():
                balanced = _load_dataset(balanced_path)
                stats = _read(stats_path)
                if (stats.get("balanced_file_sha256") != _sha256(balanced_path)
                        or stats.get("balanced_dataset_sha256")
                        != Training.sequence_dataset_sha256(balanced)
                        or stats.get("sampler_seed") != H9.BALANCED_SAMPLER_SEEDS[round_index]):
                    raise ValueError(f"H9 scenario-balanced round {round_index + 1} hash mismatch")
            else:
                balanced, stats = H8Training.scenario_balanced_replay(
                    family, dagger_pool, seed=H9.BALANCED_SAMPLER_SEEDS[round_index])
                balanced_file_hash = _atomic_dataset(balanced_path, balanced)
                stats.update({"balanced_file_sha256": balanced_file_hash,
                              "balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced),
                              "sampler_seed": H9.BALANCED_SAMPLER_SEEDS[round_index],
                              "family_dataset_sha256": Training.sequence_dataset_sha256(family),
                              "dagger_pool_dataset_sha256": Training.sequence_dataset_sha256(dagger_pool)})
                G0.atomic_write_json(stats_path, stats, create_only=True)
            replay_stats.append(stats)
            _update_registry(active_dagger_round=round_index + 1,
                             active_dagger_update_seed=H9.DAGGER_UPDATE_SEEDS[round_index],
                             dagger_optimizer_update_status="RUNNING",
                             learner_update_started=True)
            Training.train_updates(model, balanced, updates=H9.DAGGER_UPDATES_PER_ROUND,
                                   seed=H9.DAGGER_UPDATE_SEEDS[round_index], run_directory=RUN_DIR,
                                   stage=f"h9_dagger_{round_index + 1}", batch_size=H9.BATCH_SIZE,
                                   learning_rate=H9.LEARNING_RATE, source_hashes=manifest["files"], resume=True)
            _update_registry(completed_dagger_rounds=round_index + 1,
                             active_dagger_round=None, active_dagger_update_seed=None,
                             dagger_optimizer_update_status="COMPLETED")
        final_checkpoint = RUN_DIR / "h9_dagger_3_latest.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("H9 DAgger-3 checkpoint is missing")
    except Exception as error:
        return _technical_failure(error, "scenario_conditioned_family_bc_dagger")

    try:
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": _load_policy(Freeze.G1_RUN2_CHECKPOINT, C1CNN),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT, C1CNN),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT, C1CNN),
            "h7_family_bc": _load_policy(Freeze.H7_BC_CHECKPOINT, C1CNN),
            "h8_dagger": _load_policy(Freeze.H8_CHECKPOINT, C1CNN),
            "h9_family_bc": family_bc_model,
            "h9_dagger": _load_policy(final_checkpoint, C1H9CNN),
        }
        _update_registry(evaluation_seed_status="consumed", stage="paired_h9_train_only_evaluation")
        rows = []
        for local_index, profile_id in enumerate(indices):
            params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
            switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
            noise = H9.evaluation_noise()[local_index:local_index + 1]
            row = {"profile_index": int(profile_id), "scenario_seed_ids": noise.reshape(-1).tolist(),
                   "policies": {}}
            for name, policy in policies.items():
                evaluated = Evaluation.evaluate_paired(
                    params, switch, fixed_gains, initial[local_index:local_index + 1],
                    target[local_index:local_index + 1], noise, policy=policy)
                if name == "run2_bc":
                    row["fixed"], row["profile_tuned"] = evaluated["fixed"][0], evaluated["profile_tuned"][0]
                row["policies"][name] = evaluated["cnn"][0]
            row["manifest_sha256"] = _sha256(Freeze.MANIFEST_PATH)
            G0.atomic_write_json(DATA_DIR / "evaluation_profiles" / f"profile_{local_index:02d}.json",
                                 row, create_only=True)
            rows.append(row)
    except Exception as error:
        return _technical_failure(error, "h9_train_only_evaluation")

    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    candidate_rows = [{"primary_iae": row["policies"]["h9_dagger"]["primary_iae"],
                       "divergence": row["policies"]["h9_dagger"]["divergence"],
                       "false_action_s4": row["policies"]["h9_dagger"]["false_action_s4"]} for row in rows]
    run2_rows = [{"primary_iae": row["policies"]["run2_bc"]["primary_iae"]} for row in rows]
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], candidate_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, candidate_rows)
    improvement = H9.paired_iae_improvement(run2_rows, candidate_rows)
    divergence = any(row["divergence"] for row in candidate_rows)
    fa_values = [row["false_action_s4"] for row in candidate_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    result = {"status": status, "run_id": "C1-H9-class-conditioned-balanced-DAgger-run9",
              "train_only": True, "validation_opened": False, "independent_test_opened": False,
              "gates": {"overfit": overfit, "family": family,
                        "paired_iae_improvement_vs_run2_BC": improvement,
                        "divergence": divergence, "max_s4_false_action": max_fa},
              "balanced_replay_round_stats": replay_stats,
              "profiles": rows, "evaluation_seed_block": H9.EVALUATION_SEEDS,
              "candidate_checkpoint_sha256": _sha256(final_checkpoint),
              "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _render_report(result), create_only=True)
    _update_registry(run_status="COMPLETED", h9_gate_status=status,
                     result_sha256=_sha256(RESULT_PATH), completed_dagger_rounds=H9.DAGGER_ROUNDS,
                     validation_opened=False, independent_test_opened=False,
                     completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def _render_report(result):
    gates = result["gates"]
    lines = [
        "# C1 H9 run 9 — class-conditioned scenario-aware DAgger",
        "",
        f"**Status:** `{result['status']}`. Train-only result; validation/independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H8 DAgger | H9 BC | H9 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h5_dagger']['primary_iae']} | {p['h6_dagger']['primary_iae']} | "
            f"{p['h7_family_bc']['primary_iae']} | {p['h8_dagger']['primary_iae']} | "
            f"{p['h9_family_bc']['primary_iae']} | {p['h9_dagger']['primary_iae']} | "
            f"{p['h9_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def _load_policy(path, model_type):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_type()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h9() if args.verify else run_h9()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())