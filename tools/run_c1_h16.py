"""Run the single frozen C1 H16 activity-gated structured-PID learner."""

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
import c1_h14_training as H14Training
import c1_h16_protocol as H16
import c1_h16_training as Training
import c1_training as C1Training
import plant_c1 as Plant
from c1_h16_policy import C1H16ActivityPIDPolicy
from c1_h15_protocol import PROFILE_COUNT
from c1_h13_policy import C1H13GainPolicy
from c1_h12_policy import C1H12PIDPolicy
from c1_h11_policy import C1H11PIDPolicy
from c1_h10_policy import C1H10CNN
from c1_h9_policy import C1H9CNN
from c1_policy import C1CNN, C1CNNController
from tools import freeze_c1_h16 as Freeze

RUN_DIR = Freeze.RUN_DIR
DATA_DIR = ROOT / "diagnostics" / "c1_h16_activity_pid_run16"
RESULT_PATH = Freeze.RESULT_PATH
REPORT_PATH = ROOT / "docs" / "C1_H16_RUN16_RESULT.md"
FAMILY_DATA = DATA_DIR / "family_bc_gain_dataset.npz"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"
FIELDS = ("history", "action_target", "parameter_target", "parameter_mask",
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


def _atomic_dataset(path, dataset, gain_targets):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    try:
        with open(temporary, "wb") as stream:
            payload = {field: getattr(dataset, field) for field in FIELDS}
            payload["gain_targets"] = np.asarray(gain_targets, dtype=np.float32)
            np.savez_compressed(stream, **payload)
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
    with np.load(path, allow_pickle=False) as archive:
        dataset = C1Training.C1SequenceDataset(**{field: archive[field].copy() for field in FIELDS})
        gains = archive["gain_targets"].copy()
    dataset.validate()
    return dataset, Training.validate_gain_targets(dataset, gains)


def _profiles_and_gains(screen):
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
            raise ValueError(f"H16 profile/gain registry mismatch at {profile_index}")
        indices.append(profile_index)
        params.append(profile)
        switches.append(switch)
        gains.append(fit)
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return (indices, stack(params), stack(switches),
            np.asarray([fit["initial_gains"] for fit in gains], dtype=float),
            np.asarray([fit["switch_gains"] for fit in gains], dtype=float))


def _gain_bounds():
    bounds = _read(Freeze.GAIN_BOUNDS)
    base = np.asarray(bounds["gain_base"], dtype=np.float32)
    upper = np.asarray(bounds["gain_upper"], dtype=np.float32)
    if base.shape != (Plant.N_X, 3) or upper.shape != (Plant.N_X, 3):
        raise ValueError("frozen H16 gain bounds have incorrect shape")
    return base, upper


def _collect_family(profiles, switches, initial, target):
    return H14Training.collect_expert_repeatwise(
        profiles, switches, initial, target, H16.family_bc_noise(), stride=4)


def _collect_dagger(model, profiles, switches, initial, target, noise_grid):
    return H14Training.collect_dagger_repeatwise(
        profiles, switches, initial, target, noise_grid,
        C1CNNController(model.eval(), device="cpu"), stride=4)


def _load_policy(path, model_type, *model_args):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_type(*model_args)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _evaluate_profiles(indices, profiles, switches, initial, target,
                       fixed_gains, policies, manifest_sha256):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    noise = H16.evaluation_noise()
    rows = []
    for index, profile_id in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{index:02d}.json"
        seed_ids = noise[index].reshape(-1).tolist()
        if path.exists():
            row = _read(path)
            if row.get("seed_ids") != seed_ids or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H16 evaluation row {index} source/seed mismatch")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H16 evaluation interrupted; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=index)
        params = {key: value[index:index + 1].copy() for key, value in profiles.items()}
        switch = {key: value[index:index + 1].copy() for key, value in switches.items()}
        row = {"profile_index": int(profile_id), "seed_ids": seed_ids, "policies": {}}
        for name, policy in policies.items():
            paired = Evaluation.evaluate_paired(
                params, switch, fixed_gains, initial[index:index + 1], target[index:index + 1],
                noise[index:index + 1], policy=policy)
            if name == "run2_bc":
                row["fixed"], row["profile_tuned"] = paired["fixed"][0], paired["profile_tuned"][0]
            row["policies"][name] = paired["cnn"][0]
        row["manifest_sha256"] = manifest_sha256
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=index + 1)
        rows.append(row)
    return rows


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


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


def run_h16():
    registry = _read(Freeze.REGISTRY_PATH)
    frozen = Freeze.verify_h16(allow_running=registry.get("run_status") == "RUNNING")
    manifest = _read(Freeze.MANIFEST_PATH)
    if frozen.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H16 source manifest hash mismatch")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1, seed_block_status="in_progress",
                         started_utc=datetime.now(timezone.utc).isoformat())
    elif registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("H16 authorizes one run only")
    try:
        screen = _read(Freeze.G1_SCREEN)
        indices, profiles, switches, initial, target = _profiles_and_gains(screen)
        gain_base, gain_upper = _gain_bounds()
        if FAMILY_DATA.exists():
            family, family_gains = _load_dataset(FAMILY_DATA)
            state = _read(Freeze.REGISTRY_PATH)
            if (_sha256(FAMILY_DATA) != state.get("family_bc_dataset_file_sha256")
                    or Training.combined_dataset_sha256(family, family_gains)
                    != state.get("family_bc_dataset_sha256")):
                raise ValueError("H16 family-BC data hash mismatch")
        else:
            state = _read(Freeze.REGISTRY_PATH)
            if state.get("family_bc_collection_status") == "COLLECTING":
                raise RuntimeError("H16 family-BC interrupted; refuse seed replay")
            _update_registry(family_bc_collection_status="COLLECTING",
                             family_bc_seed_status="consumed", family_bc_seed_block=list(H16.BC_DEMO_SEEDS))
            family, family_gains, family_stats = _collect_family(profiles, switches, initial, target)
            file_sha = _atomic_dataset(FAMILY_DATA, family, family_gains)
            _update_registry(family_bc_collection_status="SAVED",
                             family_bc_dataset_sha256=Training.combined_dataset_sha256(family, family_gains),
                             family_bc_dataset_file_sha256=file_sha,
                             family_collection_stats=family_stats)
        torch.manual_seed(H16.RUN_SEED)
        model = C1H16ActivityPIDPolicy(gain_base, gain_upper)
        Training.train_h16_updates(model, family, family_gains, updates=H16.BC_UPDATES,
                                   seed=H16.RUN_SEED, run_directory=RUN_DIR, stage="h16_family_bc",
                                   batch_size=H16.BATCH_SIZE, learning_rate=H16.BC_LEARNING_RATE,
                                   source_hashes=manifest["files"], resume=True)
        family_model = C1H16ActivityPIDPolicy(gain_base, gain_upper)
        family_model.load_state_dict(model.state_dict())
        dagger_datasets, dagger_gains, replay_stats = [], [], []
        for round_index in range(H16.DAGGER_ROUNDS):
            round_number = round_index + 1
            data_path = DATA_DIR / f"dagger_round_{round_number}_gain_dataset.npz"
            file_key = f"dagger_round_{round_number}_dataset_file_sha256"
            state = _read(Freeze.REGISTRY_PATH)
            if data_path.exists():
                labels, label_gains = _load_dataset(data_path)
                if (_sha256(data_path) != state.get(file_key)
                        or Training.combined_dataset_sha256(labels, label_gains)
                        != state.get(f"dagger_round_{round_number}_dataset_sha256")):
                    raise ValueError(f"H16 DAgger label/gain hash mismatch at round {round_number}")
            else:
                if state.get("active_dagger_round") is not None:
                    raise RuntimeError("H16 DAgger interrupted without a saved data file")
                noise = H16.dagger_noise(round_index)
                _update_registry(active_dagger_round=round_number,
                                 active_rollout_seed_block=[int(noise.min()), int(noise.max())],
                                 dagger_rollout_seed_status="consumed")
                labels, label_gains = H14Training.collect_dagger_repeatwise(
                    profiles, switches, initial, target, noise,
                    C1CNNController(model, device="cpu"), stride=4)
                file_sha = _atomic_dataset(data_path, labels, label_gains)
                _update_registry(**{file_key: file_sha,
                                    f"dagger_round_{round_number}_dataset_sha256":
                                        Training.combined_dataset_sha256(labels, label_gains),
                                    "active_dagger_round": None})
            dagger_datasets.append(labels)
            dagger_gains.append(label_gains)
            pool, pool_gains = H13Training.concatenate_gain_datasets(
                *list(zip(dagger_datasets, dagger_gains)))
            balanced_path = DATA_DIR / f"h16_balanced_round_{round_number}_gain_dataset.npz"
            stats_path = DATA_DIR / f"h16_balanced_round_{round_number}.json"
            if balanced_path.exists() and stats_path.exists():
                balanced, balanced_gains = _load_dataset(balanced_path)
                stats = _read(stats_path)
                if (stats.get("balanced_file_sha256") != _sha256(balanced_path)
                        or stats.get("balanced_dataset_sha256")
                        != Training.combined_dataset_sha256(balanced, balanced_gains)):
                    raise ValueError(f"H16 balanced replay hash mismatch at round {round_number}")
            else:
                balanced, balanced_gains, stats = H14Training.scenario_balanced_replay(
                    family, family_gains, pool, pool_gains,
                    seed=H16.BALANCED_SAMPLER_SEEDS[round_index])
                file_sha = _atomic_dataset(balanced_path, balanced, balanced_gains)
                stats.update({"balanced_file_sha256": file_sha,
                              "balanced_dataset_sha256": Training.combined_dataset_sha256(balanced, balanced_gains),
                              "sampler_seed": H16.BALANCED_SAMPLER_SEEDS[round_index]})
                G0.atomic_write_json(stats_path, stats, create_only=True)
            replay_stats.append(stats)
            model.freeze_representation_for_dagger()
            _update_registry(active_dagger_round=round_number,
                             active_dagger_update_seed=H16.DAGGER_UPDATE_SEEDS[round_index],
                             dagger_optimizer_update_status="RUNNING")
            Training.train_h16_updates(model, balanced, balanced_gains,
                                       updates=H16.DAGGER_UPDATES_PER_ROUND,
                                       seed=H16.DAGGER_UPDATE_SEEDS[round_index],
                                       run_directory=RUN_DIR, stage=f"h16_dagger_{round_number}",
                                       batch_size=H16.BATCH_SIZE,
                                       learning_rate=H16.DAGGER_LEARNING_RATE,
                                       source_hashes=manifest["files"], resume=True)
            _update_registry(completed_dagger_rounds=round_number, active_dagger_round=None,
                             active_dagger_update_seed=None,
                             dagger_optimizer_update_status="COMPLETED")
        candidate = RUN_DIR / "h16_dagger_3_latest.pt"
        if not candidate.is_file():
            raise FileNotFoundError("H16 final DAgger candidate missing")
    except Exception as error:
        return _technical_failure(error, "h16_activity_gated_structured_pid_dagger")
    return _evaluate_h16(indices, profiles, switches, initial, target, gain_base,
                         gain_upper, candidate, family_model, replay_stats, manifest["files"])


def _evaluate_h16(indices, profiles, switches, initial, target,
                  gain_base, gain_upper, candidate, family_model, replay_stats, source_hashes):
    try:
        fixed_gains = np.asarray(_read(Freeze.G0_RESULT)["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": _load_policy(Freeze.RUN2_CHECKPOINT, C1CNN),
            "h5_dagger": _load_policy(Freeze.H5_CHECKPOINT, C1CNN),
            "h6_dagger": _load_policy(Freeze.H6_CHECKPOINT, C1CNN),
            "h7_family_bc": _load_policy(Freeze.H7_BC_CHECKPOINT, C1CNN),
            "h8_dagger": _load_policy(Freeze.H8_CHECKPOINT, C1CNN),
            "h9_dagger": _load_policy(Freeze.H9_CHECKPOINT, C1H9CNN),
            "h10_dagger": _load_policy(Freeze.H10_CHECKPOINT, C1H10CNN),
            "h11_dagger": _load_policy(Freeze.H11_CHECKPOINT, C1H11PIDPolicy, gain_base, gain_upper),
            "h12_dagger": _load_policy(Freeze.H12_CHECKPOINT, C1H12PIDPolicy, gain_base, gain_upper),
            "h15_dagger": _load_policy(Freeze.H15_CHECKPOINT, C1H13GainPolicy, gain_base, gain_upper),
            "h16_family_bc": family_model,
            "h16_dagger": _load_policy(candidate, C1H16ActivityPIDPolicy, gain_base, gain_upper),
        }
        _update_registry(evaluation_seed_status="consumed", stage="paired_h16_train_only_evaluation")
        rows = _evaluate_profiles(indices, profiles, switches, initial, target,
                                  fixed_gains, policies, _sha256(Freeze.MANIFEST_PATH))
    except Exception as error:
        return _technical_failure(error, "h16_train_only_paired_evaluation")
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    candidate_rows = _controller_rows(rows, "h16_dagger")
    run2_rows = [{"primary_iae": row["policies"]["run2_bc"]["primary_iae"]} for row in rows]
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], candidate_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, candidate_rows)
    paired = H16.paired_iae_improvement(run2_rows, candidate_rows)
    divergence = any(row["divergence"] for row in candidate_rows)
    fa_values = [row["false_action_s4"] for row in candidate_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, paired)
    result = {"status": status, "run_id": "C1-H16-activity-gated-structured-PID-run16",
              "train_only": True, "validation_opened": False, "independent_test_opened": False,
              "gates": {"overfit": overfit, "family": family,
                        "paired_iae_improvement_vs_run2_BC": paired,
                        "divergence": divergence, "max_s4_false_action": max_fa},
              "balanced_replay_round_stats": replay_stats,
              "profiles": rows, "evaluation_seed_block": H16.EVALUATION_SEEDS,
              "candidate_checkpoint_sha256": _sha256(candidate),
              "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    _update_registry(run_status="COMPLETED", h16_gate_status=status,
                     result_sha256=_sha256(RESULT_PATH), completed_dagger_rounds=H16.DAGGER_ROUNDS,
                     validation_opened=False, independent_test_opened=False,
                     completed_utc=datetime.now(timezone.utc).isoformat())
    return result


def _load_policy(path, model_type, *model_args):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = model_type(*model_args)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _evaluate_profiles(indices, profiles, switches, initial, target,
                       fixed_gains, policies, manifest_sha256):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    noise = H16.evaluation_noise()
    rows = []
    for index, profile_id in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{index:02d}.json"
        seeds = noise[index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("seed_ids") != seeds or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H16 evaluation row {index} provenance mismatch")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H16 evaluation interrupted; do not replay seeds")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=index)
        params = {key: value[index:index + 1].copy() for key, value in profiles.items()}
        switch = {key: value[index:index + 1].copy() for key, value in switches.items()}
        row = {"profile_index": int(profile_id), "seed_ids": seeds, "policies": {}}
        for name, policy in policies.items():
            paired = Evaluation.evaluate_paired(
                params, switch, fixed_gains, initial[index:index + 1], target[index:index + 1],
                noise[index:index + 1], policy=policy)
            if name == "run2_bc":
                row["fixed"], row["profile_tuned"] = paired["fixed"][0], paired["profile_tuned"][0]
            row["policies"][name] = paired["cnn"][0]
        row["manifest_sha256"] = manifest_sha256
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=index + 1)
        rows.append(row)
    return rows


def _controller_rows(rows, name):
    return [{"primary_iae": row["policies"][name]["primary_iae"],
             "divergence": row["policies"][name]["divergence"],
             "false_action_s4": row["policies"][name]["false_action_s4"]} for row in rows]


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H16 train-only evaluation",
        "",
        f"**Status:** `{result['status']}`. Validation/independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_h16(allow_running=True) if args.verify else run_h16()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())