"""Continue the same H8 run at the saved DAgger round-3 data."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_h6_protocol as H6
import c1_h8_protocol as H8
import c1_training as Training
from c1_policy import C1CNN
from tools import freeze_c1_h8_resume as Freeze
from tools import run_c1_h8 as Initial

RESULT_PATH = Freeze.RESUMED_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H8_RUN8_RESUME_RESULT.md"
BALANCED3 = DATA_DIR = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8"
BALANCED3 = DATA_DIR / "scenario_balanced_round_3.npz"
BALANCED3_STATS = DATA_DIR / "scenario_balanced_round_3.json"
EVALUATION_DIR = DATA_DIR / "evaluation_profiles"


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


def _technical_failure(error, stage):
    payload = {"status": "NOT EVALUATED / TECHNICAL FAILURE", "stage": stage,
               "error": repr(error), "traceback": traceback.format_exc(),
               "validation_opened": False, "independent_test_opened": False,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status=payload["status"], technical_failure=payload,
                     validation_opened=False, independent_test_opened=False)
    return payload


def _profile_rows(indices, profiles, switches, initial, target, fixed_gains,
                  policies, manifest_sha256):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    noise = H8.evaluation_noise()
    rows = []
    for local_index, profile_index in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{local_index:02d}.json"
        seeds = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if row.get("scenario_seed_ids") != seeds or row.get("manifest_sha256") != manifest_sha256:
                raise ValueError(f"H8 evaluation row {local_index} disagrees with frozen provenance")
            rows.append(row)
            continue
        registry = _read(Freeze.REGISTRY_PATH)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("H8 evaluation row was interrupted; do not replay noise")
        _update_registry(evaluation_seed_status="consumed", evaluation_active_profile=local_index)
        params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
        switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
        seed_matrix = noise[local_index:local_index + 1]
        evaluated_row = {"profile_index": int(profile_index), "scenario_seed_ids": seeds,
                         "policies": {}}
        for name, policy in policies.items():
            metrics = Evaluation.evaluate_paired(
                params, switch, fixed_gains, initial[local_index:local_index + 1],
                target[local_index:local_index + 1], seed_matrix, policy=policy)
            if name == "run2_bc":
                evaluated_row["fixed"] = metrics["fixed"][0]
                evaluated_row["profile_tuned"] = metrics["profile_tuned"][0]
            evaluated_row["policies"][name] = metrics["cnn"][0]
        evaluated_row["manifest_sha256"] = manifest_sha256
        G0.atomic_write_json(path, evaluated_row, create_only=True)
        _update_registry(evaluation_active_profile=None, profiles_completed=local_index + 1)
        rows.append(evaluated_row)
    return rows


def _rows(rows, policy):
    return [{"primary_iae": row["policies"][policy]["primary_iae"],
             "divergence": row["policies"][policy]["divergence"],
             "false_action_s4": row["policies"][policy]["false_action_s4"]} for row in rows]


def run_resume():
    freeze = Freeze.verify_resume()
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    if freeze.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH):
        raise ValueError("H8 resume manifest hash mismatch")
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") != "RUNNING" or registry.get("run_count") != 1:
        raise RuntimeError("H8 continuation must stay inside the single registered run")
    try:
        screen = _read(ROOT / "diagnostics" / "c1_g1_train_profile_screen.json")
        indices, profiles, switches, initial, target = Initial._profile_inputs(screen)
        family = Initial._load_dataset(Freeze.FAMILY_DATA)
        family_checkpoint = torch.load(Freeze.FAMILY_CHECKPOINT, map_location="cpu", weights_only=False)
        base_manifest = _read(Freeze.BASE_MANIFEST)
        if (Training.sequence_dataset_sha256(family) != registry.get("family_bc_dataset_sha256")
                or _sha256(Freeze.FAMILY_DATA) != registry.get("family_bc_dataset_file_sha256")
                or family_checkpoint.get("update") != H8.BC_UPDATES
                or family_checkpoint.get("seed") != H8.RUN_SEED
                or family_checkpoint.get("dataset_sha256") != Training.sequence_dataset_sha256(family)
                or family_checkpoint.get("source_hashes") != base_manifest.get("files")):
            raise ValueError("H8 family-BC data/checkpoint resume provenance mismatch")
        family_model = C1CNN()
        family_model.load_state_dict(family_checkpoint["model_state_dict"])

        dagger_datasets = [Initial._load_dataset(path) for path in Freeze.DAGGER_DATA]
        for index, data in enumerate(dagger_datasets):
            if (Training.sequence_dataset_sha256(data)
                    != registry.get(f"dagger_round_{index + 1}_dataset_sha256")
                    or _sha256(Freeze.DAGGER_DATA[index])
                    != registry.get(f"dagger_round_{index + 1}_dataset_file_sha256")):
                raise ValueError(f"H8 DAgger round {index + 1} data provenance mismatch")
        balanced_round2 = Initial._load_dataset(Freeze.BALANCED_DATA[1])
        dagger2_checkpoint = torch.load(Freeze.DAGGER_CHECKPOINTS[1],
                                        map_location="cpu", weights_only=False)
        if (dagger2_checkpoint.get("update") != H8.DAGGER_UPDATES_PER_ROUND
                or dagger2_checkpoint.get("seed") != H8.DAGGER_UPDATE_SEEDS[1]
                or dagger2_checkpoint.get("dataset_sha256")
                != Training.sequence_dataset_sha256(balanced_round2)
                or dagger2_checkpoint.get("source_hashes") != base_manifest.get("files")):
            raise ValueError("H8 DAgger round-2 checkpoint provenance mismatch")
        model = C1CNN()
        model.load_state_dict(dagger2_checkpoint["model_state_dict"])
        balanced3 = Initial._load_dataset(BALANCED3)
        stats3 = _read(BALANCED3_STATS)
        if (stats3.get("sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[2]
                or stats3.get("balanced_file_sha256") != _sha256(BALANCED3)
                or stats3.get("balanced_dataset_sha256")
                != Training.sequence_dataset_sha256(balanced3)
                or registry.get("dagger_round_3_balanced_sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[2]
                or registry.get("dagger_round_3_balanced_dataset_file_sha256") != _sha256(BALANCED3)
                or registry.get("dagger_round_3_balanced_dataset_sha256")
                != Training.sequence_dataset_sha256(balanced3)):
            raise ValueError("H8 reconstructed balanced-round-3 data does not match the resume registry")
        balanced3_sha = _sha256(BALANCED3)
        _update_registry(active_dagger_round=3, active_dagger_update_seed=H8.DAGGER_UPDATE_SEEDS[2],
                         dagger_round_3_status="TRAINING",
                         dagger_optimizer_update_status="RUNNING",
                         dagger_round_3_balanced_sampler_seed=H8.BALANCED_SAMPLER_SEEDS[2],
                         dagger_round_3_balanced_dataset_sha256=Training.sequence_dataset_sha256(balanced3),
                         dagger_round_3_balanced_dataset_file_sha256=balanced3_sha,
                         learner_update_started=True)
        Training.train_updates(model, balanced3, updates=H8.DAGGER_UPDATES_PER_ROUND,
                               seed=H8.DAGGER_UPDATE_SEEDS[2], run_directory=Freeze.RUN_DIR,
                               stage="h8_dagger_3", batch_size=H8.BATCH_SIZE,
                               learning_rate=H8.LEARNING_RATE,
                               source_hashes=manifest["files"], resume=True)
        _update_registry(completed_dagger_rounds=3, active_dagger_round=None,
                         active_dagger_update_seed=None, dagger_round_3_status="COMPLETE",
                         dagger_optimizer_update_status="COMPLETED")
        final_checkpoint = Freeze.RUN_DIR / "h8_dagger_3_latest.pt"
        if not final_checkpoint.is_file():
            raise FileNotFoundError("H8 DAgger-3 checkpoint is missing")
    except Exception as error:
        return _technical_failure(error, stage="h8_dagger_round3_resume")

    try:
        fixed_gains = np.asarray(_read(ROOT / "diagnostics" / "c1_g0_qualification_result.json")
                                 ["robust_pid_gains"], dtype=float)
        policies = {
            "run2_bc": Initial._load_policy(ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"),
            "h5_dagger": Initial._load_policy(ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"),
            "h6_dagger": Initial._load_policy(ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"),
            "h7_family_bc": Initial._load_policy(ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"),
            "h8_family_bc": family_model,
            "h8_dagger": Initial._load_policy(final_checkpoint),
        }
        rows = []
        for local_index, profile_id in enumerate(indices):
            params = {key: value[local_index:local_index + 1].copy() for key, value in profiles.items()}
            switch = {key: value[local_index:local_index + 1].copy() for key, value in switches.items()}
            noise = H8.evaluation_noise()[local_index:local_index + 1]
            row = {"profile_index": int(profile_id), "scenario_seed_ids": noise.reshape(-1).tolist(),
                   "policies": {}}
            for name, policy in policies.items():
                evaluated = Evaluation.evaluate_paired(
                    params, switch, fixed_gains, initial[local_index:local_index + 1],
                    target[local_index:local_index + 1], noise, policy=policy)
                if name == "run2_bc":
                    row["fixed"], row["profile_tuned"] = evaluated["fixed"][0], evaluated["profile_tuned"][0]
                row["policies"][name] = evaluated["cnn"][0]
            G0.atomic_write_json(DATA_DIR / "evaluation_profiles" / f"profile_{local_index:02d}.json",
                                 row, create_only=True)
            rows.append(row)
    except Exception as error:
        return _technical_failure(error, stage="h8_train_only_evaluation")

    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    candidate_rows = [{"primary_iae": row["policies"]["h8_dagger"]["primary_iae"],
                       "divergence": row["policies"]["h8_dagger"]["divergence"],
                       "false_action_s4": row["policies"]["h8_dagger"]["false_action_s4"]} for row in rows]
    run2_rows = [{"primary_iae": row["policies"]["run2_bc"]["primary_iae"]} for row in rows]
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], candidate_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, candidate_rows)
    improvement = H8.paired_iae_improvement(run2_rows, candidate_rows)
    divergence = any(row["divergence"] for row in candidate_rows)
    fa_values = [row["false_action_s4"] for row in candidate_rows]
    max_fa = max(float(value) for value in fa_values) if all(
        value is not None and np.isfinite(float(value)) for value in fa_values) else None
    gate = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    result = {"status": gate, "run_id": "C1-H8-scenario-aware-balanced-DAgger-run8",
              "train_only": True, "validation_opened": False, "independent_test_opened": False,
              "gates": {"overfit": overfit, "family": family,
                        "paired_iae_improvement_vs_run2_BC": improvement,
                        "divergence": divergence, "max_s4_false_action": max_fa},
              "profiles": rows, "evaluation_seed_block": H8.EVALUATION_SEEDS,
              "candidate_checkpoint_sha256": _sha256(final_checkpoint),
              "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    registry = _read(Freeze.REGISTRY_PATH)
    registry.update({"run_status": "COMPLETED", "h8_gate_status": gate,
                     "result_sha256": _sha256(RESULT_PATH), "completed_dagger_rounds": 3,
                     "validation_opened": False, "independent_test_opened": False,
                     "completed_utc": datetime.now(timezone.utc).isoformat()})
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze-resume", action="store_true")
    actions.add_argument("--verify-resume", action="store_true")
    actions.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.freeze_resume:
        result = Freeze.freeze_resume()
    elif args.verify_resume:
        result = Freeze.verify_resume()
    else:
        result = run_resume()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())