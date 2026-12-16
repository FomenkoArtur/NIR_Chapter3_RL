"""Freeze one fresh train-only H6 evaluation for the already-trained candidate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import c1_g0 as G0
import c1_h6_protocol as H6
import c1_h6_eval_protocol as Eval
import c1_training as Training

TRAIN_MANIFEST = ROOT / "diagnostics" / "c1_h6_manifest_revision5.json"
TRAIN_REGISTRY = ROOT / "diagnostics" / "c1_h6_seed_registry_revision5.json"
TRAIN_RESULT = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "resumed_result_revision5.json"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H6_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_family_bc_latest.pt"
RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
RESULT_PATH = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
REPORT_PATH = ROOT / "docs" / "C1_H6_EVAL_RECOVERY_RESULT.md"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h6_eval_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h6_eval_seed_registry.json"

FROZEN_INPUTS = (
    "c1_h6_protocol.py", "c1_h6_eval_protocol.py", "c1_evaluation.py", "c1_g0.py",
    "c1_g1_protocol.py", "c1_training.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "plant_c1.py", "c1_policy.py",
    "tools/freeze_c1_h6_eval.py", "tools/evaluate_c1_h6_candidate.py",
    "ensemble/acceptance/test_c1_h6_eval_recovery.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_28_H6_EVALUATION_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_21_H6_SCREEN_PATH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_22_H6_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_23_H6_RESUME_SCREEN_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_24_H6_PARTIAL_FREEZE.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_25_H6_DAGGER_ROUND_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_26_H6_ROUND1_REGISTRY_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_27_H6_DAGGER_ROUND1_REGISTRY.md",
    "docs/C1_H6_RESUME_PREFLIGHT_DIAGNOSIS.md",
    "diagnostics/c1_h6_manifest_revision5.json", "diagnostics/c1_h6_seed_registry_revision5.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/resumed_result_revision5.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/result.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/family_bc_dataset.npz",
    "diagnostics/c1_h6_family_bc_dagger_run6/dagger_round_1_dataset.npz",
    "diagnostics/c1_h6_family_bc_dagger_run6/dagger_round_2_dataset.npz",
    "diagnostics/c1_h6_family_bc_dagger_run6/dagger_round_3_dataset.npz",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_family_bc_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_1_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_2_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
                        for index in range(8))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h6_family_bc_dagger_run6/h6_family_bc_updates/update_{update:06d}.json"
    for update in range(1, 8_001))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_{round_index}_updates/update_{update:06d}.json"
    for round_index in range(1, 4) for update in range(1, 1_001))


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    return dataset


def _inputs():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("H6 evaluation frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H6 evaluation frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_completed_training():
    Eval.validate_seed_blocks()
    train_manifest = _read(TRAIN_MANIFEST)
    registry = _read(TRAIN_REGISTRY)
    result = _read(TRAIN_RESULT)
    if (result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or result.get("stage") != "train_only_paired_evaluation"
            or result.get("validation_opened") is not False
            or result.get("independent_test_opened") is not False
            or registry.get("run_count") != 1
            or registry.get("completed_dagger_rounds") != 3
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H6 completed training/technical evaluation-stop state is inconsistent")
    if registry.get("manifest_sha256") != _sha256(TRAIN_MANIFEST):
        raise ValueError("H6 training registry is not bound to its pre-run manifest")
    completed_updates = (train_manifest.get("family_bc_updates_completed", -1)
                         + registry.get("completed_dagger_rounds", -1)
                         * H6.DAGGER_UPDATES_PER_ROUND)
    if (train_manifest.get("run_id") != H6.RUN_ID
            or train_manifest.get("family_bc_updates_completed") != H6.BC_UPDATES
            or registry.get("completed_dagger_rounds") != H6.DAGGER_ROUNDS
            or completed_updates != H6_TOTAL_UPDATES):
        raise ValueError("H6 training manifest update budget differs from frozen protocol")
    candidate = torch.load(H6_CHECKPOINT, map_location="cpu", weights_only=False)
    family = _load_dataset(ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "family_bc_dataset.npz")
    dagger_data = [_load_dataset(ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6"
                                 / f"dagger_round_{round_index}_dataset.npz")
                   for round_index in range(1, H6.DAGGER_ROUNDS + 1)]
    combined = Training.concatenate_datasets(family, *dagger_data)
    if (candidate.get("update") != H6.DAGGER_UPDATES_PER_ROUND
            or candidate.get("seed") != H6.DAGGER_UPDATE_SEEDS[-1]
            or candidate.get("dataset_sha256") != Training.sequence_dataset_sha256(combined)
            or candidate.get("source_hashes") != train_manifest.get("files")):
        raise ValueError("H6 final candidate checkpoint/data/source provenance mismatch")
    for checkpoint in (H6_CHECKPOINT, H6_BC_CHECKPOINT, RUN2_CHECKPOINT, H5_CHECKPOINT):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    return train_manifest, registry, result


H6_TOTAL_UPDATES = 8_000 + 3_000


def freeze_eval():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H6 evaluation create-only artifacts already exist")
    _validate_completed_training()
    hashes = _inputs()
    manifest = {
        "schema": "c1-h6-train-only-evaluation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_manifest_sha256": _sha256(TRAIN_MANIFEST),
        "training_result_sha256": _sha256(TRAIN_RESULT),
        "candidate_checkpoint_sha256": _sha256(H6_CHECKPOINT),
        "files": hashes,
        "seed_blocks": Eval.SEED_BLOCKS,
        "profile_ids": _read(G1_SCREEN)["selected_hard_profiles"],
        "validation_opened": False,
        "independent_test_opened": False,
        "profile_cluster_count": Eval.PROFILE_COUNT,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h6-train-only-evaluation-registry-v1",
        "evaluation_id": "C1-H6-run6-train-only-eval",
        "manifest_sha256": manifest_hash,
        "seed_blocks": Eval.SEED_BLOCKS,
        "evaluation_seed_status": "reserved",
        "evaluation_status": "NOT_STARTED",
        "profiles_completed": 0,
        "max_evaluations": 1,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H6_EVALUATION_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "evaluation_status": registry["evaluation_status"]}


def verify_eval():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H6 evaluation manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H6 evaluation frozen files changed: {changed}")
    _validate_completed_training()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("evaluation_status") != "NOT_STARTED"
            or registry.get("evaluation_seed_status") != "reserved"
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H6 evaluation registry is not reserved and holdout-closed")
    return {"status": "H6_EVALUATION_PRE_RUN_VERIFY_PASS",
            "manifest_sha256": _sha256(MANIFEST_PATH), "evaluation_status": registry["evaluation_status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_eval() if args.freeze else verify_eval()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())