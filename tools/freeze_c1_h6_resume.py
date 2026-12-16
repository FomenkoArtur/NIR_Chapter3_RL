"""Freeze a same-run H6 continuation from the saved family-BC/Dagger state."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_g1_protocol as G1
import c1_h5_protocol as H5
import c1_h6_protocol as H6
import c1_training as Training

BASE_MANIFEST = ROOT / "diagnostics" / "c1_h6_manifest.json"
BASE_REGISTRY = ROOT / "diagnostics" / "c1_h6_seed_registry.json"
PREVIOUS_RESULT = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "result.json"
PREVIOUS_RESUME_RESULT = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "resumed_result.json"
PREVIOUS_ROUND2_RESULT = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "resumed_result_revision4.json"
PREVIOUS_MANIFEST = ROOT / "diagnostics" / "c1_h6_manifest_revision4.json"
PREVIOUS_REGISTRY = ROOT / "diagnostics" / "c1_h6_seed_registry_revision4.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h6_manifest_revision5.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h6_seed_registry_revision5.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
FAMILY_DATASET = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "family_bc_dataset.npz"
FAMILY_CHECKPOINT = RUN_DIR / "h6_family_bc_latest.pt"
DAGGER1_DATASET = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "dagger_round_1_dataset.npz"
DAGGER1_CHECKPOINT = RUN_DIR / "h6_dagger_1_latest.pt"
DAGGER1_UPDATE_DIR = RUN_DIR / "h6_dagger_1_updates"
RESUMED_RESULT = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "resumed_result_revision5.json"

FROZEN_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_g1_protocol.py", "c1_h6_protocol.py",
    "c1_rollouts.py", "c1_controllers.py", "c1_experts.py", "c1_tuning.py",
    "c1_evaluation.py", "c1_training.py", "c1_policy.py",
    "tools/freeze_c1_h6.py", "tools/freeze_c1_h6_resume.py", "tools/run_c1_h6.py",
    "tools/audit_c1_h6_resume_state.py",
    "ensemble/acceptance/test_c1_control.py", "ensemble/acceptance/test_c1_g0_protocol.py",
    "ensemble/acceptance/test_c1_g1_sanity.py", "ensemble/acceptance/test_c1_h5_dagger.py",
    "ensemble/acceptance/test_c1_h5_recovery.py", "ensemble/acceptance/test_c1_h6.py",
    "docs/PREREGISTRATION_C1.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_21_H6_SCREEN_PATH.md",
    "docs/C1_H6_RESUME_PREFLIGHT_DIAGNOSIS.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_22_H6_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_23_H6_RESUME_SCREEN_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_24_H6_PARTIAL_FREEZE.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_25_H6_DAGGER_ROUND_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_26_H6_ROUND1_REGISTRY_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_27_H6_DAGGER_ROUND1_REGISTRY.md",
    "diagnostics/c1_h6_manifest.json", "diagnostics/c1_h6_seed_registry.json",
    "diagnostics/c1_h6_manifest_revision2.json", "diagnostics/c1_h6_seed_registry_revision2.json",
    "diagnostics/c1_h6_manifest_revision3.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/result.json",
    "diagnostics/c1_h6_manifest_revision4.json",
    "diagnostics/c1_h6_seed_registry_revision4.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/resumed_result.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/resumed_result_revision4.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/family_bc_dataset.npz",
    "diagnostics/c1_h6_family_bc_dagger_run6/dagger_round_1_dataset.npz",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_1_latest.pt",
    "diagnostics/c1_h6_resume_preflight_audit.json",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_sanity_result.json",
    "diagnostics/c1_g1_train_profile_screen.json", "diagnostics/c1_g1_overfit_result.json",
    "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_family_bc_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
                        for index in range(G1.PROFILE_COUNT))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h6_family_bc_dagger_run6/h6_family_bc_updates/update_{update:06d}.json"
    for update in range(1, H6.BC_UPDATES + 1))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_1_updates/update_{update:06d}.json"
    for update in range(1, H6.DAGGER_UPDATES_PER_ROUND + 1))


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
        raise ValueError("H6 resume input list contains duplicate files")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H6 resume inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_h6_run_state():
    H6.validate_seed_blocks()
    base_manifest, base_registry = _read(BASE_MANIFEST), _read(BASE_REGISTRY)
    previous_manifest, previous_registry = _read(PREVIOUS_MANIFEST), _read(PREVIOUS_REGISTRY)
    result = _read(PREVIOUS_RESULT)
    resume_result = _read(PREVIOUS_RESUME_RESULT)
    round2_result = _read(PREVIOUS_ROUND2_RESULT)
    if (base_registry.get("manifest_sha256") != _sha256(BASE_MANIFEST)
            or previous_registry.get("manifest_sha256") != _sha256(PREVIOUS_MANIFEST)
            or previous_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous_registry.get("run_count") != 1
            or previous_registry.get("independent_test_opened") is not False
            or result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or result.get("validation_opened") is not False
            or result.get("independent_test_opened") is not False
            or resume_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume_result.get("validation_opened") is not False
            or resume_result.get("independent_test_opened") is not False
            or round2_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or round2_result.get("independent_test_opened") is not False):
        raise RuntimeError("H6 run-1 failure/registry provenance is inconsistent")
    family_checkpoint = torch.load(FAMILY_CHECKPOINT, map_location="cpu", weights_only=False)
    family_dataset = _load_dataset(FAMILY_DATASET)
    dagger1_dataset = _load_dataset(DAGGER1_DATASET)
    dagger1_checkpoint = torch.load(DAGGER1_CHECKPOINT, map_location="cpu", weights_only=False)
    dagger1_aggregate = Training.concatenate_datasets(family_dataset, dagger1_dataset)
    family_dataset_hash = Training.sequence_dataset_sha256(family_dataset)
    if (family_checkpoint.get("update") != H6.BC_UPDATES
            or family_checkpoint.get("seed") != H6.RUN_SEED
            or family_checkpoint.get("dataset_sha256") != family_dataset_hash
            or family_checkpoint.get("dataset_sha256") != base_registry.get("family_bc_dataset_hash")
            or family_checkpoint.get("dataset_sha256") != previous_registry.get("family_bc_dataset_sha256")
            or family_checkpoint.get("source_hashes") != base_manifest.get("files")):
        raise ValueError("H6 family-BC checkpoint is not a completed, hash-matched 8,000-update stage")
    if (base_registry.get("family_bc_collection_status") != "SAVED"
            or base_registry.get("family_bc_dataset_file_sha256") != _sha256(FAMILY_DATASET)
            or base_registry.get("family_bc_dataset_hash") != family_dataset_hash
            or previous_registry.get("dagger_round_1_dataset_file_sha256") != _sha256(DAGGER1_DATASET)
            or previous_registry.get("dagger_round_1_dataset_hash")
            != Training.sequence_dataset_sha256(dagger1_dataset)):
        raise ValueError("H6 family-BC/Dagger-1 saved data do not match registry hashes")
    if (previous_registry.get("dagger_round_1_dataset_file_sha256") != _sha256(DAGGER1_DATASET)
            or previous_registry.get("dagger_round_1_status") != "DATA_SAVED / UPDATE_NOT_STARTED"
            or previous_registry.get("dagger_optimizer_update_status") != "COMPLETED"
            or previous_registry.get("completed_dagger_rounds") != 1
            or previous_registry.get("active_dagger_round") != 1
            or "G1_SCREEN" not in str(resume_result.get("error"))
            or "DAGGER_UPDATE_SEEDS" not in str(result.get("error"))
            or "do not replay noise" not in str(round2_result.get("error"))):
        raise RuntimeError("H6 run-6 round-1 registry state differs from the frozen technical history")
    dagger1_data_hash = Training.sequence_dataset_sha256(dagger1_aggregate)
    if (not DAGGER1_CHECKPOINT.is_file()):
        raise FileNotFoundError("completed H6 DAgger round-1 checkpoint is missing")
    dagger1_checkpoint = torch.load(DAGGER1_CHECKPOINT, map_location="cpu", weights_only=False)
    if (dagger1_checkpoint.get("update") != H6.DAGGER_UPDATES_PER_ROUND
            or dagger1_checkpoint.get("seed") != H6.DAGGER_UPDATE_SEEDS[0]
            or dagger1_checkpoint.get("dataset_sha256") != dagger1_data_hash
            or dagger1_checkpoint.get("source_hashes") != _read(PREVIOUS_MANIFEST).get("files")):
        raise ValueError("H6 DAgger round-1 checkpoint is not a completed, hash-matched stage")
    update_records = []
    for update in range(1, H6.DAGGER_UPDATES_PER_ROUND + 1):
        path = DAGGER1_UPDATE_DIR / f"update_{update:06d}.json"
        record = _read(path)
        if (record.get("stage") != "h6_dagger_1" or record.get("update") != update
                or record.get("seed") != H6.DAGGER_UPDATE_SEEDS[0]
                or record.get("dataset_sha256") != dagger1_data_hash):
            raise ValueError(f"H6 DAgger round-1 update record {update} has inconsistent provenance")
        update_records.append(record)
    if update_records[-1].get("update") != H6.DAGGER_UPDATES_PER_ROUND:
        raise ValueError("H6 DAgger round-1 update ledger is incomplete")
    if RESUMED_RESULT.exists():
        raise FileExistsError("H6 continuation result already exists")
    return previous_registry, result


def freeze_resume():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists():
        raise FileExistsError("H6 revision-2 manifest/registry already exists")
    previous_registry, result = _validate_h6_run_state()
    files = _inputs()
    manifest = {
        "schema": "c1-h6-family-bc-dagger-resume-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "previous_manifest_sha256": _sha256(PREVIOUS_MANIFEST),
        "base_run_manifest_sha256": _sha256(BASE_MANIFEST),
        "previous_registry_sha256": _sha256(PREVIOUS_REGISTRY),
        "run1_failure_sha256": _sha256(PREVIOUS_RESULT),
        "files": files,
        "seed_blocks": H6.SEED_BLOCKS,
        "run_id": H6.RUN_ID,
        "family_bc_updates_completed": H6.BC_UPDATES,
        "family_bc_checkpoint_sha256": _sha256(FAMILY_CHECKPOINT),
        "dagger_round_1_dataset_sha256": _sha256(DAGGER1_DATASET),
        "next_optimizer_seed": H6.DAGGER_UPDATE_SEEDS[0],
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h6-family-bc-dagger-registry-v2-resume",
        "run_id": "C1-H6-family-BC-DAgger-run6",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H6.SEED_BLOCKS,
        "seed_block_status": "in_progress",
        "run_status": "RUNNING",
        "run_count": 1,
        "max_runs": 1,
        "family_bc_status": "COMPLETED",
        "family_bc_updates_completed": H6.BC_UPDATES,
        "family_bc_checkpoint_sha256": _sha256(FAMILY_CHECKPOINT),
        "family_bc_dataset_sha256": previous_registry["family_bc_dataset_sha256"],
        "family_bc_dataset_file_sha256": _sha256(FAMILY_DATASET),
        "dagger_round_1_dataset_file_sha256": _sha256(DAGGER1_DATASET),
        "dagger_round_1_dataset_hash": previous_registry["dagger_round_1_dataset_hash"],
        "dagger_round_1_status": "COMPLETE",
        "dagger_optimizer_update_status": "COMPLETED",
        "dagger_round_1_checkpoint_sha256": _sha256(DAGGER1_CHECKPOINT),
        "completed_dagger_rounds": 1,
        "active_dagger_round": None,
        "active_dagger_round_status": "COMPLETE",
        "active_dagger_update_seed": None,
        "learner_update_started": True,
        "remaining_dagger_update_seeds": list(H6.DAGGER_UPDATE_SEEDS[1:]),
        "previous_run_failure": result["error"],
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "C1_H6_RESUME_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": registry["run_status"], "round1_update_status": "NOT_STARTED"}


def verify_resume():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H6 revision-2 resume manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H6 resume frozen inputs changed: {changed}")
    _validate_h6_run_state()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "RUNNING"
            or registry.get("run_count") != 1
            or registry.get("family_bc_status") != "COMPLETED"
            or registry.get("dagger_round_1_status") != "COMPLETE"
            or registry.get("completed_dagger_rounds") != 1
            or registry.get("dagger_optimizer_update_status") != "COMPLETED"
            or registry.get("dagger_round_1_checkpoint_sha256") != _sha256(DAGGER1_CHECKPOINT)
            or registry.get("learner_update_started") is not True
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H6 resume registry is not in the expected same-run continuation state")
    return {"status": "C1_H6_RESUME_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"], "run_count": registry["run_count"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze-resume", action="store_true")
    actions.add_argument("--verify-resume", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_resume() if args.freeze_resume else verify_resume()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
