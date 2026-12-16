"""Freeze a same-run H7 continuation after the family-BC stage."""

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
import c1_h6_protocol as H6
import c1_h7_protocol as H7
import c1_training as Training

BASE_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest.json"
BASE_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry.json"
PREVIOUS_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "result.json"
PREVIOUS_MANIFEST = BASE_MANIFEST
PREVIOUS_REGISTRY = BASE_REGISTRY
RESUME2_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest_revision2.json"
RESUME2_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision2.json"
RESUME3_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest_revision3.json"
RESUME3_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision3.json"
RESUME4_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest_revision4.json"
RESUME4_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision4.json"
RESUME5_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest_revision5.json"
RESUME5_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision5.json"
RESUME6_MANIFEST = ROOT / "diagnostics" / "c1_h7_manifest_revision6.json"
RESUME6_REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision6.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h7_manifest_revision7.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h7_seed_registry_revision7.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
FAMILY_DATASET = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "family_bc_dataset.npz"
FAMILY_CHECKPOINT = RUN_DIR / "h7_family_bc_latest.pt"
FAMILY_UPDATES = RUN_DIR / "h7_family_bc_updates"
DAGGER1_CHECKPOINT = RUN_DIR / "h7_dagger_1_latest.pt"
DAGGER1_UPDATES = RUN_DIR / "h7_dagger_1_updates"
PREVIOUS_RESULT_PATH = PREVIOUS_RESULT
PREVIOUS_RESUME3_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision3.json"
PREVIOUS_RESUME5_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision5.json"
PREVIOUS_RESUME6_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision6.json"
RESUMED_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision7.json"

FROZEN_INPUTS = (
    "c1_h7_protocol.py", "c1_h7_training.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "tools/freeze_c1_h7_resume.py", "tools/run_c1_h7.py",
    "tools/freeze_c1_h7.py", "ensemble/acceptance/test_c1_h7.py",
    "ensemble/acceptance/test_c1_h7_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_30_H7_BALANCED_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_31_H7_DAGGER_COLLECTOR_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_32_H7_RESUME_VERIFY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_33_H7_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_34_H7_FINAL_RESUME_FREEZE.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_35_H7_FAMILY_DATA_HASH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_36_H7_DATA_HASH_FIELD.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_37_H7_DAGGER_STATE_CORRECTION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_38_H7_ROUND1_NOT_RUN.md",
    "diagnostics/c1_h7_manifest.json", "diagnostics/c1_h7_seed_registry.json",
    "diagnostics/c1_h7_manifest_revision2.json", "diagnostics/c1_h7_seed_registry_revision2.json",
    "diagnostics/c1_h7_manifest_revision3.json", "diagnostics/c1_h7_seed_registry_revision3.json",
    "diagnostics/c1_h7_manifest_revision4.json", "diagnostics/c1_h7_seed_registry_revision4.json",
    "diagnostics/c1_h7_manifest_revision5.json", "diagnostics/c1_h7_seed_registry_revision5.json",
    "diagnostics/c1_h7_manifest_revision6.json", "diagnostics/c1_h7_seed_registry_revision6.json",
    "diagnostics/c1_h7_balanced_dagger_run7/result.json",
    "diagnostics/c1_h7_balanced_dagger_run7/resumed_result_revision3.json",
    "diagnostics/c1_h7_balanced_dagger_run7/resumed_result_revision5.json",
    "diagnostics/c1_h7_balanced_dagger_run7/resumed_result_revision6.json",
    "diagnostics/c1_h7_balanced_dagger_run7/family_bc_dataset.npz",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "diagnostics/c1_h6_eval_recovery_result.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
                        for index in range(G1.PROFILE_COUNT))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_updates/update_{update:06d}.json"
    for update in range(1, H7.BC_UPDATES + 1))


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


def _validate_unstarted_dagger_round(checkpoint_exists, update_summary_count):
    if checkpoint_exists or int(update_summary_count) != 0:
        raise RuntimeError("H7 DAgger round-1 optimizer output already exists; do not treat as pre-update resume")
    return True


validate_unstarted_dagger_round = _validate_unstarted_dagger_round


def _inputs():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("H7 resume frozen inputs contain duplicates")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H7 resume inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_h7_run1_state():
    H7.validate_seed_blocks()
    previous_manifest, previous_registry = _read(BASE_MANIFEST), _read(BASE_REGISTRY)
    resume2_registry = _read(RESUME2_REGISTRY)
    resume3_manifest, resume3_registry = _read(RESUME3_MANIFEST), _read(RESUME3_REGISTRY)
    resume4_manifest, resume4_registry = _read(RESUME4_MANIFEST), _read(RESUME4_REGISTRY)
    resume5_manifest, resume5_registry = _read(RESUME5_MANIFEST), _read(RESUME5_REGISTRY)
    resume6_manifest, resume6_registry = _read(RESUME6_MANIFEST), _read(RESUME6_REGISTRY)
    failure = _read(PREVIOUS_RESULT)
    resume3_failure = _read(PREVIOUS_RESUME3_RESULT)
    resume5_failure = _read(PREVIOUS_RESUME5_RESULT)
    resume6_failure = _read(PREVIOUS_RESUME6_RESULT)
    if (previous_registry.get("manifest_sha256") != _sha256(BASE_MANIFEST)
            or previous_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous_registry.get("run_count") != 1
            or previous_registry.get("validation_opened") is not False
            or previous_registry.get("independent_test_opened") is not False
            or failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "only 0-dimensional arrays" not in str(failure.get("error"))):
        raise RuntimeError("H7 run-1 technical failure/registry state is inconsistent")
    if (resume2_registry.get("manifest_sha256") != _sha256(RESUME2_MANIFEST)
            or resume2_registry.get("run_status") != "RUNNING"
            or resume2_registry.get("run_count") != 1
            or resume2_registry.get("family_bc_status") != "COMPLETED"
            or resume2_registry.get("round1_status") != "NOT COLLECTED / NO DATA SAVED"
            or resume2_registry.get("validation_opened") is not False
            or resume2_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H7 revision-2 registry is not the expected same-run reserved state")
    if (resume3_registry.get("manifest_sha256") != _sha256(RESUME3_MANIFEST)
            or resume3_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume3_registry.get("run_count") != 1
            or resume3_registry.get("validation_opened") is not False
            or resume3_registry.get("independent_test_opened") is not False
            or resume3_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "G1_SCREEN" not in str(resume3_failure.get("error"))):
        raise RuntimeError("H7 revision-3 G1-screen technical stop is inconsistent")
    if (resume4_registry.get("manifest_sha256") != _sha256(RESUME4_MANIFEST)
            or resume4_registry.get("run_status") != "RUNNING"
            or resume4_registry.get("run_count") != 1
            or resume4_registry.get("family_bc_status") != "COMPLETED"
            or resume4_registry.get("round1_status") != "NOT COLLECTED / NO DATA SAVED"
            or resume4_registry.get("validation_opened") is not False
            or resume4_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H7 revision-4 registry is not the expected same-run reserved state")
    if (resume5_registry.get("manifest_sha256") != _sha256(RESUME5_MANIFEST)
            or resume5_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume5_registry.get("run_count") != 1
            or resume5_registry.get("family_bc_status") != "COMPLETED"
            or resume5_registry.get("round1_status") != "NOT COLLECTED / NO DATA SAVED"
            or resume5_registry.get("validation_opened") is not False
            or resume5_registry.get("independent_test_opened") is not False
            or resume5_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "family-BC dataset file hash" not in str(resume5_failure.get("error"))):
        raise RuntimeError("H7 revision-5 family-data hash technical stop is inconsistent")
    if (resume6_registry.get("manifest_sha256") != _sha256(RESUME6_MANIFEST)
            or resume6_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume6_registry.get("run_count") != 1
            or resume6_registry.get("family_bc_status") != "COMPLETED"
            or resume6_registry.get("round1_status") != "NOT COLLECTED / NO DATA SAVED"
            or resume6_registry.get("validation_opened") is not False
            or resume6_registry.get("independent_test_opened") is not False
            or resume6_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "family-BC dataset file hash differs from registry"
            not in str(resume6_failure.get("error"))):
        raise RuntimeError("H7 revision-6 family-BC registry-key technical stop is inconsistent")
    family = _load_dataset(FAMILY_DATASET)
    checkpoint = torch.load(FAMILY_CHECKPOINT, map_location="cpu", weights_only=False)
    if (checkpoint.get("update") != H7.BC_UPDATES
            or checkpoint.get("seed") != H7.RUN_SEED
            or checkpoint.get("dataset_sha256") != Training.sequence_dataset_sha256(family)
            or checkpoint.get("dataset_sha256") != previous_registry.get("family_bc_dataset_hash")
            or checkpoint.get("source_hashes") != previous_manifest.get("files")
            or previous_registry.get("family_bc_collection_status") != "SAVED"
            or previous_registry.get("family_bc_dataset_file_sha256") != _sha256(FAMILY_DATASET)):
        raise ValueError("H7 family-BC checkpoint/dataset provenance is inconsistent")
    if (previous_registry.get("active_dagger_round") != 1
            or previous_registry.get("rollout_seed_status") != "consumed"
            or previous_registry.get("dagger_dataset_sha256") is not None):
        raise RuntimeError("H7 round-1 rollout state differs from the saved technical-failure record")
    update_count = (len(list(DAGGER1_UPDATES.glob("update_*.json")))
                    if DAGGER1_UPDATES.exists() else 0)
    _validate_unstarted_dagger_round(DAGGER1_CHECKPOINT.exists(), update_count)
    if RESUMED_RESULT.exists():
        raise FileExistsError("H7 revision-4 resume result already exists")
    return previous_manifest, previous_registry, failure, checkpoint, family


def freeze_resume():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESUMED_RESULT.exists():
        raise FileExistsError("H7 revision-6 manifest/registry/result already exists")
    previous_manifest, previous_registry, failure, checkpoint, family = _validate_h7_run1_state()
    hashes = _inputs()
    manifest = {
        "schema": "c1-h7-balanced-bc-dagger-resume-v6",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "previous_manifest_sha256": _sha256(BASE_MANIFEST),
        "resume_revision2_manifest_sha256": _sha256(RESUME2_MANIFEST),
        "resume_revision2_registry_sha256": _sha256(RESUME2_REGISTRY),
        "resume_revision4_manifest_sha256": _sha256(RESUME4_MANIFEST),
        "resume_revision4_registry_sha256": _sha256(RESUME4_REGISTRY),
        "previous_registry_sha256": _sha256(BASE_REGISTRY),
        "run1_technical_failure_sha256": _sha256(PREVIOUS_RESULT),
        "files": hashes,
        "seed_blocks": H7.SEED_BLOCKS,
        "run_id": H7.RUN_ID,
        "family_bc_updates_completed": H7.BC_UPDATES,
        "family_bc_checkpoint_sha256": _sha256(FAMILY_CHECKPOINT),
        "family_bc_dataset_sha256": Training.sequence_dataset_sha256(family),
        "round1_original_seed_block_retired": H7.ORIGINAL_DAGGER_ROUND1_RETIRED,
        "round1_recovery_seed_block": H7.DAGGER_ROLLOUT_BLOCKS[0],
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h7-balanced-bc-dagger-registry-v6-resume",
        "run_id": "C1-H7-balanced-family-BC-DAgger-run7",
        "manifest_sha256": manifest_hash,
        "resume_parent_manifest_sha256": _sha256(RESUME2_MANIFEST),
        "seed_blocks": H7.SEED_BLOCKS,
        "seed_block_status": "in_progress",
        "run_status": "RUNNING",
        "run_count": 1,
        "max_runs": 1,
        "family_bc_status": "COMPLETED",
        "family_bc_updates_completed": H7.BC_UPDATES,
        "family_bc_checkpoint_sha256": _sha256(FAMILY_CHECKPOINT),
        "family_bc_dataset_sha256": Training.sequence_dataset_sha256(family),
        "family_bc_dataset_file_sha256": _sha256(FAMILY_DATASET),
        "round1_status": "NOT COLLECTED / NO DATA SAVED",
        "round1_original_seed_block_status": "RETIRED",
        "round1_recovery_seed_block_status": "reserved",
        "validation_opened": False,
        "independent_test_opened": False,
        "previous_run_failure": failure["error"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H7_RESUME_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "family_bc_updates_completed": H7.BC_UPDATES,
            "round1_recovery_seed_block": H7.DAGGER_ROLLOUT_BLOCKS[0]}


def verify_resume():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H7 revision-2 resume manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H7 resume frozen sources changed: {changed}")
    _validate_h7_run1_state()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "RUNNING"
            or registry.get("run_count") != 1
            or registry.get("family_bc_status") != "COMPLETED"
            or registry.get("round1_status") != "NOT COLLECTED / NO DATA SAVED"
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H7 resume registry is not in the expected same-run state")
    return {"status": "H7_RESUME_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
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