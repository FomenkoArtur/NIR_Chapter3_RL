"""Freeze a single H5 continuation after the recorded pre-evaluation technical failure."""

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

import c1_g0 as G0
import c1_h5_protocol as H5

PREVIOUS_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_manifest.json"
PREVIOUS_REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_seed_registry.json"
REVISION2_RECOVERY_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_recovery_manifest_revision2.json"
REVISION2_RECOVERY_REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_recovery_registry_revision2.json"
REVISION1_RECOVERY_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_recovery_manifest.json"
REVISION1_RECOVERY_REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_recovery_registry.json"
RUN3_FAILURE = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "result.json"
RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_FAILURE_AUDIT = ROOT / "diagnostics" / "c1_h5_dagger_failure_readonly_audit_revision2.json"
ROUND_DATA_DIR = ROOT / "diagnostics" / "c1_h5_dagger_run3"
ROUND1_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_1_latest.pt"
ROUND2_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_2_latest.pt"
ROUND3_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_3_latest.pt"
ROUND3_UPDATE_DIR = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_3_updates"
RECOVERY_DIR = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5"
PREVIOUS_RECOVERY_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_recovery_manifest_revision3.json"
PREVIOUS_RECOVERY_REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_recovery_registry_revision3.json"
RECOVERY_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_recovery_manifest_revision4.json"
RECOVERY_REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_recovery_registry_revision4.json"
PREVIOUS_RECOVERY_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_result.json"
RECOVERY_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"

FROZEN_INPUTS = (
    "c1_h5_protocol.py", "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py",
    "c1_controllers.py", "c1_experts.py", "c1_tuning.py", "c1_evaluation.py",
    "c1_training.py", "c1_policy.py", "tools/freeze_c1_h5_recovery.py",
    "tools/recover_c1_h5_dagger.py", "tools/audit_h5_dagger_failure.py",
    "ensemble/acceptance/test_c1_h5_dagger.py", "ensemble/acceptance/test_c1_h5_recovery.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_12_H5_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_13_H5_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_14_H5_RECOVERY_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_15_H5_RECOVERY_DATA_HASH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_16_H5_HASH_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_17_H5_DATA_HASH_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_18_H5_RECOVERY_TEST_HASH.md",
    "docs/C1_H5_DAGGER_RUN3_RESULT.md",
    "docs/C1_H5_RECOVERY_RUN4_FAILURE.md",
    "diagnostics/c1_h5_dagger_manifest.json",
    "diagnostics/c1_h5_dagger_seed_registry.json",
    "diagnostics/c1_h5_dagger_recovery_manifest.json",
    "diagnostics/c1_h5_dagger_recovery_registry.json",
    "diagnostics/c1_h5_dagger_recovery_manifest_revision2.json",
    "diagnostics/c1_h5_dagger_recovery_registry_revision2.json",
    "diagnostics/c1_h5_dagger_recovery_manifest_revision3.json",
    "diagnostics/c1_h5_dagger_recovery_registry_revision3.json",
    "diagnostics/c1_h5_dagger_recovery_result.json",
    "diagnostics/c1_h5_dagger_run3/result.json",
    "diagnostics/c1_h5_dagger_run3/dagger_round_1_dataset.npz",
    "diagnostics/c1_h5_dagger_run3/dagger_round_2_dataset.npz",
    "diagnostics/c1_h5_dagger_run3/dagger_round_3_dataset.npz",
    "diagnostics/c1_h5_dagger_failure_readonly_audit_revision2.json",
    "diagnostics/c1_g1_sanity_manifest_revision9.json",
    "diagnostics/c1_g1_sanity_result.json",
    "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_g1_overfit_result.json",
    "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g0_qualification_result.json",
    "diagnostics/c1_g0_manifest_revision2.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_run3/h5_dagger_1_latest.pt",
    "checkpoints/c1_h5_dagger_run3/h5_dagger_2_latest.pt",
) + tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
          for index in range(8)) + tuple(
    f"checkpoints/c1_h5_dagger_run3/h5_dagger_{round_index}_updates/update_{update:06d}.json"
    for round_index in (1, 2) for update in range(1, H5.UPDATES_PER_ROUND + 1)
)


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_hashes():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("H5 recovery frozen inputs contain duplicate paths")
    missing = [path for path in FROZEN_INPUTS if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"H5 recovery inputs are missing: {missing}")
    return {path: _sha256(ROOT / path) for path in FROZEN_INPUTS}


def _validate_recovery_state():
    H5.validate_seed_blocks()
    previous = _read(PREVIOUS_REGISTRY)
    revision2_registry = _read(REVISION2_RECOVERY_REGISTRY)
    failure = _read(RUN3_FAILURE)
    recovery_failure = _read(PREVIOUS_RECOVERY_RESULT)
    audit = _read(G1_RUN2_AUDIT)
    h5_audit = _read(H5_FAILURE_AUDIT)
    prior_evaluation_status = previous.get("evaluation_seed_status") or "reserved"
    evaluation_rows = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "evaluation_profiles"
    if (previous.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous.get("run_count") != 1
            or prior_evaluation_status != "reserved"
            or previous.get("evaluation_active_profile") is not None
            or previous.get("independent_test_opened") is not False):
        raise RuntimeError("original H5 run is not the expected technical-failure state")
    if (revision2_registry.get("manifest_sha256") != _sha256(REVISION2_RECOVERY_MANIFEST)
            or revision2_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or revision2_registry.get("run_count") != 1
            or revision2_registry.get("recovery_seed_status") != "consumed"
            or revision2_registry.get("evaluation_seed_status") != "reserved"
            or revision2_registry.get("validation_opened") is not False
            or revision2_registry.get("independent_test_opened") is not False
            or recovery_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or recovery_failure.get("recovery_run_id") != 4
            or recovery_failure.get("validation_opened") is not False
            or recovery_failure.get("independent_test_opened") is not False):
        raise RuntimeError("H6 run-4 technical failure/seed state does not match the recovery amendment")
    if evaluation_rows.exists() and any(evaluation_rows.glob("profile_*.json")):
        raise RuntimeError("H5 paired evaluation rows already exist; do not reuse their seed block")
    if (failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or failure.get("validation_opened") is not False
            or failure.get("independent_test_opened") is not False):
        raise ValueError("H5 run-3 failure record is not a pre-evaluation technical stop")
    if audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY" or audit.get("validation_or_test_read") is not False:
        raise ValueError("G1 run-2 diagnostic is not train-data-only")
    if (h5_audit.get("status") != "READ_ONLY_DIAGNOSTIC"
            or h5_audit.get("round3_update_summary_count") != 0
            or h5_audit.get("read_only_batch_forward_status") != "PASS"
            or h5_audit.get("read_only_backward_no_optimizer_step_status") != "PASS"
            or h5_audit.get("memory_probe_status") != "PASS"
            or h5_audit.get("optimizer_steps_run") is not False
            or h5_audit.get("validation_or_test_opened") is not False
            or h5_audit.get("h5_manifest_sha256") != _sha256(PREVIOUS_MANIFEST)
            or h5_audit.get("round2_checkpoint_sha256") != _sha256(ROUND2_CHECKPOINT)
            or h5_audit.get("dataset_sha256")
            != _sha256(ROUND_DATA_DIR / "dagger_round_3_dataset.npz")):
        raise ValueError("H5 read-only failure audit does not match the saved train-only artifacts")
    if (ROUND3_CHECKPOINT.exists() or (ROUND3_UPDATE_DIR.exists()
                                       and any(ROUND3_UPDATE_DIR.glob("update_*.json")))):
        raise RuntimeError("H5 round-3 update/checkpoint exists; continuation seed/state must be re-reviewed")
    if RECOVERY_RESULT.exists():
        raise FileExistsError("H5 recovery result already exists; do not repeat its paired evaluation")
    if RECOVERY_DIR.exists() and any(RECOVERY_DIR.rglob("*.pt")):
        raise RuntimeError("H5 recovery checkpoint already exists; inspect before freezing")
    prior = _read(REVISION1_RECOVERY_REGISTRY)
    if (prior.get("manifest_sha256") != _sha256(REVISION1_RECOVERY_MANIFEST)
            or prior.get("run_status") != "NOT_STARTED"
            or prior.get("run_count") != 0
            or prior.get("evaluation_seed_status") != "reserved"
            or prior.get("validation_opened") is not False
            or prior.get("independent_test_opened") is not False):
        raise RuntimeError("H5 recovery revision-1 registry is not an unused reserved pre-run state")
    return previous, failure, audit


def freeze_recovery():
    if RECOVERY_MANIFEST.exists() or RECOVERY_REGISTRY.exists():
        raise FileExistsError("H5 recovery revision-4 manifest/registry already exists")
    previous, failure, audit = _validate_recovery_state()
    files = _input_hashes()
    manifest = {
        "schema": "c1-h5-dagger-technical-recovery-v4-run5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "previous_recovery_manifest_sha256": _sha256(REVISION2_RECOVERY_MANIFEST),
        "previous_recovery_registry_sha256": _sha256(REVISION2_RECOVERY_REGISTRY),
        "previous_recovery_failure_sha256": _sha256(PREVIOUS_RECOVERY_RESULT),
        "revision1_recovery_manifest_sha256": _sha256(REVISION1_RECOVERY_MANIFEST),
        "revision1_recovery_registry_sha256": _sha256(REVISION1_RECOVERY_REGISTRY),
        "base_manifest_sha256": _sha256(PREVIOUS_MANIFEST),
        "base_registry_sha256": _sha256(PREVIOUS_REGISTRY),
        "files": files,
        "seed_blocks": H5.SEED_BLOCKS,
        "run5_seed": H5.DAGGER_RECOVERY_SEED,
        "run3_failure_status": failure["status"],
        "round3_update_summary_count": 0,
        "round3_dataset_sha256": _sha256(ROUND_DATA_DIR / "dagger_round_3_dataset.npz"),
        "round2_checkpoint_sha256": _sha256(ROUND2_CHECKPOINT),
        "g1_run2_train_audit_sha256": _sha256(G1_RUN2_AUDIT),
        "evaluation_seed_status": "reserved",
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(RECOVERY_MANIFEST, manifest, create_only=True)
    registry = {
        "schema": "c1-h5-dagger-technical-recovery-registry-v4-run5",
        "recovery_id": "C1-H5-DAGGER-run5-continuation",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H5.SEED_BLOCKS,
        "seed_block_status": "reserved",
        "run_status": "NOT_STARTED",
        "run_count": 0,
        "max_runs": 1,
        "parent_h5_run_status": previous["run_status"],
        "parent_g1_run2_checkpoint_sha256": _sha256(RUN2_CHECKPOINT),
        "round3_dataset_sha256": _sha256(ROUND_DATA_DIR / "dagger_round_3_dataset.npz"),
        "rollout_datasets_reused": [1, 2, 3],
        "evaluation_seed_status": "reserved",
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(RECOVERY_REGISTRY, registry, create_only=True)
    return {"status": "H5_RECOVERY_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run5_seed": H5.DAGGER_RECOVERY_SEED,
            "round2_checkpoint_sha256": _sha256(ROUND2_CHECKPOINT)}


def verify_recovery():
    if not RECOVERY_MANIFEST.is_file() or not RECOVERY_REGISTRY.is_file():
        raise FileNotFoundError("H5 recovery create-only manifest and reserved registry are required")
    manifest = _read(RECOVERY_MANIFEST)
    registry = _read(RECOVERY_REGISTRY)
    current = _input_hashes()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H5 recovery frozen inputs changed: {changed}")
    _validate_recovery_state()
    if (registry.get("manifest_sha256") != _sha256(RECOVERY_MANIFEST)
            or registry.get("run_status") != "NOT_STARTED"
            or registry.get("run_count") != 0
            or registry.get("evaluation_seed_status") != "reserved"
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H5 recovery registry is not in the reserved, holdout-closed state")
    return {"status": "H5_RECOVERY_PRE_RUN_VERIFY_PASS",
            "manifest_sha256": _sha256(RECOVERY_MANIFEST),
            "run_status": registry["run_status"],
            "evaluation_seed_status": registry["evaluation_seed_status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_recovery() if args.freeze else verify_recovery()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
