"""Create and verify the one-run author-DRAFT C1 H6 pre-run freeze."""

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
import c1_g1_protocol as G1
import c1_h5_protocol as H5
import c1_h6_protocol as H6

PREVIOUS_MANIFEST_PATH = ROOT / "diagnostics" / "c1_h6_manifest.json"
PREVIOUS_REGISTRY_PATH = ROOT / "diagnostics" / "c1_h6_seed_registry.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h6_manifest_revision2.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h6_seed_registry_revision2.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_RESULT = ROOT / "diagnostics" / "c1_g1_sanity_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN1_FAILURE = ROOT / "diagnostics" / "c1_g1_sanity_run1_technical_failure.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_RUN3_FAILURE = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "result.json"
H5_RUN4_FAILURE = ROOT / "diagnostics" / "c1_h5_dagger_recovery_result.json"
H5_RUN5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H5_RUN5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
RUN_DIR = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6"
FAMILY_BC_DATASET_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "family_bc_dataset.npz"
H6_DAGGER1_DATASET_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "dagger_round_1_dataset.npz"
RESULT_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "result.json"
RESUMED_RESULT_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "resumed_result.json"

FROZEN_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_g1_protocol.py", "c1_h5_protocol.py", "c1_h6_protocol.py",
    "c1_rollouts.py", "c1_controllers.py", "c1_experts.py", "c1_tuning.py",
    "c1_evaluation.py", "c1_training.py", "c1_policy.py",
    "tools/freeze_c1_h6.py", "tools/run_c1_h6.py",
    "ensemble/acceptance/test_c1_control.py", "ensemble/acceptance/test_c1_g0_protocol.py",
    "ensemble/acceptance/test_c1_g1_sanity.py", "ensemble/acceptance/test_c1_h5_dagger.py",
    "ensemble/acceptance/test_c1_h5_recovery.py", "ensemble/acceptance/test_c1_h6.py",
    "docs/PREREGISTRATION_C1.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_3.md", "docs/PREREGISTRATION_C1_AMENDMENT_4.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_5.md", "docs/PREREGISTRATION_C1_AMENDMENT_6.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_7.md", "docs/PREREGISTRATION_C1_AMENDMENT_8.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_9.md", "docs/PREREGISTRATION_C1_AMENDMENT_10.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_11.md", "docs/PREREGISTRATION_C1_AMENDMENT_12_H5_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_13_H5_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_14_H5_RECOVERY_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_15_H5_RECOVERY_DATA_HASH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_16_H5_HASH_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_17_H5_DATA_HASH_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_18_H5_RECOVERY_TEST_HASH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md",
    "docs/C1_G1_TRAIN_SCREEN.md", "docs/C1_G1_RUN2_DIAGNOSIS.md",
    "docs/C1_H5_DAGGER_RUN3_RESULT.md", "docs/C1_H5_RECOVERY_RUN4_FAILURE.md",
    "docs/C1_H5_DAGGER_RECOVERY_RESULT.md", "docs/C1_H5_RUN5_PROVENANCE.md",
    "diagnostics/c1_g0_manifest_revision2.json", "diagnostics/c1_g0_seed_registry_revision2.json",
    "diagnostics/c1_h6_manifest.json", "diagnostics/c1_h6_seed_registry.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/result.json",
    "diagnostics/c1_h6_family_bc_dagger_run6/family_bc_dataset.npz",
    "diagnostics/c1_h6_family_bc_dagger_run6/dagger_round_1_dataset.npz",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_family_bc_latest.pt",
    "diagnostics/c1_g0_qualification_result.json",
    "diagnostics/c1_g1_sanity_manifest_revision9.json", "diagnostics/c1_g1_seed_registry_revision9.json",
    "diagnostics/c1_g1_train_profile_screen.json", "diagnostics/c1_g1_sanity_result.json",
    "diagnostics/c1_g1_baseline_precheck_revision7.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_g1_sanity_run1_technical_failure.json",
    "diagnostics/c1_h5_dagger_manifest.json", "diagnostics/c1_h5_dagger_seed_registry.json",
    "diagnostics/c1_h5_dagger_run3/result.json",
    "diagnostics/c1_h5_dagger_recovery_manifest_revision3.json",
    "diagnostics/c1_h5_dagger_recovery_registry_revision3.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "diagnostics/c1_h5_dagger_failure_readonly_audit_revision2.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
                        for index in range(G1.PROFILE_COUNT))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_g1_sanity_seed165003000/overfit_updates/update_{update:06d}.json"
    for update in range(1, 101))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _inputs():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("C1 H6 input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"C1 H6 inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_historical_status():
    H6.validate_seed_blocks()
    g0, g1 = _read(G0_RESULT), _read(G1_RESULT)
    screen, g1_run2, g1_audit = _read(G1_SCREEN), _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5_run3, h5_run4, h5_run5 = _read(H5_RUN3_FAILURE), _read(H5_RUN4_FAILURE), _read(H5_RUN5_RESULT)
    if not G1.validate_g0_pass(g0):
        raise RuntimeError("C1 G0 baseline gap is not PASS")
    if (screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H6.PROFILE_COUNT
            or g1.get("status") != "FAIL"
            or g1_run2.get("status") != "FAIL"
            or g1_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5_run3.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or h5_run4.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or h5_run5.get("status") != "FAIL"):
        raise ValueError("C1 G0/G1/H5 historical outcomes differ from the H6 protocol record")
    if (_sha256(G1_RUN2_CHECKPOINT) != g1_audit.get("checkpoint_sha256")
            or _sha256(H5_RUN5_CHECKPOINT) != h5_run5.get("recovery_checkpoint_sha256")):
        raise ValueError("C1 prior learner checkpoint hashes do not match their recorded results")
    return g0, g1, screen, g1_run2, g1_audit, h5_run3, h5_run4, h5_run5


def freeze_h6():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("C1 H6 create-only output already exists; refusing to overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("C1 H6 checkpoint already exists before the pre-run freeze")
    historical = _validate_historical_status()
    files = _inputs()
    manifest = {
        "schema": "c1-h6-family-bc-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": files,
        "seed_blocks": H6.SEED_BLOCKS,
        "g0_manifest_sha256": _sha256(ROOT / "diagnostics" / "c1_g0_manifest_revision2.json"),
        "run_seed": H6.RUN_SEED,
        "total_updates": H6.TOTAL_UPDATES,
        "profiles": H6.PROFILE_COUNT,
        "selected_train_profile_ids": _read(G1_SCREEN)["selected_hard_profiles"],
        "validation_opened": False,
        "independent_test_opened": False,
        "g1_status": historical[1]["status"],
        "h5_status": historical[-1]["status"],
    }
    manifest_sha = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h6-seed-registry-v1",
        "run_id": "C1-H6-family-BC-DAgger-run6",
        "manifest_sha256": manifest_sha,
        "seed_blocks": H6.SEED_BLOCKS,
        "seed_block_status": "reserved",
        "run_status": "NOT_STARTED",
        "run_count": 0,
        "max_runs": 1,
        "run_seed": H6.RUN_SEED,
        "updates_budget": H6.TOTAL_UPDATES,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "C1_H6_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_sha,
            "run_status": registry["run_status"], "test_opened": False}


def verify_h6():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("C1 H6 pre-run manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    inputs = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != inputs[path]]
    if changed:
        raise ValueError(f"C1 H6 frozen inputs changed: {changed}")
    _validate_historical_status()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "NOT_STARTED"
            or registry.get("run_count") != 0
            or registry.get("seed_block_status") != "reserved"
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("C1 H6 registry is not in the reserved, holdout-closed state")
    return {"status": "C1_H6_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"], "holdout_opened": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h6() if args.freeze else verify_h6()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
