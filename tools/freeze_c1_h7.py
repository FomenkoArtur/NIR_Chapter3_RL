"""Create and verify the single-run C1 H7 balanced replay pre-training freeze."""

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
import c1_h6_protocol as H6
import c1_h7_protocol as H7

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h7_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h7_seed_registry.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H6_TRAIN_MANIFEST = ROOT / "diagnostics" / "c1_h6_manifest_revision5.json"
H6_TRAIN_REGISTRY = ROOT / "diagnostics" / "c1_h6_seed_registry_revision5.json"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
RUN_DIR = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7"
RESULT_PATH = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "result.json"

FROZEN_INPUTS = (
    "c1_h7_protocol.py", "c1_h7_training.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "hybrid_controller.py",
    "tools/freeze_c1_h7.py", "tools/run_c1_h7.py",
    "ensemble/acceptance/test_c1_h7.py", "ensemble/acceptance/test_c1_h7_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_20_H6_DAGGER_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_21_H6_SCREEN_PATH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_22_H6_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_23_H6_RESUME_SCREEN_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_24_H6_PARTIAL_FREEZE.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_25_H6_DAGGER_ROUND_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_26_H6_ROUND1_REGISTRY_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_27_H6_DAGGER_ROUND1_REGISTRY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_28_H6_EVALUATION_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_29_H6_AGGREGATION_ONLY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_30_H7_BALANCED_DAGGER.md",
    "docs/C1_H6_FAILURE_DIAGNOSIS.md", "docs/C1_H6_EVAL_RECOVERY_RESULT.md",
    "docs/C1_H6_EVAL_PROVENANCE.md",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h6_eval_manifest.json", "diagnostics/c1_h6_eval_seed_registry.json",
    "diagnostics/c1_h6_manifest_revision5.json", "diagnostics/c1_h6_seed_registry_revision5.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
                        for index in range(G1.PROFILE_COUNT))


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inputs():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("H7 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H7 frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_historical_outcomes():
    H7.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6 = _read(H5_RESULT), _read(H6_RESULT)
    h6_registry, h6_manifest = _read(H6_TRAIN_REGISTRY), _read(H6_TRAIN_MANIFEST)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H7.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL"
            or h6.get("status") != "FAIL"):
        raise RuntimeError("H7 historical G0/G1/H5/H6 result ledger differs from its protocol")
    if (h6_registry.get("completed_dagger_rounds") != 3
            or h6_registry.get("run_count") != 1
            or h6_registry.get("validation_opened") is not False
            or h6_registry.get("independent_test_opened") is not False
            or h6_manifest.get("family_bc_updates_completed") != H6.BC_UPDATES
            or (h6_manifest.get("family_bc_updates_completed", -1)
                + h6_registry.get("completed_dagger_rounds", -1)
                * H6.DAGGER_UPDATES_PER_ROUND) != H6.TOTAL_UPDATES):
        raise RuntimeError("H6 learner/evaluation completion state is inconsistent")
    if (_sha256(G1_RUN2_CHECKPOINT) != run2_audit.get("checkpoint_sha256")
            or _sha256(H5_CHECKPOINT) != h5.get("recovery_checkpoint_sha256")
            or _sha256(H6_CHECKPOINT) != h6.get("candidate_checkpoint_sha256")):
        raise ValueError("H7 frozen comparator checkpoint provenance mismatch")
    return g0, screen, h5, h6


def freeze_h7():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H7 manifest/registry/result already exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H7 checkpoint exists before its pre-run freeze")
    _, screen, h5, h6 = _validate_historical_outcomes()
    hashes = _inputs()
    manifest = {
        "schema": "c1-h7-balanced-bc-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": hashes,
        "seed_blocks": H7.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "run_seed": H7.RUN_SEED,
        "total_updates": H7.TOTAL_UPDATES,
        "h5_result_status": h5["status"],
        "h6_result_status": h6["status"],
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h7-balanced-bc-dagger-registry-v1",
        "run_id": "C1-H7-balanced-family-BC-DAgger-run7",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H7.SEED_BLOCKS,
        "seed_block_status": "reserved",
        "run_status": "NOT_STARTED",
        "run_count": 0,
        "max_runs": 1,
        "updates_budget": H7.TOTAL_UPDATES,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H7_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": registry["run_status"], "holdout_opened": False}


def verify_h7():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H7 pre-run manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H7 frozen source/results changed: {changed}")
    _validate_historical_outcomes()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "NOT_STARTED"
            or registry.get("run_count") != 0
            or registry.get("seed_block_status") != "reserved"
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H7 registry is not in its one-run reserved, holdout-closed state")
    return {"status": "H7_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"], "holdout_opened": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h7() if args.freeze else verify_h7()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())