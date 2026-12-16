"""Create and verify the one-run C1 H9 class-conditioned DAgger freeze."""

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
import c1_h8_protocol as H8
import c1_h9_protocol as H9

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h9_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h9_seed_registry.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H7_AUDIT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
H7_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision6.json"
H8_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
H8_MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest_revision6.json"
H8_REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry_revision6.json"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"
H8_CHECKPOINT = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8" / "h8_dagger_3_latest.pt"
RUN_DIR = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9"
RESULT_PATH = ROOT / "diagnostics" / "c1_h9_class_conditioned_run9" / "result.json"

FROZEN_INPUTS = (
    "c1_h9_protocol.py", "c1_h9_policy.py", "c1_h8_protocol.py", "c1_h8_training.py",
    "c1_h7_protocol.py", "c1_h6_protocol.py", "c1_g0.py", "c1_g1_protocol.py",
    "c1_rollouts.py", "c1_controllers.py", "c1_experts.py", "c1_tuning.py",
    "c1_evaluation.py", "c1_training.py", "c1_policy.py", "plant_c1.py",
    "tools/freeze_c1_h9.py", "tools/run_c1_h9.py",
    "ensemble/acceptance/test_c1_h9.py", "ensemble/acceptance/test_c1_h9_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_52_H9_CLASS_CONDITIONED_DAGGER.md",
    "docs/C1_H6_FAILURE_DIAGNOSIS.md", "docs/C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md",
    "docs/C1_H8_RUN8_RESULT.md", "docs/C1_H8_RUN8_PROVENANCE.md",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h7_balanced_dagger_run7/resumed_result_revision6.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h8_manifest_revision6.json", "diagnostics/c1_h8_seed_registry_revision6.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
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
        raise ValueError("H9 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H9 frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_historical_outcomes():
    H9.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7, h8 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT, H8_RESULT))
    h8_manifest, h8_registry = _read(H8_MANIFEST), _read(H8_REGISTRY)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H9.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL"
            or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL"
            or h8_registry.get("run_status") != "COMPLETED"
            or h8_registry.get("validation_opened") is not False
            or h8_registry.get("independent_test_opened") is not False
            or h8_manifest.get("completed_updates", -1) + H8.DAGGER_UPDATES_PER_ROUND
            != H8.TOTAL_UPDATES
            or h8_registry.get("completed_dagger_rounds") != H8.DAGGER_ROUNDS
            or h8_registry.get("family_bc_updates_completed") != H8.BC_UPDATES):
        raise RuntimeError("H9 pre-run historical result ledger differs from the frozen design")
    if (_sha256(G1_RUN2_CHECKPOINT) != run2_audit.get("checkpoint_sha256")
            or _sha256(H5_CHECKPOINT) != h5.get("recovery_checkpoint_sha256")
            or _sha256(H8_CHECKPOINT) != h8.get("candidate_checkpoint_sha256")):
        raise ValueError("H9 evaluation-comparator checkpoint provenance mismatch")
    return g0, screen, h5, h6, h7, h8


def freeze_h9():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H9 manifest/registry/result already exists")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H9 checkpoint exists before pre-run freeze")
    _, screen, h5, h6, h7, h8 = _validate_historical_outcomes()
    hashes = _inputs()
    manifest = {
        "schema": "c1-h9-class-conditioned-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": hashes,
        "seed_blocks": H9.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "run_seed": H9.RUN_SEED,
        "total_updates": H9.TOTAL_UPDATES,
        "h5_status": h5["status"], "h6_status": h6["status"],
        "h7_status": h7["balanced_stratum_status"], "h8_status": h8["status"],
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h9-class-conditioned-dagger-registry-v1",
        "run_id": "C1-H9-class-conditioned-balanced-DAgger-run9",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H9.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1,
        "updates_budget": H9.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H9_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": registry["run_status"], "holdout_opened": False}


def verify_h9(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H9 pre-run manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H9 frozen inputs changed: {changed}")
    _validate_historical_outcomes()
    expected_status = "RUNNING" if allow_running else "NOT_STARTED"
    expected_run_count = 1 if allow_running else 0
    expected_seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != expected_status
            or registry.get("run_count") != expected_run_count
            or registry.get("seed_block_status") != expected_seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H9 registry is not in its one-run reserved, holdout-closed state")
    return {"status": "H9_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"], "holdout_opened": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h9() if args.freeze else verify_h9()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())