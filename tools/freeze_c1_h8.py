"""Create and verify the one-run C1 H8 scenario-aware DAgger freeze."""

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

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h8_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h8_seed_registry.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H7_AUDIT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
H7_RESULT = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7" / "resumed_result_revision6.json"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
RUN_DIR = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8"
RESULT_PATH = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "result.json"

FROZEN_INPUTS = (
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h7_training.py",
    "c1_h6_protocol.py", "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py",
    "c1_controllers.py", "c1_experts.py", "c1_tuning.py", "c1_evaluation.py",
    "c1_training.py", "c1_policy.py", "plant_c1.py",
    "tools/freeze_c1_h8.py", "tools/run_c1_h8.py",
    "ensemble/acceptance/test_c1_h8.py", "ensemble/acceptance/test_c1_h8_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_19_H6_FAMILY_BC_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_30_H7_BALANCED_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_31_H7_DAGGER_COLLECTOR_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_32_H7_RESUME_VERIFY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_33_H7_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_34_H7_FINAL_RESUME_FREEZE.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_35_H7_FAMILY_DATA_HASH.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_36_H7_DATA_HASH_FIELD.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_37_H7_DAGGER_STATE_CORRECTION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_38_H7_ROUND1_NOT_RUN.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md",
    "docs/C1_H6_FAILURE_DIAGNOSIS.md", "docs/C1_H6_EVAL_RECOVERY_RESULT.md",
    "docs/C1_H6_EVAL_PROVENANCE.md", "docs/C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h7_balanced_dagger_run7/resumed_result_revision6.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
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
        raise ValueError("H8 frozen input list has duplicate files")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H8 frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_historical_outcomes():
    H8.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7 = _read(H5_RESULT), _read(H6_RESULT), _read(H7_AUDIT)
    h7_result = _read(H7_RESULT)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H8.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL"
            or h6.get("status") != "FAIL"
            or h7.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h7_result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"):
        raise RuntimeError("H8 preregistration history does not match the recorded H5/H6/H7 outcomes")
    return g0, screen, h5, h6, h7


def freeze_h8():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H8 manifest/registry/result already exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H8 checkpoint exists before its pre-run source freeze")
    _, screen, h5, h6, h7 = _validate_historical_outcomes()
    hashes = _inputs()
    manifest = {
        "schema": "c1-h8-scenario-aware-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": hashes,
        "seed_blocks": H8.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "run_seed": H8.RUN_SEED,
        "total_updates": H8.TOTAL_UPDATES,
        "h5_status": h5["status"], "h6_status": h6["status"],
        "h7_status": h7["balanced_stratum_status"],
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h8-scenario-aware-dagger-registry-v1",
        "run_id": "C1-H8-scenario-aware-balanced-DAgger-run8",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H8.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1,
        "updates_budget": H8.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H8_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": registry["run_status"], "holdout_opened": False}


def verify_h8(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H8 pre-run manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H8 frozen inputs changed: {changed}")
    _validate_historical_outcomes()
    if not registry_state_matches(registry, _sha256(MANIFEST_PATH), allow_running=allow_running):
        raise RuntimeError("H8 registry is not in its one-run reserved, holdout-closed state")
    return {"status": "H8_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"], "holdout_opened": False}


def registry_state_matches(registry, manifest_sha256, *, allow_running=False):
    expected_status = "RUNNING" if allow_running else "NOT_STARTED"
    expected_count = 1 if allow_running else 0
    expected_seed_status = "in_progress" if allow_running else "reserved"
    return (
        registry.get("manifest_sha256") == manifest_sha256
        and registry.get("run_status") == expected_status
        and registry.get("run_count") == expected_count
        and registry.get("seed_block_status") == expected_seed_status
        and registry.get("validation_opened") is False
        and registry.get("independent_test_opened") is False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h8() if args.freeze else verify_h8()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())