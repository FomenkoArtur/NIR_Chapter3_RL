"""Create and verify the single-run C1 H16 activity-gated PID source/seed freeze."""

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
import c1_h10_protocol as H10
import c1_h11_protocol as H11
import c1_h12_protocol as H12
import c1_h15_protocol as H15
import c1_h16_protocol as H16

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h16_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h16_seed_registry.json"
GAIN_BOUNDS = ROOT / "diagnostics" / "c1_h11_gain_bounds.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H7_AUDIT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
H8_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
H9_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision5.json"
H9_AUDIT = ROOT / "diagnostics" / "c1_h9_eval_result_audit.json"
H10_RESULT = ROOT / "diagnostics" / "c1_h10_evaluation_result_revision2.json"
H10_AUDIT = ROOT / "diagnostics" / "c1_h10_eval_result_audit.json"
H11_RESULT = ROOT / "diagnostics" / "c1_h11_evaluation_result.json"
H11_AUDIT = ROOT / "diagnostics" / "c1_h11_eval_result_audit.json"
H12_RESULT = ROOT / "diagnostics" / "c1_h12_evaluation_result.json"
H12_AUDIT = ROOT / "diagnostics" / "c1_h12_eval_result_audit.json"
H13_RESULT = ROOT / "diagnostics" / "c1_h13_supervised_gain_run13" / "result.json"
H13_REGISTRY = ROOT / "diagnostics" / "c1_h13_seed_registry.json"
H14_RESULT = ROOT / "diagnostics" / "c1_h14_supervised_gain_run14" / "result.json"
H14_REGISTRY = ROOT / "diagnostics" / "c1_h14_seed_registry.json"
H14_SMOKE = ROOT / "diagnostics" / "c1_h14_collector_design_smoke.json"
H15_RESULT = ROOT / "diagnostics" / "c1_h15_supervised_gain_run15" / "result.json"
H15_AUDIT = ROOT / "diagnostics" / "c1_h15_eval_result_audit.json"
H15_CHECKPOINT = ROOT / "checkpoints" / "c1_h15_supervised_gain_run15" / "h15_dagger_3_latest.pt"
RUN_DIR = ROOT / "checkpoints" / "c1_h16_activity_pid_run16"
RESULT_PATH = ROOT / "diagnostics" / "c1_h16_activity_pid_run16" / "result.json"

COMPARATORS = (
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
    "checkpoints/c1_h10_parameter_conditioned_run10/h10_dagger_3_latest.pt",
    "checkpoints/c1_h11_structured_pid_run11/h11_dagger_3_latest.pt",
    "checkpoints/c1_h12_adapter_pid_run12/h12_dagger_3_latest.pt",
    "checkpoints/c1_h15_supervised_gain_run15/h15_dagger_3_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h16_protocol.py", "c1_h16_policy.py", "c1_h16_training.py",
    "c1_h15_protocol.py", "c1_h14_protocol.py", "c1_h14_training.py",
    "c1_h13_protocol.py", "c1_h13_training.py", "c1_h13_policy.py",
    "c1_h12_protocol.py", "c1_h12_policy.py", "c1_h11_protocol.py", "c1_h11_policy.py",
    "c1_h10_protocol.py", "c1_h10_policy.py", "c1_h9_protocol.py", "c1_h9_policy.py",
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "tools/freeze_c1_h16.py", "tools/run_c1_h16.py",
    "ensemble/acceptance/test_c1_h16_policy.py", "ensemble/acceptance/test_c1_h16_training.py",
    "ensemble/acceptance/test_c1_h16_eval.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_69_H15_GAIN_PIPELINE_RECOVERY.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_70_H16_ACTIVITY_GATED_PID.md",
    "docs/C1_H15_RUN15_RESULT.md", "docs/C1_H15_FAILURE_DIAGNOSIS.md",
    "docs/C1_H15_EVAL_RESULT_AUDIT.md", "docs/C1_H14_TECHNICAL_FAILURE.md",
    "diagnostics/c1_h11_gain_bounds.json",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "diagnostics/c1_h10_evaluation_result_revision2.json", "diagnostics/c1_h10_eval_result_audit.json",
    "diagnostics/c1_h11_evaluation_result.json", "diagnostics/c1_h11_eval_result_audit.json",
    "diagnostics/c1_h12_evaluation_result.json", "diagnostics/c1_h12_eval_result_audit.json",
    "diagnostics/c1_h13_supervised_gain_run13/result.json", "diagnostics/c1_h13_seed_registry.json",
    "diagnostics/c1_h14_supervised_gain_run14/result.json", "diagnostics/c1_h14_seed_registry.json",
    "diagnostics/c1_h14_collector_design_smoke.json",
    "diagnostics/c1_h15_supervised_gain_run15/result.json", "diagnostics/c1_h15_eval_result_audit.json",
) + COMPARATORS
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(H16.PROFILE_COUNT))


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
        raise ValueError("H16 frozen inputs contain duplicate paths")
    missing = [path for path in FROZEN_INPUTS if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"H16 frozen inputs missing: {missing}")
    return {path: _sha256(ROOT / path) for path in FROZEN_INPUTS}


def _validate_history():
    H16.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT))
    h8, h9, h10 = map(_read, (H8_RESULT, H9_RESULT, H10_RESULT))
    h9_audit, h10_audit = _read(H9_AUDIT), _read(H10_AUDIT)
    h11, h12 = map(_read, (H11_RESULT, H12_RESULT))
    h11_audit, h12_audit = _read(H11_AUDIT), _read(H12_AUDIT)
    h15, h15_audit = _read(H15_RESULT), _read(H15_AUDIT)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H16.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL" or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL"
            or h9.get("status") != "FAIL" or h9_audit.get("status") != "VERIFIED"
            or h10.get("status") != "FAIL" or h10_audit.get("status") != "VERIFIED"
            or h11.get("status") != "FAIL" or h11_audit.get("status") != "VERIFIED"
            or h12.get("status") != "FAIL" or h12_audit.get("status") != "VERIFIED"
            or h15.get("status") != "FAIL" or h15_audit.get("status") != "VERIFIED"):
        raise RuntimeError("H16 baseline/history ledger is inconsistent with recorded C1 outcomes")
    return screen, h15


def freeze_h16():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H16 manifest/registry/result exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H16 checkpoint exists before its pre-run freeze")
    screen, h15 = _validate_history()
    files = _inputs()
    manifest = {
        "schema": "c1-h16-activity-gated-structured-pid-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "seed_blocks": H16.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "h15_status": h15["status"],
        "run_seed": H16.RUN_SEED, "total_updates": H16.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h16-activity-gated-pid-registry-v1",
        "run_id": "C1-H16-activity-gated-structured-PID-run16",
        "manifest_sha256": manifest_hash, "seed_blocks": H16.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1, "updates_budget": H16.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H16_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": "NOT_STARTED", "holdout_opened": False}


def verify_h16(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H16 source/seed freeze is required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H16 frozen inputs changed: {changed}")
    _validate_history()
    expected_status = "RUNNING" if allow_running else "NOT_STARTED"
    expected_count = 1 if allow_running else 0
    expected_seeds = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != expected_status
            or registry.get("run_count") != expected_count
            or registry.get("seed_block_status") != expected_seeds
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H16 registry/holdout state mismatch")
    return {"status": "H16_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": expected_status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h16() if args.freeze else verify_h16()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())