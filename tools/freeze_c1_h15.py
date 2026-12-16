"""Create and verify the single-run C1 H15 supervised-gain replication freeze."""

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
import c1_h13_protocol as H13
import c1_h14_protocol as H14
import c1_h15_protocol as H15

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h15_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h15_seed_registry.json"
GAIN_BOUNDS = ROOT / "diagnostics" / "c1_h11_gain_bounds.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_AUDIT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"
H8_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
H8_CHECKPOINT = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8" / "h8_dagger_3_latest.pt"
H9_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision5.json"
H9_AUDIT = ROOT / "diagnostics" / "c1_h9_eval_result_audit.json"
H9_CHECKPOINT = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9" / "h9_dagger_3_latest.pt"
H10_RESULT = ROOT / "diagnostics" / "c1_h10_evaluation_result_revision2.json"
H10_AUDIT = ROOT / "diagnostics" / "c1_h10_eval_result_audit.json"
H10_CHECKPOINT = ROOT / "checkpoints" / "c1_h10_parameter_conditioned_run10" / "h10_dagger_3_latest.pt"
H11_RESULT = ROOT / "diagnostics" / "c1_h11_evaluation_result.json"
H11_AUDIT = ROOT / "diagnostics" / "c1_h11_eval_result_audit.json"
H11_CHECKPOINT = ROOT / "checkpoints" / "c1_h11_structured_pid_run11" / "h11_dagger_3_latest.pt"
H12_RESULT = ROOT / "diagnostics" / "c1_h12_evaluation_result.json"
H12_AUDIT = ROOT / "diagnostics" / "c1_h12_eval_result_audit.json"
H12_CHECKPOINT = ROOT / "checkpoints" / "c1_h12_adapter_pid_run12" / "h12_dagger_3_latest.pt"
H13_RESULT = ROOT / "diagnostics" / "c1_h13_supervised_gain_run13" / "result.json"
H13_REGISTRY = ROOT / "diagnostics" / "c1_h13_seed_registry.json"
H14_RESULT = ROOT / "diagnostics" / "c1_h14_supervised_gain_run14" / "result.json"
H14_REGISTRY = ROOT / "diagnostics" / "c1_h14_seed_registry.json"
H14_MANIFEST = ROOT / "diagnostics" / "c1_h14_manifest.json"
H14_SMOKE = ROOT / "diagnostics" / "c1_h14_collector_design_smoke.json"
H14_SMOKE_REPORT = ROOT / "docs" / "C1_H14_COLLECTOR_DESIGN_SMOKE.md"
RUN_DIR = ROOT / "checkpoints" / "c1_h15_supervised_gain_run15"
RESULT_PATH = ROOT / "diagnostics" / "c1_h15_supervised_gain_run15" / "result.json"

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
)
FROZEN_INPUTS = (
    "c1_h15_protocol.py", "c1_h14_protocol.py", "c1_h14_training.py",
    "c1_h13_protocol.py", "c1_h13_training.py", "c1_h13_policy.py",
    "c1_h12_protocol.py", "c1_h12_policy.py", "c1_h11_protocol.py", "c1_h11_policy.py",
    "c1_h10_protocol.py", "c1_h10_policy.py", "c1_h9_protocol.py", "c1_h9_policy.py",
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "tools/freeze_c1_h15.py", "tools/run_c1_h15.py",
    "tools/smoke_c1_h15_collector.py", "ensemble/acceptance/test_c1_h15.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_66_H13_SUPERVISED_GAIN_ESTIMATION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_67_H14_CORRECTED_GAIN_SUPERVISION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_68_H14_SMOKE_HASH_HELPER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_69_H15_GAIN_PIPELINE_RECOVERY.md",
    "docs/C1_H13_TECHNICAL_FAILURE.md", "docs/C1_H14_TECHNICAL_FAILURE.md",
    "docs/C1_H14_COLLECTOR_DESIGN_SMOKE.md", "docs/C1_H12_TRAIN_ONLY_EVALUATION.md",
    "docs/C1_H11_TRAIN_ONLY_EVALUATION.md", "docs/C1_H10_TRAIN_ONLY_EVALUATION.md",
    "diagnostics/c1_h11_gain_bounds.json", "diagnostics/c1_h13_supervised_gain_run13/result.json",
    "diagnostics/c1_h13_seed_registry.json", "diagnostics/c1_h14_supervised_gain_run14/result.json",
    "diagnostics/c1_h14_seed_registry.json", "diagnostics/c1_h14_manifest.json",
    "diagnostics/c1_h14_collector_design_smoke.json",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "diagnostics/c1_h10_evaluation_result_revision2.json", "diagnostics/c1_h10_eval_result_audit.json",
    "diagnostics/c1_h11_evaluation_result.json", "diagnostics/c1_h11_eval_result_audit.json",
    "diagnostics/c1_h12_evaluation_result.json", "diagnostics/c1_h12_eval_result_audit.json",
) + COMPARATORS
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(H15.PROFILE_COUNT))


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
        raise ValueError("H15 frozen inputs contain duplicate paths")
    missing = [path for path in FROZEN_INPUTS if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"H15 frozen inputs missing: {missing}")
    return {path: _sha256(ROOT / path) for path in FROZEN_INPUTS}


def _validate_history():
    H15.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT))
    h8, h9, h10 = map(_read, (H8_RESULT, H9_RESULT, H10_RESULT))
    h9_audit, h10_audit = _read(H9_AUDIT), _read(H10_AUDIT)
    h11, h12 = map(_read, (H11_RESULT, H12_RESULT))
    h11_audit, h12_audit = _read(H11_AUDIT), _read(H12_AUDIT)
    h13, h13_registry = _read(H13_RESULT), _read(H13_REGISTRY)
    h14, h14_registry, h14_manifest, smoke = map(_read, (H14_RESULT, H14_REGISTRY, H14_MANIFEST, H14_SMOKE))
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H15.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL" or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL"
            or h9.get("status") != "FAIL" or h9_audit.get("status") != "VERIFIED"
            or h10.get("status") != "FAIL" or h10_audit.get("status") != "VERIFIED"
            or h11.get("status") != "FAIL" or h11_audit.get("status") != "VERIFIED"
            or h12.get("status") != "FAIL" or h12_audit.get("status") != "VERIFIED"
            or h13.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or h13_registry.get("run_count") != 1
            or h14.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or h14_registry.get("run_count") != 1
            or h14_manifest.get("seed_blocks", {}).get("h14_dagger_rollout_noise")
            != [205_001_000, 205_001_479]
            or h14_manifest.get("validation_opened") is not False
            or h14_manifest.get("independent_test_opened") is not False
            or smoke.get("status") != "DESIGN_ONLY_SMOKE_PASS"
            or smoke.get("seed_block") != list(H14.DESIGN_SMOKE_SEEDS)):
        raise RuntimeError("H15 previous-result/history ledger is inconsistent")
    return screen, h14


def freeze_h15():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H15 manifest/registry/result exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H15 checkpoint exists before the pre-run freeze")
    screen, h14 = _validate_history()
    files = _inputs()
    manifest = {
        "schema": "c1-h15-corrected-supervised-gain-replication-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "seed_blocks": H15.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "h13_status": "NOT EVALUATED / TECHNICAL FAILURE",
        "h14_status": h14["status"],
        "collector_smoke_sha256": _sha256(H14_SMOKE),
        "run_seed": H15.RUN_SEED, "total_updates": H15.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h15-corrected-supervised-gain-registry-v1",
        "run_id": "C1-H15-corrected-supervised-gain-DAgger-run15",
        "manifest_sha256": manifest_hash, "seed_blocks": H15.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1, "updates_budget": H15.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H15_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": "NOT_STARTED", "holdout_opened": False}


def verify_h15(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H15 source/seed freeze is required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H15 frozen files changed: {changed}")
    _validate_history()
    status = "RUNNING" if allow_running else "NOT_STARTED"
    count = 1 if allow_running else 0
    seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != status
            or registry.get("run_count") != count
            or registry.get("seed_block_status") != seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H15 registry is not in the expected run/holdout state")
    return {"status": "H15_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h15() if args.freeze else verify_h15()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())