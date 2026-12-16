"""Create and verify the single-run C1 H17 corrected activity-PID freeze."""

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
import c1_h17_protocol as H17

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h17_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h17_seed_registry.json"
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
H15_RESULT = ROOT / "diagnostics" / "c1_h15_supervised_gain_run15" / "result.json"
H15_AUDIT = ROOT / "diagnostics" / "c1_h15_eval_result_audit.json"
H16_RESULT = ROOT / "diagnostics" / "c1_h16_activity_pid_run16" / "result.json"
H16_REGISTRY = ROOT / "diagnostics" / "c1_h16_seed_registry.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h17_activity_pid_run17"
RESULT_PATH = ROOT / "diagnostics" / "c1_h17_activity_pid_run17" / "result.json"
H16_FAMILY_BC = ROOT / "checkpoints" / "c1_h16_activity_pid_run16" / "h16_family_bc_latest.pt"
H16_CANDIDATE = H16_FAMILY_BC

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
    "checkpoints/c1_h16_activity_pid_run16/h16_family_bc_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h17_protocol.py", "c1_h17_training.py", "c1_h16_protocol.py", "c1_h16_training.py",
    "c1_h16_policy.py", "c1_h15_protocol.py", "c1_h14_protocol.py", "c1_h14_training.py",
    "c1_h13_protocol.py", "c1_h13_training.py", "c1_h13_policy.py",
    "c1_h12_protocol.py", "c1_h12_policy.py", "c1_h11_protocol.py", "c1_h11_policy.py",
    "c1_h10_protocol.py", "c1_h10_policy.py", "c1_h9_protocol.py", "c1_h9_policy.py",
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "tools/freeze_c1_h17.py", "tools/run_c1_h17.py",
    "ensemble/acceptance/test_c1_h17.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_70_H16_ACTIVITY_GATED_PID.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_71_H17_H16_TECHNICAL_REPLICATION.md",
    "docs/C1_H16_TECHNICAL_FAILURE.md", "diagnostics/c1_h16_activity_pid_run16/result.json",
    "diagnostics/c1_h16_seed_registry.json", "diagnostics/c1_h11_gain_bounds.json",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "diagnostics/c1_h10_evaluation_result_revision2.json", "diagnostics/c1_h10_eval_result_audit.json",
    "diagnostics/c1_h11_evaluation_result.json", "diagnostics/c1_h11_eval_result_audit.json",
    "diagnostics/c1_h12_evaluation_result.json", "diagnostics/c1_h12_eval_result_audit.json",
    "diagnostics/c1_h15_supervised_gain_run15/result.json", "diagnostics/c1_h15_eval_result_audit.json",
)
FROZEN_INPUTS += COMPARATORS
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(H17.PROFILE_COUNT))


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
        raise ValueError("H17 frozen inputs contain duplicates")
    missing = [path for path in FROZEN_INPUTS if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"H17 frozen inputs missing: {missing}")
    return {path: _sha256(ROOT / path) for path in FROZEN_INPUTS}


def _validate_h16_history():
    H17.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    h16, h16_registry = _read(H16_RESULT), _read(H16_REGISTRY)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H17.PROFILE_COUNT
            or h16.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or h16.get("stage") != "h16_activity_gated_structured_pid_dagger"
            or "too many values to unpack" not in str(h16.get("error"))
            or h16_registry.get("run_count") != 1
            or h16_registry.get("completed_dagger_rounds", 0) != 0
            or h16_registry.get("validation_opened") is not False
            or h16_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H16 technical-stop history changed")
    if not H16_FAMILY_BC.is_file():
        raise FileNotFoundError("H16 family-BC comparator checkpoint is missing")
    return screen, h16, h16_registry


def freeze_h17():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H17 manifest/registry/result exists")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H17 checkpoint exists before its pre-run freeze")
    screen, h16, h16_registry = _validate_h16_history()
    files = _inputs()
    manifest = {
        "schema": "c1-h17-corrected-activity-pid-replication-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "seed_blocks": H17.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "h16_status": h16["status"],
        "h16_dagger_seed_status": h16_registry.get("dagger_rollout_seed_status"),
        "run_seed": H17.RUN_SEED, "total_updates": H17.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h17-corrected-activity-pid-registry-v1",
        "run_id": "C1-H17-corrected-activity-gated-PID-replication-run17",
        "manifest_sha256": manifest_hash, "seed_blocks": H17.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1, "updates_budget": H17.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H17_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": "NOT_STARTED", "holdout_opened": False}


def verify_h17(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H17 pre-run freeze is required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H17 frozen files changed: {changed}")
    _validate_h16_history()
    status = "RUNNING" if allow_running else "NOT_STARTED"
    count = 1 if allow_running else 0
    seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != status
            or registry.get("run_count") != count
            or registry.get("seed_block_status") != seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H17 run registry/holdout status mismatch")
    return {"status": "H17_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h17() if args.freeze else verify_h17()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())