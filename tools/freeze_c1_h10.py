"""Create and verify the single-run C1 H10 parameter-conditioned DAgger freeze."""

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

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h10_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h10_seed_registry.json"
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
RUN_DIR = ROOT / "checkpoints" / "c1_h10_parameter_conditioned_run10"
RESULT_PATH = ROOT / "diagnostics" / "c1_h10_parameter_conditioned_run10" / "result.json"

COMPARATORS = (
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h10_protocol.py", "c1_h10_policy.py", "c1_h9_protocol.py",
    "c1_h9_policy.py", "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py",
    "c1_h6_protocol.py", "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py",
    "c1_controllers.py", "c1_experts.py", "c1_tuning.py", "c1_evaluation.py",
    "c1_training.py", "c1_policy.py", "plant_c1.py",
    "tools/freeze_c1_h10.py", "tools/run_c1_h10.py",
    "ensemble/acceptance/test_c1_h10.py", "ensemble/acceptance/test_c1_h10_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_52_H9_CLASS_CONDITIONED_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_53_H9_EVALUATION_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_54_H9_EVALUATION_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_55_H9_EVAL_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_56_H9_G0_EVALUATION_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_57_H9_COMPARATOR_BINDINGS.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_58_H10_CLASS_PARAMETER_CONDITIONED.md",
    "docs/C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md",
    "docs/C1_H9_FAILURE_DIAGNOSIS.md", "docs/C1_H9_TRAIN_ONLY_EVALUATION.md",
    "docs/C1_H9_EVAL_RESULT_AUDIT.md",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json", "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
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
        raise ValueError("H10 frozen inputs contain duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H10 frozen inputs missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_history():
    H10.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7, h8 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT, H8_RESULT))
    h9, h9_audit = _read(H9_RESULT), _read(H9_AUDIT)
    h8_manifest, h8_registry = _read(ROOT / "diagnostics" / "c1_h8_manifest_revision6.json"), _read(
        ROOT / "diagnostics" / "c1_h8_seed_registry_revision6.json")
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H10.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL"
            or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL"
            or h8_registry.get("run_status") != "COMPLETED"
            or h8_registry.get("completed_dagger_rounds") != H8.DAGGER_ROUNDS
            or h8_registry.get("validation_opened") is not False
            or h8_registry.get("independent_test_opened") is not False
            or h8_manifest.get("completed_updates", -1) + H8.DAGGER_UPDATES_PER_ROUND
            != H8.TOTAL_UPDATES
            or h9.get("status") != "FAIL"
            or h9_audit.get("status") != "VERIFIED"
            or h9_audit.get("evaluation_seed_status") != "consumed"
            or h9.get("validation_opened") is not False
            or h9.get("independent_test_opened") is not False):
        raise RuntimeError("H10 pre-run H5–H9 history does not match the recorded ledger")
    if (h9_audit.get("candidate_checkpoint_sha256")
            != h9.get("candidate_checkpoint_sha256")):
        raise ValueError("H9 comparator candidate hash differs from its train-only result")
    for relative, expected in (
            (COMPARATORS[0], run2_audit.get("checkpoint_sha256")),
            (COMPARATORS[1], h5.get("recovery_checkpoint_sha256")),
            (COMPARATORS[-1], h9.get("candidate_checkpoint_sha256"))):
        if _sha256(ROOT / relative) != expected:
            raise ValueError(f"H10 comparator checkpoint hash mismatch: {relative}")
    return screen, h9


def freeze_h10():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H10 manifest/registry/result exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H10 checkpoint exists before its preregistered source freeze")
    screen, h9 = _validate_history()
    files = _inputs()
    manifest = {
        "schema": "c1-h10-class-parameter-conditioned-dagger-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
        "seed_blocks": H10.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "candidate_h9_checkpoint_sha256": h9["candidate_checkpoint_sha256"],
        "run_seed": H10.RUN_SEED,
        "total_updates": H10.TOTAL_UPDATES,
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h10-class-parameter-conditioned-registry-v1",
        "run_id": "C1-H10-class-parameter-conditioned-DAgger-run10",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H10.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1,
        "updates_budget": H10.TOTAL_UPDATES,
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H10_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "run_status": registry["run_status"], "holdout_opened": False}


def verify_h10(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H10 pre-run freeze manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H10 frozen inputs changed: {changed}")
    _validate_history()
    expected_status = "RUNNING" if allow_running else "NOT_STARTED"
    expected_count = 1 if allow_running else 0
    expected_seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != expected_status
            or registry.get("run_count") != expected_count
            or registry.get("seed_block_status") != expected_seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H10 run registry is not in the expected holdout-closed state")
    return {"status": "H10_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h10() if args.freeze else verify_h10()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())