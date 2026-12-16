"""Create and verify the single-run C1 H11 structured-PID source/seed freeze."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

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
import plant_c1 as Plant

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h11_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h11_seed_registry.json"
GAIN_BOUNDS_PATH = ROOT / "diagnostics" / "c1_h11_gain_bounds.json"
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
RUN_DIR = ROOT / "checkpoints" / "c1_h11_structured_pid_run11"
RESULT_PATH = ROOT / "diagnostics" / "c1_h11_structured_pid_run11" / "result.json"

COMPARATORS = (
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
    "checkpoints/c1_h10_parameter_conditioned_run10/h10_dagger_3_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h11_protocol.py", "c1_h11_policy.py", "c1_h10_protocol.py", "c1_h10_policy.py",
    "c1_h9_protocol.py", "c1_h9_policy.py", "c1_h8_protocol.py", "c1_h8_training.py",
    "c1_h7_protocol.py", "c1_h6_protocol.py", "c1_g0.py", "c1_g1_protocol.py",
    "c1_rollouts.py", "c1_controllers.py", "c1_experts.py", "c1_tuning.py",
    "c1_evaluation.py", "c1_training.py", "c1_policy.py", "plant_c1.py",
    "tools/freeze_c1_h11.py", "tools/run_c1_h11.py",
    "ensemble/acceptance/test_c1_h11_policy.py", "ensemble/acceptance/test_c1_h11_training.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_52_H9_CLASS_CONDITIONED_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_58_H10_CLASS_PARAMETER_CONDITIONED.md",
    "docs/C1_H9_FAILURE_DIAGNOSIS.md", "docs/C1_H10_FAILURE_DIAGNOSIS.md",
    "docs/C1_H9_TRAIN_ONLY_EVALUATION.md", "docs/C1_H10_TRAIN_ONLY_EVALUATION.md",
    "docs/C1_H9_EVAL_RESULT_AUDIT.md", "docs/C1_H10_EVAL_RESULT_AUDIT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_61_H11_STRUCTURED_PID.md",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json", "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "diagnostics/c1_h10_evaluation_result_revision2.json", "diagnostics/c1_h10_eval_result_audit.json",
    "diagnostics/c1_h11_gain_bounds.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
    "checkpoints/c1_h10_parameter_conditioned_run10/h10_dagger_3_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(8))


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
        raise ValueError("H11 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H11 frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _gain_bounds(screen):
    expert = []
    for profile_index in screen["selected_hard_profiles"]:
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{profile_index:03d}.json")
        for key in ("initial_gains", "switch_gains"):
            value = np.asarray(fit[key], dtype=float)
            if value.shape != (3, Plant.N_X) or not np.isfinite(value).all() or np.any(value < 0.0):
                raise ValueError(f"invalid frozen expert gain registry at profile {profile_index}")
            expert.append(value.T)
    expert_max = np.max(np.stack(expert, axis=0), axis=0)
    fixed_raw = np.asarray(_read(G0_RESULT)["robust_pid_gains"], dtype=float)
    if fixed_raw.shape != (3, Plant.N_X) or not np.isfinite(fixed_raw).all() or np.any(fixed_raw < 0.0):
        raise ValueError("fixed robust-PID gain vector is invalid")
    base = fixed_raw.T
    upper = np.maximum.reduce((1.5 * expert_max, 1.25 * base, base + 1e-6))
    if np.any(upper <= 0.0) or np.any(base > upper):
        raise ValueError("derived H11 gain bounds do not contain the fixed baseline")
    return {"gain_base": base.tolist(), "gain_upper": upper.tolist(),
            "expert_gain_max": expert_max.tolist(), "expert_profile_ids": screen["selected_hard_profiles"],
            "margin_formula": "max(1.5*max_selected_G1_expert_gain, 1.25*fixed_robust_gain, fixed_robust_gain+1e-6)"}


def _validate_history():
    H11.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7, h8 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT, H8_RESULT))
    h9, h9_audit = _read(H9_RESULT), _read(H9_AUDIT)
    h10, h10_audit = _read(H10_RESULT), _read(H10_AUDIT)
    h8_manifest, h8_registry = _read(ROOT / "diagnostics" / "c1_h8_manifest_revision6.json"), _read(
        ROOT / "diagnostics" / "c1_h8_seed_registry_revision6.json")
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H11.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL"
            or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL"
            or h8_registry.get("run_status") != "COMPLETED"
            or h8_registry.get("completed_dagger_rounds") != H8.DAGGER_ROUNDS
            or h8_manifest.get("completed_updates", -1) + H8.DAGGER_UPDATES_PER_ROUND != H8.TOTAL_UPDATES
            or h9.get("status") != "FAIL" or h9_audit.get("status") != "VERIFIED"
            or h10.get("status") != "FAIL" or h10_audit.get("status") != "VERIFIED"):
        raise RuntimeError("H11 baseline/history evidence is inconsistent with the recorded C1 studies")
    return screen, h9, h10


def freeze_h11():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H11 manifest/registry/result already exists")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H11 checkpoint exists before the pre-run source freeze")
    screen, h9, h10 = _validate_history()
    gain_bounds = _gain_bounds(screen)
    if GAIN_BOUNDS_PATH.exists():
        if _read(GAIN_BOUNDS_PATH) != gain_bounds:
            raise ValueError("existing H11 gain bounds do not match the preregistered baseline-only formula")
    else:
        G0.atomic_write_json(GAIN_BOUNDS_PATH, gain_bounds, create_only=True)
    files = _inputs()
    manifest = {
        "schema": "c1-h11-structured-pid-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "seed_blocks": H11.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "h9_status": h9["status"], "h10_status": h10["status"],
        "gain_bounds_sha256": _sha256(GAIN_BOUNDS_PATH),
        "run_seed": H11.RUN_SEED, "total_updates": H11.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h11-structured-pid-registry-v1",
        "run_id": "C1-H11-history-inferred-structured-PID-run11",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H11.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1, "updates_budget": H11.TOTAL_UPDATES,
        "gain_bounds_sha256": _sha256(GAIN_BOUNDS_PATH),
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H11_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "gain_bounds_sha256": registry["gain_bounds_sha256"], "run_status": "NOT_STARTED"}


def verify_h11(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file() or not GAIN_BOUNDS_PATH.is_file():
        raise FileNotFoundError("H11 protocol, gain bounds, and registry freeze are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H11 frozen files changed: {changed}")
    screen, _, _ = _validate_history()
    expected_bounds = _gain_bounds(screen)
    if (_read(GAIN_BOUNDS_PATH) != expected_bounds
            or manifest.get("gain_bounds_sha256") != _sha256(GAIN_BOUNDS_PATH)):
        raise ValueError("H11 gain-bound manifest differs from the deterministic expert registry")
    expected_status = "RUNNING" if allow_running else "NOT_STARTED"
    expected_count = 1 if allow_running else 0
    expected_seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != expected_status
            or registry.get("run_count") != expected_count
            or registry.get("seed_block_status") != expected_seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H11 run registry is not in the expected holdout-closed state")
    return {"status": "H11_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h11() if args.freeze else verify_h11()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())