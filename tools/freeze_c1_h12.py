"""Create and verify the one-run C1 H12 adapter-based structured-PID freeze."""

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
import c1_h12_protocol as H12
import plant_c1 as Plant

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h12_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h12_seed_registry.json"
GAIN_BOUNDS_PATH = ROOT / "diagnostics" / "c1_h12_gain_bounds.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_RESULT = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
G1_RUN2_AUDIT = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
RUN2_CHECKPOINT = G1_RUN2_CHECKPOINT
H5_RESULT = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_RESULT = ROOT / "diagnostics" / "c1_h6_eval_recovery_result.json"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_AUDIT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"
H8_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
H8_CHECKPOINT = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8" / "h8_dagger_3_latest.pt"
H9_CHECKPOINT = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9" / "h9_dagger_3_latest.pt"
H10_CHECKPOINT = ROOT / "checkpoints" / "c1_h10_parameter_conditioned_run10" / "h10_dagger_3_latest.pt"
H11_CHECKPOINT = ROOT / "checkpoints" / "c1_h11_structured_pid_run11" / "h11_dagger_3_latest.pt"
H9_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision5.json"
H9_AUDIT = ROOT / "diagnostics" / "c1_h9_eval_result_audit.json"
H10_RESULT = ROOT / "diagnostics" / "c1_h10_evaluation_result_revision2.json"
H10_AUDIT = ROOT / "diagnostics" / "c1_h10_eval_result_audit.json"
H11_RESULT = ROOT / "diagnostics" / "c1_h11_evaluation_result.json"
H11_AUDIT = ROOT / "diagnostics" / "c1_h11_eval_result_audit.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h12_adapter_pid_run12"
RESULT_PATH = ROOT / "diagnostics" / "c1_h12_adapter_pid_run12" / "result.json"

COMPARATORS = (
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
    "checkpoints/c1_h10_parameter_conditioned_run10/h10_dagger_3_latest.pt",
    "checkpoints/c1_h11_structured_pid_run11/h11_dagger_3_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h12_protocol.py", "c1_h12_policy.py", "c1_h11_protocol.py", "c1_h11_policy.py",
    "c1_h10_protocol.py", "c1_h10_policy.py", "c1_h9_protocol.py", "c1_h9_policy.py",
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_training.py",
    "c1_policy.py", "plant_c1.py", "tools/freeze_c1_h12.py", "tools/run_c1_h12.py",
    "ensemble/acceptance/test_c1_h12_policy.py", "ensemble/acceptance/test_c1_h12_training.py",
    "ensemble/acceptance/test_c1_h12_eval.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_61_H11_STRUCTURED_PID.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_62_H11_EVALUATION_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_64_H12_ADAPTIVE_LATENT_DAGGER.md",
    "docs/C1_H9_FAILURE_DIAGNOSIS.md", "docs/C1_H10_FAILURE_DIAGNOSIS.md",
    "docs/C1_H11_FAILURE_DIAGNOSIS.md", "docs/C1_H9_TRAIN_ONLY_EVALUATION.md",
    "docs/C1_H10_TRAIN_ONLY_EVALUATION.md", "docs/C1_H11_TRAIN_ONLY_EVALUATION.md",
    "diagnostics/c1_h11_gain_bounds.json",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json", "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json", "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h9_evaluation_result_revision5.json", "diagnostics/c1_h9_eval_result_audit.json",
    "diagnostics/c1_h10_evaluation_result_revision2.json", "diagnostics/c1_h10_eval_result_audit.json",
    "diagnostics/c1_h11_evaluation_result.json", "diagnostics/c1_h11_eval_result_audit.json",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(H12.PROFILE_COUNT))
FROZEN_INPUTS += COMPARATORS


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
        raise ValueError("H12 frozen inputs contain duplicate paths")
    missing = [path for path in FROZEN_INPUTS if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"H12 frozen inputs missing: {missing}")
    return {path: _sha256(ROOT / path) for path in FROZEN_INPUTS}


def _derive_gain_bounds(screen):
    expert = []
    for profile_index in screen["selected_hard_profiles"]:
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{profile_index:03d}.json")
        for key in ("initial_gains", "switch_gains"):
            values = np.asarray(fit[key], dtype=float)
            if values.shape != (3, Plant.N_X) or not np.isfinite(values).all() or np.any(values < 0.0):
                raise ValueError(f"invalid baseline expert gains at profile {profile_index}")
            expert.append(values.T)
    max_expert = np.max(np.stack(expert, axis=0), axis=0)
    fixed_raw = np.asarray(_read(G0_RESULT)["robust_pid_gains"], dtype=float)
    if fixed_raw.shape != (3, Plant.N_X) or not np.isfinite(fixed_raw).all() or np.any(fixed_raw < 0.0):
        raise ValueError("invalid fixed robust-PID gain vector")
    base = fixed_raw.T
    upper = np.maximum.reduce((
        H12.GAIN_ENVELOPE_EXPERT_MULTIPLIER * max_expert,
        H12.GAIN_ENVELOPE_BASE_MULTIPLIER * base,
        base + H12.GAIN_FLOOR))
    return {"gain_base": base.tolist(), "gain_upper": upper.tolist(),
            "expert_gain_max": max_expert.tolist(),
            "profile_ids": list(screen["selected_hard_profiles"]),
            "formula": "max(1.5*max_selected_G1_expert_gain, 1.25*G0_robust_gain, G0_robust_gain+1e-6)"}


def _validate_history():
    H12.validate_seed_blocks()
    g0, screen = _read(G0_RESULT), _read(G1_SCREEN)
    run2, run2_audit = _read(G1_RUN2_RESULT), _read(G1_RUN2_AUDIT)
    h5, h6, h7 = map(_read, (H5_RESULT, H6_RESULT, H7_AUDIT))
    h8, h9, h10 = map(_read, (H8_RESULT, H9_RESULT, H10_RESULT))
    h9_audit, h10_audit = _read(H9_AUDIT), _read(H10_AUDIT)
    h11, h11_audit = _read(H11_RESULT), _read(H11_AUDIT)
    if (not G1.validate_g0_pass(g0)
            or screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H12.PROFILE_COUNT
            or run2.get("status") != "FAIL"
            or run2_audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or h5.get("status") != "FAIL" or h6.get("status") != "FAIL"
            or h7.get("balanced_stratum_status") != "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER"
            or h8.get("status") != "FAIL" or h9.get("status") != "FAIL"
            or h10.get("status") != "FAIL" or h11.get("status") != "FAIL"
            or h9_audit.get("status") != "VERIFIED" or h10_audit.get("status") != "VERIFIED"
            or h11_audit.get("status") != "VERIFIED"):
        raise RuntimeError("H12 historical run/baseline status does not match the recorded results")
    return screen, h10, h11


def freeze_h12():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESULT_PATH.exists():
        raise FileExistsError("H12 manifest/registry/result exists; refusing overwrite")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("H12 learner artifact exists before the pre-run freeze")
    screen, h10, h11 = _validate_history()
    gain_bounds = _derive_gain_bounds(screen)
    if GAIN_BOUNDS_PATH.exists():
        if _read(GAIN_BOUNDS_PATH) != gain_bounds:
            raise ValueError("existing H12 gain bounds differ from the frozen baseline formula")
    else:
        G0.atomic_write_json(GAIN_BOUNDS_PATH, gain_bounds, create_only=True)
    files = _inputs()
    manifest = {
        "schema": "c1-h12-adapter-structured-pid-dagger-pre-run-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files, "seed_blocks": H12.SEED_BLOCKS,
        "selected_train_profiles": screen["selected_hard_profiles"],
        "gain_bounds_sha256": _sha256(GAIN_BOUNDS_PATH),
        "h10_status": h10["status"], "h11_status": h11["status"],
        "run_seed": H12.RUN_SEED, "total_updates": H12.TOTAL_UPDATES,
        "validation_opened": False, "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h12-adapter-structured-pid-registry-v1",
        "run_id": "C1-H12-adapter-structured-PID-DAgger-run12",
        "manifest_sha256": manifest_hash, "seed_blocks": H12.SEED_BLOCKS,
        "seed_block_status": "reserved", "run_status": "NOT_STARTED",
        "run_count": 0, "max_runs": 1, "updates_budget": H12.TOTAL_UPDATES,
        "gain_bounds_sha256": _sha256(GAIN_BOUNDS_PATH),
        "validation_opened": False, "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H12_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "gain_bounds_sha256": registry["gain_bounds_sha256"], "run_status": "NOT_STARTED"}


def verify_h12(*, allow_running=False):
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file() or not GAIN_BOUNDS_PATH.is_file():
        raise FileNotFoundError("H12 manifest/registry/gain bounds are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path, digest in manifest.get("files", {}).items()
               if current.get(path) != digest]
    if changed:
        raise ValueError(f"H12 frozen files changed: {changed}")
    screen, _, _ = _validate_history()
    expected_bounds = _derive_gain_bounds(screen)
    if (_read(GAIN_BOUNDS_PATH) != expected_bounds
            or manifest.get("gain_bounds_sha256") != _sha256(GAIN_BOUNDS_PATH)):
        raise ValueError("H12 gain bounds do not match frozen G0/G1 registry")
    status = "RUNNING" if allow_running else "NOT_STARTED"
    count = 1 if allow_running else 0
    seed_status = "in_progress" if allow_running else "reserved"
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != status
            or registry.get("run_count") != count
            or registry.get("seed_block_status") != seed_status
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H12 registry is not in the expected run/holdout state")
    return {"status": "H12_PRE_RUN_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h12() if args.freeze else verify_h12()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())