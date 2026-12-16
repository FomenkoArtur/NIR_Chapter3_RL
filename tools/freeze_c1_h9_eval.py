"""Freeze the train-only H9 evaluation continuation without reopening training."""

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
import c1_h9_protocol as H9

TRAIN_MANIFEST = ROOT / "diagnostics" / "c1_h9_manifest.json"
TRAIN_REGISTRY = ROOT / "diagnostics" / "c1_h9_seed_registry.json"
TRAIN_FAILURE = ROOT / "diagnostics" / "c1_h9_class_conditioned_run9" / "result.json"
CANDIDATE = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9" / "h9_dagger_3_latest.pt"
PREVIOUS_MANIFEST = ROOT / "diagnostics" / "c1_h9_evaluation_manifest.json"
PREVIOUS_REGISTRY = ROOT / "diagnostics" / "c1_h9_evaluation_seed_registry.json"
PREVIOUS2_MANIFEST = ROOT / "diagnostics" / "c1_h9_evaluation_manifest_revision2.json"
PREVIOUS2_REGISTRY = ROOT / "diagnostics" / "c1_h9_evaluation_seed_registry_revision2.json"
PREVIOUS3_MANIFEST = ROOT / "diagnostics" / "c1_h9_evaluation_manifest_revision3.json"
PREVIOUS3_REGISTRY = ROOT / "diagnostics" / "c1_h9_evaluation_seed_registry_revision3.json"
PREVIOUS3_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision3.json"
PREVIOUS4_MANIFEST = ROOT / "diagnostics" / "c1_h9_evaluation_manifest_revision4.json"
PREVIOUS4_REGISTRY = ROOT / "diagnostics" / "c1_h9_evaluation_seed_registry_revision4.json"
PREVIOUS_EVALUATION_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h9_evaluation_manifest_revision5.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h9_evaluation_seed_registry_revision5.json"
EVALUATION_RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision5.json"
PROFILE_RESULTS = ROOT / "diagnostics" / "c1_h9_eval_profiles_revision5"
G1_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G0_RESULT = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_RUN2_CHECKPOINT = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5" / "h6_recover_dagger_3_latest.pt"
H6_CHECKPOINT = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_dagger_3_latest.pt"
H7_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h7_balanced_dagger_run7" / "h7_family_bc_latest.pt"
H8_CHECKPOINT = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8" / "h8_dagger_3_latest.pt"
FAMILY_BC_CHECKPOINT = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9" / "h9_family_bc_latest.pt"

COMPARATORS = (
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_3_latest.pt",
    "checkpoints/c1_h9_class_conditioned_run9/h9_family_bc_latest.pt",
)
FROZEN_INPUTS = (
    "c1_h9_protocol.py", "c1_h9_policy.py", "c1_evaluation.py", "c1_training.py",
    "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "plant_c1.py", "c1_policy.py",
    "tools/freeze_c1_h9_eval.py", "tools/evaluate_c1_h9.py",
    "ensemble/acceptance/test_c1_h9.py", "ensemble/acceptance/test_c1_h9_training.py",
    "ensemble/acceptance/test_c1_h9_eval.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_52_H9_CLASS_CONDITIONED_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_53_H9_EVALUATION_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_54_H9_EVALUATION_PREFLIGHT.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_55_H9_EVAL_SCREEN_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_56_H9_G0_EVALUATION_BINDING.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_57_H9_COMPARATOR_BINDINGS.md",
    "diagnostics/c1_h9_manifest.json", "diagnostics/c1_h9_seed_registry.json",
    "diagnostics/c1_h9_evaluation_manifest.json",
    "diagnostics/c1_h9_evaluation_seed_registry.json",
    "diagnostics/c1_h9_evaluation_manifest_revision2.json",
    "diagnostics/c1_h9_evaluation_seed_registry_revision2.json",
    "diagnostics/c1_h9_evaluation_manifest_revision3.json",
    "diagnostics/c1_h9_evaluation_seed_registry_revision3.json",
    "diagnostics/c1_h9_evaluation_result_revision3.json",
    "diagnostics/c1_h9_evaluation_manifest_revision4.json",
    "diagnostics/c1_h9_evaluation_seed_registry_revision4.json",
    "diagnostics/c1_h9_evaluation_result.json",
    "diagnostics/c1_h9_class_conditioned_run9/result.json",
    "checkpoints/c1_h9_class_conditioned_run9/h9_dagger_3_latest.pt",
    "diagnostics/c1_g0_qualification_result.json", "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_h5_dagger_recovery_run5_result.json",
    "diagnostics/c1_h6_eval_recovery_result.json",
    "diagnostics/c1_h7_round1_balanced_data_audit.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision6.json",
    "diagnostics/c1_h8_manifest_revision6.json", "diagnostics/c1_h8_seed_registry_revision6.json",
) + COMPARATORS
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(H9.PROFILE_COUNT))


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
        raise ValueError("H9 evaluation frozen-input list contains duplicates")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H9 evaluation frozen inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_training_stop():
    H9.validate_seed_blocks()
    train_manifest, registry, result = (_read(TRAIN_MANIFEST), _read(TRAIN_REGISTRY), _read(TRAIN_FAILURE))
    previous_manifest, previous_registry = _read(PREVIOUS_MANIFEST), _read(PREVIOUS_REGISTRY)
    previous2_registry = _read(PREVIOUS2_REGISTRY)
    previous_evaluation_failure = _read(PREVIOUS_EVALUATION_RESULT)
    previous3_registry = _read(PREVIOUS3_REGISTRY)
    previous3_failure = _read(PREVIOUS3_RESULT)
    previous4_registry = _read(PREVIOUS4_REGISTRY)
    if (registry.get("manifest_sha256") != _sha256(TRAIN_MANIFEST)
            or registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or registry.get("run_count") != 1
            or registry.get("completed_dagger_rounds") != H9.DAGGER_ROUNDS
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False
            or result.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or result.get("stage") != "h9_train_only_evaluation"
            or "RUN2_CHECKPOINT" not in str(result.get("error"))):
        raise RuntimeError("H9 training stop is not the expected comparator-path failure")
    if (registry.get("evaluation_seed_status") is not None
            or any((ROOT / "diagnostics" / "c1_h9_class_conditioned_run9" / "evaluation_profiles").glob("profile_*.json"))):
        raise RuntimeError("H9 evaluation seed/row appears to have been consumed")
    if (previous_registry.get("evaluation_manifest_sha256") != _sha256(PREVIOUS_MANIFEST)
            or previous_registry.get("evaluation_seed_status") != "reserved"
            or previous_registry.get("evaluation_attempt_count") != 0
            or previous_registry.get("candidate_checkpoint_sha256") != _sha256(CANDIDATE)
            or previous_registry.get("validation_opened") is not False
            or previous_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H9 revision-1 evaluation reservation is not in its sealed state")
    if (previous2_registry.get("evaluation_manifest_sha256") != _sha256(PREVIOUS2_MANIFEST)
            or previous2_registry.get("evaluation_attempt_count") != 1
            or previous2_registry.get("evaluation_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous2_registry.get("evaluation_seed_status") != "reserved"
            or previous2_registry.get("candidate_checkpoint_sha256") != _sha256(CANDIDATE)
            or previous2_registry.get("validation_opened") is not False
            or previous2_registry.get("independent_test_opened") is not False
            or previous_evaluation_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "G1_SCREEN" not in str(previous_evaluation_failure.get("error"))):
        raise RuntimeError("H9 revision-2 zero-metric evaluation stop is inconsistent")
    if (previous3_registry.get("evaluation_manifest_sha256") != _sha256(PREVIOUS3_MANIFEST)
            or previous3_registry.get("evaluation_attempt_count") != 1
            or previous3_registry.get("evaluation_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous3_registry.get("evaluation_seed_status") != "reserved"
            or previous3_registry.get("candidate_checkpoint_sha256") != _sha256(CANDIDATE)
            or previous3_registry.get("validation_opened") is not False
            or previous3_registry.get("independent_test_opened") is not False
            or previous3_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "G0_RESULT" not in str(previous3_failure.get("error"))):
        raise RuntimeError("H9 revision-3 G0-path technical stop is inconsistent")
    if (previous4_registry.get("evaluation_manifest_sha256") != _sha256(PREVIOUS4_MANIFEST)
            or previous4_registry.get("evaluation_attempt_count") != 0
            or previous4_registry.get("evaluation_seed_status") != "reserved"
            or previous4_registry.get("candidate_checkpoint_sha256") != _sha256(CANDIDATE)
            or previous4_registry.get("validation_opened") is not False
            or previous4_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H9 revision-4 evaluation block is not the expected reserved state")
    if not CANDIDATE.is_file():
        raise FileNotFoundError("H9 frozen candidate checkpoint is missing")
    if EVALUATION_RESULT.exists() or PROFILE_RESULTS.exists():
        raise FileExistsError("H9 evaluation outputs already exist")
    return train_manifest, registry, result


def freeze_evaluation():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists():
        raise FileExistsError("H9 revision-2 evaluation freeze already exists")
    train_manifest, train_registry, failure = _validate_training_stop()
    hashes = _inputs()
    candidate_hash = _sha256(CANDIDATE)
    manifest = {
        "schema": "c1-h9-train-only-evaluation-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_manifest_sha256": _sha256(TRAIN_MANIFEST),
        "training_registry_sha256": _sha256(TRAIN_REGISTRY),
        "training_failure_sha256": _sha256(TRAIN_FAILURE),
        "candidate_checkpoint_sha256": candidate_hash,
        "files": hashes,
        "seed_blocks": H9.SEED_BLOCKS,
        "evaluation_seed_block": H9.EVALUATION_SEEDS,
        "bootstrap_seed_block": H9.BOOTSTRAP_SEEDS,
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h9-train-only-evaluation-registry-v1",
        "run_id": "C1-H9-class-conditioned-balanced-DAgger-run9-evaluation",
        "evaluation_manifest_sha256": manifest_hash,
        "training_run_id": train_registry.get("run_id"),
        "training_gate_status": "NOT EVALUATED / TECHNICAL FAILURE BEFORE METRICS",
        "candidate_checkpoint_sha256": candidate_hash,
        "evaluation_seed_block": list(H9.EVALUATION_SEEDS),
        "evaluation_seed_status": "reserved",
        "evaluation_attempt_count": 0,
        "max_evaluation_attempts": 1,
        "validation_opened": False,
        "independent_test_opened": False,
        "prior_failure": failure["error"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H9_EVALUATION_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "candidate_sha256": candidate_hash, "evaluation_seed_status": "reserved"}


def verify_evaluation():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H9 evaluation-only freeze is required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H9 evaluation frozen inputs changed: {changed}")
    _, train_registry, _ = _validate_training_stop()
    if (registry.get("evaluation_manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("evaluation_seed_status") != "reserved"
            or registry.get("evaluation_attempt_count") != 0
            or registry.get("candidate_checkpoint_sha256") != _sha256(CANDIDATE)
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False
            or train_registry.get("validation_opened") is not False):
        raise RuntimeError("H9 evaluation registry is not in its reserved, holdout-closed state")
    return {"status": "H9_EVALUATION_VERIFY_PASS", "candidate_sha256": _sha256(CANDIDATE),
            "evaluation_seed_status": registry["evaluation_seed_status"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_evaluation() if args.freeze else verify_evaluation()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())