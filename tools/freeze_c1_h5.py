"""Freeze the author-DRAFT C1 H5 DAgger-rescue run before any optimizer update."""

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
import c1_h5_protocol as H5

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h5_dagger_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h5_dagger_seed_registry.json"
G0_RESULT_PATH = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_RESULT_PATH = ROOT / "diagnostics" / "c1_g1_sanity_result.json"
G1_SCREEN_PATH = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RUN2_AUDIT_PATH = ROOT / "diagnostics" / "c1_g1_run2_train_audit_confirm.json"
RUN2_CHECKPOINT_PATH = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
H5_RUN_DIR = ROOT / "checkpoints" / "c1_h5_dagger_run3"
H5_RESULT_PATH = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "result.json"

FROZEN_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_g1_protocol.py", "c1_h5_protocol.py",
    "c1_rollouts.py", "c1_controllers.py", "c1_experts.py", "c1_tuning.py",
    "c1_evaluation.py", "c1_training.py", "c1_policy.py",
    "tools/freeze_c1_h5.py", "tools/run_c1_h5_dagger.py", "tools/audit_c1_g1_run2.py",
    "ensemble/acceptance/test_c1_control.py", "ensemble/acceptance/test_c1_g0_protocol.py",
    "ensemble/acceptance/test_c1_g1_sanity.py", "ensemble/acceptance/test_c1_h5_dagger.py",
    "docs/PREREGISTRATION_C1.md", "docs/PREREGISTRATION_C1_AMENDMENT_1.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_2.md", "docs/PREREGISTRATION_C1_AMENDMENT_3.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_4.md", "docs/PREREGISTRATION_C1_AMENDMENT_5.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_6.md", "docs/PREREGISTRATION_C1_AMENDMENT_7.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_8.md", "docs/PREREGISTRATION_C1_AMENDMENT_9.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_10.md", "docs/PREREGISTRATION_C1_AMENDMENT_11.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_12_H5_DAGGER.md",
    "docs/C1_G1_TRAIN_SCREEN.md", "docs/C1_G1_RUN2_DIAGNOSIS.md",
    "diagnostics/c1_g0_manifest_revision2.json", "diagnostics/c1_g0_seed_registry_revision2.json",
    "diagnostics/c1_g0_qualification_result.json",
    "diagnostics/c1_g1_sanity_manifest_revision9.json", "diagnostics/c1_g1_seed_registry_revision9.json",
    "diagnostics/c1_g1_train_profile_screen.json", "diagnostics/c1_g1_sanity_result.json",
    "diagnostics/c1_g1_baseline_precheck_revision7.json",
    "diagnostics/c1_g1_overfit_result.json", "diagnostics/c1_g1_run2_train_audit_confirm.json",
    "diagnostics/c1_g1_sanity_run1_technical_failure.json",
    "diagnostics/c1_g1_interface_parity_revision4.json",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
)
FROZEN_INPUTS += tuple(
    f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json" for index in range(G1.PROFILE_COUNT))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_g1_sanity_seed165003000/overfit_updates/update_{update:06d}.json"
    for update in range(1, 101))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _input_hashes():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("C1 H5 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"C1 H5 freeze inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_historical_results():
    H5.validate_seed_blocks()
    g0 = _read(G0_RESULT_PATH)
    g1 = _read(G1_RESULT_PATH)
    screen = _read(G1_SCREEN_PATH)
    audit = _read(G1_RUN2_AUDIT_PATH)
    if not G1.validate_g0_pass(g0):
        raise RuntimeError("C1 G0 baseline gate is not PASS")
    if (g1.get("status") != "FAIL" or g1.get("stopped_at") != "overfit"
            or g1["stage_result"]["status"] != "FAIL"):
        raise RuntimeError("C1 G1 run-2 defined overfit FAIL is required for H5 rescue")
    if (screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != H5.PROFILE_COUNT):
        raise RuntimeError("C1 G1 baseline-only hard-profile screen is incomplete")
    if (audit.get("status") != "TRAIN_DATA_DIAGNOSTIC_ONLY"
            or audit.get("closed_loop_eval_repeated") is not False
            or audit.get("validation_or_test_read") is not False
            or audit.get("checkpoint_sha256") != _sha256(RUN2_CHECKPOINT_PATH)):
        raise ValueError("C1 G1 run-2 train-only audit/checkpoint provenance mismatch")
    return g0, g1, screen, audit


def freeze_h5():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists():
        raise FileExistsError("C1 H5 create-only manifest/registry already exists")
    if H5_RESULT_PATH.exists() or (H5_RUN_DIR.exists() and any(H5_RUN_DIR.rglob("*.pt"))):
        raise RuntimeError("C1 H5 run output/checkpoint already exists; do not overwrite or refreeze")
    g0, g1, screen, audit = _validate_historical_results()
    hashes = _input_hashes()
    manifest = {
        "schema": "c1-h5-dagger-rescue-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": hashes,
        "seed_blocks": H5.SEED_BLOCKS,
        "g0_manifest_sha256": _sha256(ROOT / "diagnostics" / "c1_g0_manifest_revision2.json"),
        "g0_status": g0["status"],
        "g1_status": g1["status"],
        "g1_overfit_closure": g1["stage_result"]["closure"]["closure_ratio_of_means"],
        "g1_run2_checkpoint_sha256": audit["checkpoint_sha256"],
        "run3_budget": H5.DAGGER_ROUNDS * H5.UPDATES_PER_ROUND,
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h5-dagger-rescue-registry-v1",
        "run_id": "C1-H5-DAGGER-run3",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H5.SEED_BLOCKS,
        "seed_block_status": "reserved",
        "run_status": "NOT_STARTED",
        "run_count": 0,
        "max_runs": 1,
        "parent_c1_run3_seed": H5.RUN_SEED,
        "g1_result_status": "FAIL",
        "run2_checkpoint_sha256": audit["checkpoint_sha256"],
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "C1_H5_PRE_RUN_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "registry": str(REGISTRY_PATH), "run2_checkpoint_sha256": audit["checkpoint_sha256"]}


def verify_h5():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("C1 H5 pre-run manifest and reserved registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current_hashes = _input_hashes()
    changed = [name for name in FROZEN_INPUTS
               if manifest.get("files", {}).get(name) != current_hashes[name]]
    if changed:
        raise ValueError(f"C1 H5 frozen source/evidence inputs changed: {changed}")
    _validate_historical_results()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "NOT_STARTED"
            or registry.get("seed_block_status") != "reserved"
            or registry.get("run_count") != 0
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("C1 H5 registry is not in the reserved, holdout-closed state")
    return {"status": "C1_H5_PRE_RUN_VERIFY_PASS",
            "manifest_sha256": _sha256(MANIFEST_PATH),
            "run_status": registry["run_status"],
            "independent_test_opened": registry["independent_test_opened"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_h5() if args.freeze else verify_h5()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
