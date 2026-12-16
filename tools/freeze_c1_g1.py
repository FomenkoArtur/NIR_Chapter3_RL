"""Create and verify the C1 G1 train-only sanity source/seed freeze."""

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

HISTORICAL_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest.json"
HISTORICAL_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry.json"
REVISION2_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision2.json"
REVISION2_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry_revision2.json"
REVISION3_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision3.json"
REVISION3_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry_revision3.json"
REVISION4_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision4.json"
REVISION4_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry_revision4.json"
PREVIOUS_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision8.json"
PREVIOUS_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry_revision8.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision9.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_g1_seed_registry_revision9.json"
G0_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g0_manifest_revision2.json"
G0_REGISTRY_PATH = ROOT / "diagnostics" / "c1_g0_seed_registry_revision2.json"
G0_RESULT_PATH = ROOT / "diagnostics" / "c1_g0_qualification_result.json"
G1_SCREEN_PATH = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity.json"
G1_REVISION3_PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity_revision3.json"
G1_REVISION4_PARITY_PATH = ROOT / "diagnostics" / "c1_g1_interface_parity_revision4.json"
PREVIOUS_PRECHECK_PATH = ROOT / "diagnostics" / "c1_g1_baseline_precheck.json"
PRECHECK_PATH = ROOT / "diagnostics" / "c1_g1_baseline_precheck_revision7.json"
OVERFIT_PATH = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
FAMILY_PATH = ROOT / "diagnostics" / "c1_g1_family_result.json"
DAGGER_PATH = ROOT / "diagnostics" / "c1_g1_dagger_result.json"
FINAL_PATH = ROOT / "diagnostics" / "c1_g1_sanity_result.json"
RUN_DIR = ROOT / "checkpoints" / "c1_g1_sanity_seed165003000"
RUN2_DIR = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001"
RUN1_FAILURE_PATH = ROOT / "diagnostics" / "c1_g1_sanity_run1_technical_failure.json"
RUN1_UPDATE_DIR = RUN_DIR / "overfit_updates"
G1_PRECHECK_PATH = ROOT / "diagnostics" / "c1_g1_baseline_precheck_revision7.json"
FROZEN_INPUTS = (
    "plant_c1.py", "c1_g0.py", "c1_g1_protocol.py", "c1_rollouts.py",
    "c1_controllers.py", "c1_experts.py", "c1_tuning.py", "c1_evaluation.py",
    "c1_training.py", "c1_policy.py", "tools/freeze_c1_g1.py",
    "tools/run_c1_g1_sanity.py", "ensemble/acceptance/test_c1_control.py",
    "ensemble/acceptance/test_c1_g0_protocol.py", "ensemble/acceptance/test_c1_g1_sanity.py",
    "docs/PREREGISTRATION_C1.md", "docs/PREREGISTRATION_C1_AMENDMENT_1.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_2.md", "docs/PREREGISTRATION_C1_AMENDMENT_3.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_4.md", "docs/PREREGISTRATION_C1_AMENDMENT_5.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_6.md", "docs/PREREGISTRATION_C1_AMENDMENT_7.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_8.md", "docs/PREREGISTRATION_C1_AMENDMENT_9.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_10.md", "docs/PREREGISTRATION_C1_AMENDMENT_11.md",
    "docs/C1_G0_BASELINE_QUALIFICATION.md", "docs/C1_G1_TRAIN_SCREEN.md",
    "diagnostics/c1_g0_manifest_revision2.json",
    "diagnostics/c1_g0_seed_registry_revision2.json",
    "diagnostics/c1_g0_qualification_result.json",
    "diagnostics/c1_g1_sanity_manifest.json", "diagnostics/c1_g1_seed_registry.json",
    "diagnostics/c1_g1_sanity_manifest_revision2.json",
    "diagnostics/c1_g1_seed_registry_revision2.json",
    "diagnostics/c1_g1_sanity_manifest_revision3.json",
    "diagnostics/c1_g1_seed_registry_revision3.json",
    "diagnostics/c1_g1_sanity_manifest_revision4.json",
    "diagnostics/c1_g1_seed_registry_revision4.json",
    "diagnostics/c1_g1_sanity_manifest_revision5.json",
    "diagnostics/c1_g1_seed_registry_revision5.json",
    "diagnostics/c1_g1_sanity_manifest_revision6.json",
    "diagnostics/c1_g1_seed_registry_revision6.json",
    "diagnostics/c1_g1_sanity_manifest_revision7.json",
    "diagnostics/c1_g1_seed_registry_revision7.json",
    "diagnostics/c1_g1_sanity_manifest_revision8.json",
    "diagnostics/c1_g1_seed_registry_revision8.json",
    "diagnostics/c1_g1_baseline_precheck.json",
    "diagnostics/c1_g1_baseline_precheck_revision7.json",
    "diagnostics/c1_g1_sanity_run1_technical_failure.json",
    "diagnostics/c1_g1_train_profile_screen.json",
    "diagnostics/c1_g1_interface_parity.json",
    "diagnostics/c1_g1_interface_parity_revision3.json",
    "diagnostics/c1_g1_interface_parity_revision4.json",
) + tuple(f"diagnostics/c1_g1_profile_tuning/profile_{index:03d}.json"
          for index in range(G1.PROFILE_COUNT)) + tuple(
    f"checkpoints/c1_g1_sanity_seed165003000/overfit_updates/update_{update:06d}.json"
    for update in range(1, 101)
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_create_only(path, payload):
    return G0.atomic_write_json(path, payload, create_only=True)


def _validate_g0_pass():
    if not G0_MANIFEST_PATH.is_file() or not G0_REGISTRY_PATH.is_file() or not G0_RESULT_PATH.is_file():
        raise FileNotFoundError("completed C1 G0 provenance files are required")
    manifest_hash = _sha256(G0_MANIFEST_PATH)
    registry = _read(G0_REGISTRY_PATH)
    result = _read(G0_RESULT_PATH)
    if (registry.get("manifest_sha256") != manifest_hash
            or registry.get("seed_block_status") != "consumed"
            or registry.get("attempt_status") != "COMPLETED"
            or registry.get("evaluation_profile_rows_saved") != G0.PROFILE_COUNT
            or result.get("manifest_sha256") != manifest_hash):
        raise ValueError("C1 G0 registry/result provenance is not complete and consumed")
    G1.validate_g0_pass(result)
    return manifest_hash, registry, result


def current_frozen_files():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("C1 G1 frozen input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"C1 G1 freeze inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def freeze_g1_resume():
    G1.validate_seed_blocks()
    g0_hash, g0_registry, g0_result = _validate_g0_pass()
    if MANIFEST_PATH.is_file() and REGISTRY_PATH.is_file():
        return {"status": "C1_G1_RESUME_FREEZE_EXISTS",
                "manifest_sha256": _sha256(MANIFEST_PATH), "registry": str(REGISTRY_PATH)}
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists():
        raise FileExistsError("partial C1 G1 revision-8 freeze exists; inspect before proceeding")
    if not PREVIOUS_MANIFEST_PATH.is_file() or not PREVIOUS_REGISTRY_PATH.is_file():
        raise FileNotFoundError("the revision-7 G1 manifest/registry are required as history")
    previous_manifest_hash = _sha256(PREVIOUS_MANIFEST_PATH)
    previous_registry = _read(PREVIOUS_REGISTRY_PATH)
    old_sanity_status = previous_registry.get("sanity_evaluation_seed_status")
    if (previous_registry.get("manifest_sha256") != previous_manifest_hash
            or previous_registry.get("attempt_status") != "RUNNING"
            or previous_registry.get("attempt_count") != 1
            or previous_registry.get("parity_status") != "PASS"
            or previous_registry.get("parity_seed_status") != "consumed"
            or previous_registry.get("baseline_screen_status") != "PASS"
            or old_sanity_status != "consumed"
            or previous_registry.get("learner_update_started") is not False
            or previous_registry.get("run1_training_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous_registry.get("run1_updates_completed") != 100
            or previous_registry.get("run2_training_status") != "RESERVED"
            or previous_registry.get("run2_initialization_seed") != G1.SANITY_INITIALIZATION_SEED
            or previous_registry.get("independent_test_opened") is not False):
        raise RuntimeError("previous G1 state is not the expected run-1 failure/run-2 reserved state")
    if (previous_registry.get("stage") != "run2_pre_run_freeze_pending"
            or previous_registry.get("attempt_status") != "RUNNING"):
        raise RuntimeError("previous G1 state is not the expected pending run-2 reservation")
    if OVERFIT_PATH.exists() or FAMILY_PATH.exists() \
            or DAGGER_PATH.exists() or FINAL_PATH.exists():
        raise RuntimeError("C1 G1 learner outcomes exist; run-2 retry freeze is no longer applicable")
    if RUN_DIR.exists() and any(RUN_DIR.rglob("*.pt")):
        raise RuntimeError("run-1 checkpoint exists; do not classify it as the recorded serialization failure")
    if RUN2_DIR.exists() and any(RUN2_DIR.rglob("*.pt")):
        raise RuntimeError("run-2 checkpoint exists before its pre-run freeze")
    failure = _read(RUN1_FAILURE_PATH)
    if (failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or failure.get("updates_completed") != 100
            or failure.get("checkpoint_write", {}).get("saved") is not False):
        raise ValueError("run-1 technical failure record is incomplete or inconsistent")
    precheck = _read(G1_PRECHECK_PATH)
    if precheck.get("status") != "PASS":
        raise ValueError("run-2 continuation requires the completed train-only baseline precheck PASS")
    update_records = []
    for update in range(1, 101):
        path = RUN1_UPDATE_DIR / f"update_{update:06d}.json"
        record = _read(path)
        if (record.get("stage") != "overfit" or record.get("update") != update
                or record.get("seed") != 165_003_000
                or record.get("dataset_sha256")
                != failure.get("latest_update", {}).get("dataset_sha256")):
            raise ValueError(f"run-1 update record {update} fails seed/dataset provenance")
        update_records.append(record)
    final_update = update_records[-1]
    if (final_update.get("train_loss") != failure.get("latest_update", {}).get("train_loss")
            or final_update.get("source_manifest_sha256")
            != failure.get("latest_update", {}).get("source_manifest_sha256")):
        raise ValueError("run-1 failure JSON does not match the final atomic update record")
    if not HISTORICAL_MANIFEST_PATH.is_file() or not HISTORICAL_REGISTRY_PATH.is_file():
        raise FileNotFoundError("original G1 manifest/registry history is missing")
    screen = _read(G1_SCREEN_PATH)
    parity = _read(G1_REVISION4_PARITY_PATH)
    precheck = _read(G1_PRECHECK_PATH)
    selected = screen.get("selected_hard_profiles", [])
    expected_precheck_fingerprints = [screen["profiles"][index]["profile_sha256"] for index in selected]
    expected_precheck_blocks = {
        "overfit": G1.SEED_BLOCKS["overfit_evaluation_noise"],
        "family": G1.SEED_BLOCKS["family_evaluation_noise"],
        "dagger": G1.SEED_BLOCKS["dagger_evaluation_noise"],
    }
    if (screen.get("status") != "PASS"
            or len(screen.get("selected_hard_profiles", [])) != G1.SELECTED_HARD_PROFILES
            or screen.get("selected_hard_profiles") != previous_registry.get("selected_hard_profiles")
            or len(screen.get("profiles", [])) != G1.PROFILE_COUNT
            or precheck.get("active_group") is not None
            or set(precheck.get("groups", {})) != {"overfit", "family", "dagger"}
            or any(value.get("status") != "PASS" for value in precheck["groups"].values())
            or precheck.get("profile_fingerprints") != expected_precheck_fingerprints
            or precheck.get("evaluation_seed_blocks") != expected_precheck_blocks
            or parity.get("status") != "PASS"
            or parity.get("max_command_difference", float("inf")) > 1e-6
            or parity.get("iae_difference", float("inf")) > 1e-6
            or previous_registry.get("revision4_parity_sha256") != _sha256(G1_REVISION4_PARITY_PATH)):
        raise ValueError("G1 screen/parity/precheck evidence is not eligible for run-2 continuation")
    for row in screen["profiles"]:
        index = int(row["profile_index"])
        fit_path = ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{index:03d}.json"
        fit = _read(fit_path)
        if (fit.get("profile_sha256") != row.get("profile_sha256")
                or fit.get("switch_sha256") != row.get("switch_sha256")):
            raise ValueError(f"G1 baseline screen fit/profile provenance mismatch at index {index}")
    files = current_frozen_files()
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists():
        raise FileExistsError("C1 G1 revision-8 freeze already exists; refusing to overwrite")
    manifest = {
        "schema": "c1-g1-train-only-freeze-v8-resume",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_commit": "ca32771aac5b287c945b8fc8b3b685226b797160",
        "files": files,
        "seed_blocks": G1.SEED_BLOCKS,
        "g0_manifest_sha256": g0_hash,
        "previous_g1_manifest_sha256": previous_manifest_hash,
        "previous_g1_registry_sha256": _sha256(PREVIOUS_REGISTRY_PATH),
        "historical_g1_manifest_sha256": _sha256(HISTORICAL_MANIFEST_PATH),
        "historical_g1_registry_sha256": _sha256(HISTORICAL_REGISTRY_PATH),
        "baseline_screen_sha256": _sha256(G1_SCREEN_PATH),
        "revision4_pid_parity_sha256": _sha256(G1_REVISION4_PARITY_PATH),
        "previous_precheck_journal_sha256": _sha256(PREVIOUS_PRECHECK_PATH),
        "g0_result_status": g0_result["status"],
        "g0_ratio_of_means": g0_result["g0_comparison"]["ratio_of_means_fixed_over_profile_tuned"],
        "g0_lcb95": g0_result["g0_comparison"]["profile_cluster_bootstrap_one_sided_95_lcb"],
        "g0_evaluation_rows": int(g0_registry["evaluation_profile_rows_saved"]),
    }
    manifest_hash = _write_create_only(MANIFEST_PATH, manifest)
    registry = {
        "schema": "c1-g1-train-only-registry-v8-resume",
        "attempt_id": previous_registry["attempt_id"],
        "manifest_sha256": manifest_hash,
        "g0_manifest_sha256": g0_hash,
        "seed_blocks": G1.SEED_BLOCKS,
        "seed_block_status": "reserved",
        "attempt_status": "RUNNING",
        "attempt_count": 1,
        "baseline_screen_status": "PASS",
        "parity_status": "PASS",
        "screen_seed_status": "consumed",
        "revision3_parity_status": "PASS",
        "revision3_parity_sha256": _sha256(G1_REVISION3_PARITY_PATH),
        "revision3_parity_seed_status": "consumed",
        "revision3_parity_seed_block": G1.SEED_BLOCKS["revision3_interface_parity_noise"],
        "revision4_parity_status": "PASS",
        "revision4_parity_sha256": _sha256(G1_REVISION4_PARITY_PATH),
        "revision4_parity_seed_status": "consumed",
        "revision4_parity_seed_block": G1.SEED_BLOCKS["interface_parity_noise"],
        "superseded_parity_seed_block": G1.SEED_BLOCKS["superseded_interface_parity_noise"],
        "parity_seed_status": "consumed",
        "superseded_eval_seed_blocks_without_metrics": {
            "overfit": G1.SEED_BLOCKS["superseded_overfit_eval_closed_without_metrics"],
            "family": G1.SEED_BLOCKS["superseded_family_eval_closed_without_metrics"],
            "dagger": G1.SEED_BLOCKS["superseded_dagger_eval_closed_without_metrics"],
        },
        "revision4_eval_seed_blocks_without_metrics": {
            "overfit": G1.SEED_BLOCKS["revision4_overfit_eval_closed_without_metrics"],
            "family": G1.SEED_BLOCKS["revision4_family_eval_closed_without_metrics"],
            "dagger": G1.SEED_BLOCKS["revision4_dagger_eval_closed_without_metrics"],
        },
        "revision6_eval_seed_blocks_without_metrics": {
            "overfit": G1.SEED_BLOCKS["revision6_overfit_eval_closed_without_metrics"],
            "family": G1.SEED_BLOCKS["revision6_family_eval_closed_without_metrics"],
            "dagger": G1.SEED_BLOCKS["revision6_dagger_eval_closed_without_metrics"],
        },
        "run1_training_status": "NOT EVALUATED / TECHNICAL FAILURE",
        "run1_updates_completed": 100,
        "run1_initialization_seed": G1.RUN1_SANITY_INITIALIZATION_SEED,
        "run1_demo_noise_block": G1.SEED_BLOCKS["run1_overfit_demonstration_noise_consumed"],
        "run1_failure_record_sha256": _sha256(RUN1_FAILURE_PATH),
        "run1_update_record_count": 100,
        "training_runs_used": 1,
        "training_runs_maximum": 3,
        "run2_training_status": "RESERVED",
        "run2_initialization_seed": G1.SANITY_INITIALIZATION_SEED,
        "run2_demo_noise_block": G1.SEED_BLOCKS["overfit_demonstration_noise"],
        "remaining_main_training_seed": G1.SEED_BLOCKS["main_training_run_seeds"],
        "sanity_evaluation_seed_status": "consumed",
        "paired_evaluation_noise_reuse_from_precheck": True,
        "learner_update_started": False,
        "learner_status": "RUN2_RESERVED",
        "stage": "run2_pre_run_freeze_pending",
        "previous_precheck_journal_sha256": _sha256(PREVIOUS_PRECHECK_PATH),
        "independent_test_opened": False,
        "selected_hard_profiles": screen["selected_hard_profiles"],
        "screen_sha256": _sha256(G1_SCREEN_PATH),
        "resumes_manifest_sha256": previous_manifest_hash,
        "resumes_registry_sha256": _sha256(PREVIOUS_REGISTRY_PATH),
        "historical_manifest_sha256": _sha256(HISTORICAL_MANIFEST_PATH),
        "historical_registry_sha256": _sha256(HISTORICAL_REGISTRY_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_create_only(REGISTRY_PATH, registry)
    return {"status": "C1_G1_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "registry": str(REGISTRY_PATH), "g0_status": g0_result["status"]}


def verify_g1_freeze():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("C1 G1 create-only manifest and reserved registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current_files = current_frozen_files()
    changed = [name for name in FROZEN_INPUTS if manifest.get("files", {}).get(name) != current_files[name]]
    if changed:
        raise ValueError(f"C1 G1 frozen inputs changed: {changed}")
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("seed_block_status") != "reserved"
            or registry.get("attempt_status") not in {"NOT_STARTED", "RUNNING"}
            or registry.get("baseline_screen_status") != "PASS"
            or registry.get("parity_status") != "PASS"
            or registry.get("parity_seed_status") != "consumed"
            or registry.get("sanity_evaluation_seed_status") != "consumed"
            or registry.get("paired_evaluation_noise_reuse_from_precheck") is not True
            or registry.get("learner_update_started") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("C1 G1 registry is not in its reserved pre-learner state")
    _validate_g0_pass()
    return {"status": "C1_G1_RESUME_FREEZE_PASS",
            "manifest_sha256": _sha256(MANIFEST_PATH),
            "seed_block_status": registry["seed_block_status"],
            "attempt_status": registry["attempt_status"],
            "independent_test_opened": registry["independent_test_opened"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze", action="store_true",
                         help="freeze revision 2 after G0 PASS and train-only baseline/parity evidence")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_g1_resume() if args.freeze else verify_g1_freeze()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
