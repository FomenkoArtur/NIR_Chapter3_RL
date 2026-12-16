"""Freeze a same-run H8 continuation from completed DAgger round 2."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_h8_protocol as H8
import c1_h8_training as H8Training
import c1_training as Training

BASE_MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest.json"
BASE_REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry.json"
BASE_FAILURE_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "result.json"
PREVIOUS_RESUME_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result.json"
RESUME2_MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest_revision2.json"
RESUME2_REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry_revision2.json"
RESUME3_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision3.json"
RESUME3_MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest_revision3.json"
RESUME3_REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry_revision3.json"
PREVIOUS_MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest_revision5.json"
PREVIOUS_REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry_revision5.json"
PREVIOUS_RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision5.json"
MANIFEST_PATH = ROOT / "diagnostics" / "c1_h8_manifest_revision6.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h8_seed_registry_revision6.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8"
DATA_DIR = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8"
FAMILY_DATA = DATA_DIR / "family_bc_scenario_dataset.npz"
FAMILY_CHECKPOINT = RUN_DIR / "h8_family_bc_latest.pt"
DAGGER_DATA = [DATA_DIR / f"dagger_round_{i}_dataset.npz" for i in (1, 2, 3)]
DAGGER_CHECKPOINTS = [RUN_DIR / f"h8_dagger_{i}_latest.pt" for i in (1, 2)]
BALANCED_DATA = [DATA_DIR / f"scenario_balanced_round_{i}.npz" for i in (1, 2)]
BALANCED_STATS = [DATA_DIR / f"scenario_balanced_round_{i}.json" for i in (1, 2)]
BALANCED3 = DATA_DIR / "scenario_balanced_round_3.npz"
BALANCED3_STATS = DATA_DIR / "scenario_balanced_round_3.json"
RESUMED_RESULT = DATA_DIR / "resumed_result_revision6.json"

FROZEN_INPUTS = (
    "c1_h8_protocol.py", "c1_h8_training.py", "c1_h7_protocol.py", "c1_h6_protocol.py",
    "c1_g0.py", "c1_training.py", "c1_rollouts.py", "c1_controllers.py",
    "c1_experts.py", "c1_tuning.py", "c1_evaluation.py", "c1_policy.py", "plant_c1.py",
    "tools/freeze_c1_h8.py", "tools/freeze_c1_h8_resume.py", "tools/run_c1_h8.py",
    "tools/run_c1_h8_resume.py",
    "ensemble/acceptance/test_c1_h8.py", "ensemble/acceptance/test_c1_h8_training.py",
    "ensemble/acceptance/test_c1_h8_resume.py",
    "docs/PREREGISTRATION_C1_AMENDMENT_39_H8_SCENARIO_AWARE_DAGGER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_40_H8_SAMPLER_SEED_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_41_H8_ROUND3_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_42_H8_REGISTRY_DAGGER_HASHES.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_43_H8_BALANCED_DATA_RESUME.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_44_H8_DETERMINISTIC_RECONSTRUCTION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_45_H8_SEED_USAGE_CORRECTION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_46_H8_LAYERED_STOP_CORRECTION.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_47_H8_RESUME_LOADER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_48_H8_RESUME_DATA_LOADER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_49_H8_BALANCED_DATA_LOADER.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_50_H8_RESUME_LOADER_ERROR.md",
    "docs/PREREGISTRATION_C1_AMENDMENT_51_H8_BALANCED_HASH_BINDING.md",
    "docs/C1_H6_FAILURE_DIAGNOSIS.md", "docs/C1_H6_EVAL_RECOVERY_RESULT.md",
    "docs/C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md",
    "diagnostics/c1_h8_manifest.json", "diagnostics/c1_h8_seed_registry.json",
    "diagnostics/c1_h8_manifest_revision2.json", "diagnostics/c1_h8_seed_registry_revision2.json",
    "diagnostics/c1_h8_manifest_revision3.json", "diagnostics/c1_h8_seed_registry_revision3.json",
    "diagnostics/c1_h8_manifest_revision4.json", "diagnostics/c1_h8_seed_registry_revision4.json",
    "diagnostics/c1_h8_manifest_revision5.json", "diagnostics/c1_h8_seed_registry_revision5.json",
    "diagnostics/c1_h8_scenario_aware_run8/result.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision3.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision4.json",
    "diagnostics/c1_h8_scenario_aware_run8/resumed_result_revision5.json",
    "diagnostics/c1_h8_scenario_aware_run8/family_bc_scenario_dataset.npz",
    "diagnostics/c1_h8_scenario_aware_run8/dagger_round_1_dataset.npz",
    "diagnostics/c1_h8_scenario_aware_run8/dagger_round_2_dataset.npz",
    "diagnostics/c1_h8_scenario_aware_run8/dagger_round_3_dataset.npz",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_1.npz",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_1.json",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_2.npz",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_2.json",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_3.npz",
    "diagnostics/c1_h8_scenario_aware_run8/scenario_balanced_round_3.json",
    "checkpoints/c1_h8_scenario_aware_run8/h8_family_bc_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_1_latest.pt",
    "checkpoints/c1_h8_scenario_aware_run8/h8_dagger_2_latest.pt",
    "checkpoints/c1_g1_sanity_seed165003001/overfit_latest.pt",
    "checkpoints/c1_h5_dagger_recovery_run5/h6_recover_dagger_3_latest.pt",
    "checkpoints/c1_h6_family_bc_dagger_run6/h6_dagger_3_latest.pt",
    "checkpoints/c1_h7_balanced_dagger_run7/h7_family_bc_latest.pt",
)
FROZEN_INPUTS += tuple(f"diagnostics/c1_g1_profile_tuning/profile_{i:03d}.json"
                        for i in range(8))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h8_scenario_aware_run8/h8_family_bc_updates/update_{update:06d}.json"
    for update in range(1, H8.BC_UPDATES + 1))
FROZEN_INPUTS += tuple(
    f"checkpoints/c1_h8_scenario_aware_run8/h8_dagger_{round_index}_updates/update_{update:06d}.json"
    for round_index in (1, 2) for update in range(1, H8.DAGGER_UPDATES_PER_ROUND + 1))


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_dataset(path, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".npz", dir=path.parent)
    os.close(descriptor)
    try:
        with open(temporary, "wb") as stream:
            np.savez_compressed(stream, **{key: getattr(dataset, key) for key in (
                "history", "action_target", "parameter_target", "parameter_mask",
                "class_target", "quiet_mask", "profile_index", "scenario_id")})
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return _sha256(path)


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index", "scenario_id")})
    dataset.validate()
    return dataset


def _inputs():
    if len(FROZEN_INPUTS) != len(set(FROZEN_INPUTS)):
        raise ValueError("H8 resume input list contains duplicate paths")
    missing = [name for name in FROZEN_INPUTS if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"H8 resume inputs are missing: {missing}")
    return {name: _sha256(ROOT / name) for name in FROZEN_INPUTS}


def _validate_h8_state():
    H8.validate_seed_blocks()
    base_manifest, base_registry = _read(BASE_MANIFEST), _read(BASE_REGISTRY)
    resume2_manifest, resume2_registry = _read(RESUME2_MANIFEST), _read(RESUME2_REGISTRY)
    resume3_manifest, resume3_registry = _read(RESUME3_MANIFEST), _read(RESUME3_REGISTRY)
    previous_manifest, previous_registry = _read(PREVIOUS_MANIFEST), _read(PREVIOUS_REGISTRY)
    initial_failure = _read(BASE_FAILURE_RESULT)
    resume2_failure = _read(PREVIOUS_RESUME_RESULT)
    resume3_failure = _read(RESUME3_RESULT)
    latest_failure = _read(PREVIOUS_RESULT)
    family = _load_dataset(FAMILY_DATA)
    if (base_registry.get("manifest_sha256") != _sha256(BASE_MANIFEST)
            or base_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or base_registry.get("run_count") != 1
            or base_registry.get("completed_dagger_rounds") != 2
            or base_registry.get("validation_opened") is not False
            or base_registry.get("independent_test_opened") is not False
            or initial_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "BALANCED_SAMPLER_SEEDS" not in str(initial_failure.get("traceback"))
            or resume2_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "round 1 data provenance mismatch" not in str(resume2_failure.get("error"))):
        raise RuntimeError("H8 run-8 technical stop/registry state is inconsistent")
    if (resume2_registry.get("manifest_sha256") != _sha256(RESUME2_MANIFEST)
            or resume2_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume2_registry.get("run_count") != 1
            or resume2_registry.get("completed_dagger_rounds") != 2
            or resume2_registry.get("validation_opened") is not False
            or resume2_registry.get("independent_test_opened") is not False
            or previous_registry.get("manifest_sha256") != _sha256(PREVIOUS_MANIFEST)
            or previous_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous_registry.get("run_count") != 1
            or previous_registry.get("completed_dagger_rounds") != 2
            or previous_registry.get("validation_opened") is not False
            or previous_registry.get("independent_test_opened") is not False):
        raise RuntimeError("H8 resume revision-2/3 technical-state registries do not match frozen records")
    if (resume3_registry.get("manifest_sha256") != _sha256(RESUME3_MANIFEST)
            or resume3_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or resume3_registry.get("run_count") != 1
            or resume3_registry.get("completed_dagger_rounds") != 2
            or resume3_registry.get("validation_opened") is not False
            or resume3_registry.get("independent_test_opened") is not False
            or resume3_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "_atomic_dataset" not in str(resume3_failure.get("traceback"))):
        raise RuntimeError("H8 revision-3 persistence technical record is inconsistent")
    if (previous_registry.get("manifest_sha256") != _sha256(PREVIOUS_MANIFEST)
            or previous_registry.get("run_status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or previous_registry.get("run_count") != 1
            or previous_registry.get("completed_dagger_rounds") != 2
            or previous_registry.get("validation_opened") is not False
            or previous_registry.get("independent_test_opened") is not False
            or latest_failure.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or "balanced3_sha" not in str(latest_failure.get("traceback"))):
        raise RuntimeError("H8 revision-5 balanced-hash technical record is inconsistent")
    family_checkpoint = torch.load(FAMILY_CHECKPOINT, map_location="cpu", weights_only=False)
    if (family_checkpoint.get("update") != H8.BC_UPDATES
            or family_checkpoint.get("seed") != H8.RUN_SEED
            or family_checkpoint.get("dataset_sha256") != Training.sequence_dataset_sha256(family)
            or family_checkpoint.get("dataset_sha256") != base_registry.get("family_bc_dataset_sha256")
            or family_checkpoint.get("source_hashes") != base_manifest.get("files")
            or base_registry.get("family_bc_collection_status") != "SAVED"
            or base_registry.get("family_bc_dataset_file_sha256") != _sha256(FAMILY_DATA)):
        raise ValueError("H8 family-BC dataset/checkpoint provenance mismatch")
    third_round_start = H8.DAGGER_ROLLOUT_NOISE_START + 2 * H8.PROFILE_COUNT * H8.SCENARIO_COUNT * H8.NOISE_REPEATS
    third_round_stop = third_round_start + H8.PROFILE_COUNT * H8.SCENARIO_COUNT * H8.NOISE_REPEATS - 1
    if (base_registry.get("active_dagger_round") is not None
            or base_registry.get("completed_dagger_rounds") != 2
            or base_registry.get("dagger_rollout_seed_status") != "consumed"
            or base_registry.get("active_rollout_seed_block") != [third_round_start, third_round_stop]
            or base_registry.get("dagger_round_3_dataset_file_sha256") != _sha256(DAGGER_DATA[2])
            or base_registry.get("validation_opened") is not False):
        raise RuntimeError("H8 technical stop is not at DAgger-3 balanced-sampler stage")
    for index in range(2):
        balanced = _load_dataset(BALANCED_DATA[index])
        stats = _read(BALANCED_STATS[index])
        dagger = _load_dataset(DAGGER_DATA[index])
        checkpoint = torch.load(DAGGER_CHECKPOINTS[index], map_location="cpu", weights_only=False)
        if (stats.get("sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[index]
                or stats.get("balanced_file_sha256") != _sha256(BALANCED_DATA[index])
                or stats.get("balanced_dataset_sha256") != Training.sequence_dataset_sha256(balanced)
                or base_registry.get(f"dagger_round_{index + 1}_dataset_file_sha256") != _sha256(DAGGER_DATA[index])
                or base_registry.get(f"dagger_round_{index + 1}_dataset_sha256")
                != Training.sequence_dataset_sha256(dagger)
                or checkpoint.get("update") != H8.DAGGER_UPDATES_PER_ROUND
                or checkpoint.get("seed") != H8.DAGGER_UPDATE_SEEDS[index]
                or checkpoint.get("source_hashes") != base_manifest.get("files")):
            raise ValueError(f"H8 completed DAgger round {index + 1} provenance mismatch")
    dagger3 = _load_dataset(DAGGER_DATA[2])
    dagger_pool = Training.concatenate_datasets(*[_load_dataset(path) for path in DAGGER_DATA])
    if base_registry.get("dagger_round_3_dataset_sha256") != Training.sequence_dataset_sha256(dagger3):
        raise ValueError("H8 round-3 rollout dataset content hash mismatch")
    if BALANCED3.exists() != BALANCED3_STATS.exists():
        raise RuntimeError("H8 round-3 balanced dataset/statistics are only partially saved")
    if BALANCED3.exists():
        balanced3 = _load_dataset(BALANCED3)
        stats3 = _read(BALANCED3_STATS)
        if (stats3.get("sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[2]
                or stats3.get("balanced_file_sha256") != _sha256(BALANCED3)
                or stats3.get("balanced_dataset_sha256")
                != Training.sequence_dataset_sha256(balanced3)
                or stats3.get("family_dataset_sha256") != Training.sequence_dataset_sha256(family)
                or stats3.get("dagger_pool_dataset_sha256")
                != Training.sequence_dataset_sha256(dagger_pool)):
            raise ValueError("H8 deterministically reconstructed round-3 dataset provenance mismatch")
    if (RUN_DIR / "h8_dagger_3_latest.pt").exists():
        raise RuntimeError("H8 DAgger-3 state differs from the technical failure record")
    return base_manifest, base_registry, latest_failure, family


def freeze_resume():
    if MANIFEST_PATH.exists() or REGISTRY_PATH.exists() or RESUMED_RESULT.exists():
        raise FileExistsError("H8 revision-2 resume outputs already exist")
    base_manifest, base_registry, failure, family = _validate_h8_state()
    dagger3 = _load_dataset(DAGGER_DATA[2])
    dagger_pool = Training.concatenate_datasets(*[_load_dataset(path) for path in DAGGER_DATA])
    if BALANCED3.exists():
        balanced3 = _load_dataset(BALANCED3)
        balanced3_stats = _read(BALANCED3_STATS)
    else:
        balanced3, balanced3_stats = H8Training.scenario_balanced_replay(
            family, dagger_pool, seed=H8.BALANCED_SAMPLER_SEEDS[2])
        balanced3_file_sha256 = _atomic_dataset(BALANCED3, balanced3)
        balanced3_stats.update({
            "balanced_file_sha256": balanced3_file_sha256,
            "balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced3),
            "sampler_seed": H8.BALANCED_SAMPLER_SEEDS[2],
            "family_dataset_sha256": Training.sequence_dataset_sha256(family),
            "dagger_pool_dataset_sha256": Training.sequence_dataset_sha256(dagger_pool),
            "sampler_seed_reconstruction": "same registered seed; deterministic from saved run-8 data",
        })
        G0.atomic_write_json(BALANCED3_STATS, balanced3_stats, create_only=True)
    if (balanced3_stats.get("sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[2]
            or balanced3_stats.get("balanced_file_sha256") != _sha256(BALANCED3)
            or balanced3_stats.get("balanced_dataset_sha256")
            != Training.sequence_dataset_sha256(balanced3)
            or balanced3_stats.get("family_dataset_sha256")
            != Training.sequence_dataset_sha256(family)
            or balanced3_stats.get("dagger_pool_dataset_sha256")
            != Training.sequence_dataset_sha256(dagger_pool)):
        raise ValueError("H8 reconstructed balanced replay does not match frozen sources/seed")
    hashes = _inputs()
    manifest = {
        "schema": "c1-h8-scenario-aware-dagger-resume-v4",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "base_manifest_sha256": _sha256(BASE_MANIFEST),
        "base_registry_sha256": _sha256(BASE_REGISTRY),
        "run1_technical_failure_sha256": _sha256(PREVIOUS_RESULT),
        "files": hashes,
        "seed_blocks": H8.SEED_BLOCKS,
        "run_id": H8.RUN_ID,
        "completed_updates": H8.BC_UPDATES + 2 * H8.DAGGER_UPDATES_PER_ROUND,
        "dagger_round_3_balanced_sampler_seed": H8.BALANCED_SAMPLER_SEEDS[2],
        "dagger_round_3_balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced3),
        "dagger_round_3_balanced_dataset_file_sha256": _sha256(BALANCED3),
        "dagger_round_3_optimizer_seed": H8.DAGGER_UPDATE_SEEDS[2],
        "validation_opened": False,
        "independent_test_opened": False,
    }
    manifest_hash = G0.atomic_write_json(MANIFEST_PATH, manifest, create_only=True)
    registry = {
        "schema": "c1-h8-scenario-aware-dagger-registry-v4-resume",
        "run_id": "C1-H8-scenario-aware-balanced-DAgger-run8",
        "manifest_sha256": manifest_hash,
        "seed_blocks": H8.SEED_BLOCKS,
        "seed_block_status": "in_progress",
        "run_status": "RUNNING",
        "run_count": 1,
        "max_runs": 1,
        "family_bc_status": "COMPLETED",
        "family_bc_updates_completed": H8.BC_UPDATES,
        "family_bc_dataset_sha256": Training.sequence_dataset_sha256(family),
        "family_bc_dataset_file_sha256": _sha256(FAMILY_DATA),
        "completed_dagger_rounds": 2,
        "dagger_round_1_status": "COMPLETE",
        "dagger_round_1_dataset_file_sha256": base_registry["dagger_round_1_dataset_file_sha256"],
        "dagger_round_1_dataset_sha256": base_registry["dagger_round_1_dataset_sha256"],
        "dagger_round_2_status": "COMPLETE",
        "dagger_round_2_dataset_file_sha256": base_registry["dagger_round_2_dataset_file_sha256"],
        "dagger_round_2_dataset_sha256": base_registry["dagger_round_2_dataset_sha256"],
        "dagger_round_3_dataset_file_sha256": _sha256(DAGGER_DATA[2]),
        "dagger_round_3_dataset_sha256": Training.sequence_dataset_sha256(dagger3),
        "dagger_round_3_status": "DATA_SAVED / BALANCED_SAVED / UPDATE_NOT_STARTED",
        "dagger_round_3_balanced_sampler_seed": H8.BALANCED_SAMPLER_SEEDS[2],
        "dagger_round_3_balanced_sampler_seed_status": "CONSUMED_BY_DETERMINISTIC_RECONSTRUCTION",
        "dagger_round_3_balanced_dataset_sha256": Training.sequence_dataset_sha256(balanced3),
        "dagger_round_3_balanced_dataset_file_sha256": _sha256(BALANCED3),
        "balanced_sampler_seed_status": "ROUND_1_2_CONSUMED; ROUND_3_RECONSTRUCTED",
        "remaining_dagger_update_seeds": [H8.DAGGER_UPDATE_SEEDS[2]],
        "validation_opened": False,
        "independent_test_opened": False,
        "previous_run_failure": failure["error"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(REGISTRY_PATH, registry, create_only=True)
    return {"status": "H8_RESUME_FREEZE_PASS", "manifest_sha256": manifest_hash,
            "completed_updates": manifest["completed_updates"], "run_count": 1,
            "holdout_opened": False}


def verify_resume():
    if not MANIFEST_PATH.is_file() or not REGISTRY_PATH.is_file():
        raise FileNotFoundError("H8 revision-2 resume manifest/registry are required")
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    current = _inputs()
    changed = [path for path in FROZEN_INPUTS if manifest.get("files", {}).get(path) != current[path]]
    if changed:
        raise ValueError(f"H8 resume source files changed: {changed}")
    _validate_h8_state()
    if (registry.get("manifest_sha256") != _sha256(MANIFEST_PATH)
            or registry.get("run_status") != "RUNNING"
            or registry.get("run_count") != 1
            or registry.get("completed_dagger_rounds") != 2
            or registry.get("dagger_round_3_status") != "DATA_SAVED / BALANCED_SAVED / UPDATE_NOT_STARTED"
            or registry.get("dagger_round_3_balanced_sampler_seed") != H8.BALANCED_SAMPLER_SEEDS[2]
            or registry.get("dagger_round_3_balanced_sampler_seed_status")
            != "CONSUMED_BY_DETERMINISTIC_RECONSTRUCTION"
            or registry.get("dagger_round_3_balanced_dataset_file_sha256") != _sha256(BALANCED3)
            or registry.get("dagger_round_3_balanced_dataset_sha256")
            != Training.sequence_dataset_sha256(_load_dataset(BALANCED3))
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H8 resume registry is not the expected same-run continuation state")
    return {"status": "H8_RESUME_VERIFY_PASS", "manifest_sha256": _sha256(MANIFEST_PATH),
            "completed_updates": manifest["completed_updates"], "run_count": registry["run_count"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze-resume", action="store_true")
    actions.add_argument("--verify-resume", action="store_true")
    args = parser.parse_args(argv)
    result = freeze_resume() if args.freeze_resume else verify_resume()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())