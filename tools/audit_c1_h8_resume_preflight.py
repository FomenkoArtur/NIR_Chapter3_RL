"""Read-only field-level audit of H8 run-8 resume state."""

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
import c1_h8_protocol as H8
import c1_training as Training

RUN_DIR = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8"
DATA_DIR = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8"
MANIFEST = ROOT / "diagnostics" / "c1_h8_manifest.json"
REGISTRY = ROOT / "diagnostics" / "c1_h8_seed_registry.json"
RESULT = DATA_DIR / "result.json"
OUT_MD = ROOT / "docs" / "C1_H8_RESUME_PREFLIGHT_DIAGNOSIS.md"
AUDIT_REVISION2_JSON = ROOT / "diagnostics" / "c1_h8_resume_preflight_audit_revision2.json"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset(path):
    with np.load(path, allow_pickle=False) as data:
        value = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index", "scenario_id")})
    value.validate()
    return Training.sequence_dataset_sha256(value)


def audit():
    H8.validate_seed_blocks()
    manifest, registry, result = _read(MANIFEST), _read(REGISTRY), _read(RESULT)
    resume2_registry = _read(ROOT / "diagnostics" / "c1_h8_seed_registry_revision2.json")
    resume3_registry = _read(ROOT / "diagnostics" / "c1_h8_seed_registry_revision3.json")
    initial_failure = _read(DATA_DIR / "result.json")
    resume2_failure = _read(DATA_DIR / "resumed_result.json")
    resume3_failure = _read(DATA_DIR / "resumed_result_revision3.json")
    third_start = (H8.DAGGER_ROLLOUT_NOISE_START
                   + 2 * H8.PROFILE_COUNT * H8.SCENARIO_COUNT * H8.NOISE_REPEATS)
    third_stop = third_start + H8.PROFILE_COUNT * H8.SCENARIO_COUNT * H8.NOISE_REPEATS - 1
    dagger_data = [DATA_DIR / f"dagger_round_{i}_dataset.npz" for i in (1, 2, 3)]
    checks = {
        "base_manifest_registry_hash": registry.get("manifest_sha256") == _sha256(MANIFEST),
        "base_run_status": registry.get("run_status") == "NOT EVALUATED / TECHNICAL FAILURE",
        "base_completed_rounds": registry.get("completed_dagger_rounds") == 2,
        "initial_failure_token": "BALANCED_SAMPLER_SEEDS" in str(initial_failure.get("traceback")),
        "resume2_failure_token": "round 1 data provenance mismatch" in str(resume2_failure.get("error")),
        "resume3_failure_token": "_atomic_dataset" in str(resume3_failure.get("traceback")),
        "resume2_manifest_registry_hash": resume2_registry.get("manifest_sha256")
            == _sha256(ROOT / "diagnostics" / "c1_h8_manifest_revision2.json"),
        "resume3_manifest_registry_hash": resume3_registry.get("manifest_sha256")
            == _sha256(ROOT / "diagnostics" / "c1_h8_manifest_revision3.json"),
        "resume2_technical_status": resume2_registry.get("run_status") == "NOT EVALUATED / TECHNICAL FAILURE",
        "resume3_technical_status": resume3_registry.get("run_status") == "NOT EVALUATED / TECHNICAL FAILURE",
        "resume2_rounds": resume2_registry.get("completed_dagger_rounds") == 2,
        "resume3_rounds": resume3_registry.get("completed_dagger_rounds") == 2,
    }
    return {
        "status": "READ_ONLY_DIAGNOSTIC",
        "validation_or_test_read": False,
        "optimizer_update_performed": False,
        "registry_manifest_hash_match": registry.get("manifest_sha256") == _sha256(MANIFEST),
        "resume_checks": checks,
        "failed_resume_checks": [name for name, passed in checks.items() if not passed],
        "base_run_status": registry.get("run_status"),
        "run_count": registry.get("run_count"),
        "completed_dagger_rounds": registry.get("completed_dagger_rounds"),
        "failure_status": result.get("status"),
        "failure_stage": result.get("stage"),
        "failure_error": result.get("error"),
        "dagger_rollout_seed_status": registry.get("dagger_rollout_seed_status"),
        "active_dagger_round": registry.get("active_dagger_round"),
        "active_rollout_seed_block": registry.get("active_rollout_seed_block"),
        "expected_round3_rollout_block": [third_start, third_stop],
        "round3_rollout_file_sha_match": registry.get("dagger_round_3_dataset_file_sha256")
            == _sha256(dagger_data[2]),
        "round3_rollout_content_sha_match": registry.get("dagger_round_3_dataset_sha256")
            == _dataset(dagger_data[2]),
        "round3_balanced_file_exists": (DATA_DIR / "scenario_balanced_round_3.npz").exists(),
        "round3_checkpoint_exists": (RUN_DIR / "h8_dagger_3_latest.pt").exists(),
        "round3_optimizer_seed": H8.DAGGER_UPDATE_SEEDS[2],
        "round3_balanced_sampler_seed": H8.BALANCED_SAMPLER_SEEDS[2],
        "base_manifest_sha256": _sha256(MANIFEST),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    lines = [
        "# C1 H8 run-8 resume preflight audit",
        "",
        "**Status:** read-only diagnostic; no plant rollout, optimizer, or holdout was run.",
        f"- Run/registry: `{result['base_run_status']}`, count `{result['run_count']}`, completed DAgger rounds `{result['completed_dagger_rounds']}`.",
        f"- Stop: `{result['failure_status']}` at `{result['failure_stage']}`; error `{result['failure_error']}`.",
        f"- DAgger-3 data file/content hashes match registry: `{result['round3_rollout_file_sha_match']}` / `{result['round3_rollout_content_sha_match']}`.",
        f"- Active round/seed block: `{result['active_dagger_round']}` / `{result['active_rollout_seed_block']}`; expected round-3 block `{result['expected_round3_rollout_block']}`.",
        f"- Round-3 balanced dataset/checkpoint exist: `{result['round3_balanced_file_exists']}` / `{result['round3_checkpoint_exists']}`.",
        f"- Reserved next seeds: sampler `{result['round3_balanced_sampler_seed']}`, optimizer `{result['round3_optimizer_seed']}`.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="print read-only status without writing an audit artifact")
    args = parser.parse_args()
    result = audit()
    if not args.inspect:
        G0.atomic_write_json(AUDIT_REVISION2_JSON, result, create_only=True)
        G0.atomic_write_text(OUT_MD, _report(result), create_only=False)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("created_utc",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
