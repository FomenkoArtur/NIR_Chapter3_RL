"""Bind the saved H11 aggregate/result to its evaluation registry without recomputing metrics."""

from __future__ import annotations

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
import c1_h11_protocol as H11
from tools import freeze_c1_h11_eval as Freeze


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete_registry():
    result = _read(Freeze.EVALUATION_RESULT)
    registry = _read(Freeze.REGISTRY_PATH)
    manifest_sha = _sha256(Freeze.MANIFEST_PATH)
    candidate_sha = _sha256(Freeze.CANDIDATE)
    result_sha = _sha256(Freeze.EVALUATION_RESULT)
    if registry.get("evaluation_status") == "COMPLETED":
        if (registry.get("evaluation_manifest_sha256") != manifest_sha
                or registry.get("result_sha256") != result_sha
                or registry.get("candidate_checkpoint_sha256") != candidate_sha
                or result.get("candidate_checkpoint_sha256") != candidate_sha
                or registry.get("evaluation_seed_status") != "consumed"
                or registry.get("validation_opened") is not False
                or registry.get("independent_test_opened") is not False):
            raise RuntimeError("completed H11 registry does not match the saved result/candidate")
        return {"status": "H11_REGISTRY_ALREADY_COMPLETED", "h11_gate_status": result["status"],
                "result_sha256": result_sha, "evaluation_attempt_count": registry["evaluation_attempt_count"],
                "evaluation_seed_status": registry["evaluation_seed_status"],
                "holdouts_opened": False}
    if (registry.get("evaluation_manifest_sha256") != manifest_sha
            or registry.get("evaluation_attempt_count") != 1
            or registry.get("evaluation_status") != "RUNNING"
            or registry.get("evaluation_seed_status") != "consumed"
            or registry.get("profiles_completed") != H11.PROFILE_COUNT
            or registry.get("evaluation_active_profile") is not None
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H11 evaluation registry is not the expected complete train-only state")
    if (result.get("status") != "FAIL"
            or result.get("aggregation_only") is not True
            or result.get("candidate_checkpoint_sha256") != candidate_sha
            or result.get("evaluation_manifest_sha256") != manifest_sha
            or result.get("evaluation_seed_block") != list(H11.EVALUATION_SEEDS)
            or result.get("validation_opened") is not False
            or result.get("independent_test_opened") is not False
            or len(result.get("profiles", [])) != H11.PROFILE_COUNT):
        raise ValueError("H11 saved aggregate/result does not bind to candidate/evaluation freeze")
    expected_noise = H11.evaluation_noise()
    for index, row in enumerate(result["profiles"]):
        if row.get("seed_ids") != expected_noise[index].reshape(-1).tolist():
            raise ValueError(f"H11 aggregate profile {index} has a seed mismatch")
        saved = _read(Freeze.PROFILE_RESULTS / f"profile_{index:02d}.json")
        if saved != row:
            raise ValueError(f"H11 aggregate profile {index} differs from its saved paired row")
    registry.update({"evaluation_status": "COMPLETED", "h11_gate_status": result["status"],
                     "result_sha256": result_sha,
                     "evaluation_aggregation_recovery": "saved rows only; no metrics recomputed",
                     "completed_utc": datetime.now(timezone.utc).isoformat(),
                     "validation_opened": False, "independent_test_opened": False})
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return {"status": "H11_REGISTRY_COMPLETED", "h11_gate_status": result["status"],
            "result_sha256": registry["result_sha256"], "evaluation_attempt_count": 1,
            "evaluation_seed_status": registry["evaluation_seed_status"],
            "holdouts_opened": False}


def main():
    result = complete_registry()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())