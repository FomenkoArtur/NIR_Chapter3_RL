"""Read-only hash and seed-ledger audit of the completed H11 train-only result."""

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

AUDIT_PATH = ROOT / "diagnostics" / "c1_h11_eval_result_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H11_EVAL_RESULT_AUDIT.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit():
    manifest, registry, result = map(_read, (Freeze.MANIFEST_PATH, Freeze.REGISTRY_PATH,
                                             Freeze.EVALUATION_RESULT))
    current = Freeze._inputs()
    changed = [path for path, digest in manifest.get("files", {}).items()
               if current.get(path) != digest]
    candidate_hash = _sha256(Freeze.CANDIDATE)
    seed_blocks_ok = H11.validate_seed_blocks()
    profiles = result.get("profiles", [])
    profile_rows_match = len(profiles) == H11.PROFILE_COUNT
    noise = H11.evaluation_noise()
    if profile_rows_match:
        for index, row in enumerate(profiles):
            saved_path = Freeze.PROFILE_RESULTS / f"profile_{index:02d}.json"
            if (not saved_path.is_file()
                    or _read(saved_path) != row
                    or row.get("seed_ids") != noise[index].reshape(-1).tolist()):
                profile_rows_match = False
                break
    status = "VERIFIED" if (
        not changed
        and registry.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH)
        and registry.get("evaluation_attempt_count") == 1
        and registry.get("evaluation_status") == "COMPLETED"
        and registry.get("evaluation_seed_status") == "consumed"
        and registry.get("profiles_completed") == H11.PROFILE_COUNT
        and registry.get("validation_opened") is False
        and registry.get("independent_test_opened") is False
        and result.get("status") == "FAIL"
        and result.get("aggregation_only") is True
        and result.get("candidate_checkpoint_sha256") == candidate_hash
        and result.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH)
        and result.get("validation_opened") is False
        and result.get("independent_test_opened") is False
        and profile_rows_match and seed_blocks_ok) else "AUDIT_FAIL"
    return {
        "status": status,
        "h11_gate_status": result.get("status"),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "registry_bound": registry.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH),
        "candidate_checkpoint_sha256": candidate_hash,
        "candidate_hash_match": result.get("candidate_checkpoint_sha256") == candidate_hash,
        "frozen_input_count": len(manifest.get("files", {})),
        "changed_count": len(changed),
        "changed": changed,
        "profile_rows_match": profile_rows_match,
        "evaluation_seed_block": H11.EVALUATION_SEEDS,
        "evaluation_attempt_count": registry.get("evaluation_attempt_count"),
        "evaluation_seed_status": registry.get("evaluation_seed_status"),
        "seed_blocks_disjoint": seed_blocks_ok,
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "audited_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    report = "\n".join([
        "# C1 H11 evaluation provenance audit",
        "",
        f"**Audit:** `{result['status']}`; H11 train-only gate `{result['h11_gate_status']}`.",
        f"Manifest SHA `{result['manifest_sha256']}`; registry bound `{result['registry_bound']}`; candidate hash `{result['candidate_hash_match']}`.",
        f"Frozen files `{result['frozen_input_count']}`; changed `{result['changed_count']}`; saved paired rows verified `{result['profile_rows_match']}`.",
        f"Evaluation attempt/seed state `{result['evaluation_attempt_count']}` / `{result['evaluation_seed_status']}`; block `{result['evaluation_seed_block']}`.",
        f"Holdouts opened: validation `{result['validation_opened']}`, independent test `{result['independent_test_opened']}`.",
        "",
    ])
    G0.atomic_write_text(REPORT_PATH, report, create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "h11_gate_status", "candidate_hash_match", "changed_count",
        "profile_rows_match", "evaluation_attempt_count", "evaluation_seed_status",
        "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())