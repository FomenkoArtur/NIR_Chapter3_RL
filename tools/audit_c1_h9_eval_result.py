"""Read-only hash and seed-ledger audit of the completed H9 train-only evaluation."""

from __future__ import annotations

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
from tools import freeze_c1_h9_eval as Freeze

AUDIT_PATH = ROOT / "diagnostics" / "c1_h9_eval_result_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H9_EVAL_RESULT_AUDIT.md"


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
    mismatches = [path for path, digest in manifest["files"].items()
                  if current.get(path) != digest]
    candidate_hash = _sha256(Freeze.CANDIDATE)
    seed_blocks_ok = H9.validate_seed_blocks()
    status = "VERIFIED" if (not mismatches
                             and registry.get("evaluation_attempt_count") == 1
                             and registry.get("evaluation_seed_status") == "consumed"
                             and registry.get("evaluation_status") == "COMPLETED"
                             and registry.get("validation_opened") is False
                             and registry.get("independent_test_opened") is False
                             and result.get("candidate_checkpoint_sha256") == candidate_hash
                             and result.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH)) else "POST_RUN_AUDIT_FAIL"
    return {
        "status": status,
        "h9_gate_status": result.get("status"),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "registry_manifest_bound": registry.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH),
        "candidate_checkpoint_sha256": candidate_hash,
        "candidate_result_hash_match": result.get("candidate_checkpoint_sha256") == candidate_hash,
        "frozen_input_count": len(manifest["files"]),
        "source_mismatch_count": len(mismatches),
        "source_mismatches": mismatches,
        "evaluation_seed_block": H9.EVALUATION_SEEDS,
        "evaluation_attempt_count": registry.get("evaluation_attempt_count"),
        "evaluation_seed_status": registry.get("evaluation_seed_status"),
        "seed_blocks_disjoint": seed_blocks_ok,
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    lines = [
        "# C1 H9 evaluation result provenance audit",
        "",
        f"**Status:** `{result['status']}`; H9 train-only gate `{result['h9_gate_status']}`.",
        f"- Evaluation manifest `{result['manifest_sha256']}`; registry bound `{result['registry_manifest_bound']}`.",
        f"- Candidate hash match `{result['candidate_result_hash_match']}`; frozen inputs `{result['frozen_input_count']}`; source mismatches `{result['source_mismatch_count']}`.",
        f"- Evaluation attempt/seed state `{result['evaluation_attempt_count']}` / `{result['evaluation_seed_status']}`; block `{result['evaluation_seed_block']}`.",
        f"- Seed disjointness `{result['seed_blocks_disjoint']}`; validation/independent-test opened `{result['validation_opened']}` / `{result['independent_test_opened']}`.",
        "",
    ]
    G0.atomic_write_text(REPORT_PATH, "\n".join(lines), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "h9_gate_status", "candidate_result_hash_match", "source_mismatch_count",
        "evaluation_attempt_count", "evaluation_seed_status", "validation_opened",
        "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())