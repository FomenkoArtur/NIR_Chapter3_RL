"""Read-only hash and seed-ledger audit of the completed H10 train-only evaluation."""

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
import c1_h10_protocol as H10
from tools import freeze_c1_h10_eval as Freeze

AUDIT_PATH = ROOT / "diagnostics" / "c1_h10_eval_result_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H10_EVAL_RESULT_AUDIT.md"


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
    changed = [path for path, digest in manifest["files"].items() if current.get(path) != digest]
    candidate_hash = _sha256(Freeze.CANDIDATE)
    return {
        "status": "VERIFIED" if (not changed
                                  and registry.get("evaluation_attempt_count") == 1
                                  and registry.get("evaluation_seed_status") == "consumed"
                                  and registry.get("evaluation_status") == "COMPLETED"
                                  and registry.get("validation_opened") is False
                                  and registry.get("independent_test_opened") is False
                                  and result.get("candidate_checkpoint_sha256") == candidate_hash
                                  and result.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH))
        else "POST_RUN_TREE_DIFF",
        "h10_gate_status": result.get("status"),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "registry_bound": registry.get("evaluation_manifest_sha256") == _sha256(Freeze.MANIFEST_PATH),
        "candidate_checkpoint_sha256": candidate_hash,
        "candidate_hash_match": result.get("candidate_checkpoint_sha256") == candidate_hash,
        "frozen_input_count": len(manifest["files"]),
        "changed_count": len(changed),
        "changed": changed,
        "evaluation_seed_block": H10.EVALUATION_SEEDS,
        "evaluation_attempt_count": registry.get("evaluation_attempt_count"),
        "evaluation_seed_status": registry.get("evaluation_seed_status"),
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "audited_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    report = "\n".join([
        "# C1 H10 evaluation provenance audit",
        "",
        f"**Audit status:** `{result['status']}`; H10 train-only gate `{result['h10_gate_status']}`.",
        f"Manifest SHA-256 `{result['manifest_sha256']}`; registry bound `{result['registry_bound']}`; candidate hash match `{result['candidate_hash_match']}`.",
        f"Frozen inputs `{result['frozen_input_count']}`; changed `{result['changed_count']}`.",
        f"Evaluation attempt/status `{result['evaluation_attempt_count']}` / `{result['evaluation_seed_status']}`; seed block `{result['evaluation_seed_block']}`.",
        f"Validation/independent-test opened `{result['validation_opened']}` / `{result['independent_test_opened']}`.",
        *[f"- Changed: `{path}`" for path in result["changed"]],
        "",
    ])
    G0.atomic_write_text(REPORT_PATH, report, create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "h10_gate_status", "candidate_hash_match", "changed_count",
        "evaluation_attempt_count", "evaluation_seed_status", "validation_opened",
        "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())