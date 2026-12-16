"""Read-only provenance audit for the completed C1 H8 run-8 result."""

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

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h8_manifest_revision6.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h8_seed_registry_revision6.json"
RESULT_PATH = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8" / "h8_dagger_3_latest.pt"
AUDIT_PATH = ROOT / "diagnostics" / "c1_h8_run8_manifest_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H8_RUN8_PROVENANCE.md"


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
    manifest, registry, result = map(_read, (MANIFEST_PATH, REGISTRY_PATH, RESULT_PATH))
    mismatches, missing = [], []
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
            continue
        actual = _sha256(path)
        if actual != expected:
            mismatches.append({"path": relative, "expected": expected, "actual": actual})
    manifest_sha = _sha256(MANIFEST_PATH)
    checkpoint_sha = _sha256(CHECKPOINT_PATH)
    return {
        "status": "VERIFIED" if not mismatches and not missing else "POST_RUN_TREE_DIFF",
        "h8_gate_status": result.get("status"),
        "manifest_sha256": manifest_sha,
        "registry_manifest_match": registry.get("manifest_sha256") == manifest_sha,
        "result_manifest_match": result.get("manifest_sha256") == manifest_sha,
        "checkpoint_recorded_sha256": result.get("candidate_checkpoint_sha256"),
        "checkpoint_current_sha256": checkpoint_sha,
        "checkpoint_hash_match": result.get("candidate_checkpoint_sha256") == checkpoint_sha,
        "frozen_input_count": len(manifest["files"]),
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    lines = [
        "# C1 H8 run-8 provenance audit",
        "",
        f"**Source-tree status:** `{result['status']}`. This is a read-only hash comparison; no model rollout or metric was recomputed.",
        f"- H8 train-only gate: `{result['h8_gate_status']}`.",
        f"- Manifest SHA-256 `{result['manifest_sha256']}`; registry/result bindings `{result['registry_manifest_match']}` / `{result['result_manifest_match']}`.",
        f"- Candidate checkpoint hash match: `{result['checkpoint_hash_match']}`.",
        f"- Frozen inputs `{result['frozen_input_count']}`; post-run differences `{result['mismatch_count']}`; missing `{result['missing_count']}`.",
        f"- Validation/independent-test opened: `{result['validation_opened']}` / `{result['independent_test_opened']}`.",
        "",
    ]
    for item in result["mismatches"]:
        lines.append(f"- Changed `{item['path']}`: expected `{item['expected']}`, current `{item['actual']}`.")
    for path in result["missing"]:
        lines.append(f"- Missing frozen input `{path}`.")
    return "\n".join(lines) + "\n"


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    print(json.dumps({"status": result["status"], "h8_gate_status": result["h8_gate_status"],
                      "mismatch_count": result["mismatch_count"],
                      "checkpoint_hash_match": result["checkpoint_hash_match"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())