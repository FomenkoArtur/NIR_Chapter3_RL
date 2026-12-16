"""Read-only hash audit for the completed H5 recovery run-5 manifest."""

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

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h5_dagger_recovery_manifest_revision3.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h5_dagger_recovery_registry_revision3.json"
RESULT_PATH = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5_result.json"
AUDIT_PATH = ROOT / "diagnostics" / "c1_h5_run5_manifest_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H5_RUN5_PROVENANCE.md"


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
    mismatches = []
    missing = []
    for relative_path, expected in manifest["files"].items():
        path = ROOT / relative_path
        if not path.is_file():
            missing.append(relative_path)
            continue
        actual = _sha256(path)
        if actual != expected:
            mismatches.append({"path": relative_path, "expected": expected, "actual": actual})
    manifest_sha256 = _sha256(MANIFEST_PATH)
    registry_match = registry.get("manifest_sha256") == manifest_sha256
    result_match = result.get("manifest_sha256") == manifest_sha256
    status = "VERIFIED" if not mismatches and not missing and registry_match and result_match else "POST_RUN_TREE_DIFF"
    return {
        "status": status,
        "run_status": result.get("status"),
        "manifest_sha256": manifest_sha256,
        "registry_manifest_match": registry_match,
        "result_manifest_match": result_match,
        "frozen_input_count": len(manifest["files"]),
        "mismatch_count": len(mismatches),
        "missing_count": len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "holdout_opened": bool(result.get("validation_opened") or result.get("independent_test_opened")),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    lines = [
        "# C1 H5 recovery run-5 provenance audit",
        "",
        f"**Status:** `{result['status']}`. This read-only audit recalculates source hashes only; no controller rollout or training was run.",
        f"- Run result: `{result['run_status']}`; manifest SHA-256 `{result['manifest_sha256']}`.",
        f"- Frozen inputs: `{result['frozen_input_count']}`; mismatches `{result['mismatch_count']}`; missing `{result['missing_count']}`.",
        f"- Registry/result manifest bindings: `{result['registry_manifest_match']}` / `{result['result_manifest_match']}`.",
        f"- Validation/independent-test opened: `{result['holdout_opened']}`.",
        "",
    ]
    for item in result["mismatches"]:
        lines.append(f"- Mismatch `{item['path']}`: expected `{item['expected']}`, current `{item['actual']}`.")
    for path in result["missing"]:
        lines.append(f"- Missing frozen input: `{path}`.")
    if result["status"] == "VERIFIED":
        lines.append("All run-5 frozen inputs still match the manifest.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=AUDIT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)
    result = audit()
    json_path = args.json if args.json.is_absolute() else ROOT / args.json
    report_path = args.report if args.report.is_absolute() else ROOT / args.report
    G0.atomic_write_json(json_path, result, create_only=True)
    G0.atomic_write_text(report_path, _report(result), create_only=True)
    print(json.dumps({"status": result["status"], "json": str(json_path),
                      "report": str(report_path), "mismatch_count": result["mismatch_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
