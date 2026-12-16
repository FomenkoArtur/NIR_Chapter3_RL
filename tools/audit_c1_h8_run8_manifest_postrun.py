"""Read-only post-run check of H8 revision-6 frozen inputs against the working tree."""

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
AUDIT_PATH = ROOT / "diagnostics" / "c1_h8_run8_manifest_postrun_audit_revision2.json"
REPORT_PATH = ROOT / "docs" / "C1_H8_RUN8_POSTRUN_AUDIT_REVISION2.md"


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
    changed, missing = [], []
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
            continue
        actual = _sha256(path)
        if actual != expected:
            changed.append({"path": relative, "expected": expected, "actual": actual})
    manifest_sha = _sha256(MANIFEST_PATH)
    checkpoint_sha = _sha256(CHECKPOINT_PATH)
    return {
        "status": "VERIFIED" if not changed and not missing else "POST_RUN_TREE_DIFF",
        "h8_status": result.get("status"),
        "manifest_sha256": manifest_sha,
        "registry_bound": registry.get("manifest_sha256") == manifest_sha,
        "result_bound": result.get("manifest_sha256") == manifest_sha,
        "checkpoint_sha256_matches": result.get("candidate_checkpoint_sha256") == checkpoint_sha,
        "frozen_input_count": len(manifest["files"]),
        "changed_count": len(changed),
        "missing_count": len(missing),
        "changed": changed,
        "missing": missing,
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "audited_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    lines = [
        "# C1 H8 run-8 post-run source audit",
        "",
        f"**Result:** `{result['status']}`; train-only H8 outcome `{result['h8_status']}`.",
        f"- Revision-6 manifest SHA: `{result['manifest_sha256']}`; registry/result bindings: `{result['registry_bound']}` / `{result['result_bound']}`.",
        f"- Candidate checkpoint hash match: `{result['checkpoint_sha256_matches']}`.",
        f"- Frozen inputs: `{result['frozen_input_count']}`; changed `{result['changed_count']}`, missing `{result['missing_count']}`.",
        f"- Holdouts opened: validation `{result['validation_opened']}`, independent test `{result['independent_test_opened']}`.",
        "",
    ]
    lines.extend(f"- Changed: `{item['path']}`" for item in result["changed"])
    lines.extend(f"- Missing: `{path}`" for path in result["missing"])
    G0.atomic_write_text(REPORT_PATH, "\n".join(lines) + "\n", create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "h8_status", "checkpoint_sha256_matches", "frozen_input_count",
        "changed_count", "missing_count", "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())