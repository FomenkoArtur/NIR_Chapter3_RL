"""Read-only provenance and seed-ledger audit of the completed H15 train-only result."""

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
import c1_h15_protocol as H15
from tools import freeze_c1_h15 as Freeze

AUDIT_PATH = ROOT / "diagnostics" / "c1_h15_eval_result_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_H15_EVAL_RESULT_AUDIT.md"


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
                                             Freeze.RESULT_PATH))
    current = Freeze._inputs()
    changed = [path for path, digest in manifest["files"].items() if current.get(path) != digest]
    candidate_hash = _sha256(Freeze.RUN_DIR / "h15_dagger_3_latest.pt")
    rows = result.get("profiles", [])
    row_match = len(rows) == H15.PROFILE_COUNT
    noise = H15.evaluation_noise()
    if row_match:
        for index, row in enumerate(rows):
            saved_path = Freeze.RUN_DIR.parent.parent / "diagnostics" / "c1_h15_supervised_gain_run15" / "evaluation_profiles" / f"profile_{index:02d}.json"
            if (not saved_path.is_file() or _read(saved_path) != row
                    or row.get("seed_ids") != noise[index].reshape(-1).tolist()):
                row_match = False
                break
    status = "VERIFIED" if (
        not changed
        and registry.get("manifest_sha256") == _sha256(Freeze.MANIFEST_PATH)
        and registry.get("run_status") == "COMPLETED"
        and registry.get("run_count") == 1
        and registry.get("completed_dagger_rounds") == H15.DAGGER_ROUNDS
        and registry.get("evaluation_seed_status") == "consumed"
        and registry.get("profiles_completed") == H15.PROFILE_COUNT
        and registry.get("result_sha256") == _sha256(Freeze.RESULT_PATH)
        and registry.get("validation_opened") is False
        and registry.get("independent_test_opened") is False
        and result.get("status") == "FAIL"
        and result.get("candidate_checkpoint_sha256") == candidate_hash
        and result.get("manifest_sha256") == _sha256(Freeze.MANIFEST_PATH)
        and result.get("validation_opened") is False
        and result.get("independent_test_opened") is False
        and row_match) else "AUDIT_FAIL"
    return {
        "status": status, "h15_gate_status": result.get("status"),
        "manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "candidate_checkpoint_sha256": candidate_hash,
        "candidate_hash_match": result.get("candidate_checkpoint_sha256") == candidate_hash,
        "frozen_input_count": len(manifest["files"]),
        "changed_count": len(changed), "changed": changed,
        "profile_rows_match": row_match,
        "evaluation_seed_block": H15.EVALUATION_SEEDS,
        "run_count": registry.get("run_count"),
        "evaluation_seed_status": registry.get("evaluation_seed_status"),
        "validation_opened": result.get("validation_opened"),
        "independent_test_opened": result.get("independent_test_opened"),
        "audited_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = audit()
    G0.atomic_write_json(AUDIT_PATH, result, create_only=True)
    report = "\n".join([
        "# C1 H15 evaluation provenance audit",
        "",
        f"**Status:** `{result['status']}`; H15 train-only gate `{result['h15_gate_status']}`.",
        f"Manifest SHA `{result['manifest_sha256']}`; frozen inputs `{result['frozen_input_count']}`; changed `{result['changed_count']}`.",
        f"Candidate hash match `{result['candidate_hash_match']}`; saved paired rows verified `{result['profile_rows_match']}`.",
        f"Run count/evaluation seed state `{result['run_count']}` / `{result['evaluation_seed_status']}`; block `{result['evaluation_seed_block']}`.",
        f"Validation/independent-test opened `{result['validation_opened']}` / `{result['independent_test_opened']}`.",
        "",
    ])
    G0.atomic_write_text(REPORT_PATH, report, create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "h15_gate_status", "candidate_hash_match", "changed_count",
        "profile_rows_match", "run_count", "evaluation_seed_status",
        "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())