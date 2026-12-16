"""Render H15's saved train-only JSON and complete the registry without reevaluation."""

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

RESULT = Freeze.RESULT_PATH
REPORT = ROOT / "docs" / "C1_H15_RUN15_RESULT.md"
PROFILE_DIR = Freeze.RUN_DIR.parent.parent / "diagnostics" / "c1_h15_supervised_gain_run15" / "evaluation_profiles"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _render(result):
    gates = result["gates"]
    lines = [
        "# C1 H15 corrected supervised-gain train-only result",
        "",
        f"**Status:** `{result['status']}`. One H15 run completed; validation/independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H5 | H6 | H7 | H8 | H9 | H10 | H11 | H12 | H15 BC | H15 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        columns = ["h5_dagger", "h6_dagger", "h7_family_bc", "h8_dagger", "h9_dagger",
                   "h10_dagger", "h11_dagger", "h12_dagger", "h15_family_bc", "h15_dagger"]
        values = [str(row["profile_index"]), str(row["fixed"]["primary_iae"]),
                  str(row["profile_tuned"]["primary_iae"]), str(p["run2_bc"]["primary_iae"])]
        values += [str(p[name]["primary_iae"]) for name in columns]
        values += [str(p["h15_dagger"]["false_action_s4"])]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def finalize():
    result = _read(RESULT)
    registry = _read(Freeze.REGISTRY_PATH)
    manifest_sha = _sha256(Freeze.MANIFEST_PATH)
    candidate_sha = _sha256(Freeze.RUN_DIR / "h15_dagger_3_latest.pt")
    if (registry.get("manifest_sha256") != manifest_sha
            or registry.get("run_count") != 1
            or registry.get("run_status") != "RUNNING"
            or registry.get("completed_dagger_rounds") != H15.DAGGER_ROUNDS
            or registry.get("evaluation_seed_status") != "consumed"
            or registry.get("profiles_completed") != H15.PROFILE_COUNT
            or registry.get("evaluation_active_profile") is not None
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False
            or result.get("candidate_checkpoint_sha256") != candidate_sha
            or result.get("manifest_sha256") != manifest_sha
            or len(result.get("profiles", [])) != H15.PROFILE_COUNT
            or result.get("validation_opened") is not False
            or result.get("independent_test_opened") is not False):
        raise RuntimeError("H15 saved result/registry/candidate state is inconsistent")
    noise = H15.evaluation_noise()
    for index, row in enumerate(result["profiles"]):
        if row.get("seed_ids") != noise[index].reshape(-1).tolist():
            raise ValueError(f"H15 profile row {index} has a seed mismatch")
        saved_path = PROFILE_DIR / f"profile_{index:02d}.json"
        if _read(saved_path) != row:
            raise ValueError(f"H15 aggregate row {index} differs from its saved profile result")
    if REPORT.exists():
        raise FileExistsError("H15 report already exists; preserve the existing record")
    G0.atomic_write_text(REPORT, _render(result), create_only=True)
    registry.update({"run_status": "COMPLETED", "h15_gate_status": result["status"],
                     "result_sha256": _sha256(RESULT),
                     "report_sha256": _sha256(REPORT),
                     "report_recovery": "rendered from saved metrics; no evaluation recomputed",
                     "completed_utc": datetime.now(timezone.utc).isoformat(),
                     "validation_opened": False, "independent_test_opened": False})
    G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    return {"status": "H15_RESULT_FINALIZED", "controller_gate": result["status"],
            "result_sha256": registry["result_sha256"], "report_sha256": registry["report_sha256"],
            "evaluation_seed_status": registry["evaluation_seed_status"],
            "validation_opened": False, "independent_test_opened": False}


def main():
    result = finalize()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())