"""Deterministically aggregate already-saved H11 train-only paired profile rows."""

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

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_h6_protocol as H6
import c1_h11_protocol as H11
from tools import freeze_c1_h11_eval as Freeze

RESULT_PATH = Freeze.EVALUATION_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H11_TRAIN_ONLY_EVALUATION.md"
PROFILE_DIR = Freeze.PROFILE_RESULTS


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paired_improvement(run2_rows, candidate_rows):
    if len(run2_rows) != len(candidate_rows) or len(run2_rows) != H11.PROFILE_COUNT:
        raise ValueError(f"H11 paired bootstrap requires {H11.PROFILE_COUNT} profile clusters")
    run2 = np.asarray([row["primary_iae"] for row in run2_rows], dtype=float)
    candidate = np.asarray([row["primary_iae"] for row in candidate_rows], dtype=float)
    if (not np.isfinite(run2).all() or not np.isfinite(candidate).all()
            or np.any(run2 <= 0.0) or np.any(candidate <= 0.0)):
        return {"status": "UNDEFINED", "mean_improvement": None, "lcb95": None}
    differences = run2 - candidate
    rng = np.random.default_rng(H11.BOOTSTRAP_SEED_START)
    indices = rng.integers(0, H11.PROFILE_COUNT,
                           size=(H11.BOOTSTRAP_REPLICATES, H11.PROFILE_COUNT))
    means = differences[indices].mean(axis=1)
    return {"status": "DEFINED", "mean_improvement": float(differences.mean()),
            "lcb95": float(np.quantile(means, 0.05)),
            "profile_differences": differences.tolist(),
            "bootstrap_seed": H11.BOOTSTRAP_SEED_START,
            "bootstrap_replicates": H11.BOOTSTRAP_REPLICATES,
            "profile_cluster_count": H11.PROFILE_COUNT}


def _verify_saved_rows():
    manifest, registry = _read(Freeze.MANIFEST_PATH), _read(Freeze.REGISTRY_PATH)
    current = Freeze._inputs()
    changed = [path for path, digest in manifest.get("files", {}).items()
               if current.get(path) != digest]
    if changed:
        raise ValueError(f"H11 evaluation sources changed after freeze: {changed}")
    if (registry.get("evaluation_manifest_sha256") != _sha256(Freeze.MANIFEST_PATH)
            or registry.get("evaluation_attempt_count") != 1
            or registry.get("evaluation_status") != "RUNNING"
            or registry.get("evaluation_seed_status") != "consumed"
            or registry.get("profiles_completed") != H11.PROFILE_COUNT
            or registry.get("evaluation_active_profile") is not None
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False
            or RESULT_PATH.exists()):
        raise RuntimeError("H11 evaluation is not the expected complete, unaggregated train-only state")
    return manifest, registry


def aggregate():
    manifest, registry = _verify_saved_rows()
    rows = [_read(PROFILE_DIR / f"profile_{index:02d}.json") for index in range(H11.PROFILE_COUNT)]
    for index, row in enumerate(rows):
        expected_seeds = H11.evaluation_noise()[index].reshape(-1).tolist()
        if (row.get("seed_ids") != expected_seeds
                or row.get("manifest_sha256") != _sha256(Freeze.MANIFEST_PATH)):
            raise ValueError(f"H11 saved row {index} does not match frozen seed/protocol provenance")
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    candidate_rows = [{"primary_iae": row["policies"]["h11_dagger"]["primary_iae"],
                       "divergence": row["policies"]["h11_dagger"]["divergence"],
                       "false_action_s4": row["policies"]["h11_dagger"]["false_action_s4"]} for row in rows]
    run2_rows = [{"primary_iae": row["policies"]["run2_bc"]["primary_iae"]} for row in rows]
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], candidate_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, candidate_rows)
    paired = _paired_improvement(run2_rows, candidate_rows)
    divergence = any(row["divergence"] for row in candidate_rows)
    false_actions = [row["false_action_s4"] for row in candidate_rows]
    max_fa = max(float(value) for value in false_actions) if all(
        value is not None and np.isfinite(float(value)) for value in false_actions) else None
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, paired)
    candidate = Freeze.CANDIDATE
    return {"status": status, "run_id": "C1-H11-structured-PID-gain-scheduler-run11",
            "train_only": True, "validation_opened": False, "independent_test_opened": False,
            "aggregation_only": True,
            "gates": {"overfit": overfit, "family": family,
                      "paired_iae_improvement_vs_run2_BC": paired,
                      "divergence": divergence, "max_s4_false_action": max_fa},
            "profiles": rows, "evaluation_seed_block": H11.EVALUATION_SEEDS,
            "candidate_checkpoint_sha256": _sha256(candidate),
            "evaluation_manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
            "bootstrap_seed": H11.BOOTSTRAP_SEED_START,
            "bootstrap_replicates": H11.BOOTSTRAP_REPLICATES,
            "created_utc": datetime.now(timezone.utc).isoformat()}


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H11 train-only evaluation",
        "",
        f"**Status:** `{result['status']}`. Aggregated from the eight already-saved paired profile rows; no evaluation rerun. Validation/independent-test remain sealed.",
        f"Overfit/family closure `{gates['overfit'].get('closure_ratio_of_means')}/{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "| Profile | Fixed | Matched PID | Run-2 BC | H8 | H9 | H10 | H11 BC | H11 structured PID | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        p = row["policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {p['run2_bc']['primary_iae']} | "
            f"{p['h8_dagger']['primary_iae']} | {p['h9_dagger']['primary_iae']} | "
            f"{p['h10_dagger']['primary_iae']} | {p['h11_family_bc']['primary_iae']} | "
            f"{p['h11_dagger']['primary_iae']} | {p['h11_dagger']['false_action_s4']} |")
    lines.append(f"Profile-cluster bootstrap: seed `{result['bootstrap_seed']}`, replicates `{result['bootstrap_replicates']}`.")
    return "\n".join(lines) + "\n"


def main():
    result = aggregate()
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
    _update = _read(Freeze.REGISTRY_PATH)
    _update.update({"evaluation_status": "COMPLETED", "h11_gate_status": result["status"],
                    "result_sha256": G0.file_sha256(RESULT_PATH),
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "validation_opened": False, "independent_test_opened": False})
    G0.atomic_write_json(Freeze.REGISTRY_PATH, _update)
    print(json.dumps({"status": result["status"], "gates": result["gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())