"""Aggregate the already saved H6 train-only profile rows without rerunning simulations."""

from __future__ import annotations

import argparse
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
import c1_h6_eval_protocol as Eval
import c1_h6_protocol as H6
from tools import freeze_c1_h6_eval as Freeze

RESULT_PATH = Freeze.RESULT_PATH
REPORT_PATH = Freeze.REPORT_PATH
PROFILE_ROWS_DIR = ROOT / "diagnostics" / "c1_h6_eval_recovery" / "profiles"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _controller_rows(rows, name):
    return [{"primary_iae": row["paired_policies"][name]["primary_iae"],
             "divergence": row["paired_policies"][name]["divergence"],
             "false_action_s4": row["paired_policies"][name]["false_action_s4"]}
            for row in rows]


def _load_profile_rows():
    manifest = _read(Freeze.MANIFEST_PATH)
    registry = _read(Freeze.REGISTRY_PATH)
    changed = []
    missing = []
    for path, expected in manifest.get("files", {}).items():
        candidate = ROOT / path
        if not candidate.is_file():
            missing.append(path)
        else:
            actual = _sha256(candidate)
            if actual != expected:
                changed.append({"path": path, "expected": expected, "actual": actual})
    allowed_post_run_changes = {"ensemble/acceptance/test_c1_h6_eval_recovery.py"}
    unexpected = [item["path"] for item in changed if item["path"] not in allowed_post_run_changes]
    if missing or unexpected:
        raise ValueError(f"unexpected H6 frozen-input differences: missing={missing}, changed={unexpected}")
    if (registry.get("evaluation_seed_status") != "consumed"
            or registry.get("evaluation_status") != "RUNNING"
            or registry.get("profiles_completed") != Eval.PROFILE_COUNT
            or registry.get("evaluation_active_profile") is not None
            or registry.get("validation_opened") is not False
            or registry.get("independent_test_opened") is not False):
        raise RuntimeError("H6 evaluation registry is not a complete train-only row set")
    expected_noise = Eval.evaluation_noise()
    manifest_sha = _sha256(Freeze.MANIFEST_PATH)
    rows = []
    for index in range(Eval.PROFILE_COUNT):
        path = PROFILE_ROWS_DIR / f"profile_{index:02d}.json"
        row = _read(path)
        if (row.get("manifest_sha256") != manifest_sha
                or row.get("noise_seeds") != expected_noise[index].reshape(-1).tolist()
                or row.get("profile_index") != index):
            raise ValueError(f"H6 saved evaluation row {index} does not match frozen profile/seed manifest")
        policies = row.get("paired_policies", {})
        if set(policies) != {"run2_bc", "h5_dagger", "h6_family_bc", "h6_dagger"}:
            raise ValueError(f"H6 saved evaluation row {index} is missing a paired controller")
        rows.append(row)
    return manifest, registry, rows, changed


def aggregate():
    manifest, registry, rows, changed = _load_profile_rows()
    fixed_rows = [{"primary_iae": row["fixed"]["primary_iae"],
                   "divergence": row["fixed"]["divergence"],
                   "false_action_s4": row["fixed"]["false_action_s4"]} for row in rows]
    matched_rows = [{"primary_iae": row["profile_tuned"]["primary_iae"],
                     "divergence": row["profile_tuned"]["divergence"],
                     "false_action_s4": row["profile_tuned"]["false_action_s4"]} for row in rows]
    h6_rows = _controller_rows(rows, "h6_dagger")
    run2_rows = _controller_rows(rows, "run2_bc")
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], h6_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, h6_rows)
    improvement = Eval.paired_iae_improvement(run2_rows, h6_rows)
    divergence = any(row["divergence"] for row in h6_rows)
    fa_values = [row["false_action_s4"] for row in h6_rows]
    max_fa = (max(float(value) for value in fa_values)
              if all(value is not None and np.isfinite(float(value)) for value in fa_values) else None)
    status = H6.h6_gate_status(overfit, family, divergence, max_fa, improvement)
    return {
        "status": status,
        "evaluation_id": "C1-H6-run6-train-only-eval",
        "aggregation_only": True,
        "metrics_recomputed_from_rollouts": False,
        "bootstrap_reconstructed_from_saved_rows": True,
        "bootstrap_seed_reused_deterministically": Eval.BOOTSTRAP_SEED_START,
        "aggregation_tool_sha256": _sha256(Path(__file__).resolve()),
        "train_only": True,
        "validation_opened": False,
        "independent_test_opened": False,
        "gates": {"overfit": overfit, "family": family,
                  "paired_iae_improvement_vs_run2_BC": improvement,
                  "divergence": divergence, "max_s4_false_action": max_fa},
        "profiles": rows,
        "post_run_source_differences": changed,
        "source_integrity_status": "POST_RUN_TEST_CHANGE" if changed else "VERIFIED",
        "evaluation_seed_block": Eval.EVALUATION_SEEDS,
        "candidate_checkpoint_sha256": manifest["candidate_checkpoint_sha256"],
        "evaluation_manifest_sha256": _sha256(Freeze.MANIFEST_PATH),
        "source_result_registry_status": registry["evaluation_status"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    gates = result["gates"]
    lines = [
        "# C1 H6 train-only evaluation — aggregation result",
        "",
        f"**Status:** `{result['status']}`. Aggregation only; saved paired rows were used and no rollout was rerun.",
        f"**Gates:** overfit closure `{gates['overfit'].get('closure_ratio_of_means')}`; family closure `{gates['family'].get('closure_ratio_of_means')}`; paired IAE-improvement LCB95 vs run-2 BC `{gates['paired_iae_improvement_vs_run2_BC'].get('lcb95')}`; divergence `{gates['divergence']}`; max S4 FA `{gates['max_s4_false_action']}`.",
        "Validation and independent-test blocks remain unopened.",
        f"Post-run source audit: `{result['source_integrity_status']}`; only listed post-run test-source differences are accepted and preserved in JSON.",
        "| Profile | Fixed IAE | Matched PID | Run-2 BC | H5 DAgger | H6 BC | H6 DAgger | S4 FA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profiles"]:
        metrics = row["paired_policies"]
        lines.append(
            f"| {row['profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {metrics['run2_bc']['primary_iae']} | "
            f"{metrics['h5_dagger']['primary_iae']} | {metrics['h6_family_bc']['primary_iae']} | "
            f"{metrics['h6_dagger']['primary_iae']} | {metrics['h6_dagger']['false_action_s4']} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create the one-time aggregate result/report")
    args = parser.parse_args(argv)
    result = aggregate()
    if args.write:
        G0.atomic_write_json(RESULT_PATH, result, create_only=True)
        G0.atomic_write_text(REPORT_PATH, _report(result), create_only=True)
        registry = _read(Freeze.REGISTRY_PATH)
        registry.update({"evaluation_status": "COMPLETED", "h6_gate_status": result["status"],
                         "evaluation_result_sha256": _sha256(RESULT_PATH),
                         "evaluation_completed_utc": datetime.now(timezone.utc).isoformat(),
                         "validation_opened": False, "independent_test_opened": False})
        G0.atomic_write_json(Freeze.REGISTRY_PATH, registry)
    print(json.dumps({"status": result["status"],
                      "overfit_closure": result["gates"]["overfit"].get("closure_ratio_of_means"),
                      "family_closure": result["gates"]["family"].get("closure_ratio_of_means"),
                      "paired_improvement_lcb95": result["gates"]["paired_iae_improvement_vs_run2_BC"].get("lcb95"),
                      "max_s4_fa": result["gates"]["max_s4_false_action"],
                      "divergence": result["gates"]["divergence"],
                      "source_integrity": result["source_integrity_status"],
                      "aggregation_only": True, "write_result": args.write}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())