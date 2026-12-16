"""Read-only per-profile and training-curve audit of the completed H10 run."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0

RESULT = ROOT / "diagnostics" / "c1_h10_evaluation_result_revision2.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h10_parameter_conditioned_run10"
DATA_DIR = ROOT / "diagnostics" / "c1_h10_parameter_conditioned_run10"
OUT_JSON = ROOT / "diagnostics" / "c1_h10_failure_diagnosis.json"
OUT_REPORT = ROOT / "docs" / "C1_H10_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _stage(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    rows = result["profiles"]
    controllers = ("fixed", "profile_tuned", "run2_bc", "h5_dagger", "h6_dagger",
                   "h7_family_bc", "h8_dagger", "h9_dagger", "h10_family_bc", "h10_dagger")
    values = {}
    for controller in controllers:
        values[controller] = np.asarray([
            (row[controller] if controller in ("fixed", "profile_tuned")
             else row["policies"][controller])["primary_iae"] for row in rows], dtype=float)
    h10 = values["h10_dagger"]
    h10_bc = values["h10_family_bc"]
    run2 = values["run2_bc"]
    h10_fa = np.asarray([row["policies"]["h10_dagger"]["false_action_s4"] for row in rows], dtype=float)
    stages = [_stage("h10_family_bc", 8_000)] + [
        _stage(f"h10_dagger_{round_index}", 1_000) for round_index in (1, 2, 3)]
    replay = [_read(DATA_DIR / f"h10_balanced_round_{index}.json") for index in (1, 2, 3)]
    profile_rows = []
    for index, row in enumerate(rows):
        profile_rows.append({
            "profile_id": int(row["profile_index"]),
            **{f"{name}_iae": float(values[name][index]) for name in controllers},
            "h10_s4_fa": float(h10_fa[index]),
            "h10_gain_vs_bc": float(h10_bc[index] - h10[index]),
            "h10_gain_vs_run2": float(run2[index] - h10[index]),
            "h10_divergence": bool(row["policies"]["h10_dagger"]["divergence"]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H10 train-only result/update logs; no rollout or metric recomputation",
        "manifest_sha256": result["evaluation_manifest_sha256"],
        "candidate_checkpoint_sha256": result["candidate_checkpoint_sha256"],
        "gates": result["gates"],
        "mean_iae": {name: float(array.mean()) for name, array in values.items()},
        "improved_over_bc_profiles": int(np.count_nonzero(h10_bc > h10)),
        "improved_over_run2_profiles": int(np.count_nonzero(run2 > h10)),
        "s4_fa_over_gate_profiles": int(np.count_nonzero(h10_fa > 0.02)),
        "per_profile": profile_rows,
        "stage_last_update_losses": stages,
        "balanced_sampling": replay,
        "validation_opened": result["validation_opened"],
        "independent_test_opened": result["independent_test_opened"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    losses = result["stage_last_update_losses"]
    lines = [
        "# C1 H10 run-10 saved-result diagnosis",
        "",
        f"**Status:** `{result['status']}`; {result['scope']}.",
        f"Mean IAE fixed/matched/H10-BC/H10-DAgger `{result['mean_iae']['fixed']:.3f}` / `{result['mean_iae']['profile_tuned']:.3f}` / `{result['mean_iae']['h10_family_bc']:.3f}` / `{result['mean_iae']['h10_dagger']:.3f}`.",
        f"H10 DAgger improved over H10 BC on `{result['improved_over_bc_profiles']}/8` profiles and over run-2 BC on `{result['improved_over_run2_profiles']}/8`; S4 FA exceeded `0.02` on `{result['s4_fa_over_gate_profiles']}/8`.",
        "| Profile | Fixed | Matched | Run-2 BC | H10 BC | H10 DAgger | S4 FA | BC→H10 IAE gain | H10 divergence |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_profile"]:
        lines.append(
            f"| {row['profile_id']} | {row['fixed_iae']:.3f} | {row['profile_tuned_iae']:.3f} | "
            f"{row['run2_bc_iae']:.3f} | {row['h10_family_bc_iae']:.3f} | {row['h10_dagger_iae']:.3f} | "
            f"{row['h10_s4_fa']:.4f} | {row['h10_gain_vs_bc']:.3f} | {row['h10_divergence']} |")
    lines.extend([
        "",
        f"Final action-loss values (BC, DAgger 1–3): `{[row['action_loss'] for row in losses]}`.",
        f"Final class-loss values (BC, DAgger 1–3): `{[row['class_loss'] for row in losses]}`.",
        f"Final parameter-loss values (BC, DAgger 1–3): `{[row['parameter_loss'] for row in losses]}`.",
        "The evaluation is a defined train-only FAIL. H10 did not meet closure or S4 FA; this is a result for the registered single run, not proof that all class/parameter-conditioned policies fail. H9 remains a separate experiment.",
        "",
    ])
    return "\n".join(lines)


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_REPORT, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_iae", "improved_over_bc_profiles", "improved_over_run2_profiles",
        "s4_fa_over_gate_profiles", "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())