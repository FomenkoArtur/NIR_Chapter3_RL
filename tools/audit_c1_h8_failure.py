"""Read-only per-profile and training-curve audit of the completed H8 run."""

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

RESULT = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8" / "resumed_result_revision6.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h8_scenario_aware_run8"
DATA_DIR = ROOT / "diagnostics" / "c1_h8_scenario_aware_run8"
OUT_JSON = ROOT / "diagnostics" / "c1_h8_failure_diagnosis.json"
OUT_MD = ROOT / "docs" / "C1_H8_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _stage_summary(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    profiles = result["profiles"]
    controller_names = ("fixed", "profile_tuned", "run2_bc", "h5_dagger",
                        "h6_dagger", "h7_family_bc", "h8_family_bc", "h8_dagger")
    iae = {name: np.asarray([
        (row[name] if name in ("fixed", "profile_tuned") else row["policies"][name])["primary_iae"]
        for row in profiles], dtype=float) for name in controller_names}
    fa = np.asarray([row["policies"]["h8_dagger"]["false_action_s4"] for row in profiles], dtype=float)
    divergence = [bool(row["policies"]["h8_dagger"]["divergence"]) for row in profiles]
    bc_to_dagger = iae["h8_family_bc"] - iae["h8_dagger"]
    run2_to_dagger = iae["run2_bc"] - iae["h8_dagger"]
    update_stages = [
        _stage_summary("h8_family_bc", 8_000),
        *[_stage_summary(f"h8_dagger_{round_index}", 1_000) for round_index in (1, 2, 3)],
    ]
    balanced = [_read(DATA_DIR / f"scenario_balanced_round_{index}.json")
                for index in (1, 2, 3)]
    means = {name: float(values.mean()) for name, values in iae.items()}
    profile_rows = []
    for index, row in enumerate(profiles):
        profile_rows.append({
            "profile_index": int(row["profile_index"]),
            "fixed_iae": float(iae["fixed"][index]),
            "matched_pid_iae": float(iae["profile_tuned"][index]),
            "run2_bc_iae": float(iae["run2_bc"][index]),
            "h5_dagger_iae": float(iae["h5_dagger"][index]),
            "h6_dagger_iae": float(iae["h6_dagger"][index]),
            "h7_family_bc_iae": float(iae["h7_family_bc"][index]),
            "h8_family_bc_iae": float(iae["h8_family_bc"][index]),
            "h8_dagger_iae": float(iae["h8_dagger"][index]),
            "h8_s4_fa": float(fa[index]),
            "h8_family_bc_to_dagger_iae_gain": float(bc_to_dagger[index]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H8 saved train-only outputs; no rollout/training/holdout",
        "manifest_sha256": result["manifest_sha256"],
        "candidate_checkpoint_sha256": result["candidate_checkpoint_sha256"],
        "profile_count": len(profiles),
        "profile_ids": [int(row["profile_index"]) for row in profiles],
        "mean_primary_iae": means,
        "profile_rows": profile_rows,
        "h8_family_bc_to_dagger_iae_improvement_by_profile": bc_to_dagger.tolist(),
        "h8_improved_over_family_bc_profiles": int(np.count_nonzero(bc_to_dagger > 0.0)),
        "h8_improved_over_run2_bc_profiles": int(np.count_nonzero(run2_to_dagger > 0.0)),
        "h8_paired_improvement_lcb95_vs_run2_bc": result["gates"][
            "paired_iae_improvement_vs_run2_BC"]["lcb95"],
        "h8_s4_fa_by_profile": fa.tolist(),
        "h8_s4_fa_above_002_profiles": int(np.count_nonzero(fa > 0.02)),
        "h8_divergence_profiles": divergence,
        "training_stage_last_updates": update_stages,
        "balanced_sampling_stats": balanced,
        "validation_opened": result["validation_opened"],
        "independent_test_opened": result["independent_test_opened"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    lines = [
        "# C1 H8 saved-result diagnosis",
        "",
        f"**Scope/status:** `{result['scope']}`; H8 controller gates `{result['status']}`.",
        f"Mean primary IAE: fixed `{result['mean_primary_iae']['fixed']:.3f}`, matched PID `{result['mean_primary_iae']['profile_tuned']:.3f}`, H8 family-BC `{result['mean_primary_iae']['h8_family_bc']:.3f}`, H8 DAgger `{result['mean_primary_iae']['h8_dagger']:.3f}`.",
        f"H8 DAgger improved over its family-BC model on `{result['h8_improved_over_family_bc_profiles']}/8` profiles, but over run-2 BC on only `{result['h8_improved_over_run2_bc_profiles']}/8`; paired LCB95 was `{result['h8_paired_improvement_lcb95_vs_run2_bc']:.4f}`.",
        f"S4 FA exceeded `0.02` on `{result['h8_s4_fa_above_002_profiles']}/8` profiles; divergence `{sum(result['h8_divergence_profiles'])}/8`.",
        "| Profile | Fixed PID | Matched PID | Run-2 BC | H5 DAgger | H6 DAgger | H7 BC | H8 BC | H8 DAgger | S4 FA | BC→H8 IAE gain |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["profile_rows"]:
        lines.append(
            f"| {row['profile_index']} | {row['fixed_iae']:.3f} | {row['matched_pid_iae']:.3f} | "
            f"{row['run2_bc_iae']:.3f} | {row['h5_dagger_iae']:.3f} | {row['h6_dagger_iae']:.3f} | "
            f"{row['h7_family_bc_iae']:.3f} | {row['h8_family_bc_iae']:.3f} | "
            f"{row['h8_dagger_iae']:.3f} | {row['h8_s4_fa']:.4f} | "
            f"{row['h8_family_bc_to_dagger_iae_gain']:.3f} |")
    lines.extend([
        "",
        f"Last update action-loss trajectory: `{[stage['action_loss'] for stage in result['training_stage_last_updates']]}`; quiet-action loss: `{[stage['false_action_loss'] for stage in result['training_stage_last_updates']]}`.",
        "Diagnostic interpretation only: a high H8 DAgger action loss/FA and a negative paired improvement are consistent with a failed imitation/adaptation path; they do not prove a unique causal mechanism. Holdouts remain sealed.",
    ])
    return "\n".join(lines) + "\n"


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_MD, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_primary_iae", "h8_improved_over_family_bc_profiles",
        "h8_improved_over_run2_bc_profiles", "h8_s4_fa_above_002_profiles",
        "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())