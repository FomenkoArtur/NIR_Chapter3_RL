"""Read-only per-profile and training-curve audit of the completed H11 result."""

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

RESULT = ROOT / "diagnostics" / "c1_h11_evaluation_result.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h11_structured_pid_run11"
DATA_DIR = ROOT / "diagnostics" / "c1_h11_structured_pid_run11"
OUT_JSON = ROOT / "diagnostics" / "c1_h11_failure_diagnosis.json"
OUT_REPORT = ROOT / "docs" / "C1_H11_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _last_update(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    rows = result["profiles"]
    controllers = ("fixed", "profile_tuned", "run2_bc", "h5_dagger", "h6_dagger",
                   "h7_family_bc", "h8_dagger", "h9_dagger", "h10_dagger",
                   "h11_family_bc", "h11_dagger")
    values = {name: np.asarray([
        (row[name] if name in ("fixed", "profile_tuned")
         else row["policies"][name])["primary_iae"] for row in rows], dtype=float)
        for name in controllers}
    candidate_fa = np.asarray([row["policies"]["h11_dagger"]["false_action_s4"] for row in rows], dtype=float)
    stage_summaries = [_last_update("h11_family_bc", 8_000)] + [
        _last_update(f"h11_dagger_{round_index}", 1_000) for round_index in (1, 2, 3)]
    replay_stats = [_read(DATA_DIR / f"h11_balanced_round_{round_index}.json")
                    for round_index in (1, 2, 3)]
    per_profile = []
    for index, row in enumerate(rows):
        per_profile.append({
            "profile_id": int(row["profile_index"]),
            "fixed_iae": float(values["fixed"][index]),
            "matched_pid_iae": float(values["profile_tuned"][index]),
            "run2_bc_iae": float(values["run2_bc"][index]),
            "h11_family_bc_iae": float(values["h11_family_bc"][index]),
            "h11_dagger_iae": float(values["h11_dagger"][index]),
            "h11_s4_fa": float(candidate_fa[index]),
            "h11_divergence": bool(row["policies"]["h11_dagger"]["divergence"]),
            "dagger_iae_gain_vs_h11_bc": float(values["h11_family_bc"][index]
                                                - values["h11_dagger"][index]),
            "dagger_iae_gain_vs_run2_bc": float(values["run2_bc"][index]
                                                 - values["h11_dagger"][index]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H11 saved train-only metrics and update summaries",
        "mean_iae": {name: float(array.mean()) for name, array in values.items()},
        "per_profile": per_profile,
        "h11_dagger_improved_over_bc_profiles": int(np.count_nonzero(values["h11_family_bc"]
                                                                         > values["h11_dagger"])),
        "h11_dagger_improved_over_run2_profiles": int(np.count_nonzero(values["run2_bc"]
                                                                           > values["h11_dagger"])),
        "h11_s4_fa_over_gate_profiles": int(np.count_nonzero(candidate_fa > 0.02)),
        "stage_last_update_losses": stage_summaries,
        "balanced_replay_stats": replay_stats,
        "validation_opened": result["validation_opened"],
        "independent_test_opened": result["independent_test_opened"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    stages = result["stage_last_update_losses"]
    lines = [
        "# C1 H11 run-11 failure diagnosis",
        "",
        f"**Status:** `{result['status']}`; {result['scope']}. No rollout/metric was recomputed.",
        f"Mean IAE fixed/matched/run-2/H11-BC/H11-Dagger: `{result['mean_iae']['fixed']:.3f}` / `{result['mean_iae']['profile_tuned']:.3f}` / `{result['mean_iae']['run2_bc']:.3f}` / `{result['mean_iae']['h11_family_bc']:.3f}` / `{result['mean_iae']['h11_dagger']:.3f}`.",
        f"H11 DAgger improved over H11 BC on `{result['h11_dagger_improved_over_bc_profiles']}/8` profiles and over run-2 BC on `{result['h11_dagger_improved_over_run2_profiles']}/8`; S4 FA exceeded 0.02 on `{result['h11_s4_fa_over_gate_profiles']}/8`.",
        "| Profile | Fixed | Matched | Run-2 BC | H11 BC | H11 DAgger | S4 FA | BC→H11 IAE gain | Divergence |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_profile"]:
        lines.append(
            f"| {row['profile_id']} | {row['fixed_iae']:.3f} | {row['matched_pid_iae']:.3f} | "
            f"{row['run2_bc_iae']:.3f} | {row['h11_family_bc_iae']:.3f} | "
            f"{row['h11_dagger_iae']:.3f} | {row['h11_s4_fa']:.4f} | "
            f"{row['dagger_iae_gain_vs_h11_bc']:.3f} | {row['h11_divergence']} |")
    lines.extend([
        "",
        f"Final action-loss values (BC, DAgger 1–3): `{[stage['action_loss'] for stage in stages]}`.",
        f"Final class-loss values (BC, DAgger 1–3): `{[stage['class_loss'] for stage in stages]}`.",
        f"Final parameter-loss values (BC, DAgger 1–3): `{[stage['parameter_loss'] for stage in stages]}`.",
        "The H11 candidate is a defined train-only FAIL. Secondary paired improvement does not compensate for failed closure and S4 false-action gates; this is evidence for the registered run, not proof all structured gain schedulers fail.",
        "",
    ])
    return "\n".join(lines)


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_REPORT, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_iae", "h11_dagger_improved_over_bc_profiles",
        "h11_dagger_improved_over_run2_profiles", "h11_s4_fa_over_gate_profiles",
        "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())