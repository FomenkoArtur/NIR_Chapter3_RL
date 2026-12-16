"""Read-only per-profile/update-summary diagnosis of the completed H12 run."""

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
import c1_h12_protocol as H12

RESULT = ROOT / "diagnostics" / "c1_h12_evaluation_result.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h12_adapter_pid_run12"
DATA_DIR = ROOT / "diagnostics" / "c1_h12_adapter_pid_run12"
OUT_JSON = ROOT / "diagnostics" / "c1_h12_failure_diagnosis.json"
OUT_REPORT = ROOT / "docs" / "C1_H12_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _last_update(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    profiles = result["profiles"]
    controllers = ("fixed", "profile_tuned", "run2_bc", "h9_dagger", "h10_dagger",
                   "h11_dagger", "h12_family_bc", "h12_dagger")
    iae = {name: np.asarray([
        (row[name] if name in ("fixed", "profile_tuned")
         else row["policies"][name])["primary_iae"] for row in profiles], dtype=float)
        for name in controllers}
    fa = np.asarray([row["policies"]["h12_dagger"]["false_action_s4"] for row in profiles], dtype=float)
    stages = [_last_update("h12_family_bc", H12.BC_UPDATES)] + [
        _last_update(f"h12_dagger_{index}", H12.DAGGER_UPDATES_PER_ROUND)
        for index in range(1, H12.DAGGER_ROUNDS + 1)]
    balanced = [_read(DATA_DIR / f"h12_balanced_round_{index}.json")
                for index in range(1, H12.DAGGER_ROUNDS + 1)]
    profile_rows = []
    for index, row in enumerate(profiles):
        profile_rows.append({
            "profile_id": int(row["profile_index"]),
            **{f"{name}_iae": float(iae[name][index]) for name in controllers},
            "h12_s4_fa": float(fa[index]),
            "h12_gain_vs_bc": float(iae["h12_family_bc"][index] - iae["h12_dagger"][index]),
            "h12_divergence": bool(row["policies"]["h12_dagger"]["divergence"]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H12 saved train-only metrics/update summaries; no rollout or metric recomputation",
        "manifest_sha256": result["evaluation_manifest_sha256"],
        "candidate_checkpoint_sha256": result["candidate_checkpoint_sha256"],
        "gates": result["gates"],
        "mean_iae": {name: float(value.mean()) for name, value in iae.items()},
        "dagger_improved_over_bc_profiles": int(np.count_nonzero(iae["h12_family_bc"]
                                                                     > iae["h12_dagger"])),
        "s4_fa_over_gate_profiles": int(np.count_nonzero(fa > 0.02)),
        "divergence_profiles": int(sum(row["h12_divergence"] for row in profile_rows)),
        "per_profile": profile_rows,
        "stage_last_update_losses": stages,
        "balanced_sampling_stats": balanced,
        "validation_opened": result["validation_opened"],
        "independent_test_opened": result["independent_test_opened"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    stages = result["stage_last_update_losses"]
    lines = [
        "# C1 H12 run-12 failure diagnosis",
        "",
        f"**Status:** `{result['status']}`; {result['scope']}.",
        f"Mean IAE fixed/matched/H12-BC/H12-DAgger `{result['mean_iae']['fixed']:.3f}` / `{result['mean_iae']['profile_tuned']:.3f}` / `{result['mean_iae']['h12_family_bc']:.3f}` / `{result['mean_iae']['h12_dagger']:.3f}`.",
        f"H12 DAgger improved over H12 BC on `{result['dagger_improved_over_bc_profiles']}/8` profiles; S4 FA exceeded `0.02` on `{result['s4_fa_over_gate_profiles']}/8`; divergence `{result['divergence_profiles']}/8`.",
        "| Profile | Fixed | Matched | Run-2 BC | H12 BC | H12 DAgger | S4 FA | BC→H12 IAE gain | Divergence |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_profile"]:
        lines.append(
            f"| {row['profile_id']} | {row['fixed_iae']:.3f} | {row['profile_tuned_iae']:.3f} | "
            f"{row['run2_bc_iae']:.3f} | {row['h12_family_bc_iae']:.3f} | "
            f"{row['h12_dagger_iae']:.3f} | {row['h12_s4_fa']:.4f} | "
            f"{row['h12_gain_vs_bc']:.3f} | {row['h12_divergence']} |")
    lines.extend([
        "",
        f"Final action-loss values (BC, DAgger 1–3): `{[row['action_loss'] for row in stages]}`.",
        f"Final class-loss values (BC, DAgger 1–3): `{[row['class_loss'] for row in stages]}`.",
        f"Final parameter-loss values (BC, DAgger 1–3): `{[row['parameter_loss'] for row in stages]}`.",
        "Interpretation is limited to this one registered train-only H12 run; no general claim follows. Holdouts remain sealed.",
        "",
    ])
    return "\n".join(lines)


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_REPORT, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_iae", "dagger_improved_over_bc_profiles",
        "s4_fa_over_gate_profiles", "divergence_profiles",
        "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())