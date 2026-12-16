"""Read-only per-profile and training-curve audit of the H15 train-only result."""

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
import c1_h15_protocol as H15

RESULT = ROOT / "diagnostics" / "c1_h15_supervised_gain_run15" / "result.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h15_supervised_gain_run15"
DATA_DIR = ROOT / "diagnostics" / "c1_h15_supervised_gain_run15"
OUT_JSON = ROOT / "diagnostics" / "c1_h15_failure_diagnosis.json"
OUT_REPORT = ROOT / "docs" / "C1_H15_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _last_update(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    rows = result["profiles"]
    keys = ("fixed", "profile_tuned", "run2_bc", "h5_dagger", "h6_dagger",
            "h7_family_bc", "h8_dagger", "h9_dagger", "h10_dagger",
            "h11_dagger", "h12_dagger", "h15_family_bc", "h15_dagger")
    iae = {name: np.asarray([
        (row[name] if name in ("fixed", "profile_tuned")
         else row["policies"][name])["primary_iae"] for row in rows], dtype=float)
        for name in keys}
    fa = np.asarray([row["policies"]["h15_dagger"]["false_action_s4"] for row in rows], dtype=float)
    divergence = [bool(row["policies"]["h15_dagger"]["divergence"]) for row in rows]
    stages = [_last_update("h15_family_bc", H15.BC_UPDATES)] + [
        _last_update(f"h15_dagger_{round_index}", H15.DAGGER_UPDATES_PER_ROUND)
        for round_index in range(1, H15.DAGGER_ROUNDS + 1)]
    replay = [_read(DATA_DIR / f"h15_balanced_round_{round_index}.json")
              for round_index in range(1, H15.DAGGER_ROUNDS + 1)]
    per_profile = []
    for index, row in enumerate(rows):
        per_profile.append({
            "profile_id": int(row["profile_index"]),
            **{f"{name}_iae": float(iae[name][index]) for name in keys},
            "h15_fa": float(fa[index]), "h15_divergence": divergence[index],
            "h15_gain_vs_bc": float(iae["h15_family_bc"][index] - iae["h15_dagger"][index]),
            "h15_gain_vs_run2": float(iae["run2_bc"][index] - iae["h15_dagger"][index]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H15 saved train-only metrics and update summaries",
        "manifest_sha256": result["manifest_sha256"],
        "candidate_checkpoint_sha256": result["candidate_checkpoint_sha256"],
        "gates": result["gates"],
        "mean_iae": {name: float(values.mean()) for name, values in iae.items()},
        "dagger_improved_over_bc_profiles": int(np.count_nonzero(iae["h15_family_bc"] > iae["h15_dagger"])),
        "dagger_improved_over_run2_profiles": int(np.count_nonzero(iae["run2_bc"] > iae["h15_dagger"])),
        "s4_fa_over_gate_profiles": int(np.count_nonzero(fa > 0.02)),
        "divergence_profiles": int(sum(divergence)),
        "per_profile": per_profile, "stage_last_update_losses": stages,
        "balanced_sampling": replay,
        "validation_opened": result["validation_opened"],
        "independent_test_opened": result["independent_test_opened"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    stages = result["stage_last_update_losses"]
    lines = [
        "# C1 H15 run-15 failure diagnosis",
        "",
        f"**Status:** `{result['status']}`; {result['scope']}.",
        f"Mean IAE fixed/matched/H15-BC/H15-DAgger `{result['mean_iae']['fixed']:.3f}` / `{result['mean_iae']['profile_tuned']:.3f}` / `{result['mean_iae']['h15_family_bc']:.3f}` / `{result['mean_iae']['h15_dagger']:.3f}`.",
        f"DAgger improved versus H15 BC on `{result['dagger_improved_over_bc_profiles']}/8` profiles and versus run-2 BC on `{result['dagger_improved_over_run2_profiles']}/8`; S4 FA exceeded `0.02` on `{result['s4_fa_over_gate_profiles']}/8`; divergence `{result['divergence_profiles']}/8`.",
        "| Profile | Fixed | Matched | Run-2 BC | H15 BC | H15 DAgger | S4 FA | BC→H15 IAE gain | Divergence |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_profile"]:
        lines.append(
            f"| {row['profile_id']} | {row['fixed_iae']:.3f} | {row['profile_tuned_iae']:.3f} | "
            f"{row['run2_bc_iae']:.3f} | {row['h15_family_bc_iae']:.3f} | {row['h15_dagger_iae']:.3f} | "
            f"{row['h15_fa']:.4f} | {row['h15_gain_vs_bc']:.3f} | {row['h15_divergence']} |")
    lines.extend([
        "",
        f"Action loss (BC, DAgger 1–3): `{[row['action_loss'] for row in stages]}`.",
        f"Gain loss (BC, DAgger 1–3): `{[row['gain_loss'] for row in stages]}`.",
        "H15 is a defined FAIL under unchanged gates. Its positive paired secondary comparison does not overcome negative closure and S4 false-action failures; no general claim follows.",
        "",
    ])
    return "\n".join(lines)


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_REPORT, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_iae", "dagger_improved_over_bc_profiles", "s4_fa_over_gate_profiles",
        "divergence_profiles", "validation_opened", "independent_test_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())