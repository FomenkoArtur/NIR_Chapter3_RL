"""Read-only diagnosis of frozen H9 train-only outputs and stage losses."""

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

RESULT = ROOT / "diagnostics" / "c1_h9_evaluation_result_revision5.json"
RUN_DIR = ROOT / "checkpoints" / "c1_h9_class_conditioned_run9"
DIAGNOSTICS = ROOT / "diagnostics" / "c1_h9_class_conditioned_run9"
OUT_JSON = ROOT / "diagnostics" / "c1_h9_failure_diagnosis.json"
OUT_REPORT = ROOT / "docs" / "C1_H9_FAILURE_DIAGNOSIS.md"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _update(stage, update):
    return _read(RUN_DIR / f"{stage}_updates" / f"update_{update:06d}.json")


def diagnose():
    result = _read(RESULT)
    profiles = result["profiles"]
    h9_dagger = np.asarray([row["policies"]["h9_dagger"]["primary_iae"] for row in profiles])
    h9_bc = np.asarray([row["policies"]["h9_family_bc"]["primary_iae"] for row in profiles])
    fixed = np.asarray([row["fixed"]["primary_iae"] for row in profiles])
    run2 = np.asarray([row["policies"]["run2_bc"]["primary_iae"] for row in profiles])
    fa = np.asarray([row["policies"]["h9_dagger"]["false_action_s4"] for row in profiles])
    stages = [_update("h9_family_bc", 8_000)] + [
        _update(f"h9_dagger_{round_index}", 1_000) for round_index in (1, 2, 3)]
    replay = [_read(DIAGNOSTICS / f"h9_balanced_round_{index}.json")
              for index in (1, 2, 3)]
    per_profile = []
    for index, row in enumerate(profiles):
        per_profile.append({
            "profile_id": row["profile_index"],
            "fixed_iae": float(fixed[index]),
            "run2_bc_iae": float(run2[index]),
            "h9_family_bc_iae": float(h9_bc[index]),
            "h9_dagger_iae": float(h9_dagger[index]),
            "h9_dagger_false_action_s4": float(fa[index]),
            "dagger_iae_gain_vs_h9_bc": float(h9_bc[index] - h9_dagger[index]),
            "dagger_iae_gain_vs_run2_bc": float(run2[index] - h9_dagger[index]),
        })
    return {
        "status": result["status"],
        "scope": "read-only H9 frozen train-only artifacts; no new rollout, optimizer, or evaluation",
        "manifest_sha256": result["evaluation_manifest_sha256"],
        "checkpoint_sha256": result["candidate_checkpoint_sha256"],
        "gates": result["gates"],
        "mean_iae": {"fixed": float(fixed.mean()), "run2_bc": float(run2.mean()),
                     "h9_family_bc": float(h9_bc.mean()), "h9_dagger": float(h9_dagger.mean())},
        "dagger_improved_vs_h9_bc_profiles": int(np.count_nonzero(h9_bc > h9_dagger)),
        "dagger_improved_vs_run2_bc_profiles": int(np.count_nonzero(run2 > h9_dagger)),
        "s4_fa_over_gate_profiles": int(np.count_nonzero(fa > 0.02)),
        "divergence_profiles": int(sum(bool(row["policies"]["h9_dagger"]["divergence"])
                                       for row in profiles)),
        "per_profile": per_profile,
        "stage_last_update_losses": stages,
        "scenario_balanced_replay": replay,
        "holdouts_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    losses = result["stage_last_update_losses"]
    lines = [
        "# C1 H9 run-9 failure diagnosis",
        "",
        f"**Status:** `{result['status']}`; {result['scope']}.",
        f"Mean IAE fixed/run-2 BC/H9-BC/H9-DAgger: `{result['mean_iae']['fixed']:.3f}` / `{result['mean_iae']['run2_bc']:.3f}` / `{result['mean_iae']['h9_family_bc']:.3f}` / `{result['mean_iae']['h9_dagger']:.3f}`.",
        f"DAgger improved IAE over H9 BC on `{result['dagger_improved_vs_h9_bc_profiles']}/8` profiles and over run-2 BC on `{result['dagger_improved_vs_run2_bc_profiles']}/8`; S4 FA exceeded `0.02` on `{result['s4_fa_over_gate_profiles']}/8`; divergence `{result['divergence_profiles']}/8`.",
        "| Profile | Fixed | Run-2 BC | H9 BC | H9 DAgger | S4 FA | BC→DAgger IAE gain |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["per_profile"]:
        lines.append(
            f"| {row['profile_id']} | {row['fixed_iae']:.3f} | {row['run2_bc_iae']:.3f} | "
            f"{row['h9_family_bc_iae']:.3f} | {row['h9_dagger_iae']:.3f} | "
            f"{row['h9_dagger_false_action_s4']:.4f} | {row['dagger_iae_gain_vs_h9_bc']:.3f} |")
    lines.extend([
        "",
        f"Final action-loss values (BC, DAgger 1–3): `{[row['action_loss'] for row in losses]}`.",
        f"Final class-loss values (BC, DAgger 1–3): `{[row['class_loss'] for row in losses]}`.",
        "H9 is a defined train-only FAIL. H9-class-conditioned action used predicted probabilities, not privileged class labels; the positive paired improvement secondary gate does not override the failed closure and S4 false-action gates. This diagnosis does not establish a unique cause or general impossibility.",
        "",
    ])
    return "\n".join(lines)


def main():
    result = diagnose()
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    G0.atomic_write_text(OUT_REPORT, _report(result), create_only=True)
    print(json.dumps({key: result[key] for key in (
        "status", "mean_iae", "dagger_improved_vs_h9_bc_profiles",
        "dagger_improved_vs_run2_bc_profiles", "s4_fa_over_gate_profiles",
        "divergence_profiles", "holdouts_opened")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())