"""Fail-closed reduced-model sanity runner for the separate B3 study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from h4_b3_experts import b3_expert_builder, b3_policy_factory, expert_registry_sha256
from h4_b3_rollouts import B3ReducedRolloutEnvironment, SCENARIOS
from h4_sanity import run_level_sanity
import plant_reduced as R


def run_b3_sanity(identification, qualification, level=0, seed=65_000_000,
                  device="cpu", expansion_factor=2.0):
    """Run ordered B3 sanity checks only after matching baseline qualification."""
    if level not in (0, 1):
        raise ValueError("B3 sanity supports reduced levels 0 and 1 only")
    if not isinstance(identification, dict) or not isinstance(qualification, dict):
        raise TypeError("identification and qualification must be JSON objects")
    if qualification.get("status") != "PASS" or qualification.get("level") != level:
        raise ValueError("B3 learning sanity is blocked until the same level qualifies on baselines")
    if qualification.get("expert_registry_sha256") != expert_registry_sha256(identification):
        raise ValueError("B3 qualification expert/identification hash does not match")
    if not R.N_X == 8 or not (expansion_factor >= 1.0):
        raise ValueError("invalid B3 model contract or family expansion")

    registry = {"registry_sha256": qualification["expert_registry_sha256"]}
    result = run_level_sanity(
        level, registry, seed=seed, device=device, qualification=qualification,
        environment_factory=B3ReducedRolloutEnvironment,
        expert_builder=b3_expert_builder,
        environment_kwargs={"identification": identification,
                            "expansion_factor": float(expansion_factor)},
        model_factory=b3_policy_factory, scenario_names=SCENARIOS)
    result.update({
        "schema": "h4-b3-learning-sanity-v1",
        "study": "B3 reduced two-lag model; full ODE transfer is descriptive Level 2 only",
        "identification_sha256": qualification.get("identification_sha256"),
        "expert_registry_sha256": qualification["expert_registry_sha256"],
        "main_budget_run": False,
        "control_final_accessed": False,
        "n300_certification_run": False,
    })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identification", required=True)
    parser.add_argument("--qualification", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=65_000_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expansion-factor", type=float, default=2.0)
    args = parser.parse_args(argv)

    identification_path = Path(args.identification)
    qualification_path = Path(args.qualification)
    output_path = Path(args.output)
    identification = R.load_identification(identification_path)
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if qualification.get("identification_sha256") is not None:
        import hashlib
        actual = hashlib.sha256(identification_path.read_bytes()).hexdigest()
        if actual != qualification["identification_sha256"]:
            raise ValueError("qualification refers to a different identification report")
    result = run_b3_sanity(identification, qualification, args.level, args.seed,
                           args.device, args.expansion_factor)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing report: {output_path}")
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(f"B3 level-{args.level} sanity: {result['status']}")
    print(f"report: {output_path}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
