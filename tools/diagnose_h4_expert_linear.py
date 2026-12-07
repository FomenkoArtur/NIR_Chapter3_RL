"""Held-out level-0 linear identifiability diagnostic; does not train a CNN."""

import argparse
import json
from pathlib import Path

from h4_linear_diagnostics import diagnose_expert_linear_mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-trajectories", type=int, default=16)
    parser.add_argument("--heldout-trajectories", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=140)
    parser.add_argument("--alpha", type=float, default=1e-6)
    parser.add_argument("--output", type=Path,
                        default=Path("diagnostics/h4_b2_expert_linear_diagnostic.json"))
    args = parser.parse_args()
    if args.train_trajectories < 1 or args.heldout_trajectories < 1:
        parser.error("trajectory counts must be positive")

    result = diagnose_expert_linear_mapping(
        train_sensor_seeds=range(65_500_000, 65_500_000 + args.train_trajectories),
        validation_sensor_seeds=range(65_600_000, 65_600_000 + args.heldout_trajectories),
        horizon=args.horizon, alpha=args.alpha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "profile_id": result["profile_id"],
        "heldout_action_rows": result["heldout_action_rows"],
        "r2": {key: value["r2_pooled"] for key, value in result["regressions"].items()},
        "expert_action_diagnostics": result["expert_action_diagnostics"],
    }, indent=2))


if __name__ == "__main__":
    main()
