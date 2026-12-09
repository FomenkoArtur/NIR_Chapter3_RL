"""Run exactly one predeclared baseline-only B4 family design iteration."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h4_b4_structural_design import atomic_write_json, evaluate_cross_tuning_design


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = evaluate_cross_tuning_design(args.iteration, args.output)
    atomic_write_json(args.output, result)
    print(f"B4 design iteration {args.iteration}: {result['off_diagonal_pass_count']}/12 cross cells PASS")
    print(f"qualification decision: {'eligible_for_one_use_baseline_qualification' if result['cross_tuning_pass'] else 'continue_predeclared_design_or_fallback'}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())