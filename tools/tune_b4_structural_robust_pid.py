"""Tune the unified B4 robust PID using only the registered Level-0 design profiles."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h4_b4_structural_fallback import _atomic_json, tune_unified_robust_pid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-evaluations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=88_950_001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = tune_unified_robust_pid(args.max_evaluations, args.seed)
    _atomic_json(args.output, result)
    print(f"unified robust PID tuning complete: {result['cma']['actual_evaluations']} CMA-ES evaluations")
    print(f"gains: {result['gains']}")
    print(f"development mean IAE={result['fit']['mean_total_IAE']:.6g}; divergences={result['fit']['divergent_episodes']}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())