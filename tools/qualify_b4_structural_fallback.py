"""Run the one-use B4 baseline-only post-hoc Path-2 qualification."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from h4_b4_structural_fallback import _atomic_json, qualify_path2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robust-tuning", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = qualify_path2(args.robust_tuning, args.protocol, args.protocol_sha256)
    _atomic_json(args.output, result)
    gate = result["family_gate"]
    print(f"B4 fallback family qualification: {result['status']}")
    print(f"fixed PID / expert lower 95% ratio={gate['fixed_pid_vs_retuned_expert'].get('lower_one_sided_95')}")
    print(f"unified robust PID / expert lower 95% ratio={gate['unified_robust_pid_vs_retuned_expert'].get('lower_one_sided_95')}")
    print(f"expert divergences={gate['expert_divergences']}; report: {args.output}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())