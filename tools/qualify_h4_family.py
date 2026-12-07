"""Baseline-only qualification of a challenging FOPDT family before CNN sanity."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from h4_experts import load_expert_registry
from h4_family_qualification import qualify_fopdt_family


def _atomic_json(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite an existing qualification report: {destination}")
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=(0, 1), required=True)
    parser.add_argument("--level0-result", help="passing level-0 result required before level 1")
    parser.add_argument("--registry", default="tuned/h4_expert_registry_b1_sanity_20261207.json")
    parser.add_argument("--expected-registry-sha256")
    parser.add_argument("--output", default=None)
    parser.add_argument("--profiles-per-scenario", type=int, default=40)
    parser.add_argument("--noise-replicates", type=int, default=4)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--incremental-fopdt", action="store_true",
                        help="qualify with B3 incremental PI expert; keeps actuator limits in the environment")
    parser.add_argument("--seed", type=int, default=None,
                        help="optional seed; defaults to a level-specific independent block")
    args = parser.parse_args(argv)

    registry = load_expert_registry(args.registry, args.expected_registry_sha256)
    previous_level_result = None
    previous_level_hash = None
    if args.level == 1:
        if not args.level0_result:
            parser.error("--level0-result is required before level-1 family qualification")
        previous_path = Path(args.level0_result)
        previous_level_result = json.loads(previous_path.read_text(encoding="utf-8"))
        previous_level_hash = hashlib.sha256(previous_path.read_bytes()).hexdigest()
    result = qualify_fopdt_family(
        registry, args.level, profiles_per_scenario=args.profiles_per_scenario,
        noise_replicates=args.noise_replicates, seed=args.seed,
        bootstrap_resamples=args.bootstrap_resamples,
        previous_level_result=previous_level_result,
        incremental_fopdt=args.incremental_fopdt,
        previous_level_result_sha256=previous_level_hash)
    destination = args.output or (
        f"diagnostics/h4_family_qualification_b1_sanity_20261207_level_{args.level}.json")
    path = _atomic_json(destination, result)
    print(f"level {args.level} family qualification: {result['status']}")
    ratio = result["ratio_fixed_over_expert"]
    ratio_lower = result["uncertainty"]["ratio_lower_95_one_sided"]
    ratio_text = f"{ratio:.4f}" if ratio is not None else "undefined"
    ratio_lower_text = f"{ratio_lower:.4f}" if ratio_lower is not None else "undefined"
    print(f"fixed PI IAE={result['fixed_PI_mean_IAE']:.6g}; expert IAE={result['expert_mean_IAE']:.6g}; "
          f"ratio={ratio_text}")
    print(f"ratio one-sided 95% lower bound={ratio_lower_text}; "
          f"difference lower bound="
          f"{result['uncertainty']['difference_lower_95_one_sided']:.6g}")
    print(f"fixed PI divergent profiles: {result['fixed_PI_divergent_profiles']}/"
          f"{result['profile_clusters']}")
    print(f"report: {path}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())