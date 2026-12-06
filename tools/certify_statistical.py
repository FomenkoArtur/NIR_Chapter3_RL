"""Exact profile-level Clopper-Pearson certificate for H4 failures.

This command only summarizes an already frozen independent evaluation. It does
not load models, generate holdout profiles, tune thresholds, or change criteria.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import beta


def clopper_pearson(failures: int, profiles: int, confidence: float = 0.95) -> dict:
    """Return exact two-sided and one-sided upper binomial confidence bounds."""
    if int(profiles) != profiles or profiles < 1:
        raise ValueError("profiles must be a positive integer")
    if int(failures) != failures or failures < 0 or failures > profiles:
        raise ValueError("failures must be an integer in [0, profiles]")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")

    alpha = 1.0 - confidence
    lower = 0.0 if failures == 0 else float(beta.ppf(alpha / 2.0, failures, profiles - failures + 1))
    upper = 1.0 if failures == profiles else float(beta.ppf(1.0 - alpha / 2.0,
                                                               failures + 1, profiles - failures))
    one_sided_upper = (1.0 if failures == profiles else
                       float(beta.ppf(confidence, failures + 1, profiles - failures)))
    return {
        "failures": int(failures),
        "profiles": int(profiles),
        "observed_failure_rate": failures / profiles,
        "confidence": float(confidence),
        "two_sided_exact_interval": [lower, upper],
        "one_sided_upper_bound": one_sided_upper,
        "epsilon_upper": one_sided_upper,
        "zero_failure_reference": failures == 0,
    }


def certify_profile_records(records, confidence=0.95):
    """Aggregate at independent profile granularity, never at rollout-row level."""
    by_profile = {}
    for row in records:
        if not isinstance(row, dict) or "profile_id" not in row:
            raise ValueError("each record must contain profile_id")
        if row.get("eligible", True) is not True:
            continue
        profile_id = str(row["profile_id"])
        if not profile_id:
            raise ValueError("profile_id must be nonempty")
        failed = bool(row.get("failed", False) or row.get("failure", False))
        by_profile[profile_id] = by_profile.get(profile_id, False) or failed
    if not by_profile:
        raise ValueError("no eligible independent profiles were provided")
    failures = sum(by_profile.values())
    result = clopper_pearson(failures, len(by_profile), confidence)
    result["profile_failures"] = [key for key, failed in by_profile.items() if failed]
    result["independent_unit"] = "profile_id; repeated rollouts are collapsed with any-failure"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--profiles", type=int, help="number of independent eligible profiles")
    group.add_argument("--input", type=Path, help="JSON with profile-level records under 'profiles' or 'rows'")
    parser.add_argument("--failures", type=int, help="failed profiles; required with --profiles")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.profiles is not None:
        if args.failures is None:
            parser.error("--failures is required with --profiles")
        result = clopper_pearson(args.failures, args.profiles, args.confidence)
    else:
        if args.failures is not None:
            parser.error("--failures cannot be used with --input")
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        records = payload.get("profiles", payload.get("rows"))
        if not isinstance(records, list):
            parser.error("input JSON must contain a list under 'profiles' or 'rows'")
        result = certify_profile_records(records, args.confidence)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()