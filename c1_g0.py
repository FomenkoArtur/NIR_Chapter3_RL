"""Seed accounting and one-use baseline-gap statistics for C1 G0."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

PROFILE_COUNT = 200
DESIGN_PROFILE_START = 150_000_000
G0_PROFILE_START = 151_000_000
G0_TUNING_NOISE_START = 167_000_000
G0_EVALUATION_NOISE_START = 168_000_000
ROBUST_OPTIMIZER_SEED = 165_000_100
INDIVIDUAL_OPTIMIZER_START = 165_001_000
BOOTSTRAP_SEED = 166_000_000
BOOTSTRAP_REPLICATES = 10_000
MINIMUM_GAP_RATIO = 1.15

SEED_LEDGER = {
    "design_profiles": [DESIGN_PROFILE_START, DESIGN_PROFILE_START + 199],
    "qualification_profiles": [G0_PROFILE_START, G0_PROFILE_START + PROFILE_COUNT - 1],
    "design_sensor_noise": [160_000_000, 160_009_999],
    "qualification_tuning_noise": [G0_TUNING_NOISE_START,
                                    G0_TUNING_NOISE_START + PROFILE_COUNT * 5 - 1],
    "qualification_evaluation_noise": [G0_EVALUATION_NOISE_START,
                                       G0_EVALUATION_NOISE_START + PROFILE_COUNT * 20 - 1],
    "optimizer": [165_000_000, 165_009_999],
    "bootstrap": [166_000_000, 166_000_999],
}


def validate_seed_ledger(ledger: dict[str, list[int]] | None = None):
    if ledger is None:
        ledger = SEED_LEDGER
    intervals = [(name, tuple(map(int, bounds))) for name, bounds in ledger.items()]
    for name, (start, end) in intervals:
        if start < 0 or end < start:
            raise ValueError(f"invalid seed range: {name}")
    for index, (left_name, left) in enumerate(intervals):
        for right_name, right in intervals[index + 1:]:
            if max(left[0], right[0]) <= min(left[1], right[1]):
                raise ValueError(f"seed ranges overlap: {left_name} and {right_name}")
    return True


def qualification_tuning_seeds(profile_index):
    if int(profile_index) != profile_index or not 0 <= profile_index < PROFILE_COUNT:
        raise ValueError("profile_index is outside the C1 G0 block")
    base = G0_TUNING_NOISE_START + int(profile_index) * 5
    return np.arange(base, base + 5, dtype=np.int64)[None, :]


def qualification_evaluation_seeds(profile_index):
    if int(profile_index) != profile_index or not 0 <= profile_index < PROFILE_COUNT:
        raise ValueError("profile_index is outside the C1 G0 block")
    base = G0_EVALUATION_NOISE_START + int(profile_index) * 20
    return np.arange(base, base + 20, dtype=np.int64).reshape(5, 4)


def profile_fingerprint(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        array = np.ascontiguousarray(np.asarray(params[key]))
        digest.update(key.encode("utf-8"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def reconcile_evaluation_registry(registry: dict[str, Any], evaluation_row_count,
                                  repair_partial=False):
    """Reconcile registry state with atomic evaluation-row files after a crash."""
    if int(evaluation_row_count) != evaluation_row_count or not 0 <= evaluation_row_count <= PROFILE_COUNT:
        raise ValueError("evaluation_row_count must be in [0, profile_count]")
    updated: dict[str, Any] = dict(registry)
    current_count = int(updated.get("evaluation_profile_rows_saved", 0) or 0)
    needs_repair = (evaluation_row_count > 0
                    and (updated.get("seed_block_status") != "consumed"
                         or current_count != evaluation_row_count))
    if needs_repair and not repair_partial:
        raise RuntimeError("registry does not reflect atomically saved evaluation rows")
    if needs_repair:
        updated.update({
            "seed_block_status": "consumed",
            "attempt_status": "RUNNING",
            "attempt_count": 1,
            "evaluation_metrics_computed": True,
            "evaluation_profile_rows_saved": int(evaluation_row_count),
            "recovery_note": "reconciled registry with atomically saved evaluation rows",
        })
    return updated


def atomic_write_json(path, payload, *, create_only=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if create_only and path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if create_only:
            os.rename(temporary, path)
        else:
            os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def atomic_write_text(path, text, *, create_only=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if create_only and path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    data = str(text)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if create_only:
            os.rename(temporary, path)
        else:
            os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def aggregate_g0(rows, bootstrap_seed=BOOTSTRAP_SEED,
                 bootstrap_replicates=BOOTSTRAP_REPLICATES):
    """Aggregate a complete profile table; never accept partial evaluation rows."""
    if len(rows) != PROFILE_COUNT:
        raise ValueError(f"G0 requires all {PROFILE_COUNT} profile rows")
    ids = [row.get("profile_index") for row in rows]
    if sorted(ids) != list(range(PROFILE_COUNT)):
        raise ValueError("G0 rows must contain every profile exactly once")
    ordered = sorted(rows, key=lambda row: row["profile_index"])
    fixed = np.asarray([row["fixed"]["primary_iae"] for row in ordered], dtype=float)
    matched = np.asarray([row["profile_tuned"]["primary_iae"] for row in ordered], dtype=float)
    matched_divergence = np.asarray([row["profile_tuned"]["divergence"] for row in ordered], dtype=bool)
    divergence_count = int(matched_divergence.sum())
    if (not np.isfinite(fixed).all() or not np.isfinite(matched).all()
            or np.any(fixed < 0.0) or np.any(matched <= 0.0)):
        return {
            "status": "FAIL" if divergence_count else "UNDEFINED",
            "reason": ("profile-tuned PID diverged; numeric ratio unavailable" if divergence_count
                       else "invalid or nonpositive profile IAE"),
            "profile_count": len(ordered),
            "profile_tuned_divergence_count": divergence_count,
        }
    if len(fixed) != len(matched):
        return {"status": "UNDEFINED", "reason": "unequal paired profile count"}
    observed = float(fixed.mean() / matched.mean())
    rng = np.random.default_rng(int(bootstrap_seed))
    draws = rng.integers(0, len(fixed), size=(int(bootstrap_replicates), len(fixed)))
    ratios = fixed[draws].mean(axis=1) / matched[draws].mean(axis=1)
    ci = np.quantile(ratios, (0.025, 0.975))
    lower = float(np.quantile(ratios, 0.05))
    no_matched_divergence = not bool(matched_divergence.any())
    status = "PASS" if lower >= MINIMUM_GAP_RATIO and no_matched_divergence else "FAIL"
    return {
        "status": status,
        "profile_count": len(fixed),
        "mean_iae_fixed": float(fixed.mean()),
        "mean_iae_profile_tuned": float(matched.mean()),
        "ratio_of_means_fixed_over_profile_tuned": observed,
        "profile_cluster_bootstrap_two_sided_95_ci": [float(ci[0]), float(ci[1])],
        "profile_cluster_bootstrap_one_sided_95_lcb": lower,
        "minimum_lcb_gate": MINIMUM_GAP_RATIO,
        "profile_tuned_divergence_count": divergence_count,
        "profile_tuned_divergence_gate": no_matched_divergence,
        "bootstrap_seed": int(bootstrap_seed),
        "bootstrap_replicates": int(bootstrap_replicates),
    }
