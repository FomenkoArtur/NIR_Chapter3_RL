"""Design-only runtime profile for one per-profile B5 CMA-ES PID fit per plant class."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_reduced_b4 as B4
from tools import qualify_b5_baseline_gap as B5

SENSOR_SEED_START = 145_100_000
OPTIMIZER_SEED_START = 145_200_000
PROFILE_CLASSES = tuple(range(len(B4.CLASS_NAMES)))


def _representative_profile(class_id: int):
    class_ids = np.full((1, B4.N_X), int(class_id), dtype=np.int64)
    return B4.product_params("nominal", B=1, class_ids=class_ids)


def _profile_one(class_id: int, budget: int):
    params = _representative_profile(class_id)
    started = time.perf_counter()
    _, metadata = B5._fit_cma_es(
        params,
        max_evaluations=budget,
        optimizer_seed=OPTIMIZER_SEED_START + class_id,
        sensor_seed_start=SENSOR_SEED_START + class_id * len(B5.SCENARIOS),
        robust=False,
    )
    elapsed = time.perf_counter() - started
    return {
        "class_id": class_id,
        "class_name": B4.CLASS_NAMES[class_id],
        "profile_id": f"nominal_homogeneous_class_{class_id}",
        "sensor_seed_start": SENSOR_SEED_START + class_id * len(B5.SCENARIOS),
        "optimizer_seed": OPTIMIZER_SEED_START + class_id,
        "objective_evaluations": metadata["objective_evaluations"],
        "scenarios_per_evaluation": len(B5.SCENARIOS),
        "rollouts": metadata["objective_evaluations"] * len(B5.SCENARIOS),
        "horizon_ticks": B5.HORIZON,
        "elapsed_seconds": elapsed,
    }


def run_profile(workers: int, budget: int):
    if workers < 1 or workers > len(PROFILE_CLASSES):
        raise ValueError(f"workers must be in [1, {len(PROFILE_CLASSES)}]")
    if budget not in B5.BUDGETS:
        raise ValueError(f"budget must be one of {B5.BUDGETS}")
    started = time.perf_counter()
    if workers == 1:
        rows = [_profile_one(class_id, budget) for class_id in PROFILE_CLASSES]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_profile_one, PROFILE_CLASSES, [budget] * len(PROFILE_CLASSES)))
    elapsed = time.perf_counter() - started
    return {
        "schema": "b5-cmaes-runtime-profile-v1",
        "purpose": "design-only compute profiling; no qualification or scientific gate",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "workers": workers,
        "budget_per_profile": budget,
        "class_results": rows,
        "total_elapsed_seconds": elapsed,
        "mean_profile_seconds": float(np.mean([row["elapsed_seconds"] for row in rows])),
        "estimated_sequential_24_profile_seconds": float(
            np.mean([row["elapsed_seconds"] for row in rows]) * 24),
        "estimated_sequential_40_profile_seconds": float(
            np.mean([row["elapsed_seconds"] for row in rows]) * 40),
        "qualification_data_access": False,
        "held_out_metric_access": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if not output.resolve().is_relative_to(ROOT):
        raise ValueError("runtime profile output must stay inside the project")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite runtime profile: {output}")
    result = run_profile(args.workers, args.budget)
    result["output"] = output.relative_to(ROOT).as_posix()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
