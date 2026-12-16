"""Design-only runtime profile for C1 robust and per-profile PID tuning."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plant_c1 as Plant
import c1_tuning as Tuning
from c1_rollouts import SCENARIOS
DESIGN_PROFILE_SEED = 150_000_000
DESIGN_NOISE_SEED = 160_000_000
DESIGN_OPTIMIZER_SEED = 165_000_000


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fit_profile(task):
    index, params, switch_params, noise, optimizer_seed, budget = task
    started = time.perf_counter()
    gains, metadata = Tuning.tune_pid(
        params, noise, optimizer_seed=optimizer_seed, robust=False, budget=budget,
        switch_params=switch_params)
    metadata["profile_index"] = index
    metadata["elapsed_seconds"] = time.perf_counter() - started
    return gains, metadata


def _sample_profiles(count, seed):
    rng = np.random.default_rng(seed)
    profiles = [Plant.sample_profile(rng) for _ in range(count)]
    switches = [Plant.sample_switch_profile(rng, profile) for profile in profiles]
    params = {key: np.concatenate([profile[key] for profile in profiles], axis=0)
              for key in profiles[0]}
    switch_params = {key: np.concatenate([profile[key] for profile in switches], axis=0)
                     for key in switches[0]}
    return params, switch_params


def profile_runtime(profile_count=4, workers=1, budget=Tuning.DEFAULT_BUDGET):
    if int(profile_count) != profile_count or profile_count < 2:
        raise ValueError("profile_count must be an integer >= 2")
    if int(workers) != workers or workers < 1:
        raise ValueError("workers must be a positive integer")
    if budget != Tuning.DEFAULT_BUDGET:
        raise ValueError(f"runtime profile uses the registered full budget {Tuning.DEFAULT_BUDGET}")
    params, switch_params = _sample_profiles(int(profile_count), DESIGN_PROFILE_SEED)
    noise = np.arange(profile_count * len(SCENARIOS), dtype=np.int64).reshape(profile_count, -1)
    noise += DESIGN_NOISE_SEED
    started = time.perf_counter()
    robust, robust_metadata = Tuning.tune_pid(
        params, noise, optimizer_seed=DESIGN_OPTIMIZER_SEED, robust=True,
        budget=budget, switch_params=switch_params)
    robust_seconds = time.perf_counter() - started

    tasks = []
    for index in range(profile_count):
        one = {key: value[index:index + 1].copy() for key, value in params.items()}
        switch = {key: value[index:index + 1].copy() for key, value in switch_params.items()}
        tasks.append((index, one, switch, noise[index:index + 1],
                      DESIGN_OPTIMIZER_SEED + 1 + index, budget))
    individual_started = time.perf_counter()
    individual_rows = []
    if workers == 1:
        individual_rows = [_fit_profile(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            individual_rows = list(pool.map(_fit_profile, tasks))
    individual_wall = time.perf_counter() - individual_started
    per_profile = [metadata["elapsed_seconds"] for _, metadata in individual_rows]
    mean_profile = float(np.mean(per_profile))
    payload = {
        "status": "DESIGN_ONLY_RUNTIME_PROFILE",
        "science_metrics_used": False,
        "qualification_profiles_read": False,
        "held_out_evaluation_noise_read": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpu_count": os.cpu_count(),
            "workers": int(workers),
        },
        "configuration": {
            "profiles": int(profile_count),
            "scenarios_per_profile": list(SCENARIOS),
            "horizon": 160,
            "cma_evaluations_per_fit": int(budget),
            "cma_population": Tuning.POPULATION,
            "design_profile_seed_start": DESIGN_PROFILE_SEED,
            "design_noise_seed_start": DESIGN_NOISE_SEED,
            "design_optimizer_seed_start": DESIGN_OPTIMIZER_SEED,
        },
        "timings_seconds": {
            "robust_fit_over_profile_panel": robust_seconds,
            "individual_fit_wall": individual_wall,
            "individual_profile_fit_mean": mean_profile,
            "individual_profile_fit_min": float(np.min(per_profile)),
            "individual_profile_fit_max": float(np.max(per_profile)),
            "forecast_individual_24_profiles_sequential": mean_profile * 24,
            "forecast_individual_40_profiles_sequential": mean_profile * 40,
            "forecast_individual_24_profiles_with_workers": mean_profile * 24 / workers,
            "forecast_individual_40_profiles_with_workers": mean_profile * 40 / workers,
        },
        "robust_fit_metadata": robust_metadata,
        "individual_profile_fits": [metadata for _, metadata in individual_rows],
        "robust_gain_sha256": hashlib.sha256(np.asarray(robust, dtype="<f8").tobytes()).hexdigest(),
        "source_hashes": {
            name: _sha256(ROOT / name) for name in (
                "plant_c1.py", "c1_rollouts.py", "c1_controllers.py",
                "c1_experts.py", "c1_tuning.py", "tools/profile_c1_tuning.py")
        },
        "interpretation": (
            "Timing only. Fit objective values and gains are not used as a baseline-gap result; "
            "linear forecasts omit robust fit, evaluation, repeats, and bootstrap costs."
        ),
    }
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = profile_runtime(args.profiles, args.workers)
    output = args.output or ROOT / "diagnostics" / f"c1_cma_runtime_{args.workers}workers.json"
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    temporary = output.with_suffix(output.suffix + ".tmp")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing runtime artifact: {output}")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"status": result["status"], "output": str(output),
                      "timings_seconds": result["timings_seconds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
