"""Дополнительные saturation/slew оценки на v2_val для отчёта Части 1."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from .baselines import (PIDRegulator, load_current_cnn, load_individual_reference,
                        load_split)
from .evalkit import BOOTSTRAP_SEED, SCENARIOS, evaluate_profile, summarize_outcomes


ROOT = Path(__file__).resolve().parent
IDEAL_DIR = ROOT.parent / "ideal"


def _evaluate(objects, regulator, **limits):
    outcomes, signatures = {}, {}
    for profile_index, profile in enumerate(SCENARIOS):
        result = evaluate_profile(
            regulator, objects, profile, seed=BOOTSTRAP_SEED + profile_index,
            **limits)
        signatures[profile] = result.pop("common_start_signature_by_kind")
        outcomes[profile] = result
    return outcomes, signatures


def main():
    torch.set_num_threads(2)
    started = time.perf_counter()
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    output_path = results_dir / "part_1_constraints.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    progress_path = results_dir / "part_1_constraints_progress.json"
    objects = load_split(data_dir / "v2_val.npz")
    tuned, tuning_details = load_individual_reference(
        data_dir / "v2_val_pid_reference.npz")
    cnn, cnn_details = load_current_cnn(IDEAL_DIR / "data")
    conditions = {
        "actuator_limit_1": {"actuator_limit": 1.0},
        "actuator_limit_5": {"actuator_limit": 5.0},
        "slew_limit_0.1": {"slew_limit": 0.1},
    }
    results = {}
    progress_path.write_text(json.dumps({
        "phase": "start", "completed_conditions": [],
        "v2_test_opened": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for condition, limits in conditions.items():
        progress_path.write_text(json.dumps({
            "phase": "evaluate_condition", "active_condition": condition,
            "completed_conditions": list(results),
            "completed_results": results,
            "v2_test_opened": False,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        pid_outcomes, pid_signatures = _evaluate(
            objects, PIDRegulator(tuned), **limits)
        cnn_outcomes, cnn_signatures = _evaluate(objects, cnn, **limits)
        results[condition] = {
            "limits": limits,
            "retuned_pid": summarize_outcomes(objects, pid_outcomes),
            "cnn": summarize_outcomes(objects, cnn_outcomes,
                                       comparator=pid_outcomes),
            "shared_start_identical_signatures": pid_signatures == cnn_signatures,
        }
        progress_path.write_text(json.dumps({
            "phase": "condition_complete", "last_condition": condition,
            "completed_conditions": list(results),
            "completed_results": results,
            "v2_test_opened": False,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {
        "split": "v2_val",
        "noise_std": 0.0,
        "retuned_pid_reference": tuning_details,
        "cnn_checkpoint": cnn_details,
        "conditions": results,
        "elapsed_seconds": time.perf_counter() - started,
        "v2_test_loaded_or_evaluated": False,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({
        condition: {
            "retuned_pid_stabilized": row["retuned_pid"]["stabilization"][
                "stabilized_fraction"],
            "cnn_stabilized": row["cnn"]["stabilization"]["stabilized_fraction"],
            "shared_start": row["shared_start_identical_signatures"],
        }
        for condition, row in results.items()
    }, ensure_ascii=False, indent=2))
    print(f"Results: {output_path}")


if __name__ == "__main__":
    main()