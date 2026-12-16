"""Сопоставление трёх уже сохранённых CNN-checkpoint на v2_val."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import torch

from .baselines import (load_report_selected_cnn, load_split,
                        load_step5c_selected_cnn)
from .evalkit import BOOTSTRAP_SEED, summarize_outcomes
from .run_part1 import (_load_controller_outcomes, _run_controller,
                        _save_controller_outcomes)


ROOT = Path(__file__).resolve().parent
IDEAL_DIR = ROOT.parent / "ideal"
RESULTS_DIR = ROOT / "results"


def main():
    torch.set_num_threads(2)
    started = time.perf_counter()
    result_path = RESULTS_DIR / "part_1_cnn_variants.json"
    if result_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path}")
    objects = load_split(ROOT / "data" / "v2_val.npz")
    retuned, _ = _load_controller_outcomes(
        RESULTS_DIR / "part_1_v2_val_retuned_pid.npz")
    part1 = json.loads((RESULTS_DIR / "part_1.json").read_text(encoding="utf-8"))
    variants = {
        "step8_report_fallback": load_report_selected_cnn(IDEAL_DIR / "data"),
        "step5c_selected": load_step5c_selected_cnn(IDEAL_DIR / "data"),
    }
    summaries = {}
    progress_path = RESULTS_DIR / "part_1_cnn_variants_progress.json"
    for index, (name, (regulator, checkpoint_details)) in enumerate(
            variants.items(), start=1):
        progress_path.write_text(json.dumps({
            "phase": "evaluate_cnn_variant", "active_variant": name,
            "completed_variants": list(summaries),
            "v2_test_opened": False,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        cache_path = RESULTS_DIR / f"part_1_v2_val_{name}.npz"
        if cache_path.exists():
            outcomes, _ = _load_controller_outcomes(cache_path)
        else:
            outcomes, signatures = _run_controller(objects, regulator)
            _save_controller_outcomes(cache_path, outcomes, signatures)
        summaries[name] = {
            "checkpoint": checkpoint_details,
            "summary": summarize_outcomes(
                objects, outcomes, comparator=retuned, seed=BOOTSTRAP_SEED),
        }
        progress_path.write_text(json.dumps({
            "phase": "variant_complete", "last_variant": name,
            "completed_variants": list(summaries),
            "v2_test_opened": False,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "split": "v2_val",
        "cnn_step8_final": part1["v2_val"]["controllers"]["cnn"],
        "cnn_alternatives": summaries,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "v2_test_opened": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    progress_path.write_text(json.dumps({
        "phase": "complete", "result": result_path.name,
        "completed_variants": list(summaries), "v2_test_opened": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "step8_final": part1["v2_val"]["controllers"]["cnn"][
            "stabilization"]["stabilized_fraction"],
        **{
            name: summary["summary"]["stabilization"]["stabilized_fraction"]
            for name, summary in summaries.items()
        },
        "result": str(result_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()