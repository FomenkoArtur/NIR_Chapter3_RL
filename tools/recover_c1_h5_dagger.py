"""Resume only the missing H5 DAgger round from saved train-only artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_evaluation as Evaluation
import c1_g0 as G0
import c1_h5_protocol as H5
import c1_training as Training
from c1_policy import C1CNN
from tools import freeze_c1_h5_recovery as Freeze
from tools import run_c1_h5_dagger as H5Run

RECOVERY_RUN_ID = 5
RECOVERY_DIR = ROOT / "checkpoints" / "c1_h5_dagger_recovery_run5"
RESULT_PATH = Freeze.RECOVERY_RESULT
REPORT_PATH = ROOT / "docs" / "C1_H5_DAGGER_RECOVERY_RESULT.md"
EVALUATION_DIR = ROOT / "diagnostics" / "c1_h5_dagger_recovery_run5" / "evaluation_profiles"


def _read(path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _update_registry(**fields):
    registry = _read(Freeze.RECOVERY_REGISTRY)
    registry.update(fields)
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    G0.atomic_write_json(Freeze.RECOVERY_REGISTRY, registry)
    return registry


def _failure(error, *, stage):
    payload = {
        "status": "NOT EVALUATED / TECHNICAL FAILURE",
        "recovery_run_id": RECOVERY_RUN_ID,
        "stage": stage,
        "error": repr(error),
        "traceback": traceback.format_exc(),
        "validation_opened": False,
        "independent_test_opened": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not RESULT_PATH.exists():
        G0.atomic_write_json(RESULT_PATH, payload, create_only=True)
    _update_registry(run_status=payload["status"], technical_failure=payload,
                     validation_opened=False, independent_test_opened=False)
    return payload


def _paired_rows(indices, profiles, switches, initial, target, fixed_gains,
                 run2_model, recovery_model, noise):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    manifest_hash = _sha256(Freeze.RECOVERY_MANIFEST)
    for local_index, profile_index in enumerate(indices):
        path = EVALUATION_DIR / f"profile_{local_index:02d}.json"
        seed_row = noise[local_index].reshape(-1).tolist()
        if path.is_file():
            row = _read(path)
            if (row.get("paired_noise_seeds") != seed_row
                    or row.get("manifest_sha256") != manifest_hash):
                raise ValueError(f"H6 saved evaluation profile {local_index} has mismatched provenance")
            registry = _read(Freeze.RECOVERY_REGISTRY)
            if registry.get("evaluation_active_profile") == local_index:
                _update_registry(evaluation_active_profile=None,
                                 evaluation_profiles_completed=local_index + 1)
            continue
        registry = _read(Freeze.RECOVERY_REGISTRY)
        if registry.get("evaluation_active_profile") is not None:
            raise RuntimeError("recovery evaluation has an active profile without a saved result; do not replay")
        _update_registry(evaluation_seed_status="consumed",
                         evaluation_active_profile=local_index,
                         stage="paired_train_evaluation")
        row = H5Run.paired_profile_evaluation(
            local_index, profiles, switches, fixed_gains, initial, target,
            run2_model, recovery_model, noise)
        row.update({"source_profile_index": int(profile_index),
                    "paired_noise_seeds": seed_row,
                    "manifest_sha256": manifest_hash})
        G0.atomic_write_json(path, row, create_only=True)
        _update_registry(evaluation_active_profile=None,
                         evaluation_profiles_completed=local_index + 1)
    return [_read(EVALUATION_DIR / f"profile_{index:02d}.json")
            for index in range(len(indices))]


def _rows(rows, key):
    return [{"primary_iae": row[key]["primary_iae"],
             "divergence": row[key]["divergence"],
             "false_action_s4": row[key]["false_action_s4"]}
            for row in rows]


def _render_report(result):
    gate = result["gates"]
    lines = [
        "# C1 H5 technical recovery run 5",
        "",
        f"**Status:** `{result['status']}`; this is train-only evidence and is not validation/independent-test acceptance.",
        f"**Parent H5 run 3:** `NOT EVALUATED / TECHNICAL FAILURE` before round-3 update summary; saved DAgger labels and round-2 checkpoint were continued without replaying rollout seeds.",
        f"**Run 5:** warm-started from saved DAgger round-2; fresh update seed `{H5.DAGGER_RECOVERY_SEED}`; updates `{H5.UPDATES_PER_ROUND}`.",
        f"**Gates:** overfit closure `{gate['overfit'].get('closure_ratio_of_means')}`; family closure `{gate['family'].get('closure_ratio_of_means')}`; paired run-2-to-recovery IAE improvement LCB95 `{gate['paired_iae_improvement'].get('lcb95')}`; max S4 FA `{gate['max_s4_false_action']}`; divergence `{gate['dagger_divergence']}.",
        "Validation, independent-test, control/final and N=300 remain sealed.",
        "",
        "| Profile | Fixed IAE | Matched PID IAE | Run-2 BC IAE | Recovery IAE | S4 FA | Diverged |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in result["profiles"]:
        lines.append(
            f"| {row['source_profile_index']} | {row['fixed']['primary_iae']} | "
            f"{row['profile_tuned']['primary_iae']} | {row['run2_bc']['primary_iae']} | "
            f"{row['run3_dagger']['primary_iae']} | {row['run3_dagger']['false_action_s4']} | "
            f"{row['run3_dagger']['divergence']} |")
    return "\n".join(lines) + "\n"


def run_recovery():
    Freeze.verify_recovery()
    manifest = _read(Freeze.RECOVERY_MANIFEST)
    registry = _read(Freeze.RECOVERY_REGISTRY)
    if RESULT_PATH.exists():
        return _read(RESULT_PATH)
    if registry.get("run_status") not in {"NOT_STARTED", "RUNNING"} or registry.get("run_count") not in {0, 1}:
        raise RuntimeError("only one H6 continuation is allowed")
    try:
        model = C1CNN()
        checkpoint = torch.load(Freeze.ROUND2_CHECKPOINT, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        datasets = [_load_dataset(path) for path in (
            ROOT / "diagnostics" / "c1_h5_dagger_run3" / f"dagger_round_{i}_dataset.npz"
            for i in range(1, 4))]
        data_hashes = [Training.sequence_dataset_sha256(dataset) for dataset in datasets]
        round3_file = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "dagger_round_3_dataset.npz"
        round3_file_hash = _sha256(round3_file)
        old_h5_registry = _read(Freeze.PREVIOUS_REGISTRY)
        expected_file_hash = manifest["files"][
            "diagnostics/c1_h5_dagger_run3/dagger_round_3_dataset.npz"]
        if (round3_file_hash != expected_file_hash
                or round3_file_hash != manifest["round3_dataset_sha256"]
                or round3_file_hash != old_h5_registry["dagger_round_3_dataset_sha256"]
                or data_hashes[2] != old_h5_registry["dagger_round_3_dataset_hash"]):
            raise ValueError("saved round-3 DAgger file/content hashes differ from frozen H5 registry")
        training_data = Training.concatenate_datasets(*datasets)
        training_dataset_hash = Training.sequence_dataset_sha256(training_data)
    except Exception as error:
        raise RuntimeError(f"H6 preflight failed before consuming recovery seed: {error!r}") from error

    if registry.get("run_status") == "NOT_STARTED":
        _update_registry(run_status="RUNNING", run_count=1,
                         recovery_seed_status="consumed",
                         training_dataset_sha256=training_dataset_hash,
                         started_utc=datetime.now(timezone.utc).isoformat(),
                         validation_opened=False, independent_test_opened=False)
    try:
        update_result = Training.train_updates(
            model, training_data, updates=H5.UPDATES_PER_ROUND,
            seed=H5.DAGGER_RECOVERY_SEED, run_directory=RECOVERY_DIR,
            stage="h6_recover_dagger_3", batch_size=H5.BATCH_SIZE,
            learning_rate=1e-3, source_hashes=manifest["files"], resume=True)
    except Exception as error:
        return _failure(error, stage="round3_recovery_training")

    screen = _read(Freeze.ROOT / "diagnostics" / "c1_g1_train_profile_screen.json")
    indices, profiles, switches, initial, target = H5Run.load_profiles_and_gains(screen)
    fixed_gains = np.asarray(_read(Freeze.ROOT / "diagnostics" / "c1_g0_qualification_result.json")
                             ["robust_pid_gains"], dtype=float)
    run2_payload = torch.load(Freeze.RUN2_CHECKPOINT, map_location="cpu", weights_only=False)
    run2_model = C1CNN()
    run2_model.load_state_dict(run2_payload["model_state_dict"])
    run2_model.eval(), model.eval()
    try:
        _update_registry(evaluation_seed_status="consumed", stage="paired_train_evaluation")
        rows = _paired_rows(indices, profiles, switches, initial, target, fixed_gains,
                            run2_model, model, H5.evaluation_noise())
    except Exception as error:
        return _failure(error, stage="paired_train_evaluation")
    fixed_rows, matched_rows = _rows(rows, "fixed"), _rows(rows, "profile_tuned")
    run2_rows, recovery_rows = _rows(rows, "run2_bc"), _rows(rows, "run3_dagger")
    overfit = Evaluation.gap_closure(fixed_rows[:1], matched_rows[:1], recovery_rows[:1])
    family = Evaluation.gap_closure(fixed_rows, matched_rows, recovery_rows)
    improvement = H5.paired_iae_improvement(run2_rows, recovery_rows)
    divergence = any(row["divergence"] for row in recovery_rows)
    fa_values = [row["false_action_s4"] for row in recovery_rows]
    maximum_fa = max(float(value) for value in fa_values) if all(value is not None for value in fa_values) else None
    gate_status = H5.h5_gate_status(overfit, family, divergence, maximum_fa, improvement)
    result = {
        "status": gate_status,
        "run_id": "C1-H5-DAGGER-run5-continuation",
        "train_only": True,
        "validation_opened": False,
        "independent_test_opened": False,
        "gates": {"overfit": overfit, "family": family,
                  "paired_iae_improvement": improvement,
                  "dagger_divergence": divergence, "max_s4_false_action": maximum_fa},
        "profiles": rows,
        "recovery_update": update_result,
        "training_dataset_sha256": training_dataset_hash,
        "round3_dataset_sha256": data_hashes[2],
        "run2_checkpoint_sha256": _sha256(Freeze.RUN2_CHECKPOINT),
        "recovery_checkpoint_sha256": _sha256(RECOVERY_DIR / "h6_recover_dagger_3_latest.pt"),
        "manifest_sha256": _sha256(Freeze.RECOVERY_MANIFEST),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(RESULT_PATH, result, create_only=True)
    G0.atomic_write_text(REPORT_PATH, _render_report(result), create_only=True)
    _update_registry(run_status="COMPLETED", recovery_gate_status=gate_status,
                     run_result_sha256=_sha256(RESULT_PATH), completed_utc=datetime.now(timezone.utc).isoformat(),
                     validation_opened=False, independent_test_opened=False)
    return result


def _load_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    return dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    result = Freeze.verify_recovery() if args.verify else run_recovery()
    print(json.dumps({"status": result.get("status"), "result": str(RESULT_PATH)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())