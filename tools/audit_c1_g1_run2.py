"""Audit run-2 supervised imitation only on its recorded train-only dataset."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from numpy.typing import NDArray
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_g1_protocol as G1
import c1_training as Training
import plant_c1 as Plant
from c1_policy import C1CNN

G1_MANIFEST_PATH = ROOT / "diagnostics" / "c1_g1_sanity_manifest_revision9.json"
G1_SCREEN_PATH = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"
G1_RESULT_PATH = ROOT / "diagnostics" / "c1_g1_sanity_result.json"
RUN1_RECORD_PATH = ROOT / "diagnostics" / "c1_g1_sanity_run1_technical_failure.json"
RUN2_OVERFIT_PATH = ROOT / "diagnostics" / "c1_g1_overfit_result.json"
RUN2_UPDATE_PATH = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_updates" / "update_002000.json"
RUN2_CHECKPOINT_PATH = ROOT / "checkpoints" / "c1_g1_sanity_seed165003001" / "overfit_latest.pt"
OUTPUT_PATH = ROOT / "diagnostics" / "c1_g1_run2_train_audit.json"
REPORT_PATH = ROOT / "docs" / "C1_G1_RUN2_DIAGNOSIS.md"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _r2(target, prediction, mask=None):
    target_array = np.asarray(target).reshape(-1)
    prediction_array = np.asarray(prediction).reshape(-1)
    if target_array.shape != prediction_array.shape:
        raise ValueError("R2 target and prediction shapes differ")
    target_values = [float(value) for value in target_array]
    prediction_values = [float(value) for value in prediction_array]
    if mask is not None:
        selected = [bool(value) for value in np.asarray(mask).reshape(-1)]
        if len(selected) != len(target_values):
            raise ValueError("R2 mask length differs from sample count")
        target_values = [value for value, keep in zip(target_values, selected) if keep]
        prediction_values = [value for value, keep in zip(prediction_values, selected) if keep]
    if not target_values:
        return None
    mean = math.fsum(target_values) / len(target_values)
    denominator = math.fsum((value - mean) ** 2 for value in target_values)
    if denominator <= 1e-15:
        return None
    numerator = math.fsum((actual - predicted) ** 2
                          for actual, predicted in zip(target_values, prediction_values))
    return float(1.0 - numerator / denominator)


def audit_run2():
    for path in (G1_MANIFEST_PATH, G1_SCREEN_PATH, G1_RESULT_PATH, RUN1_RECORD_PATH,
                 RUN2_OVERFIT_PATH, RUN2_UPDATE_PATH, RUN2_CHECKPOINT_PATH):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(G1_MANIFEST_PATH.read_text(encoding="utf-8"))
    screen = json.loads(G1_SCREEN_PATH.read_text(encoding="utf-8"))
    sanity = json.loads(G1_RESULT_PATH.read_text(encoding="utf-8"))
    run1 = json.loads(RUN1_RECORD_PATH.read_text(encoding="utf-8"))
    overfit = json.loads(RUN2_OVERFIT_PATH.read_text(encoding="utf-8"))
    update = json.loads(RUN2_UPDATE_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(RUN2_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    if manifest.get("schema") != "c1-g1-train-only-freeze-v8-resume":
        raise ValueError("unexpected C1 G1 source manifest revision")
    if (sanity.get("status") != "FAIL" or overfit.get("status") != "FAIL"
            or update.get("update") != 2000 or checkpoint.get("update") != 2000):
        raise ValueError("run-2 overfit evidence is incomplete or inconsistent")
    if checkpoint.get("source_hashes") != manifest.get("files"):
        raise ValueError("run-2 checkpoint source hash map does not match the G1 manifest")
    if (run1.get("status") != "NOT EVALUATED / TECHNICAL FAILURE"
            or run1.get("updates_completed") != 100):
        raise ValueError("run-1 technical failure record is inconsistent")
    selected_index = int(screen["selected_hard_profiles"][0])
    screen_row = screen["profiles"][selected_index]
    rng = np.random.default_rng(G1.profile_seed(selected_index))
    params = Plant.sample_profile(rng)
    switch = Plant.sample_switch_profile(rng, params)
    if (G0.profile_fingerprint(params) != screen_row["profile_sha256"]
            or G0.profile_fingerprint(switch) != screen_row["switch_sha256"]):
        raise ValueError("run-2 training profile differs from the frozen baseline screen")
    fit = json.loads((ROOT / "diagnostics" / "c1_g1_profile_tuning"
                      / f"profile_{selected_index:03d}.json").read_text(encoding="utf-8"))
    if (fit.get("profile_sha256") != screen_row["profile_sha256"]
            or fit.get("switch_sha256") != screen_row["switch_sha256"]):
        raise ValueError("run-2 teacher-gain record does not match the selected profile")
    noise = np.arange(G1.OVERFIT_DEMO_NOISE_START,
                      G1.OVERFIT_DEMO_NOISE_START + 20, dtype=np.int64).reshape(1, 5, 4)
    datasets = []
    for repeat in range(4):
        datasets.append(Training.collect_expert_sequences(
            params, switch, np.asarray(fit["initial_gains"])[None, ...],
            noise[:, :, repeat], switch_gains=np.asarray(fit["switch_gains"])[None, ...]))
    dataset = Training.concatenate_datasets(*datasets)
    dataset_hash = Training.sequence_dataset_sha256(dataset)
    if dataset_hash != overfit.get("training_dataset_sha256"):
        raise ValueError("reconstructed run-2 expert dataset hash differs from the recorded fit")
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(dataset), 1024):
            x = torch.as_tensor(dataset.history[start:start + 1024], dtype=torch.float32)
            action, _, _ = model.forward_all(x)
            predictions.append(action.cpu().numpy())
    predicted = np.concatenate(predictions, axis=0)
    target = np.asarray(dataset.action_target, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error: NDArray[np.float64] = np.asarray(predicted - target, dtype=np.float64)
    channel_rows = []
    classes = dataset.class_target
    for class_id, class_name in enumerate(Plant.CLASS_NAMES):
        mask = classes == class_id
        values: NDArray[np.float64] = np.asarray(error[np.broadcast_to(mask, error.shape)], dtype=np.float64)
        channel_rows.append({"class_id": class_id, "class_name": class_name,
                             "sample_count": int(mask.sum()),
                             "action_target_r2": _r2(target, predicted, mask),
                             "action_rmse_normalized": float(np.sqrt(np.mean(values ** 2)))
                             if len(values) else None,
                             "action_bias_normalized": float(values.mean()) if len(values) else None})
    train_r2 = _r2(target, predicted)
    result: dict[str, Any] = {
        "status": "TRAIN_DATA_DIAGNOSTIC_ONLY",
        "run2_scientific_gate": "FAIL",
        "run1_status": "NOT EVALUATED / TECHNICAL FAILURE",
        "overfit_closure": overfit["closure"]["closure_ratio_of_means"],
        "closed_loop_eval_repeated": False,
        "validation_or_test_read": False,
        "dataset_sha256": dataset_hash,
        "dataset_size": len(dataset),
        "action_prediction": {
            "train_r2": train_r2,
            "normalized_rmse": float(np.sqrt(np.mean(error ** 2))),
            "normalized_mae": float(np.mean(np.abs(error))),
            "mean_abs_target": float(np.mean(np.abs(target))),
            "fraction_targets_at_limit": float((np.abs(target) >= 1.0 - 1e-6).mean()),
            "per_class": channel_rows,
        },
        "training_curve": {
            "first_update_loss": json.loads(
                (RUN2_CHECKPOINT_PATH.parent / "overfit_updates" / "update_000001.json")
                .read_text(encoding="utf-8"))["train_loss"],
            "last_update_loss": update["train_loss"],
            "last_action_loss": update["action_loss"],
            "last_false_action_loss": update["false_action_loss"],
        },
        "checkpoint_sha256": _sha256(RUN2_CHECKPOINT_PATH),
        "g1_manifest_sha256": _sha256(G1_MANIFEST_PATH),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


def _render_report(result):
    metric = lambda value: "UNDEFINED" if value is None else f"{value:.4f}"
    lines = [
        "# C1 G1 run-2 train-data diagnosis",
        "",
        "**Status:** train-data diagnostic only; run-2 overfit remains a defined FAIL.",
        "**Scope:** existing teacher trajectories only; no closed-loop replay, validation, or independent test was run.",
        "",
        f"- Run-2 closed-loop closure: `{result['overfit_closure']:.4f}` (historical run result; not recalculated).",
        f"- Dataset hash/size: `{result['dataset_sha256']}` / `{result['dataset_size']}` windows.",
        f"- In-sample action regression: R² `{metric(result['action_prediction']['train_r2'])}`, normalized RMSE `{result['action_prediction']['normalized_rmse']:.4f}`, MAE `{result['action_prediction']['normalized_mae']:.4f}`.",
        f"- Target saturation fraction: `{result['action_prediction']['fraction_targets_at_limit']:.4%}`.",
        f"- Training loss: `{result['training_curve']['first_update_loss']:.6f}` at update 1 to `{result['training_curve']['last_update_loss']:.6f}` at update 2000; action loss `{result['training_curve']['last_action_loss']:.6f}`, quiet-action penalty `{result['training_curve']['last_false_action_loss']:.6f}`.",
        "",
        "These in-sample numbers diagnose the existing BC fit only. They do not change the overfit gate or authorize family/DAgger/validation/test evaluation.",
        "",
    ]
    for row in result["action_prediction"]["per_class"]:
        lines.append(f"- Class {row['class_name']}: n=`{row['sample_count']}`, R² `{row['action_target_r2']}`; normalized RMSE `{row['action_rmse_normalized']}`.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)
    result = audit_run2()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    report = args.report if args.report.is_absolute() else ROOT / args.report
    G0.atomic_write_json(output, result, create_only=True)
    G0.atomic_write_text(report, _render_report(result), create_only=True)
    print(json.dumps({"status": result["status"], "output": str(output),
                      "report": str(report), "train_r2": result["action_prediction"]["train_r2"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
