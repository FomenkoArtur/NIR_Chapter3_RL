"""Read-only inspection of the saved H5 round-3 dataset/checkpoint-failure state."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import c1_g0 as G0
import c1_training as Training
from c1_policy import C1CNN

DATASET = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "dagger_round_3_dataset.npz"
REGISTRY = ROOT / "diagnostics" / "c1_h5_dagger_seed_registry.json"
FAILURE = ROOT / "diagnostics" / "c1_h5_dagger_run3" / "result.json"
H5_MANIFEST = ROOT / "diagnostics" / "c1_h5_dagger_manifest.json"
UPDATE_DIR = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_3_updates"
ROUND_DATA_DIR = ROOT / "diagnostics" / "c1_h5_dagger_run3"
ROUND2_CHECKPOINT = ROOT / "checkpoints" / "c1_h5_dagger_run3" / "h5_dagger_2_latest.pt"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect():
    with DATASET.open("rb"):
        pass
    with np.load(DATASET, allow_pickle=False) as data:
        arrays = {name: data[name].copy() for name in data.files}
    with REGISTRY.open(encoding="utf-8") as stream:
        registry = json.load(stream)
    with FAILURE.open(encoding="utf-8") as stream:
        failure = json.load(stream)
    with H5_MANIFEST.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    update_files = sorted(UPDATE_DIR.glob("update_*.json")) if UPDATE_DIR.exists() else []
    round_datasets = []
    for round_index in range(1, 4):
        path = ROUND_DATA_DIR / f"dagger_round_{round_index}_dataset.npz"
        with np.load(path, allow_pickle=False) as data:
            round_datasets.append(Training.C1SequenceDataset(**{
                key: data[key].copy() for key in (
                    "history", "action_target", "parameter_target", "parameter_mask",
                    "class_target", "quiet_mask", "profile_index")}))
    aggregate = Training.concatenate_datasets(*round_datasets)
    checkpoint = torch.load(ROUND2_CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("source_hashes") != manifest.get("files"):
        raise ValueError("round-2 checkpoint source hashes differ from the frozen H5 manifest")
    model = C1CNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    forward_status = "PASS"
    forward_error = None
    try:
        indices = np.arange(min(128, len(aggregate)), dtype=np.int64)
        batch = Training._batch_tensors(aggregate, indices, torch.device("cpu"))
        with torch.no_grad():
            loss, parts = Training.c1_multitask_loss(model, *batch)
        if not torch.isfinite(loss).item() or not all(torch.isfinite(value).item() for value in parts.values()):
            forward_status = "NONFINITE"
    except Exception as exc:
        forward_status = "FAIL"
        forward_error = {"error": repr(exc), "traceback": traceback.format_exc()}
    backward_status = "NOT RUN"
    backward_error = None
    gradient_norm = None
    try:
        rng = np.random.default_rng(178_000_002)
        indices = rng.integers(0, len(aggregate), size=128)
        batch = Training._batch_tensors(aggregate, indices, torch.device("cpu"))
        model.zero_grad(set_to_none=True)
        loss, _ = Training.c1_multitask_loss(model, *batch)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        backward_status = ("PASS" if np.isfinite(gradient_norm)
                           and all(parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                                   for parameter in model.parameters()) else "NONFINITE")
    except Exception as exc:
        backward_status = "FAIL"
        backward_error = {"error": repr(exc), "traceback": traceback.format_exc()}
    memory_probe_status = "PASS"
    memory_probe_error = None
    try:
        for _ in range(100):
            Training._process_memory_bytes()
    except Exception as exc:
        memory_probe_status = "FAIL"
        memory_probe_error = {"error": repr(exc), "traceback": traceback.format_exc()}
    return {
        "status": "READ_ONLY_DIAGNOSTIC",
        "dataset_sha256": sha256(DATASET),
        "arrays": {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                           "finite": bool(np.isfinite(value).all())}
                   for name, value in arrays.items()},
        "dataset_rows": int(arrays["history"].shape[0]),
        "registry_stage": registry.get("stage"),
        "registry_active_round": registry.get("active_round"),
        "registry_completed_rounds": registry.get("completed_dagger_rounds"),
        "failure": failure,
        "round3_update_summary_count": len(update_files),
        "round3_last_update_file": update_files[-1].name if update_files else None,
        "round2_checkpoint_sha256": sha256(ROUND2_CHECKPOINT),
        "h5_manifest_sha256": sha256(H5_MANIFEST),
        "aggregated_training_rows": len(aggregate),
        "round_datasets": [len(dataset) for dataset in round_datasets],
        "read_only_batch_forward_status": forward_status,
        "read_only_batch_forward_error": forward_error,
        "read_only_backward_no_optimizer_step_status": backward_status,
        "read_only_backward_error": backward_error,
        "gradient_norm_before_clip": gradient_norm,
        "memory_probe_status": memory_probe_status,
        "memory_probe_error": memory_probe_error,
        "validation_or_test_opened": False,
        "optimizer_steps_run": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "diagnostics" / "c1_h5_dagger_failure_readonly_audit.json")
    args = parser.parse_args(argv)
    result = inspect()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    G0.atomic_write_json(output, result, create_only=True)
    print(json.dumps({"status": result["status"], "output": str(output),
                      "forward": result["read_only_batch_forward_status"],
                      "backward": result["read_only_backward_no_optimizer_step_status"],
                      "memory": result["memory_probe_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
