"""Read-only field-by-field audit of the saved C1 H6 family-BC continuation state."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_h6_protocol as H6
import c1_training as Training

MANIFEST_PATH = ROOT / "diagnostics" / "c1_h6_manifest.json"
REGISTRY_PATH = ROOT / "diagnostics" / "c1_h6_seed_registry.json"
FAMILY_DATASET_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "family_bc_dataset.npz"
FAMILY_CHECKPOINT_PATH = ROOT / "checkpoints" / "c1_h6_family_bc_dagger_run6" / "h6_family_bc_latest.pt"
DAGGER1_DATASET_PATH = ROOT / "diagnostics" / "c1_h6_family_bc_dagger_run6" / "dagger_round_1_dataset.npz"
OUTPUT_PATH = ROOT / "diagnostics" / "c1_h6_resume_preflight_audit.json"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    return dataset


def inspect():
    manifest, registry = _read(MANIFEST_PATH), _read(REGISTRY_PATH)
    checkpoint = torch.load(FAMILY_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    family = _dataset(FAMILY_DATASET_PATH)
    dagger1 = _dataset(DAGGER1_DATASET_PATH)
    current_source_hashes = manifest.get("files", {})
    checkpoint_source_hashes = checkpoint.get("source_hashes", {})
    missing = sorted(set(current_source_hashes) - set(checkpoint_source_hashes))
    extra = sorted(set(checkpoint_source_hashes) - set(current_source_hashes))
    changed = sorted(name for name in set(current_source_hashes) & set(checkpoint_source_hashes)
                     if current_source_hashes[name] != checkpoint_source_hashes[name])
    return {
        "status": "READ_ONLY_DIAGNOSTIC",
        "validation_or_test_read": False,
        "optimizer_update_performed": False,
        "manifest_sha256": _sha256(MANIFEST_PATH),
        "checkpoint_file_sha256": _sha256(FAMILY_CHECKPOINT_PATH),
        "checkpoint_update": checkpoint.get("update"),
        "checkpoint_seed": checkpoint.get("seed"),
        "expected_run_seed": H6.RUN_SEED,
        "checkpoint_dataset_sha256": checkpoint.get("dataset_sha256"),
        "recomputed_family_dataset_sha256": Training.sequence_dataset_sha256(family),
        "registry_family_dataset_sha256": registry.get("family_bc_dataset_hash"),
        "family_dataset_file_sha256": _sha256(FAMILY_DATASET_PATH),
        "registry_family_dataset_file_sha256": registry.get("family_bc_dataset_file_sha256"),
        "dagger_round1_dataset_rows": len(dagger1),
        "dagger_round1_dataset_file_sha256": _sha256(DAGGER1_DATASET_PATH),
        "registry_dagger_round1_dataset_file_sha256": registry.get("dagger_round_1_dataset_file_sha256"),
        "source_hashes_exact_match": checkpoint_source_hashes == current_source_hashes,
        "source_hash_keys_missing_from_checkpoint": missing,
        "source_hash_keys_extra_in_checkpoint": extra,
        "source_hash_values_changed": changed[:20],
        "source_hash_mismatch_count": len(missing) + len(extra) + len(changed),
        "h6_registry_run_status": registry.get("run_status"),
        "h6_registry_stage": registry.get("stage"),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def main():
    result = inspect()
    G0.atomic_write_json(OUTPUT_PATH, result, create_only=True)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
