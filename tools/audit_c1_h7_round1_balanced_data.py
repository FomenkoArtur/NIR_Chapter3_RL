"""Read-only count audit of H7 family-BC versus DAgger quiet-window strata."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import c1_g0 as G0
import c1_training as Training

DATA_DIR = ROOT / "diagnostics" / "c1_h7_balanced_dagger_run7"
FAMILY_DATA = DATA_DIR / "family_bc_dataset.npz"
DAGGER_DATA = DATA_DIR / "dagger_round_1_dataset.npz"
REGISTRY = ROOT / "diagnostics" / "c1_h7_seed_registry_revision7.json"
RESULT = ROOT / "diagnostics" / "c1_h7_round1_balanced_data_audit.json"
REPORT = ROOT / "docs" / "C1_H7_ROUND1_BALANCED_DATA_DIAGNOSIS.md"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_dataset(path):
    with np.load(path, allow_pickle=False) as data:
        dataset = Training.C1SequenceDataset(**{key: data[key].copy() for key in (
            "history", "action_target", "parameter_target", "parameter_mask",
            "class_target", "quiet_mask", "profile_index")})
    dataset.validate()
    quiet = np.asarray(dataset.quiet_mask, dtype=bool)
    return {
        "rows": int(len(dataset)),
        "all_channels_quiet_rows": int(quiet.all(axis=1).sum()),
        "all_channels_quiet_fraction": float(quiet.all(axis=1).mean()),
        "any_channel_quiet_rows": int(quiet.any(axis=1).sum()),
        "per_channel_quiet_rows": quiet.sum(axis=0).astype(int).tolist(),
        "profile_ids": np.unique(dataset.profile_index).astype(int).tolist(),
        "file_sha256": _sha256(path),
        "sequence_dataset_sha256": Training.sequence_dataset_sha256(dataset),
    }


def audit():
    with REGISTRY.open(encoding="utf-8") as stream:
        registry = json.load(stream)
    family, dagger = _read_dataset(FAMILY_DATA), _read_dataset(DAGGER_DATA)
    status = "DATA_STRATUM_UNDEFINED_FOR_BALANCED_DAGGER" if dagger["all_channels_quiet_rows"] == 0 else "DEFINED"
    return {
        "status": "TRAIN_DATA_DIAGNOSTIC_ONLY",
        "balanced_stratum_status": status,
        "sampler_precondition": "each source requires at least one all-channel quiet and one other row",
        "family_bc": family,
        "dagger_round_1": dagger,
        "h7_registry_status": registry.get("run_status"),
        "h7_technical_error": registry.get("technical_failure", {}).get("error"),
        "dagger_round_1_rollout_seed_status": registry.get("rollout_seed_status"),
        "dagger_round_1_optimizer_status": registry.get("dagger_optimizer_update_status"),
        "holdout_opened": bool(registry.get("validation_opened") or registry.get("independent_test_opened")),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(result):
    family, dagger = result["family_bc"], result["dagger_round_1"]
    return "\n".join([
        "# C1 H7 DAgger round-1 balanced-stratum diagnosis",
        "",
        "**Status:** read-only train-data diagnostic; no rollouts, optimizer updates, evaluation, or holdout were run.",
        f"- Family BC: `{family['rows']}` rows; all-channel quiet `{family['all_channels_quiet_rows']}` (`{family['all_channels_quiet_fraction']:.4f}`); per-channel quiet `{family['per_channel_quiet_rows']}`.",
        f"- DAgger round 1: `{dagger['rows']}` rows; all-channel quiet `{dagger['all_channels_quiet_rows']}` (`{dagger['all_channels_quiet_fraction']:.4f}`); per-channel quiet `{dagger['per_channel_quiet_rows']}`.",
        f"- Balanced sampler gate: `{result['balanced_stratum_status']}`; DAgger optimizer status `{result['dagger_round_1_optimizer_status']}`; holdout opened `{result['holdout_opened']}`.",
        "The report describes the saved quiet-mask labels only; it is not a controller acceptance result.",
        "",
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args(argv)
    result = audit()
    G0.atomic_write_json(RESULT, result, create_only=True)
    G0.atomic_write_text(REPORT, _report(result), create_only=True)
    print(json.dumps({"status": result["status"],
                      "balanced_stratum_status": result["balanced_stratum_status"],
                      "family_quiet_rows": result["family_bc"]["all_channels_quiet_rows"],
                      "dagger_quiet_rows": result["dagger_round_1"]["all_channels_quiet_rows"],
                      "holdout_opened": result["holdout_opened"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
