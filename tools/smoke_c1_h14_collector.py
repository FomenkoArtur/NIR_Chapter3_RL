"""Design-only smoke of H14's per-repeat DAgger rollout-noise adapter."""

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
import c1_g1_protocol as G1
import c1_h14_protocol as H14
import c1_h14_training as H14Training
import plant_c1 as Plant
from c1_h13_policy import C1H13GainPolicy
from c1_policy import C1CNNController

OUT_JSON = ROOT / "diagnostics" / "c1_h14_collector_design_smoke.json"
OUT_REPORT = ROOT / "docs" / "C1_H14_COLLECTOR_DESIGN_SMOKE.md"
GAIN_BOUNDS = ROOT / "diagnostics" / "c1_h11_gain_bounds.json"
PROFILE_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _profile_inputs(profile_ids):
    profiles, switches, initial, target = [], [], [], []
    for profile_index in profile_ids:
        rng = np.random.default_rng(G1.profile_seed(profile_index))
        profile = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, profile)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning"
                    / f"profile_{profile_index:03d}.json")
        row = _read(PROFILE_SCREEN)["profiles"][profile_index]
        if (G0.profile_fingerprint(profile) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H14 design profile {profile_index} hash mismatch")
        profiles.append(profile)
        switches.append(switch)
        initial.append(fit["initial_gains"])
        target.append(fit["switch_gains"])
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return stack(profiles), stack(switches), np.stack(initial), np.stack(target)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_smoke():
    if OUT_JSON.exists() or OUT_REPORT.exists():
        raise FileExistsError("H14 collector design smoke outputs already exist")
    screen = _read(PROFILE_SCREEN)
    selected = list(screen["selected_hard_profiles"][:2])
    profiles, switches, initial, target = _profile_inputs(selected)
    seeds = np.arange(H14.DESIGN_SMOKE_SEEDS[0], H14.DESIGN_SMOKE_SEEDS[1] + 1,
                      dtype=np.int64).reshape(2, H14.SCENARIO_COUNT, H14.NOISE_REPEATS)
    bounds = _read(GAIN_BOUNDS)
    policy = C1CNNController(C1H13GainPolicy(
        np.asarray(bounds["gain_base"], dtype=np.float32),
        np.asarray(bounds["gain_upper"], dtype=np.float32)), device="cpu")
    dataset, gain_targets, stats = H14Training.collect_dagger_repeatwise(
        profiles, switches, initial, target, seeds, policy)
    if len(dataset) == 0 or gain_targets.shape != (len(dataset), Plant.N_X, 3):
        raise AssertionError("H14 repeatwise collector returned empty or misaligned samples")
    result = {
        "status": "DESIGN_ONLY_SMOKE_PASS",
        "seed_block": list(H14.DESIGN_SMOKE_SEEDS),
        "profile_ids": selected,
        "noise_grid_shape": list(seeds.shape),
        "collector_stats": stats,
        "sequence_dataset_sha256": H14Training.combined_dataset_sha256(dataset, gain_targets),
        "input_hashes": {
            "collector": _sha256(ROOT / "c1_h14_training.py"),
            "base_collector": _sha256(ROOT / "c1_h13_training.py"),
            "profiles": _sha256(PROFILE_SCREEN),
            "gain_bounds": _sha256(GAIN_BOUNDS),
        },
        "scientific_evaluation": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    report = "\n".join([
        "# H14 DAgger collector design-only smoke",
        "",
        f"Status `{result['status']}`; profiles `{selected}`; seed range `{H14.DESIGN_SMOKE_SEEDS}`; noise grid `{seeds.shape}`.",
        f"Collected `{len(dataset)}` action/gain-labelled sequences over `{stats['repeat_count']}` valid 2-D noise repeats.",
        "This is an infrastructure/design smoke only, not H14 scientific training or evaluation.",
        "",
    ])
    G0.atomic_write_text(OUT_REPORT, report, create_only=True)
    return result


def main():
    result = run_smoke()
    print(json.dumps({key: result[key] for key in (
        "status", "seed_block", "profile_ids", "noise_grid_shape", "collector_stats")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())