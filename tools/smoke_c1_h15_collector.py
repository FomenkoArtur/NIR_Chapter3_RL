"""Design-only smoke of H15's fixed 2-D-per-repeat noise collector."""

from __future__ import annotations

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
import c1_g1_protocol as G1
import c1_h14_training as H14Training
import c1_h15_protocol as H15
import plant_c1 as Plant
from c1_h13_policy import C1H13GainPolicy
from c1_policy import C1CNNController

OUT_JSON = ROOT / "diagnostics" / "c1_h15_collector_smoke.json"
OUT_REPORT = ROOT / "docs" / "C1_H15_COLLECTOR_SMOKE.md"
GAIN_BOUNDS = ROOT / "diagnostics" / "c1_h11_gain_bounds.json"
PROFILE_SCREEN = ROOT / "diagnostics" / "c1_g1_train_profile_screen.json"


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _profile_registry(profile_ids):
    screen = _read(PROFILE_SCREEN)
    products, switches, gains, switch_gains = [], [], [], []
    for profile_id in profile_ids:
        rng = np.random.default_rng(G1.profile_seed(profile_id))
        product = Plant.sample_profile(rng)
        switch = Plant.sample_switch_profile(rng, product)
        fit = _read(ROOT / "diagnostics" / "c1_g1_profile_tuning" / f"profile_{profile_id:03d}.json")
        row = screen["profiles"][profile_id]
        if (G0.profile_fingerprint(product) != row["profile_sha256"]
                or G0.profile_fingerprint(switch) != row["switch_sha256"]
                or fit["profile_sha256"] != row["profile_sha256"]
                or fit["switch_sha256"] != row["switch_sha256"]):
            raise ValueError(f"H15 design-smoke profile {profile_id} fingerprint mismatch")
        products.append(product)
        switches.append(switch)
        gains.append(fit["initial_gains"])
        switch_gains.append(fit["switch_gains"])
    stack = lambda rows: {key: np.concatenate([row[key] for row in rows], axis=0)
                         for key in rows[0]}
    return stack(products), stack(switches), np.stack(gains), np.stack(switch_gains)


def run_smoke():
    if OUT_JSON.exists() or OUT_REPORT.exists():
        raise FileExistsError("H15 collector smoke output already exists")
    profile_ids = _read(PROFILE_SCREEN)["selected_hard_profiles"][:2]
    profiles, switches, gains, switch_gains = _profile_registry(profile_ids)
    seeds = np.arange(H15.DESIGN_SMOKE_SEEDS[0], H15.DESIGN_SMOKE_SEEDS[1] + 1,
                      dtype=np.int64).reshape(2, H15.SCENARIO_COUNT, H15.NOISE_REPEATS)
    bounds = _read(GAIN_BOUNDS)
    policy = C1CNNController(C1H13GainPolicy(
        np.asarray(bounds["gain_base"], dtype=np.float32),
        np.asarray(bounds["gain_upper"], dtype=np.float32)), device="cpu")
    data, target, stats = H14Training.collect_dagger_repeatwise(
        profiles, switches, gains, switch_gains, seeds, policy, stride=4)
    if len(data) == 0 or target.shape != (len(data), Plant.N_X, 3):
        raise AssertionError("H15 smoke produced empty or misaligned gain labels")
    result = {
        "status": "DESIGN_ONLY_SMOKE_PASS",
        "seed_block": list(H15.DESIGN_SMOKE_SEEDS),
        "profile_ids": list(profile_ids), "noise_grid_shape": list(seeds.shape),
        "collector_stats": stats,
        "gain_label_sha256": H14Training.gain_target_hash(target),
        "input_hashes": {"repeatwise_collector": _sha256(ROOT / "c1_h14_training.py"),
                         "profile_screen": _sha256(PROFILE_SCREEN),
                         "expert_gain_base": _sha256(GAIN_BOUNDS)},
        "scientific_evaluation": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    G0.atomic_write_json(OUT_JSON, result, create_only=True)
    report = "\n".join([
        "# H15 collector design smoke",
        "",
        f"Status `{result['status']}`; profiles `{profile_ids}`; design seeds `{H15.DESIGN_SMOKE_SEEDS}`; noise-grid shape `{seeds.shape}`.",
        f"Collected `{len(data)}` paired state/action/gain windows across `{stats['repeat_count']}` valid repeats.",
        "This is a collector infrastructure smoke only, not a controller evaluation or H15 scientific training result.",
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