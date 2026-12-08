"""Fail-closed reduced-model sanity runner for the separate B3 study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from h4_b3_experts import (BASE_PRODUCT, b3_expert_builder, b3_policy_factory,
                           expert_registry_sha256)
from h4_b3_rollouts import (B3ReducedRolloutEnvironment, SCENARIOS,
                            _reduced_signature)
from h4_sanity import run_level_sanity
import plant_reduced as R
from tools.qualify_b3_reduced_family import (
    DELAY_GRID_TICKS,
    FROZEN_FAMILY_K_EXPANSION_FACTOR,
    FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
    FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
)

SANITY_SEED_BLOCK = (66_000_000, 67_000_000)
SANITY_SEED_ROOT = SANITY_SEED_BLOCK[0]


def b3_parameter_identifiability_metrics(model, batch, level, device="cpu",
                                         identification=None):
    """Report validation recovery of K/T1/T2/theta, separately per output channel."""
    if identification is None or level not in (0, 1):
        raise ValueError("B3 parameter identification requires the frozen reduced-family report")
    device = torch.device(device)
    model = model.to(device).eval()
    history = batch["history"].to(device)
    with torch.no_grad():
        predicted_signature = model(history)["estimated_z"].detach().cpu().numpy()
    target_signature = batch["privileged_z"].detach().cpu().numpy()
    base = R.product_params(BASE_PRODUCT, B=1, level=0,
                            identification=identification, regime_tick=70)
    blocks = {
        "K": (0, True, "process gain"),
        "T1": (8, True, "ticks"),
        "T2": (16, True, "ticks"),
        "theta": (24, False, "ticks"),
    }
    results = {}
    for name, (offset, logarithmic, unit) in blocks.items():
        target = np.clip(target_signature[:, offset:offset + R.N_X], -4.0, 4.0)
        estimate = np.clip(predicted_signature[:, offset:offset + R.N_X], -4.0, 4.0)
        if logarithmic:
            base_values = np.asarray(base[name], dtype=float)[0]
            target_values = base_values[None, :] * np.exp(target)
            estimate_values = base_values[None, :] * np.exp(estimate)
        else:
            target_values = target * R.MAX_DELAY
            estimate_values = estimate * R.MAX_DELAY
        per_channel = []
        for channel in range(R.N_X):
            truth = target_values[:, channel]
            prediction = estimate_values[:, channel]
            denominator = float(np.square(truth - truth.mean()).sum())
            residual = truth - prediction
            per_channel.append({
                "channel": channel + 1,
                "r2": float(1.0 - np.square(residual).sum() / denominator)
                if denominator > 1e-12 else None,
                "rmse": float(np.sqrt(np.square(residual).mean())),
                "target_mean": float(truth.mean()),
                "prediction_mean": float(prediction.mean()),
            })
        all_truth, all_prediction = target_values.ravel(), estimate_values.ravel()
        total_variance = float(np.square(all_truth - all_truth.mean()).sum())
        results[name] = {
            "unit": unit,
            "r2_all_channels": float(
                1.0 - np.square(all_truth - all_prediction).sum() / total_variance)
            if total_variance > 1e-12 else None,
            "rmse_all_channels": float(np.sqrt(np.square(all_truth - all_prediction).mean())),
            "per_channel": per_channel,
            "signature_encoding": "K/T1/T2 are decoded from clipped log-ratios to the frozen B3 base; theta is normalized by MAX_DELAY",
        }
    return {
        "status": "REPORTED",
        "transitions": int(target_signature.shape[0]),
        "profiles": int(len(batch.get("profile_hashes", []))) if "profile_hashes" in batch else None,
        "parameters": results,
        "interpretation": "descriptive validation identification metrics; trajectory rows are correlated and are not independent samples",
    }


def _b3_sanity_environment_kwargs(identification):
    return {
        "identification": identification,
        "range_mode": "source_relative",
        "k_expansion_factor": FROZEN_FAMILY_K_EXPANSION_FACTOR,
        "tau_expansion_factor": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
        "theta_expansion_factor": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
        "theta_zero_floor_ticks": DELAY_GRID_TICKS,
    }


def run_b3_sanity(identification, qualification, level=0, seed=SANITY_SEED_ROOT,
                  device="cpu", expansion_factor=2.0):
    """Run ordered B3 sanity checks only after matching baseline qualification."""
    if level not in (0, 1):
        raise ValueError("B3 sanity supports reduced levels 0 and 1 only")
    if not isinstance(identification, dict) or not isinstance(qualification, dict):
        raise TypeError("identification and qualification must be JSON objects")
    if qualification.get("status") != "PASS" or qualification.get("level") != level:
        raise ValueError("B3 learning sanity is blocked until the same level qualifies on baselines")
    if qualification.get("expert_registry_sha256") != expert_registry_sha256(identification):
        raise ValueError("B3 qualification expert/identification hash does not match")
    if not SANITY_SEED_BLOCK[0] <= int(seed) < SANITY_SEED_BLOCK[1]:
        raise ValueError("B3 sanity seed must be inside the reserved, non-overlapping 66,000,000 block")
    if not R.N_X == 8 or not (expansion_factor >= 1.0):
        raise ValueError("invalid B3 model contract or family expansion")

    registry = {"registry_sha256": qualification["expert_registry_sha256"]}
    result = run_level_sanity(
        level, registry, seed=seed, device=device, qualification=qualification,
        environment_factory=B3ReducedRolloutEnvironment,
        expert_builder=b3_expert_builder,
        environment_kwargs=_b3_sanity_environment_kwargs(identification),
        model_factory=b3_policy_factory, scenario_names=SCENARIOS,
        identifiability_reporter=b3_parameter_identifiability_metrics)
    result.update({
        "schema": "h4-b3-learning-sanity-v1",
        "study": "B3 reduced two-lag model; full ODE transfer is descriptive Level 2 only",
        "identification_sha256": qualification.get("identification_sha256"),
        "expert_registry_sha256": qualification["expert_registry_sha256"],
        "main_budget_run": False,
        "control_final_accessed": False,
        "n300_certification_run": False,
        "seed_block": list(SANITY_SEED_BLOCK),
        "seed_root": int(seed),
        "family_range_mode": "source_relative",
        "family_expansion_factors": {
            "K": FROZEN_FAMILY_K_EXPANSION_FACTOR,
            "T1_T2": FROZEN_FAMILY_TAU_EXPANSION_FACTOR,
            "theta": FROZEN_FAMILY_THETA_EXPANSION_FACTOR,
            "theta_zero_boundary_floor_ticks": DELAY_GRID_TICKS,
        },
    })
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identification", required=True)
    parser.add_argument("--qualification", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--level", type=int, choices=(0, 1), default=0)
    parser.add_argument("--seed", type=int, default=SANITY_SEED_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expansion-factor", type=float, default=2.0)
    args = parser.parse_args(argv)

    identification_path = Path(args.identification)
    qualification_path = Path(args.qualification)
    output_path = Path(args.output)
    identification = R.load_identification(identification_path)
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if qualification.get("identification_sha256") is not None:
        import hashlib
        actual = hashlib.sha256(identification_path.read_bytes()).hexdigest()
        if actual != qualification["identification_sha256"]:
            raise ValueError("qualification refers to a different identification report")
    result = run_b3_sanity(identification, qualification, args.level, args.seed,
                           args.device, args.expansion_factor)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing report: {output_path}")
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(f"B3 level-{args.level} sanity: {result['status']}")
    print(f"report: {output_path}")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
