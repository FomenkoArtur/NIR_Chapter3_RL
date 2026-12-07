"""Frozen baseline experts and provenance for the separate B3 study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import plant_reduced as R
from h4_experts import IncrementalReducedSIMCPIExpert, reduced_simc_incremental_gains

BASE_PRODUCT = "Вал Ø32, сталь 45"
SAMPLE_TIME_TICKS = 1.0
SIMC_CONFIG = {
    "tau_c_fraction": 0.20,
    "integral_time_factor": 4.0,
    "gain_clip": [0.01, 12.0],
    "sample_time_ticks": SAMPLE_TIME_TICKS,
}


def _canonical_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expert_registry_sha256(identification):
    """Hash the identified family, exact expert implementation, and actuator contract."""
    source = Path(__file__).resolve().parent / "h4_experts.py"
    payload = {
        "schema": "b3-incremental-pi-expert-v1",
        "base_product": BASE_PRODUCT,
        "sample_time_ticks": SAMPLE_TIME_TICKS,
        "simc": SIMC_CONFIG,
        "expert_source_sha256": _file_hash(source),
        "identification_sha256": _canonical_hash(identification),
        "actuator": {"u_max": 1.0, "du_max": 0.25, "owner": "rollout environment"},
        "law": "du=kp*(e_t-e_prev)+ki*Ts*e_t; request=u_prev+du",
    }
    return _canonical_hash(payload)


def b3_expert_builder(environment, controller):
    """Build the matched expert or frozen base-product PI for one rollout batch."""
    if controller not in ("fixed", "expert"):
        raise ValueError(f"unsupported B3 reduced-model controller: {controller}")
    params = environment.params
    if controller == "expert":
        gains = reduced_simc_incremental_gains(params, SIMC_CONFIG)
        return IncrementalReducedSIMCPIExpert(
            params, environment.level, config=SIMC_CONFIG,
            fixed_gains={"kp": gains[0], "ki": gains[1]})

    base = R.product_params(BASE_PRODUCT, B=1, level=0,
                            identification=environment.identification, regime_tick=70)
    base_kp, base_ki = reduced_simc_incremental_gains(base, SIMC_CONFIG)
    batch = environment.batch_size
    gains = {
        "kp": np.broadcast_to(base_kp, (batch, R.N_X)).copy(),
        "ki": np.broadcast_to(base_ki, (batch, R.N_X)).copy(),
    }
    return IncrementalReducedSIMCPIExpert(
        params, level=0, config=SIMC_CONFIG, fixed_gains=gains)


def b3_policy_factory():
    """Return the preregistered action semantics for an incremental-command actor."""
    from h4_policy import H4CNN

    return H4CNN(window=32, latent_dim=48, hidden=64, du_max=0.25,
                 pi_deadband=0.0, actuator_only=True)


def initialize_b3_incremental_pi(model, expert):
    """Initialize the actor's linear bypass to exactly equal one B3 PI expert."""
    import torch

    if not model.actuator_only or model.pi_deadband != 0.0:
        raise ValueError("exact B3 PI initialization requires actuator-only mode and no deadband")
    if expert.kp.shape[0] != 1 or model.du_max <= 0.0:
        raise ValueError("exact B3 PI initialization requires one profile and positive du_max")
    coupling = np.asarray(expert.params["coupling"][0], dtype=float)
    polarity = np.asarray(expert.params["control_polarity"][0], dtype=float)
    error_map = polarity[:, None] * np.linalg.solve(coupling, np.eye(R.N_X))
    kp, ki = expert.kp[0], expert.ki[0]
    current = np.diag(kp + ki * expert.sample_time) @ error_map / model.du_max
    previous = -np.diag(kp) @ error_map / model.du_max
    with torch.no_grad():
        model.actor[-1].weight.zero_()
        model.actor[-1].bias.zero_()
        model.pi_linear.weight.zero_()
        model.pi_linear.weight[:, :R.N_X].copy_(torch.as_tensor(
            current, dtype=model.pi_linear.weight.dtype, device=model.pi_linear.weight.device))
        model.pi_linear.weight[:, R.N_X:].copy_(torch.as_tensor(
            previous, dtype=model.pi_linear.weight.dtype, device=model.pi_linear.weight.device))
    return model


__all__ = ["BASE_PRODUCT", "SIMC_CONFIG", "b3_expert_builder",
           "b3_policy_factory", "expert_registry_sha256", "initialize_b3_incremental_pi"]
