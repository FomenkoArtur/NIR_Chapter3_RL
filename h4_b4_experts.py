"""Frozen incremental PID experts and baseline registry for the separate B4 study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import plant_reduced_b4 as B4

SAMPLE_TIME = 1.0
TAU_C_FRACTION = 0.20
INTEGRAL_TIME_FACTOR = 4.0
GAIN_CLIP = (0.01, 12.0)
RLS_CONFIG = {
    "forgetting_factor": 0.99,
    "scale_bounds": [0.5, 2.0],
    "initial_covariance": 100.0,
    "adaptation_deadband": 0.02,
    "excitation_min": 0.02,
}
FROZEN_RANGES = {
    0: {"K": (0.004958441338001265, 5.248385572516923),
        "T": (0.25, 73.70785878413925), "theta": (0.25, 18.0)},
    1: {"K": (0.5, 2.0), "T": (1.0, 4.0), "theta": (2.0, 6.0)},
    2: {"K": (1.1468557940521271, 4.595541247873651),
        "T1": (0.6272189371761077, 3.0004091155878654),
        "T2_ratio": (1.0000058851570064, 1.9577601277384995), "theta": (0.25, 1.5)},
    3: {"K": (0.5, 2.0), "wn": (0.2, 0.8), "zeta": (0.15, 0.6), "theta": (0.5, 2.0)},
}
_ROOT = Path(__file__).resolve().parent


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _positive_midpoint(limits):
    return float(np.sqrt(float(limits[0]) * float(limits[1])))


def _nominal_class_parameters(class_id):
    spec = FROZEN_RANGES[int(class_id)]
    params = {
        "K": _positive_midpoint(spec["K"]),
        "T": 8.0,
        "T1": 2.0,
        "T2": 8.0,
        "theta": float(np.mean(spec["theta"])),
        "wn": 0.5,
        "zeta": 0.35,
    }
    if class_id in (0, 1):
        params["T"] = _positive_midpoint(spec["T"])
    elif class_id == 2:
        params["T1"] = _positive_midpoint(spec["T1"])
        params["T2"] = params["T1"] * float(np.mean(spec["T2_ratio"]))
    else:
        params["wn"] = _positive_midpoint(spec["wn"])
        params["zeta"] = float(np.mean(spec["zeta"]))
    return params


def frozen_nominal_params():
    """Physical-channel nominal gains source, frozen independently of sampled profiles."""
    params = B4.product_params(class_ids=np.asarray(B4.CLASS_BY_OUTPUT, dtype=np.int64))
    for channel, class_id in enumerate(B4.CLASS_BY_OUTPUT):
        values = _nominal_class_parameters(class_id)
        for key, value in values.items():
            params[key][0, channel] = value
    return params


def _simc_pi(K, tau, theta):
    tau_c = max(TAU_C_FRACTION * tau, theta)
    kp = float(np.clip(tau / (K * max(tau_c + theta, 1e-8)), *GAIN_CLIP))
    ti = min(tau, INTEGRAL_TIME_FACTOR * (tau_c + theta))
    ki = kp / max(ti, 1e-8)
    return kp, ki, 0.0


def _class_gains(class_id, K, T, T1, T2, theta, wn, zeta):
    if class_id in (0, 1):
        return _simc_pi(K, T, theta)
    if class_id == 2:
        tau = T1 + T2
        tau_c = max(TAU_C_FRACTION * tau, theta)
        kp = float(np.clip(tau / (K * max(tau_c + theta, 1e-8)), *GAIN_CLIP))
        ti = min(tau, INTEGRAL_TIME_FACTOR * (tau_c + theta))
        td = T1 * T2 / max(tau, 1e-8)
        return kp, kp / max(ti, 1e-8), float(np.clip(kp * td, 0.0, GAIN_CLIP[1]))
    wn_c = 1.5 * wn
    zeta_c = max(0.70, zeta)
    kp = float(np.clip((wn_c ** 2 - wn ** 2) / max(K * wn ** 2, 1e-8), *GAIN_CLIP))
    kd = float(np.clip((2.0 * zeta_c * wn_c - 2.0 * zeta * wn)
                       / max(K * wn ** 2, 1e-8), 0.0, GAIN_CLIP[1]))
    ki = float(np.clip(0.02 * kp * wn, 0.0, GAIN_CLIP[1]))
    return kp, ki, kd


def incremental_pid_gains(params, forced_class=None):
    """Return vectorized `(kp,ki,kd)` from the registered B4 class rules."""
    B4.validate_params(params)
    classes = np.asarray(params["class_id"], dtype=np.int64)
    batch = classes.shape[0]
    result = [np.zeros((batch, B4.N_X), dtype=float) for _ in range(3)]
    for row in range(batch):
        for channel in range(B4.N_X):
            class_id = int(classes[row, channel]) if forced_class is None else int(forced_class)
            values = _class_gains(
                class_id,
                *(float(np.asarray(params[name])[row, channel])
                  for name in ("K", "T", "T1", "T2", "theta", "wn", "zeta")))
            for index in range(3):
                result[index][row, channel] = values[index]
    if any(not np.isfinite(values).all() for values in result):
        raise ValueError("B4 expert gains must be finite")
    return tuple(result)


def class_specialist_gains(class_id):
    """Nominal gains for a controller specialized to one registered class."""
    if int(class_id) != class_id or not 0 <= class_id < len(B4.CLASS_NAMES):
        raise ValueError("class_id must be one of the four registered classes")
    params = B4.product_params(class_ids=np.full(B4.N_X, int(class_id), dtype=np.int64))
    values = _nominal_class_parameters(int(class_id))
    for channel in range(B4.N_X):
        for key, value in values.items():
            params[key][0, channel] = value
    gains = incremental_pid_gains(params, forced_class=int(class_id))
    return {name: float(values[0, 0]) for name, values in zip(("kp", "ki", "kd"), gains)}


def _nominal_gains_dict():
    return {name: values[0].tolist()
            for name, values in zip(("kp", "ki", "kd"), incremental_pid_gains(frozen_nominal_params()))}


def build_expert_registry():
    """Build a canonical manifest binding formulas, ranges, and B4 source code."""
    protocol_paths = [
        _ROOT / "docs" / "PREREGISTRATION_B4.md",
        _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_1.md",
        _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_2.md",
        _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_3.md",
        _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_4.md",
        _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_5.md",
    ]
    payload = {
        "schema": "h4-b4-incremental-expert-registry-v1",
        "sample_time": SAMPLE_TIME,
        "simc": {"tau_c_fraction": TAU_C_FRACTION,
                 "integral_time_factor": INTEGRAL_TIME_FACTOR,
                 "gain_clip": list(GAIN_CLIP)},
        "rls": dict(RLS_CONFIG),
        "actuator": {"u_max": B4.U_MAX, "du_max": B4.DU_MAX,
                     "owner": "B4 rollout environment only"},
        "fixed_nominal_pid": _nominal_gains_dict(),
        "class_specialists": {B4.CLASS_NAMES[class_id]: class_specialist_gains(class_id)
                              for class_id in range(4)},
        "frozen_intervals": {"amendment_3_candidate_ranges": FROZEN_RANGES,
                             "class_map": list(B4.CLASS_BY_OUTPUT)},
        "source_hashes": {
            "plant_reduced_b4.py": _file_sha256(_ROOT / "plant_reduced_b4.py"),
            "h4_b4_experts.py": _file_sha256(_ROOT / "h4_b4_experts.py"),
            "h4_b4_rollouts.py": _file_sha256(_ROOT / "h4_b4_rollouts.py"),
            "tools/tune_b4_baselines.py": _file_sha256(_ROOT / "tools" / "tune_b4_baselines.py"),
            "tools/qualify_b4_family.py": _file_sha256(_ROOT / "tools" / "qualify_b4_family.py"),
            "h4_b4_source_fit_design.json": _file_sha256(
                _ROOT / "diagnostics" / "h4_b4_source_ranges_design_20261209.json"),
            **{path.name: _file_sha256(path) for path in protocol_paths},
        },
        "robust_family_pid": None,
    }
    payload["registry_sha256"] = _canonical_sha256(payload)
    return payload


def validate_expert_registry(registry):
    if not isinstance(registry, dict) or registry.get("schema") != "h4-b4-incremental-expert-registry-v1":
        raise ValueError("unsupported B4 expert registry")
    expected = _canonical_sha256({key: value for key, value in registry.items() if key != "registry_sha256"})
    if registry.get("registry_sha256") != expected:
        raise ValueError("B4 expert registry SHA-256 does not match its contents")
    return True


def validate_expert_registry_sources(registry):
    validate_expert_registry(registry)
    expected_paths = {
        "plant_reduced_b4.py": _ROOT / "plant_reduced_b4.py",
        "h4_b4_experts.py": _ROOT / "h4_b4_experts.py",
        "h4_b4_rollouts.py": _ROOT / "h4_b4_rollouts.py",
        "tools/tune_b4_baselines.py": _ROOT / "tools" / "tune_b4_baselines.py",
        "tools/qualify_b4_family.py": _ROOT / "tools" / "qualify_b4_family.py",
        "h4_b4_source_fit_design.json": _ROOT / "diagnostics" / "h4_b4_source_ranges_design_20261209.json",
    }
    for path in (_ROOT / "docs" / "PREREGISTRATION_B4.md",
                 _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_1.md",
                 _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_2.md",
                 _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_3.md",
                 _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_4.md",
                 _ROOT / "docs" / "PREREGISTRATION_B4_AMENDMENT_5.md"):
        expected_paths[path.name] = path
    for name, path in expected_paths.items():
        if registry.get("source_hashes", {}).get(name) != _file_sha256(path):
            raise ValueError(f"B4 expert registry source hash mismatch: {name}")
    return True


class IncrementalB4PID:
    """Incremental PI/PID request; the rollout environment owns actuator limits."""

    action_interface = "incremental_request"

    def __init__(self, gains, deadband=0.0, name="b4_incremental_pid"):
        if set(gains) != {"kp", "ki", "kd"}:
            raise ValueError("B4 PID gains must contain kp, ki, and kd")
        self.base = {}
        for name_key, value in gains.items():
            array = np.asarray(value, dtype=float)
            if array.ndim == 0:
                array = np.full(B4.N_X, float(array))
            if array.shape not in ((B4.N_X,),) and not (array.ndim == 2 and array.shape[1] == B4.N_X):
                raise ValueError(f"{name_key} gains must have shape (8,) or (B,8)")
            if not np.isfinite(array).all() or np.any(array < 0.0):
                raise ValueError(f"{name_key} gains must be finite and nonnegative")
            self.base[name_key] = array.copy()
        if not np.isfinite(deadband) or deadband < 0.0:
            raise ValueError("deadband must be finite and nonnegative")
        self.deadband = float(deadband)
        self.name = name

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = int(batch_size)
        self.gains = {key: np.broadcast_to(value, (self.batch_size, B4.N_X)).copy()
                      for key, value in self.base.items()}
        self.previous_error = np.zeros((self.batch_size, B4.N_X), dtype=float)
        self.previous_previous_error = np.zeros_like(self.previous_error)

    def act(self, error, previous_command, tick=0):
        error = np.asarray(error, dtype=float)
        previous_command = np.asarray(previous_command, dtype=float)
        expected = (self.batch_size, B4.N_X)
        if error.shape != expected or previous_command.shape != expected:
            raise ValueError(f"B4 expert input arrays must have shape {expected}")
        if not np.isfinite(error).all() or not np.isfinite(previous_command).all():
            raise ValueError("B4 expert inputs must be finite")
        active_error = np.where(np.abs(error) > self.deadband, error, 0.0)
        delta = (self.gains["kp"] * (active_error - self.previous_error)
                 + self.gains["ki"] * SAMPLE_TIME * active_error
                 + self.gains["kd"] * (active_error - 2.0 * self.previous_error
                                         + self.previous_previous_error))
        self.previous_previous_error = self.previous_error.copy()
        self.previous_error = active_error.copy()
        return previous_command + delta


class B4RLSAdaptivePID:
    """Bounded per-channel RLS input-gain adaptation around fixed nominal PID."""

    name = "b4_rls_gain_pid"

    def __init__(self, base_gains, reference_arx, config=None):
        self.config = dict(RLS_CONFIG if config is None else config)
        reference = np.asarray(reference_arx, dtype=float)
        if reference.shape != (B4.N_X, 2) or not np.isfinite(reference).all():
            raise ValueError("reference_arx must be a finite (8,2) matrix")
        if np.any(np.abs(reference[:, 1]) < 1e-8):
            raise ValueError("reference_arx input coefficients must be nonzero")
        self.reference_arx = reference.copy()
        self.base_gains = {key: np.broadcast_to(np.asarray(value, dtype=float), (B4.N_X,)).copy()
                           for key, value in base_gains.items()}
        self.forgetting_factor = float(self.config["forgetting_factor"])
        self.scale_bounds = tuple(self.config["scale_bounds"])
        self.covariance0 = float(self.config["initial_covariance"])
        self.deadband = float(self.config["adaptation_deadband"])
        self.excitation_min = float(self.config["excitation_min"])

    def reset(self, batch_size):
        self.pid = IncrementalB4PID({key: value.copy() for key, value in self.base_gains.items()},
                                     deadband=0.0, name=self.name)
        self.pid.reset(batch_size)
        self.theta = np.broadcast_to(self.reference_arx, (batch_size, B4.N_X, 2)).copy()
        self.covariance = np.broadcast_to(np.eye(2) * self.covariance0,
                                          (batch_size, B4.N_X, 2, 2)).copy()
        self.previous_error = None
        self.gain_scale = np.ones((batch_size, B4.N_X), dtype=float)

    def act(self, error, previous_command, tick=0):
        error = np.asarray(error, dtype=float)
        previous_command = np.asarray(previous_command, dtype=float)
        if error.shape != previous_command.shape or error.shape != (self.pid.batch_size, B4.N_X):
            raise ValueError("RLS error/command batch shape mismatch")
        if self.previous_error is not None:
            phi = np.stack((self.previous_error, previous_command), axis=-1)
            eligible = ((np.maximum(np.abs(self.previous_error), np.abs(error)) >= self.deadband)
                        & (np.abs(previous_command) >= self.excitation_min))
            p_phi = np.einsum("bcij,bcj->bci", self.covariance, phi)
            denominator = self.forgetting_factor + np.einsum("bci,bci->bc", phi, p_phi)
            gain = p_phi / np.maximum(denominator, 1e-12)[..., None]
            innovation = error - np.einsum("bci,bci->bc", self.theta, phi)
            candidate = self.theta + gain * innovation[..., None]
            phi_p = np.einsum("bci,bcij->bcj", phi, self.covariance)
            covariance = (self.covariance - gain[..., :, None] * phi_p[..., None, :]) / self.forgetting_factor
            covariance = 0.5 * (covariance + covariance.swapaxes(-1, -2))
            self.theta = np.where(eligible[..., None], candidate, self.theta)
            self.covariance = np.where(eligible[..., None, None], covariance, self.covariance)
            nominal_b = self.reference_arx[:, 1][None, :]
            estimated_b = self.theta[..., 1]
            valid = ((estimated_b * nominal_b > 0.0)
                     & (np.abs(estimated_b) >= 0.1 * np.abs(nominal_b)))
            estimated_scale = np.abs(nominal_b / np.where(valid, estimated_b, nominal_b))
            self.gain_scale = np.where(valid,
                                       np.clip(estimated_scale, *self.scale_bounds), self.gain_scale)
        self.previous_error = error.copy()
        for key, base in self.base_gains.items():
            self.pid.gains[key] = self.gain_scale * base[None, :]
        return self.pid.act(error, previous_command, tick)


def reference_arx(params):
    """Build the registered nominal one-step ARX references for the RLS comparator."""
    B4.validate_params(params)
    if params["K"].shape[0] != 1:
        raise ValueError("reference_arx expects one nominal profile")
    classes = params["class_id"][0]
    reference = np.empty((B4.N_X, 2), dtype=float)
    for channel, class_id in enumerate(classes):
        if class_id in (0, 1):
            tau_eff = float(params["T"][0, channel])
        elif class_id == 2:
            tau_eff = float(params["T1"][0, channel] + params["T2"][0, channel])
        else:
            tau_eff = 1.0 / max(2.0 * float(params["zeta"][0, channel])
                                * float(params["wn"][0, channel]), 1e-8)
        a = float(np.exp(-1.0 / tau_eff))
        b = -float(params["K"][0, channel]) * (1.0 - a)
        if abs(b) < 1e-8:
            b = -1e-8
        reference[channel] = (a, b)
    return reference


def b4_expert_factory(kind, params, registry, robust_gains=None):
    """Construct one registered controller instance for an arbitrary B4 batch."""
    validate_expert_registry(registry)
    if kind == "retuned_expert":
        return IncrementalB4PID(dict(zip(("kp", "ki", "kd"), incremental_pid_gains(params))),
                                name=kind)
    if kind == "fixed_nominal_pid":
        return IncrementalB4PID(registry["fixed_nominal_pid"], name=kind)
    if kind == "robust_family_pid":
        if robust_gains is None or set(robust_gains) != {"kp", "ki", "kd"}:
            raise ValueError("robust_family_pid requires the frozen CMA-ES gain triplet")
        return IncrementalB4PID(robust_gains, name=kind)
    if kind == "rls_pid":
        return B4RLSAdaptivePID(registry["fixed_nominal_pid"],
                                reference_arx(frozen_nominal_params()), registry["rls"])
    if kind.startswith("class_specialist:"):
        name = kind.partition(":")[2]
        if name not in B4.CLASS_NAMES:
            raise ValueError(f"unknown class specialist: {name}")
        gains = registry["class_specialists"][name]
        return IncrementalB4PID(gains, name=kind)
    raise ValueError(f"unknown B4 baseline controller: {kind}")


__all__ = ["FROZEN_RANGES", "GAIN_CLIP", "RLS_CONFIG", "SAMPLE_TIME", "TAU_C_FRACTION",
           "B4RLSAdaptivePID", "IncrementalB4PID", "b4_expert_factory", "build_expert_registry",
           "class_specialist_gains", "frozen_nominal_params", "incremental_pid_gains",
           "reference_arx", "validate_expert_registry", "validate_expert_registry_sources"]