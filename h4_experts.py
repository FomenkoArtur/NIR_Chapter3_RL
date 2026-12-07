"""Frozen, measurement-only expert registry for H4 plant-ladder sanity runs."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

import ode_regulators as ODE
import plant_batch as PB
import plant_equations as O
import plant_fopdt as F
import plant_reduced as PR


REGISTRY_SCHEMA = "h4-expert-registry-v2"
ACTION_SLEW = 0.25
FOPDT_DEADBAND = 0.02
ODE_DEADBAND = 0.12
_ROOT = Path(__file__).resolve().parent


def _canonical_hash(payload):
    value = {key: item for key, item in payload.items() if key != "registry_sha256"}
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _profile_hash(params):
    digest = hashlib.sha256()
    for key in sorted(params):
        value = np.ascontiguousarray(params[key])
        digest.update(key.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _read_pid_profiles():
    path = _ROOT / "tuned" / "pid_ode_profiles.json"
    if not path.is_file():
        return {}, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("products"), dict):
        raise ValueError("tuned/pid_ode_profiles.json has an unsupported structure")
    return payload["products"], path


def _gains_for_product(product, profiles, index):
    if product in profiles:
        gains = profiles[product]
        source = "tuned/pid_ode_profiles.json"
    elif product == O.BASE_PRODUCT:
        path = _ROOT / "tuned" / "pid_ode.json"
        if not path.is_file():
            raise FileNotFoundError("the base-product tuned PID gains are missing")
        gains = json.loads(path.read_text(encoding="utf-8"))
        source = "tuned/pid_ode.json"
    else:
        tuned = ODE.tune_pid(product, n_cand=384, seed=64_000_001 + index)
        gains = {key: getattr(tuned, key).tolist() for key in ("kp", "ki", "kd")}
        source = "ode_regulators.tune_pid"
    result = {}
    for key in ("kp", "ki", "kd"):
        value = np.asarray(gains[key], dtype=float)
        if value.shape != (8,) or not np.isfinite(value).all():
            raise ValueError(f"invalid {key} gains for {product}")
        result[key] = value.tolist()
    return result, source


def build_expert_registry():
    """Build the deterministic expert manifest from the checked-in ODE gain profiles."""
    products, gain_path = _read_pid_profiles()
    ode_products = {}
    for index, product in enumerate(O.PRODUCTS):
        gains, source = _gains_for_product(product, products, index)
        plant = O.product_params(product, 1)
        ode_products[product] = {
            "role": "evaluation-only-new-product" if product == O.NEW_PRODUCT else "training-family",
            "plant_sha256": _profile_hash(plant),
            "pid": {**gains, "source": source},
            "mpc": {
                "class": "ode_regulators.MPC",
                "model": "plant_equations.product_params(product)",
                "exact_product_model": True,
                "Np": 30,
                "M": 8,
                "r": 0.4,
                "alpha": 0.6,
                "integral_mask": [1.0] * 8,
            },
        }
    sources = {
        "plant_equations.py": _file_hash(_ROOT / "plant_equations.py"),
        "plant_fopdt.py": _file_hash(_ROOT / "plant_fopdt.py"),
        "ode_regulators.py": _file_hash(_ROOT / "ode_regulators.py"),
    }
    if gain_path is not None:
        sources[gain_path.relative_to(_ROOT).as_posix()] = _file_hash(gain_path)
    base_pid_path = _ROOT / "tuned" / "pid_ode.json"
    if base_pid_path.is_file():
        sources["tuned/pid_ode.json"] = _file_hash(base_pid_path)
    fixed_params = F.product_params("nominal", 1)
    fixed_params["theta"][:] = F.BASE_THETA
    fixed_params["actuator_tau"][:] = 0.5
    fixed_kp, fixed_ki = simc_pi_gains(fixed_params)
    registry = {
        "schema": REGISTRY_SCHEMA,
        "selection": {
            "level_0": "SIMC PI with per-channel FOPDT parameters",
            "level_1": "SIMC PI with exact steady-state coupling decoupler",
            "level_2_training_teacher": "registered product PID gains",
            "level_2_reference": "registered exact-product-model MPC",
            "tuning_split": "development/expert-design only",
            "holdout_access": False,
        },
        "fopdt": {
            "simc": {"tau_c_fraction": 0.20, "dead_time_factor": 1.0,
                     "integral_time_factor": 4.0, "deadband": FOPDT_DEADBAND,
                     "action_slew": ACTION_SLEW, "gain_clip": [0.01, 12.0]},
            "fixed_base_pid": {
                "K": F.BASE_GAIN, "tau": F.BASE_TAU, "theta": F.BASE_THETA,
                "actuator_tau": 0.5,
                "kp": fixed_kp[0].tolist(), "ki": fixed_ki[0].tolist(),
                "kd": [0.0] * F.N_X, "decoupling": False,
            },
            "level_1_decoupler": "solve(coupling, measured_output)",
        },
        "level_2": {"deadband": ODE_DEADBAND, "action_slew": ACTION_SLEW,
                    "products": ode_products},
        "sources_sha256": sources,
        "status": "frozen-authored-sanity-registry; not a training run",
    }
    registry["registry_sha256"] = _canonical_hash(registry)
    return registry


def validate_expert_registry(registry):
    if not isinstance(registry, dict) or registry.get("schema") != REGISTRY_SCHEMA:
        raise ValueError("unsupported H4 expert registry schema")
    if registry.get("registry_sha256") != _canonical_hash(registry):
        raise ValueError("H4 expert registry SHA-256 does not match its contents")
    products = registry.get("level_2", {}).get("products", {})
    if set(products) != set(O.PRODUCTS):
        raise ValueError("H4 expert registry does not cover the declared ODE product family")
    fixed_pid = registry.get("fopdt", {}).get("fixed_base_pid")
    if not isinstance(fixed_pid, dict):
        raise ValueError("H4 expert registry is missing the fixed-base FOPDT PI comparator")
    for key in ("kp", "ki", "kd"):
        values = np.asarray(fixed_pid.get(key), dtype=float)
        if values.shape != (F.N_X,) or not np.isfinite(values).all():
            raise ValueError(f"invalid fixed-base FOPDT {key} gains")
    for product, entry in products.items():
        for key in ("kp", "ki", "kd"):
            values = np.asarray(entry.get("pid", {}).get(key), dtype=float)
            if values.shape != (8,) or not np.isfinite(values).all():
                raise ValueError(f"invalid registered {key} gains for {product}")
        if not entry.get("mpc", {}).get("exact_product_model", False):
            raise ValueError(f"missing exact-model MPC reference for {product}")
    return True


def save_expert_registry(registry, path):
    validate_expert_registry(registry)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(registry, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


def load_expert_registry(path, expected_hash=None):
    registry = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_expert_registry(registry)
    if expected_hash is not None and registry["registry_sha256"] != expected_hash:
        raise ValueError("H4 expert registry differs from the frozen expected hash")
    return registry


def simc_pi_gains(params, config=None):
    """Return vectorized SIMC PI gains for FOPDT profiles, without optimization."""
    F.validate_params(params)
    config = config or {"tau_c_fraction": 0.20, "dead_time_factor": 1.0,
                        "integral_time_factor": 4.0, "gain_clip": [0.01, 12.0]}
    gain = np.asarray(params["K"], dtype=float)
    tau = np.asarray(params["tau"], dtype=float)
    effective_delay = (np.asarray(params["theta"], dtype=float)
                       + np.asarray(params["actuator_tau"], dtype=float)
                       * float(config["dead_time_factor"]))
    tau_c = np.maximum(float(config["tau_c_fraction"]) * tau, effective_delay)
    kp = tau / (gain * np.maximum(tau_c + effective_delay, 1e-8))
    kp = np.clip(kp, *config["gain_clip"])
    ti = np.minimum(tau, float(config["integral_time_factor"]) * (tau_c + effective_delay))
    ki = kp / np.maximum(ti, 1e-8)
    return kp, ki


def reduced_simc_incremental_gains(params, config=None):
    """Rule-based velocity-form PI gains for the registered two-lag B3 model."""
    PR.validate_params(params)
    config = config or {"tau_c_fraction": 0.20, "integral_time_factor": 4.0,
                        "gain_clip": [0.01, 12.0]}
    gain = np.asarray(params["K"], dtype=float)
    tau = np.asarray(params["T1"], dtype=float) + np.asarray(params["T2"], dtype=float)
    delay = np.asarray(params["theta"], dtype=float)
    tau_c = np.maximum(float(config["tau_c_fraction"]) * tau, delay)
    kp = tau / (gain * np.maximum(tau_c + delay, 1e-8))
    kp = np.clip(kp, *config["gain_clip"])
    ti = np.minimum(tau, float(config["integral_time_factor"]) * (tau_c + delay))
    ki = kp / np.maximum(ti, 1e-8)
    return kp, ki


class FOPDTSIMCExpert:
    """SIMC PI expert with optional exact DC decoupling for FOPDT level 1."""

    name = "simc_pi_decoupled"

    def __init__(self, params, level, config=None):
        if level not in (0, 1):
            raise ValueError("FOPDT SIMC expert supports only levels 0 and 1")
        F.validate_params(params)
        self.level = int(level)
        self.decouple = self.level == 1
        self.params = {key: np.asarray(value, dtype=float).copy() for key, value in params.items()}
        self.config = config or {"tau_c_fraction": 0.20, "dead_time_factor": 1.0,
                                 "integral_time_factor": 4.0, "deadband": FOPDT_DEADBAND,
                                 "action_slew": ACTION_SLEW, "gain_clip": [0.01, 12.0]}
        self.kp, self.ki = simc_pi_gains(self.params, self.config)

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size != self.params["K"].shape[0]:
            raise ValueError("expert batch size must match its frozen profile batch")
        self.integral = np.zeros_like(self.kp)
        self.previous_error = np.zeros_like(self.kp)
        self.previous_command = np.zeros_like(self.kp)

    def act(self, measured, tick=0):
        measured = np.asarray(measured, dtype=float)
        if measured.shape != self.kp.shape or not np.isfinite(measured).all():
            raise ValueError("FOPDT expert measurements must be finite with shape (B, 8)")
        if self.decouple:
            measured = np.linalg.solve(self.params["coupling"], measured[..., None])[..., 0]
        active = np.abs(measured) > float(self.config["deadband"])
        raw = np.where(active, self.kp * measured, 0.0) + self.integral
        bounded = np.clip(raw, -1.0, 1.0)
        command = self.previous_command + np.clip(
            bounded - self.previous_command,
            -float(self.config["action_slew"]), float(self.config["action_slew"]))
        saturated = (np.abs(raw - bounded) > 1e-12) & (measured * raw > 0.0)
        slew_limited = (np.abs(bounded - command) > 1e-12) & (measured * (bounded - command) > 0.0)
        integrate = active & ~saturated & ~slew_limited
        self.integral = np.clip(self.integral + np.where(integrate, self.ki * measured, 0.0), -1.0, 1.0)
        self.previous_error = measured.copy()
        self.previous_command = command
        return command.copy()


class IncrementalFOPDTSIMCExpert:
    """Stateless-integration SIMC PI request; actuator limits belong to the environment."""

    name = "simc_incremental_pi_b3"
    action_interface = "incremental_request"

    def __init__(self, params, level, config=None, fixed_gains=None):
        if level not in (0, 1):
            raise ValueError("incremental FOPDT PI expert supports only levels 0 and 1")
        F.validate_params(params)
        self.level = int(level)
        self.params = {key: np.asarray(value, dtype=float).copy() for key, value in params.items()}
        self.config = config or {"tau_c_fraction": 0.20, "dead_time_factor": 1.0,
                                 "integral_time_factor": 4.0, "gain_clip": [0.01, 12.0],
                                 "sample_time_ticks": 1.0}
        self.sample_time = float(self.config.get("sample_time_ticks", 1.0))
        if not np.isfinite(self.sample_time) or self.sample_time <= 0.0:
            raise ValueError("sample_time_ticks must be finite and positive")
        if fixed_gains is None:
            self.kp, self.ki = simc_pi_gains(self.params, self.config)
        else:
            self.kp = np.broadcast_to(np.asarray(fixed_gains["kp"], dtype=float),
                                      self.params["K"].shape).copy()
            self.ki = np.broadcast_to(np.asarray(fixed_gains["ki"], dtype=float),
                                      self.params["K"].shape).copy()
        if (not np.isfinite(self.kp).all() or not np.isfinite(self.ki).all()
                or np.any(self.kp < 0.0) or np.any(self.ki < 0.0)):
            raise ValueError("incremental PI gains must be finite and non-negative")

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size != self.params["K"].shape[0]:
            raise ValueError("expert batch size must match its frozen profile batch")
        self.previous_error = np.zeros_like(self.kp)

    def act(self, measured, tick=0, previous_command=None):
        measured = np.asarray(measured, dtype=float)
        previous_command = np.asarray(previous_command, dtype=float)
        expected = self.kp.shape
        if measured.shape != expected or not np.isfinite(measured).all():
            raise ValueError("incremental PI measurements must be finite with shape (B, 8)")
        if previous_command.shape != expected or not np.isfinite(previous_command).all():
            raise ValueError("previous applied command must be finite with shape (B, 8)")
        du = (self.kp * (measured - self.previous_error)
              + self.ki * self.sample_time * measured)
        self.previous_error = measured.copy()
        return previous_command + du


class IncrementalReducedSIMCPIExpert:
    """Stateless-integration PI expert for the B3 two-lag model; limits are environmental."""

    name = "b3_reduced_incremental_simc_pi"
    action_interface = "incremental_request"

    def __init__(self, params, level, config=None, fixed_gains=None):
        if level not in (0, 1):
            raise ValueError("reduced SIMC expert supports only levels 0 and 1")
        PR.validate_params(params)
        self.level = int(level)
        self.params = {key: np.asarray(value, dtype=float).copy() for key, value in params.items()}
        self.config = config or {"tau_c_fraction": 0.20, "integral_time_factor": 4.0,
                                 "gain_clip": [0.01, 12.0], "sample_time_ticks": 1.0}
        self.sample_time = float(self.config.get("sample_time_ticks", 1.0))
        if not np.isfinite(self.sample_time) or self.sample_time <= 0.0:
            raise ValueError("sample_time_ticks must be finite and positive")
        if fixed_gains is None:
            self.kp, self.ki = reduced_simc_incremental_gains(self.params, self.config)
        else:
            self.kp = np.broadcast_to(np.asarray(fixed_gains["kp"], dtype=float),
                                      self.params["K"].shape).copy()
            self.ki = np.broadcast_to(np.asarray(fixed_gains["ki"], dtype=float),
                                      self.params["K"].shape).copy()
        if (not np.isfinite(self.kp).all() or not np.isfinite(self.ki).all()
                or np.any(self.kp < 0.0) or np.any(self.ki < 0.0)):
            raise ValueError("reduced incremental PI gains must be finite and non-negative")

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size != self.params["K"].shape[0]:
            raise ValueError("expert batch size must match its frozen reduced-model profiles")
        self.previous_error = np.zeros_like(self.kp)

    def act(self, measured, tick=0, previous_command=None):
        measured = np.asarray(measured, dtype=float)
        previous_command = np.asarray(previous_command, dtype=float)
        expected = self.kp.shape
        if measured.shape != expected or not np.isfinite(measured).all():
            raise ValueError("reduced PI measurements must be finite with shape (B, 8)")
        if previous_command.shape != expected or not np.isfinite(previous_command).all():
            raise ValueError("previous applied command must be finite with shape (B, 8)")
        if self.level == 1:
            decoupled = np.linalg.solve(self.params["coupling"], measured[..., None])[..., 0]
        else:
            decoupled = measured
        error = self.params["control_polarity"] * decoupled
        du = (self.kp * (error - self.previous_error)
              + self.ki * self.sample_time * error)
        self.previous_error = error.copy()
        return previous_command + du


class FixedFOPDTPIExpert(FOPDTSIMCExpert):
    """One nominal SIMC PI profile shared unchanged across FOPDT objects."""

    name = "fixed_base_simc_pi"

    def __init__(self, params, level, config=None, fixed_gains=None):
        super().__init__(params, level, config)
        if fixed_gains is None:
            base = F.product_params("nominal", 1)
            base["theta"][:] = F.BASE_THETA
            base["actuator_tau"][:] = 0.5
            kp, ki = simc_pi_gains(base, self.config)
            fixed_gains = {"kp": kp[0], "ki": ki[0], "kd": np.zeros(F.N_X)}
        self.kp = np.broadcast_to(np.asarray(fixed_gains["kp"], dtype=float), self.kp.shape).copy()
        self.ki = np.broadcast_to(np.asarray(fixed_gains["ki"], dtype=float), self.ki.shape).copy()
        self.kd = np.broadcast_to(np.asarray(fixed_gains.get("kd", np.zeros(F.N_X)), dtype=float),
                                  self.kp.shape).copy()
        self.decouple = False


class RegisteredODEPIDExpert:
    """Batched per-product PID using frozen gains and the same actuator limits."""

    name = "registered_product_pid"

    def __init__(self, registry, product_names):
        self.product_names = list(product_names)
        products = registry["level_2"]["products"]
        if any(name not in products for name in self.product_names):
            raise ValueError("rollout contains a product missing from the frozen H4 registry")
        self.kp = np.stack([products[name]["pid"]["kp"] for name in self.product_names]).astype(float)
        self.ki = np.stack([products[name]["pid"]["ki"] for name in self.product_names]).astype(float)
        self.kd = np.stack([products[name]["pid"]["kd"] for name in self.product_names]).astype(float)
        self.deadband = float(registry["level_2"]["deadband"])
        self.action_slew = float(registry["level_2"]["action_slew"])

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size != len(self.product_names):
            raise ValueError("expert batch size must match its registered product batch")
        self.integral = np.zeros_like(self.kp)
        self.previous_error = np.zeros_like(self.kp)
        self.previous_command = np.zeros_like(self.kp)

    def act(self, measured, tick=0):
        measured = np.asarray(measured, dtype=float)
        if measured.shape != self.kp.shape or not np.isfinite(measured).all():
            raise ValueError("ODE expert measurements must be finite with shape (B, 8)")
        active = np.abs(measured) > self.deadband
        proportional = np.where(
            active, self.kp * measured + self.kd * (measured - self.previous_error), 0.0)
        raw = proportional + self.integral
        bounded = np.clip(raw, -1.0, 1.0)
        command = self.previous_command + np.clip(
            bounded - self.previous_command, -self.action_slew, self.action_slew)
        saturated = (np.abs(raw - bounded) > 1e-12) & (measured * raw > 0.0)
        slew_limited = (np.abs(bounded - command) > 1e-12) & (measured * (bounded - command) > 0.0)
        integrate = active & ~saturated & ~slew_limited
        self.integral = np.clip(self.integral + np.where(integrate, self.ki * measured, 0.0), -1.0, 1.0)
        self.previous_error = measured.copy()
        self.previous_command = command
        return command.copy()


class RegisteredODEMPCExpert:
    """Batched MPC reference, each instance uses its exact frozen profile parameters."""

    name = "registered_exact_model_mpc"

    def __init__(self, registry, env):
        if env.level != 2:
            raise ValueError("exact-product-model MPC is registered only for level 2")
        self.product_names = list(env.product_names)
        self.controllers = []
        for index, product in enumerate(self.product_names):
            params = {key: np.asarray(value[index:index + 1], dtype=float)
                      for key, value in env.params.items()}
            self.controllers.append(build_exact_ode_mpc(product, params, registry))

    def reset(self, batch_size):
        if int(batch_size) != batch_size or batch_size != len(self.controllers):
            raise ValueError("MPC expert batch size must match its frozen profile batch")
        for controller in self.controllers:
            controller.reset(1)

    def act(self, measured, tick=0):
        measured = np.asarray(measured, dtype=float)
        if measured.shape != (len(self.controllers), 8) or not np.isfinite(measured).all():
            raise ValueError("MPC expert measurements must be finite with shape (B, 8)")
        scaled = np.clip(measured / PB.S_MIN, -30.0, 30.0)
        normalized = 1.0 / (1.0 + np.exp(-scaled))
        return np.concatenate([controller.act(normalized[index:index + 1], tick)
                                for index, controller in enumerate(self.controllers)], axis=0)


def expert_factory(registry, level2_controller="pid", fixed_fopdt=False,
                   incremental_fopdt=False):
    """Return the collector factory; it never exposes hidden state to the expert action API."""
    validate_expert_registry(registry)
    if level2_controller not in ("pid", "mpc"):
        raise ValueError("level2_controller must be pid or mpc")

    def create(env):
        if env.level in (0, 1):
            if incremental_fopdt:
                gains = registry["fopdt"]["fixed_base_pid"] if fixed_fopdt else None
                return IncrementalFOPDTSIMCExpert(
                    env.params, env.level, registry["fopdt"]["simc"], gains)
            if fixed_fopdt:
                return FixedFOPDTPIExpert(env.params, env.level, registry["fopdt"]["simc"],
                                          registry["fopdt"]["fixed_base_pid"])
            return FOPDTSIMCExpert(env.params, env.level, registry["fopdt"]["simc"])
        if level2_controller == "mpc":
            return RegisteredODEMPCExpert(registry, env)
        return RegisteredODEPIDExpert(registry, env.product_names)

    return create


def build_exact_ode_mpc(product, params=None, registry=None):
    """Construct the registered MPC reference with the exact selected product model."""
    if product not in O.PRODUCTS:
        raise ValueError(f"unknown ODE product: {product}")
    registry = registry or build_expert_registry()
    validate_expert_registry(registry)
    spec = registry["level_2"]["products"][product]["mpc"]
    if params is None:
        params = O.product_params(product, 1)
    return ODE.MPC(product, Np=spec["Np"], M=spec["M"], r=spec["r"],
                   alpha=spec["alpha"], P=params,
                   integral_mask=np.asarray(spec["integral_mask"], dtype=float))