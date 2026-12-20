"""Direct history-to-PID student and bounded ensemble controller for Part 5."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from step2_family import DT
from step5_adapt import MAX_U, WINDOW


class DirectGainEncoder(nn.Module):
    """HistoryEncoder-sized CNN whose three outputs encode signed log gains."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 24, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(24, 48, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(48, 48, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(48 * (WINDOW // 8), 128),
            nn.GELU(),
            nn.Linear(128, 3),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.encoder(history)


def encode_signed_log_gains(gains: np.ndarray) -> np.ndarray:
    values = np.asarray(gains, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("PID targets must be finite")
    return (np.sign(values) * np.log1p(np.abs(values))).astype(np.float32)


def decode_signed_log_gains(encoded: np.ndarray) -> np.ndarray:
    values = np.asarray(encoded, dtype=np.float64)
    return (np.sign(values) * np.expm1(np.minimum(np.abs(values), 30.0)))


def history_windows(history_y: np.ndarray, history_u: np.ndarray,
                    end: int, width: int = WINDOW) -> np.ndarray:
    """Return left-zero-padded trailing history, excluding sample ``end``."""
    start = max(0, int(end) - width)
    length = max(0, int(end) - start)
    values = np.zeros((history_y.shape[0], 2, width), dtype=np.float32)
    if length:
        values[:, 0, width - length:] = history_y[:, start:end]
        values[:, 1, width - length:] = history_u[:, start:end]
    return values


def transform_windows(windows: np.ndarray, input_scales: np.ndarray) -> np.ndarray:
    values = np.asarray(windows, dtype=np.float32)
    scales = np.asarray(input_scales, dtype=np.float32)
    return np.arcsinh(values / scales[None, :, None]).astype(np.float32)


def predict_ensemble(models: list[nn.Module], windows: np.ndarray,
                     input_scales: np.ndarray, target_mean: np.ndarray,
                     target_scale: np.ndarray, code_bounds: np.ndarray,
                     *, device: torch.device | str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Predict projected physical PID gains and normalized ensemble disagreement."""
    if len(models) != 3:
        raise ValueError("the Part 5 ensemble must contain exactly three students")
    transformed = transform_windows(windows, input_scales)
    batch = torch.as_tensor(transformed, dtype=torch.float32, device=device)
    predictions = []
    for model in models:
        model.eval()
        with torch.no_grad():
            predictions.append(model(batch).detach().cpu().numpy())
    normalized = np.stack(predictions, axis=0)
    disagreement = np.max(np.std(normalized, axis=0), axis=1)
    encoded = normalized * np.asarray(target_scale)[None, None, :]
    encoded += np.asarray(target_mean)[None, None, :]
    bounds = np.asarray(code_bounds, dtype=float)
    encoded = np.clip(encoded, bounds[0][None, None, :],
                      bounds[1][None, None, :])
    gains = decode_signed_log_gains(encoded).mean(axis=0)
    return gains, disagreement.astype(np.float32)


def detect_oscillation(history_y: np.ndarray, tick: int, *,
                       min_crossings: int = 2) -> np.ndarray:
    """Conservative, history-only oscillation heuristic; never reads plant kind."""
    end = int(tick)
    start = max(0, end - 300)
    values = np.asarray(history_y[:, start:end], dtype=float)
    if values.shape[1] < 12:
        return np.zeros(values.shape[0], dtype=bool)
    centered = values - np.median(values, axis=1, keepdims=True)
    delta = np.diff(values, axis=1)
    delta_center = np.median(delta, axis=1, keepdims=True)
    mad = np.median(np.abs(delta - delta_center), axis=1)
    sigma_estimate = mad / (0.6745 * np.sqrt(2.0))
    deadband = np.maximum(0.005, 3.0 * sigma_estimate)
    signs = np.where(np.abs(centered) >= deadband[:, None],
                     np.sign(centered), 0.0)
    crossings = np.zeros(values.shape[0], dtype=np.int32)
    for row in range(values.shape[0]):
        nonzero = signs[row, signs[row] != 0.0]
        if nonzero.size > 1:
            crossings[row] = np.count_nonzero(nonzero[1:] != nonzero[:-1])
    return crossings >= int(min_crossings)


class StudentController:
    """Three-head direct-gain controller implementing frozen/adaptive modes."""

    def __init__(self, models: list[nn.Module], input_scales: np.ndarray,
                 target_mean: np.ndarray, target_scale: np.ndarray,
                 code_bounds: np.ndarray, *, mode: str,
                 uncertainty_threshold: float, use_fallback: bool = True,
                 max_log_step: float = 0.10,
                 pi_gains: tuple[float, float, float] = (0.1, 0.1, 0.0),
                 device: torch.device | str = "cpu"):
        if mode not in ("frozen", "adaptive"):
            raise ValueError("mode must be 'frozen' or 'adaptive'")
        if uncertainty_threshold < 0.0 or max_log_step <= 0.0:
            raise ValueError("invalid uncertainty/rate limit")
        if len(models) != 3:
            raise ValueError("the Part 5 ensemble must contain exactly three students")
        self.models = models
        self.input_scales = np.asarray(input_scales, dtype=np.float32)
        self.target_mean = np.asarray(target_mean, dtype=np.float32)
        self.target_scale = np.asarray(target_scale, dtype=np.float32)
        self.code_bounds = np.asarray(code_bounds, dtype=np.float32)
        self.mode = mode
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.use_fallback = bool(use_fallback)
        self.max_log_step = float(max_log_step)
        self.pi_gains = np.asarray(pi_gains, dtype=float)
        self.device = device
        self.fallback_activated = 0
        self.uncertain_windows = 0
        self.total_windows = 0
        self.oscillation_detections = 0
        self.accepted_updates = 0
        self.skipped_updates = 0
        self.max_bumpless_residual = 0.0
        self.max_gain_log_delta = 0.0
        self._fallback_context_records = []
        self._fallback_context_flushed = True

    def _flush_fallback_context(self) -> None:
        if (hasattr(self, "context") and hasattr(self, "fallback")
                and not self._fallback_context_flushed):
            self._fallback_context_records.append(
                (self.context.indices.copy(), self.fallback.copy()))
            self._fallback_context_flushed = True

    def reset(self, context) -> None:
        self._flush_fallback_context()
        self.context = context
        count = len(context.indices)
        self.gains = np.zeros((count, 3), dtype=float)
        self.encoded_gains = np.zeros((count, 3), dtype=float)
        self.initialized = np.zeros(count, dtype=bool)
        self.fallback = np.zeros(count, dtype=bool)
        self.integral = np.zeros(count, dtype=float)
        self.previous_error = context.previous_error.copy()
        self.derivative = context.derivative.copy()
        self._fallback_context_flushed = False

    def _infer(self, tick: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        windows = history_windows(self.context.y_history,
                                  self.context.u_history, tick)
        transformed = transform_windows(windows, self.input_scales)
        batch = torch.as_tensor(transformed, dtype=torch.float32,
                                device=self.device)
        outputs = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                outputs.append(model(batch).detach().cpu().numpy())
        normalized = np.stack(outputs, axis=0)
        uncertainty = np.max(np.std(normalized, axis=0), axis=1)
        encoded = normalized * self.target_scale[None, None, :]
        encoded += self.target_mean[None, None, :]
        encoded = np.clip(encoded, self.code_bounds[0][None, None, :],
                          self.code_bounds[1][None, None, :])
        gains = decode_signed_log_gains(encoded).mean(axis=0)
        return gains, encoded.mean(axis=0), uncertainty

    @staticmethod
    def _command(gains: np.ndarray, error: np.ndarray,
                 integral: np.ndarray, derivative: np.ndarray) -> np.ndarray:
        return (gains[:, 0] * error + gains[:, 1] * integral
                + gains[:, 2] * derivative)

    def _switch_bumpless(self, new_gains: np.ndarray, selected: np.ndarray,
                         error: np.ndarray) -> np.ndarray:
        if not selected.any():
            return np.zeros_like(selected)
        old_command = np.clip(
            self._command(self.gains, error, self.integral, self.derivative),
            -MAX_U, MAX_U)
        ki = new_gains[:, 1]
        valid = selected & (np.abs(ki) > 1.0e-10)
        if not valid.any():
            self.skipped_updates += int(selected.sum())
            return np.zeros_like(selected)
        required_integral = (
            (old_command[valid] - new_gains[valid, 0] * error[valid]
             - new_gains[valid, 2] * self.derivative[valid]) / ki[valid])
        within_limit = (np.isfinite(required_integral)
                        & (np.abs(required_integral) <= 1.0e5))
        valid_indices = np.flatnonzero(valid)
        transferable = np.zeros_like(selected)
        transferable[valid_indices[within_limit]] = True
        self.skipped_updates += int(selected.sum() - transferable.sum())
        if not transferable.any():
            return transferable
        self.integral[transferable] = required_integral[within_limit]
        self.gains[transferable] = new_gains[transferable]
        applied_command = np.clip(
            self._command(self.gains, error, self.integral, self.derivative),
            -MAX_U, MAX_U)
        self.max_bumpless_residual = max(
            self.max_bumpless_residual,
            float(np.max(np.abs(applied_command[transferable]
                                - old_command[transferable]))))
        self.accepted_updates += int(transferable.sum())
        return transferable

    def step(self, measurement, reference, tick):
        error = np.asarray(reference, dtype=float) - np.asarray(measurement, dtype=float)
        self.derivative = (0.90 * self.derivative
                           + 0.10 * (error - self.previous_error) / DT)
        self.previous_error = error.copy()
        self.integral += np.clip(error, -1.0e4, 1.0e4) * DT

        should_infer = (tick >= self.context.activation_tick
                        and (tick == self.context.activation_tick
                             or (tick % 50 == 0
                                 and (self.mode == "adaptive"
                                      or self.use_fallback))))
        if should_infer:
            proposed, encoded, uncertainty = self._infer(tick)
            high = uncertainty > self.uncertainty_threshold
            oscillatory = detect_oscillation(
                self.context.y_history, tick)
            self.total_windows += len(error)
            self.uncertain_windows += int(high.sum())
            self.oscillation_detections += int(oscillatory.sum())
            trigger = high & oscillatory if self.use_fallback else np.zeros_like(high)
            new_fallback = trigger & ~self.fallback
            initial_fallback = new_fallback & ~self.initialized
            transfer_fallback = new_fallback & self.initialized
            if transfer_fallback.any():
                transferred = self._switch_bumpless(
                    np.broadcast_to(self.pi_gains, self.gains.shape),
                    transfer_fallback, error)
            else:
                transferred = np.zeros_like(new_fallback)
            activated = initial_fallback | transferred
            self.fallback[activated] = True
            self.fallback_activated += int(activated.sum())

            first = ~self.initialized
            if first.any():
                use_pi = first & trigger
                use_prediction = first & ~trigger
                self.gains[use_pi] = self.pi_gains
                self.gains[use_prediction] = proposed[use_prediction]
                self.encoded_gains[first] = encoded[first]
                self.initialized[first] = True

            eligible = self.initialized & ~self.fallback & ~first
            hold = high & ~oscillatory
            hold |= new_fallback & ~activated
            update = eligible & ~hold
            if self.mode == "adaptive" and update.any():
                # Bound each coefficient in signed-log1p coordinates before
                # the bumpless integrator transfer.
                low = self.code_bounds[0]
                high_bound = self.code_bounds[1]
                desired = np.clip(encoded, low, high_bound)
                bounded = self.encoded_gains + np.clip(
                    desired - self.encoded_gains,
                    -self.max_log_step, self.max_log_step)
                self.max_gain_log_delta = max(
                    self.max_gain_log_delta,
                    float(np.max(np.abs(bounded[update]
                                        - self.encoded_gains[update]))))
                proposed_limited = decode_signed_log_gains(bounded)
                transferred = self._switch_bumpless(
                    proposed_limited, update, error)
                self.encoded_gains[transferred] = bounded[transferred]

        if not self.initialized.any():
            return np.zeros_like(error)
        return self._command(self.gains, error, self.integral, self.derivative)

    def summary(self) -> dict:
        self._flush_fallback_context()
        object_count = (max((int(indices.max()) for indices, _ in
                             self._fallback_context_records if indices.size),
                            default=-1) + 1)
        activated = np.zeros(object_count, dtype=float)
        episodes = np.zeros(object_count, dtype=float)
        for indices, flags in self._fallback_context_records:
            activated[indices] += flags.astype(float)
            episodes[indices] += 1.0
        per_object_fraction = np.divide(
            activated, episodes, out=np.zeros_like(activated), where=episodes > 0)
        return {
            "fallback_activations": int(self.fallback_activated),
            "uncertain_windows": int(self.uncertain_windows),
            "total_windows": int(self.total_windows),
            "oscillation_detections": int(self.oscillation_detections),
            "accepted_updates": int(self.accepted_updates),
            "skipped_updates": int(self.skipped_updates),
            "max_bumpless_residual": float(self.max_bumpless_residual),
            "max_log_gain_step": float(self.max_gain_log_delta),
            "fallback_episode_fraction_by_object": per_object_fraction,
        }