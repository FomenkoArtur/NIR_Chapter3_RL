"""Fail-safe research API for PID plus a bounded residual controller.

This module accepts normalized measured outputs ``N[8]``. It is a simulation /
replay interface, not a certified industrial-control implementation.
"""
from __future__ import annotations

import csv
import os

import numpy as np

from config import G, N_PARAMS, T_TOTAL
from gui.ahp_weights import weighted_k
from tools.spc_shadow import SIGMA_FLOOR


class SPCReference:
    """Frozen time-indexed S4 calibration for a two-sided, standardized EWMA."""

    def __init__(self, mean, sigma, limit, lam, dwell=9, sigma_floor=SIGMA_FLOOR):
        self.mean = np.asarray(mean, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.limit = float(limit)
        self.lam = float(lam)
        self.dwell = int(dwell)
        self.sigma_floor = float(sigma_floor)
        if (self.mean.ndim != 1 or self.mean.size == 0 or self.sigma.shape != self.mean.shape
                or not np.isfinite(self.mean).all() or not np.isfinite(self.sigma).all()
                or np.any(self.sigma < 0.0) or not np.isfinite(self.limit) or self.limit <= 0.0
                or not 0.0 < self.lam <= 1.0 or self.dwell < 1
                or not np.isfinite(self.sigma_floor) or self.sigma_floor <= 0.0):
            raise ValueError('invalid frozen SPC reference')
        self.reset()

    def reset(self):
        self.previous = 0.0
        self.variance = 0.0
        self.first_alarm_tick = None
        self.inside_count = 0
        self.recovery_tick = None

    def update(self, value, tick):
        tick = int(tick)
        if tick < 0:
            raise ValueError('tick must be non-negative')
        index = min(tick, len(self.mean) - 1)
        residual = (float(value) - self.mean[index]) / max(self.sigma[index], self.sigma_floor)
        if not np.isfinite(residual):
            raise ValueError('SPC input must be finite')
        decay = 1.0 - self.lam
        self.previous = self.lam * residual + decay * self.previous
        self.variance = self.lam ** 2 + decay ** 2 * self.variance
        statistic = self.previous / np.sqrt(max(self.variance, np.finfo(float).tiny))
        signal = abs(statistic) > self.limit
        if signal and self.first_alarm_tick is None:
            self.first_alarm_tick = tick
        if self.first_alarm_tick is not None and self.recovery_tick is None:
            self.inside_count = 0 if signal else self.inside_count + 1
            if self.inside_count >= self.dwell:
                self.recovery_tick = tick - self.dwell + 1
        return {
            'statistic': float(statistic),
            'signal': bool(signal),
            'first_alarm_tick': self.first_alarm_tick,
            'recovery_tick': self.recovery_tick,
            'recovery_elapsed': (self.recovery_tick - self.first_alarm_tick
                                 if self.recovery_tick is not None and self.first_alarm_tick is not None
                                 else None),
        }


class WindowOODReference:
    """Regularized Mahalanobis detector fitted only from explicitly supplied train windows."""

    def __init__(self, mean, inverse_covariance, threshold, window_size):
        self.mean = np.asarray(mean, dtype=float)
        self.inverse_covariance = np.asarray(inverse_covariance, dtype=float)
        self.threshold = float(threshold)
        self.window_size = int(window_size)
        feature_count = 3 * N_PARAMS
        if (self.mean.shape != (feature_count,)
                or self.inverse_covariance.shape != (feature_count, feature_count)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.inverse_covariance).all()
                or not np.isfinite(self.threshold) or self.threshold <= 0.0
                or self.window_size < 1):
            raise ValueError('invalid frozen OOD reference')

    @staticmethod
    def _features(windows):
        windows = np.asarray(windows, dtype=float)
        if (windows.ndim != 3 or windows.shape[2] != N_PARAMS
                or not np.isfinite(windows).all()):
            raise ValueError(f'train windows must have shape (samples, window, {N_PARAMS})')
        return np.concatenate((windows.mean(axis=1), windows.std(axis=1), windows[:, -1]), axis=1)

    @classmethod
    def fit(cls, train_windows, threshold_quantile=0.995, ridge=1e-5):
        """Fit the detector from train windows; never pass validation/control/final data here."""
        windows = np.asarray(train_windows, dtype=float)
        features = cls._features(windows)
        if features.shape[0] < 3 or not 0.5 < threshold_quantile < 1.0 or ridge <= 0.0:
            raise ValueError('OOD fit needs at least 3 train windows, quantile in (0.5, 1), and positive ridge')
        mean = features.mean(axis=0)
        covariance = np.cov(features, rowvar=False)
        diagonal = np.diag(np.diag(covariance))
        covariance = 0.9 * covariance + 0.1 * diagonal + ridge * np.eye(features.shape[1])
        inverse = np.linalg.pinv(covariance, hermitian=True)
        centered = features - mean
        train_distance = np.sqrt(np.maximum(np.einsum('bi,ij,bj->b', centered, inverse, centered), 0.0))
        threshold = float(np.quantile(train_distance, threshold_quantile))
        return cls(mean, inverse, threshold, windows.shape[1])

    def score(self, window):
        window = np.asarray(window, dtype=float)
        if (window.shape != (self.window_size, N_PARAMS) or not np.isfinite(window).all()):
            raise ValueError(f'window must be finite with shape ({self.window_size}, {N_PARAMS})')
        feature = self._features(window[None, ...])[0] - self.mean
        return float(np.sqrt(max(float(feature @ self.inverse_covariance @ feature), 0.0)))


class ControllerAPI:
    """One-episode API: measured normalized outputs in, bounded PID/residual command out.

    ``residual.correction`` must return the already-alpha-scaled command correction
    (the contract implemented by ``tools.stage4_hybrid_benchmark.CNNResidual``).
    OOD alarms always fade the residual; EWMA fallback is opt-in because the SPC
    protocol is still report-only pending supervisor approval.
    """

    def __init__(self, pid, residual=None, ood_reference=None, spc_reference=None,
                 alpha_fade_per_tick=0.10, residual_fallback_on_spc=False,
                 log_path=None):
        if not 0.0 < alpha_fade_per_tick <= 1.0:
            raise ValueError('alpha_fade_per_tick must be in (0, 1]')
        if residual is not None and not callable(getattr(residual, 'correction', None)):
            raise TypeError('residual must implement correction(N, tick, u_prev)')
        if residual_fallback_on_spc and spc_reference is None:
            raise ValueError('SPC fallback requires an explicitly frozen SPC reference')
        self.pid = pid
        self.residual = residual
        self.ood_reference = ood_reference
        self.spc_reference = spc_reference
        self.alpha_fade_per_tick = float(alpha_fade_per_tick)
        self.residual_fallback_on_spc = bool(residual_fallback_on_spc)
        self.log_path = os.fspath(log_path) if log_path is not None else None
        self.window_size = int(getattr(residual, 'window', getattr(ood_reference, 'window_size', 32)))
        self.reset()

    def reset(self):
        self.pid.reset(1)
        if self.residual is not None:
            self.residual.reset(1)
        if self.spc_reference is not None:
            self.spc_reference.reset()
        self.history = []
        self.next_tick = 0
        self.residual_scale = 1.0
        self.fallback_latched = False
        self.fallback_reasons = set()

    def _window(self):
        values = np.asarray(self.history[-self.window_size:], dtype=float)
        if values.shape[0] < self.window_size:
            pad = np.repeat(values[:1], self.window_size - len(values), axis=0)
            values = np.concatenate((pad, values), axis=0)
        return values

    def _write_log(self, record):
        if self.log_path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        fields = list(record)
        exists = os.path.isfile(self.log_path) and os.path.getsize(self.log_path) > 0
        with open(self.log_path, 'a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(record)

    def step(self, measurement, *, tick, product='unspecified', reference=None,
             measured_physical=None, true_k=None):
        """Process one normalized observation ``N[8]`` and return the applied command ``u[8]``."""
        tick = int(tick)
        measured = np.asarray(measurement, dtype=float)
        if tick != self.next_tick or not 0 <= tick < T_TOTAL:
            raise ValueError(f'tick must equal next episode tick {self.next_tick} and be in [0, {T_TOTAL})')
        if measured.shape != (N_PARAMS,) or not np.isfinite(measured).all() or np.any((measured < 0.0) | (measured > 1.0)):
            raise ValueError(f'measurement must be finite normalized N with shape ({N_PARAMS},) in [0, 1]')
        ref = None if reference is None else np.asarray(reference, dtype=float)
        physical = None if measured_physical is None else np.asarray(measured_physical, dtype=float)
        for name, value in (('reference', ref), ('measured_physical', physical)):
            if value is not None and (value.shape != (N_PARAMS,) or not np.isfinite(value).all()):
                raise ValueError(f'{name} must be a finite vector with shape ({N_PARAMS},)')

        self.history.append(measured.copy())
        window = self._window()
        raw_k = float(G + weighted_k((measured - G)[None, None, :], start=tick)[0, -1])
        spc_result = {'statistic': None, 'signal': False, 'first_alarm_tick': None,
                      'recovery_tick': None, 'recovery_elapsed': None}
        if self.spc_reference is not None:
            spc_result = self.spc_reference.update(raw_k, tick)
        ood_score = None if self.ood_reference is None else self.ood_reference.score(window)
        reasons = []
        if (self.ood_reference is not None
                and ood_score is not None and ood_score > self.ood_reference.threshold):
            reasons.append('ood')
        if self.residual_fallback_on_spc and spc_result['signal']:
            reasons.append('spc_ewma')
        if reasons:
            self.fallback_latched = True
            self.fallback_reasons.update(reasons)
        if self.fallback_latched:
            self.residual_scale = max(0.0, self.residual_scale - self.alpha_fade_per_tick)

        measured_batch = measured[None, :]
        correction = np.zeros_like(measured_batch)
        if self.residual is not None:
            correction = np.asarray(self.residual.correction(measured_batch, tick, self.pid.u), dtype=float)
            if correction.shape != measured_batch.shape or not np.isfinite(correction).all():
                raise ValueError('residual correction must be finite and match normalized observations')
        command = self.pid.act(measured_batch, tick, additive=self.residual_scale * correction)[0]
        self.next_tick += 1
        record = {
            'tick': tick,
            'product': str(product),
            **{f'n{i}': float(measured[i]) for i in range(N_PARAMS)},
            **{f'y{i}': '' if physical is None else float(physical[i]) for i in range(N_PARAMS)},
            **{f'reference{i}': '' if ref is None else float(ref[i]) for i in range(N_PARAMS)},
            **{f'u{i}': float(command[i]) for i in range(N_PARAMS)},
            'raw_measured_k': raw_k,
            'true_k': '' if true_k is None else float(true_k),
            'ewma_statistic': '' if spc_result['statistic'] is None else spc_result['statistic'],
            'spc_signal': int(spc_result['signal']),
            'spc_first_signal_tick': '' if spc_result['first_alarm_tick'] is None else spc_result['first_alarm_tick'],
            'spc_recovery_tick': '' if spc_result['recovery_tick'] is None else spc_result['recovery_tick'],
            'spc_recovery_elapsed': '' if spc_result['recovery_elapsed'] is None else spc_result['recovery_elapsed'],
            'ood_score': '' if ood_score is None else ood_score,
            'residual_fallback': int(self.fallback_latched),
            'fallback_reason': '+'.join(sorted(self.fallback_reasons)),
            'residual_scale': self.residual_scale,
        }
        self._write_log(record)
        return command.copy()

    def acknowledge_fallback(self):
        """Explicitly re-arm the residual after operator review; never clears an alarm automatically."""
        self.fallback_latched = False
        self.fallback_reasons.clear()
        self.residual_scale = 1.0