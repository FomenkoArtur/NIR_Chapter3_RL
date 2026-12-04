"""Shared wrapper for a bounded CNN residual around a PID baseline."""

import numpy as np

from config import N_PARAMS


def zero_initialize_residual_head(network):
    """Zero both parallel output paths so a fresh residual initially returns zero."""
    import torch

    actor = getattr(network, 'actor', network)
    dense = getattr(actor, 'fc2', None)
    skip = getattr(actor, 'lin', None)
    if dense is None or skip is None or not hasattr(dense, 'weight') or not hasattr(skip, 'weight'):
        raise TypeError('residual network must expose fc2 and lin output layers')
    with torch.no_grad():
        dense.weight.zero_()
        if dense.bias is not None:
            dense.bias.zero_()
        skip.weight.zero_()
    return network


class PIDCNNResidual:
    """Apply a residual provider's correction through the PID anti-windup path.

    The provider owns residual scaling and bounds and implements
    ``reset(batch_size)`` and ``correction(N, t, u_prev)``.  The PID remains
    responsible for its ordinary amplitude/slew limits and anti-windup.
    """

    need_pid = False

    def __init__(self, pid, residual):
        if not callable(getattr(residual, 'correction', None)):
            raise TypeError('residual must provide correction(N, t, u_prev)')
        self.pid = pid
        self.residual = residual

    def reset(self, batch_size):
        self.pid.reset(batch_size)
        self.residual.reset(batch_size)

    def act(self, observations, t=0):
        measured = np.asarray(observations, dtype=float)
        if measured.ndim != 2 or measured.shape[1] != N_PARAMS:
            raise ValueError(f'N must have shape (batch, {N_PARAMS})')
        correction = np.asarray(self.residual.correction(measured, t, self.pid.u), dtype=float)
        if correction.shape != measured.shape or not np.isfinite(correction).all():
            raise ValueError('residual correction must be finite and match the observation batch shape')
        return self.pid.act(measured, t, additive=correction)


HybridPID = PIDCNNResidual
