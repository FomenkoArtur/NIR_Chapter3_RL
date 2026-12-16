"""Corrected H17 repeatwise DAgger collection wrapper for H16 activity-PID."""

from __future__ import annotations

import c1_h14_training as H14Training


def collect_dagger_round(profiles, switches, gains, switch_gains, noise_grid,
                         policy, *, stride=4):
    dataset, gain_targets, collector_stats = H14Training.collect_dagger_repeatwise(
        profiles, switches, gains, switch_gains, noise_grid, policy, stride=stride)
    return dataset, gain_targets, collector_stats
