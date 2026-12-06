"""Predeclared ADR/curriculum state machine for H4 training data generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import plant_equations as O
import plant_fopdt as F


@dataclass
class CurriculumState:
    level: int = 0
    adr_progress: float = 0.0
    consecutive_successes: int = 0
    validation_checks: int = 0


class H4Curriculum:
    """Advance only after the fixed validation threshold succeeds three times."""

    def __init__(self, initial_level=0, expansion_step=0.1, required_successes=3,
                 finite_fraction=0.95, max_reference_iae_ratio=1.10):
        if initial_level not in (0, 1, 2):
            raise ValueError("H4 level must be 0, 1, or 2")
        if not 0.0 < expansion_step <= 1.0 or required_successes < 1:
            raise ValueError("invalid ADR expansion schedule")
        if not 0.0 < finite_fraction <= 1.0 or max_reference_iae_ratio <= 0.0:
            raise ValueError("invalid ADR validation thresholds")
        self.expansion_step = float(expansion_step)
        self.required_successes = int(required_successes)
        self.finite_fraction = float(finite_fraction)
        self.max_reference_iae_ratio = float(max_reference_iae_ratio)
        self.state = CurriculumState(level=int(initial_level))

    def observe_validation(self, finite_fraction, median_iae_ratio):
        """Return a report and update ADR only from validation summaries."""
        if not np.isfinite(finite_fraction) or not np.isfinite(median_iae_ratio):
            raise ValueError("validation metrics must be finite")
        if not 0.0 <= finite_fraction <= 1.0 or median_iae_ratio < 0.0:
            raise ValueError("validation metrics are outside their valid range")
        self.state.validation_checks += 1
        passed = (finite_fraction >= self.finite_fraction
                  and median_iae_ratio <= self.max_reference_iae_ratio)
        self.state.consecutive_successes = self.state.consecutive_successes + 1 if passed else 0
        expanded = False
        if self.state.consecutive_successes >= self.required_successes:
            self.state.adr_progress = min(1.0, self.state.adr_progress + self.expansion_step)
            self.state.consecutive_successes = 0
            expanded = True
        return {
            "level": self.state.level,
            "passed": passed,
            "expanded": expanded,
            "adr_progress": self.state.adr_progress,
            "consecutive_successes": self.state.consecutive_successes,
            "validation_checks": self.state.validation_checks,
        }

    def advance_level(self):
        if self.state.adr_progress < 1.0:
            raise RuntimeError("finish the current level's ADR envelope before advancing")
        if self.state.level >= 2:
            raise RuntimeError("curriculum already reached full-ODE level 2")
        self.state.level += 1
        self.state.adr_progress = 0.0
        self.state.consecutive_successes = 0
        return self.state.level

    def sample_fopdt(self, rng, batch_size, split="train"):
        if self.state.level not in (0, 1):
            raise RuntimeError("FOPDT samples exist only at curriculum levels 0 and 1")
        return F.sample_params(rng, batch_size, level=self.state.level, split=split,
                               adr_progress=self.state.adr_progress)

    def sample_ode(self, rng, batch_size, products=None):
        if self.state.level != 2:
            raise RuntimeError("full ODE samples require curriculum level 2")
        names = list(products or [name for name in O.PRODUCTS if name != O.NEW_PRODUCT])
        if not names or any(name not in O.PRODUCTS for name in names):
            raise ValueError("products must be a nonempty known ODE product family")
        selected = rng.choice(len(names), size=batch_size)
        bases = [O.product_params(name, 1) for name in names]
        params = {key: np.stack([bases[index][key][0] for index in selected])
                  for key in bases[0]}
        if self.state.adr_progress > 0.0:
            params = O.randomize(params, rng, strength=self.state.adr_progress)
        return params, [names[index] for index in selected]