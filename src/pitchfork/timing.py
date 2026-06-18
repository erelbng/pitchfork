"""Control-rate jitter.

A "50 Hz" control loop is never exactly periodic on hardware — scheduling and
bus contention make each step a little longer or shorter. Training at a fixed
``dt`` can leave a policy brittle to that wobble. :class:`ControlRateJitter`
samples a per-env, per-step effective ``dt`` you can pass to the simulator
step (or use to scale ``action_repeat``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TimingDRConfig:
    enabled: bool = True
    nominal_dt: float = 0.02    # s (50 Hz)
    jitter_frac: float = 0.1    # dt ~ U[nominal*(1-frac), nominal*(1+frac)]


class ControlRateJitter:
    """Per-step sampler of a jittered control timestep."""

    def __init__(self, cfg: TimingDRConfig, num_envs: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.N = int(num_envs)
        self.rng = rng

    def step(self) -> np.ndarray:
        """Return (N,) effective dt for this control step."""
        dt = self.cfg.nominal_dt
        if not self.cfg.enabled or self.cfg.jitter_frac <= 0.0:
            return np.full(self.N, dt, np.float32)
        lo, hi = dt * (1.0 - self.cfg.jitter_frac), dt * (1.0 + self.cfg.jitter_frac)
        return self.rng.uniform(lo, hi, size=self.N).astype(np.float32)


__all__ = ["TimingDRConfig", "ControlRateJitter"]
