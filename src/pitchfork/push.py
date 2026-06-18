"""Per-step push perturbations.

A Poisson-timed scheduler that applies random base-frame impulses to each
env independently — the standard "shove the robot mid-stride" robustness
trick. The force/torque is sampled once per push and held for a few control
steps. Returns zeros for envs not currently being pushed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class PushConfig:
    enabled: bool = True
    interval_s:     float = 5.0    # mean interval between pushes
    force_max:      float = 12.0   # N — peak transient force
    torque_max:     float = 3.0    # N·m
    duration_steps: int = 5        # control steps a push lasts


class PushScheduler:
    """Per-env scheduler that triggers random base-frame impulses.

    Each env independently rolls a Poisson timer: at every control step
    there's a probability ``control_dt / interval_s`` of starting a new
    push. A push lasts ``duration_steps`` control steps; its force/torque
    vector is sampled once and held constant for that duration.

    ``step()`` returns ``(force, torque)`` each shaped ``(N, 3)`` to apply to
    the base of each env. Re-apply every physics substep if your simulator
    clears external forces on each step (e.g. Genesis).
    """

    def __init__(self, cfg: PushConfig, num_envs: int,
                 control_dt: float, rng: np.random.Generator):
        self.cfg = cfg
        self.N = int(num_envs)
        self.rng = rng
        self._push_prob = float(control_dt) / max(cfg.interval_s, control_dt)
        self._remaining_steps = np.zeros(self.N, dtype=np.int32)
        self._active_force = np.zeros((self.N, 3), dtype=np.float32)
        self._active_torque = np.zeros((self.N, 3), dtype=np.float32)

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.cfg.enabled:
            return (np.zeros((self.N, 3), dtype=np.float32),
                    np.zeros((self.N, 3), dtype=np.float32))

        # Decrement active push timers; clear forces when expired.
        self._remaining_steps = np.maximum(0, self._remaining_steps - 1)
        expired = self._remaining_steps == 0
        self._active_force[expired] = 0.0
        self._active_torque[expired] = 0.0

        # Roll new pushes on any env that's NOT currently being pushed.
        eligible = self._remaining_steps == 0
        if eligible.any():
            start = (self.rng.random(self.N) < self._push_prob) & eligible
            n_start = int(start.sum())
            if n_start > 0:
                # Uniform direction in the 3-ball via Gaussian normalisation.
                d = self.rng.standard_normal((n_start, 3))
                d /= (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
                mag_f = self.rng.uniform(0.0, self.cfg.force_max,
                                         size=(n_start, 1))
                mag_t = self.rng.uniform(0.0, self.cfg.torque_max,
                                         size=(n_start, 1))
                idx = np.where(start)[0]
                self._active_force[idx] = (d * mag_f).astype(np.float32)
                d2 = self.rng.standard_normal((n_start, 3))
                d2 /= (np.linalg.norm(d2, axis=1, keepdims=True) + 1e-6)
                self._active_torque[idx] = (d2 * mag_t).astype(np.float32)
                self._remaining_steps[idx] = self.cfg.duration_steps

        return self._active_force.copy(), self._active_torque.copy()


__all__ = ["PushConfig", "PushScheduler"]
