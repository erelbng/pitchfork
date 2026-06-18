"""Actuator-dynamics randomization.

Latency (``latency.py``) models *when* a command lands; this models *how
faithfully* it is executed once it does. Three effects, each with a per-env
parameter drawn at construction:

  * **Backlash / deadband** — gear lash and a dead zone: the output only
    moves once the target deviates from the current output by more than a
    per-env band. Modelled as hysteresis on the position target.
  * **First-order response lag (PT1)** — a servo cannot snap to a new target
    instantly; the output low-pass-filters toward it with a per-env time
    constant.
  * **Torque / velocity saturation** — per-env limit *scales* exposed as
    arrays for your simulator binding to clamp the realised torque/velocity.

The model operates on the **position targets** your policy emits (the common
case for a PD-controlled humanoid). Feed targets through :meth:`process`
before sending them to the simulator; read :attr:`torque_limit` /
:attr:`velocity_limit` to clamp in-sim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ._util import uniform


@dataclass
class ActuatorDRConfig:
    enabled: bool = True
    # First-order response time constant τ (s). 0 = instantaneous.
    response_time_range: Tuple[float, float] = (0.0, 0.04)
    # Backlash / deadband half-width (rad).
    backlash_range:      Tuple[float, float] = (0.0, 0.02)
    # Per-env multiplicative scale on the platform's nominal torque limit…
    torque_limit_scale_range:   Tuple[float, float] = (0.8, 1.0)
    # …and on the nominal joint velocity limit.
    velocity_limit_scale_range: Tuple[float, float] = (0.8, 1.0)


class ActuatorModel:
    """Stateful per-env, per-joint actuator surrogate. See module docstring."""

    def __init__(self, cfg: ActuatorDRConfig, num_envs: int, num_joints: int,
                 control_dt: float, rng: np.random.Generator,
                 nominal_torque_limit: float = 1.0,
                 nominal_velocity_limit: float = 1.0):
        self.cfg = cfg
        self.N, self.J = int(num_envs), int(num_joints)
        self.dt = float(control_dt)
        if not cfg.enabled:
            self.tau = np.zeros(self.N, np.float32)
            self.backlash = np.zeros(self.N, np.float32)
            self.torque_limit = np.full((self.N, self.J),
                                        nominal_torque_limit, np.float32)
            self.velocity_limit = np.full((self.N, self.J),
                                          nominal_velocity_limit, np.float32)
        else:
            self.tau = uniform(rng, cfg.response_time_range, self.N)
            self.backlash = uniform(rng, cfg.backlash_range, self.N)
            self.torque_limit = (nominal_torque_limit *
                                 uniform(rng, cfg.torque_limit_scale_range,
                                         (self.N, self.J)))
            self.velocity_limit = (nominal_velocity_limit *
                                   uniform(rng, cfg.velocity_limit_scale_range,
                                           (self.N, self.J)))
        # PT1 smoothing factor α = dt / (τ + dt), broadcast per env.
        self._alpha = (self.dt / (self.tau + self.dt))[:, None].astype(np.float32)
        self._out: Optional[np.ndarray] = None  # (N, J) filtered output

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        """Clear filter state (call on episode reset)."""
        if self._out is None:
            return
        if env_mask is None:
            self._out = None
        else:
            self._out[env_mask] = 0.0

    def process(self, target: np.ndarray) -> np.ndarray:
        """Map commanded position targets (N, J) → realised targets (N, J)."""
        target = target.astype(np.float32)
        if not self.cfg.enabled:
            return target
        if self._out is None:
            self._out = target.copy()
            return self._out.copy()

        # Backlash/deadband: move only the part of the error beyond the band.
        err = target - self._out
        band = self.backlash[:, None]
        moved = np.sign(err) * np.maximum(np.abs(err) - band, 0.0)
        engaged_target = self._out + moved
        # First-order lag toward the post-backlash target.
        self._out = self._out + self._alpha * (engaged_target - self._out)
        return self._out.astype(np.float32, copy=True)


__all__ = ["ActuatorDRConfig", "ActuatorModel"]
