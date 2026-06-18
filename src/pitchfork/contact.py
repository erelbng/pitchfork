"""Contact-pair randomization.

Friction and restitution are properties of a *pair* of surfaces, not a single
body. ``terrain.ground_friction`` and ``ball.friction`` cover the broad pitch
and ball-vs-pitch behaviour, but the two contacts that actually decide whether
a kick lands are the **foot↔ball** and **foot↔ground** pairs — the boot sole
material, its wear, and how the ball squashes against it. Those get their own
per-env draws here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ._util import uniform


@dataclass
class ContactDRConfig:
    enabled: bool = True

    foot_ground_friction_range:  Tuple[float, float] = (0.4, 1.5)
    foot_ball_friction_range:    Tuple[float, float] = (0.3, 1.2)
    foot_ball_restitution_range: Tuple[float, float] = (0.1, 0.6)


@dataclass
class ContactDRSample:
    foot_ground_friction:  np.ndarray   # (N,)
    foot_ball_friction:    np.ndarray   # (N,)
    foot_ball_restitution: np.ndarray   # (N,)

    def privileged(self) -> np.ndarray:
        """(N, 3) float32: foot_ground_friction, foot_ball_friction, foot_ball_restitution."""
        return np.stack([
            self.foot_ground_friction,
            self.foot_ball_friction,
            self.foot_ball_restitution,
        ], axis=1).astype(np.float32)

    @staticmethod
    def privileged_dim() -> int:
        return 3


def sample_contact_dr(cfg: ContactDRConfig, num_envs: int,
                      rng: np.random.Generator) -> ContactDRSample:
    if not cfg.enabled:
        mid = lambda r: float(np.mean(r))
        ones = np.ones(num_envs, np.float32)
        return ContactDRSample(
            foot_ground_friction=ones * mid(cfg.foot_ground_friction_range),
            foot_ball_friction=ones * mid(cfg.foot_ball_friction_range),
            foot_ball_restitution=ones * mid(cfg.foot_ball_restitution_range),
        )
    return ContactDRSample(
        foot_ground_friction=uniform(rng, cfg.foot_ground_friction_range, num_envs),
        foot_ball_friction=uniform(rng, cfg.foot_ball_friction_range, num_envs),
        foot_ball_restitution=uniform(rng, cfg.foot_ball_restitution_range, num_envs),
    )


__all__ = ["ContactDRConfig", "ContactDRSample", "sample_contact_dr"]
