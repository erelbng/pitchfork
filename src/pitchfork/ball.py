"""Soccer-ball randomization.

The ball is the one object every soccer skill (dribble, shoot, goalie) is
tightly coupled to, yet its dynamics are rarely modelled with the care the
robot gets. A policy that overfits one ball's mass / bounce / roll will not
transfer to a slightly under-inflated match ball on a different turf.

Per-env ball parameters are sampled ONCE at scene build (the ball does not
change mid-episode), with the exception of ``spawn_jitter`` which a caller
may re-draw on each reset.

Default ranges bracket a RoboCup-Humanoid-League ball (FIFA size 1–3 range,
roughly 0.13–0.16 m diameter, ~120–170 g) with generous slack for
inflation, wear, and turf variation. Override for your competition's ball.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ._util import uniform


@dataclass
class BallDRConfig:
    enabled: bool = True

    # ── intrinsic properties ─────────────────────────────────────
    mass_range:     Tuple[float, float] = (0.12, 0.17)   # kg
    radius_range:   Tuple[float, float] = (0.065, 0.080)  # m (≈ size 1–3)
    # Centre-of-mass offset — models an unbalanced / partially deflated ball
    # that curves when rolled. Metres, relative to geometric centre.
    com_offset_range: Tuple[float, float] = (-0.004, 0.004)

    # ── contact dynamics ─────────────────────────────────────────
    friction_range:         Tuple[float, float] = (0.3, 1.2)   # sliding μ vs ground
    rolling_friction_range: Tuple[float, float] = (0.0, 0.08)  # rolling resistance
    restitution_range:      Tuple[float, float] = (0.4, 0.85)  # bounciness 0..1

    # ── aerodynamic / pitch drag ─────────────────────────────────
    # Linear velocity damping applied each step (turf drag + air). Models how
    # quickly a struck ball decelerates — turf height/wetness changes this a lot.
    linear_damping_range:  Tuple[float, float] = (0.0, 0.5)
    angular_damping_range: Tuple[float, float] = (0.0, 0.5)

    # ── per-reset spawn jitter (xy, metres) ──────────────────────
    spawn_jitter_range: Tuple[float, float] = (-0.05, 0.05)


@dataclass
class BallDRSample:
    mass:             np.ndarray   # (N,)
    radius:           np.ndarray   # (N,)
    com_offset:       np.ndarray   # (N, 3)
    friction:         np.ndarray   # (N,)
    rolling_friction: np.ndarray   # (N,)
    restitution:      np.ndarray   # (N,)
    linear_damping:   np.ndarray   # (N,)
    angular_damping:  np.ndarray   # (N,)

    def privileged(self) -> np.ndarray:
        """(N, 7) float32: mass, radius, friction, rolling_friction,
        restitution, linear_damping, angular_damping.

        These are the contact/dynamics scalars a policy cannot directly
        observe but that a teacher can exploit. The COM offset is omitted
        (low signal, would add 3 noisy dims) — expose it yourself if needed.
        """
        return np.concatenate([
            self.mass[:, None],
            self.radius[:, None],
            self.friction[:, None],
            self.rolling_friction[:, None],
            self.restitution[:, None],
            self.linear_damping[:, None],
            self.angular_damping[:, None],
        ], axis=1).astype(np.float32)

    @staticmethod
    def privileged_dim() -> int:
        return 7

    def spawn_offset(self, cfg: BallDRConfig,
                     rng: np.random.Generator) -> np.ndarray:
        """Draw a fresh (N, 2) xy spawn jitter. Call on each episode reset.

        Unlike the intrinsic ball params this is *not* fixed for the env's
        lifetime — re-randomizing the kickoff spot each reset is what makes
        approach/positioning robust.
        """
        n = self.mass.shape[0]
        if not cfg.enabled:
            return np.zeros((n, 2), np.float32)
        return uniform(rng, cfg.spawn_jitter_range, (n, 2))


def sample_ball_dr(cfg: BallDRConfig, num_envs: int,
                   rng: np.random.Generator) -> BallDRSample:
    """Draw per-env ball params. Disabled -> nominal mid-range constants.

    When disabled we still return physically sensible values (mid mass/radius,
    nominal friction/restitution) so a scene can always be built from the
    sample without branching on the flag.
    """
    if not cfg.enabled:
        mid = lambda r: float(np.mean(r))
        ones = np.ones(num_envs, np.float32)
        return BallDRSample(
            mass=ones * mid(cfg.mass_range),
            radius=ones * mid(cfg.radius_range),
            com_offset=np.zeros((num_envs, 3), np.float32),
            friction=ones * mid(cfg.friction_range),
            rolling_friction=np.zeros(num_envs, np.float32),
            restitution=ones * mid(cfg.restitution_range),
            linear_damping=np.zeros(num_envs, np.float32),
            angular_damping=np.zeros(num_envs, np.float32),
        )
    return BallDRSample(
        mass=uniform(rng, cfg.mass_range, num_envs),
        radius=uniform(rng, cfg.radius_range, num_envs),
        com_offset=uniform(rng, cfg.com_offset_range, (num_envs, 3)),
        friction=uniform(rng, cfg.friction_range, num_envs),
        rolling_friction=uniform(rng, cfg.rolling_friction_range, num_envs),
        restitution=uniform(rng, cfg.restitution_range, num_envs),
        linear_damping=uniform(rng, cfg.linear_damping_range, num_envs),
        angular_damping=uniform(rng, cfg.angular_damping_range, num_envs),
    )


__all__ = ["BallDRConfig", "BallDRSample", "sample_ball_dr"]
