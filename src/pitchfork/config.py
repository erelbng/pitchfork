"""Top-level Pitchfork configuration.

A single :class:`DomainRandConfig` composes one sub-config per randomization
domain. Keep one of these next to your training config.

Granular control:

  * Disable a whole domain:           ``cfg.ball.enabled = False``
  * Disable everything at once:       ``DomainRandConfig(enabled=False)``
    (the master flag is propagated to every sub-config in ``__post_init__``)
  * Disable a single axis:            collapse its range to ``(c, c)``

Defaults target a RoboCup-Humanoid-League-style setup (Booster-T1-aligned
robot dynamics, a size-1–3 ball, level artificial turf) and are meant as a
sane starting point, not a fixed prescription — override freely.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ball import BallDRConfig
from .latency import LatencyDRConfig
from .obs_noise import ObsNoiseConfig
from .push import PushConfig
from .robot import RobotDRConfig
from .terrain import TerrainDRConfig


@dataclass
class DomainRandConfig:
    """Composed DR config. ``enabled=False`` switches off every domain."""

    enabled: bool = True

    robot:     RobotDRConfig    = field(default_factory=RobotDRConfig)
    ball:      BallDRConfig     = field(default_factory=BallDRConfig)
    terrain:   TerrainDRConfig  = field(default_factory=TerrainDRConfig)
    push:      PushConfig       = field(default_factory=PushConfig)
    latency:   LatencyDRConfig  = field(default_factory=LatencyDRConfig)
    obs_noise: ObsNoiseConfig   = field(default_factory=ObsNoiseConfig)

    # Which domains contribute to the teacher's privileged observation. Order
    # here is the concatenation order in ``DRSample.as_privileged_obs``.
    privileged_domains: tuple = ("robot", "ball", "terrain")

    def __post_init__(self):
        if not self.enabled:
            for sub in (self.robot, self.ball, self.terrain,
                        self.push, self.latency, self.obs_noise):
                sub.enabled = False
            # LatencyDRConfig owns nested channels.
            self.latency.action.enabled = False
            self.latency.obs.enabled = False


__all__ = ["DomainRandConfig"]
