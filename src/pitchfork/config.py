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

Domains split into three kinds by *when* they act:

  * **build-time** (sampled once per scene build via ``sample_dr``):
    ``robot``, ``ball``, ``terrain``, ``contact``
  * **per-reset** (re-drawn each episode): ``init_state``
  * **per-step** (stateful processors you construct and call in the loop):
    ``push``, ``latency``, ``obs_noise``, ``actuator``, ``perception``,
    ``obs_dropout``, ``timing``
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .actuator import ActuatorDRConfig
from .ball import BallDRConfig
from .contact import ContactDRConfig
from .dropout import ObsDropoutConfig
from .init_state import InitialStateDRConfig
from .latency import LatencyDRConfig
from .obs_noise import ObsNoiseConfig
from .perception import PerceptionDRConfig
from .push import PushConfig
from .robot import RobotDRConfig
from .terrain import TerrainDRConfig
from .timing import TimingDRConfig


@dataclass
class DomainRandConfig:
    """Composed DR config. ``enabled=False`` switches off every domain."""

    enabled: bool = True

    # ── build-time physical params ───────────────────────────────
    robot:   RobotDRConfig    = field(default_factory=RobotDRConfig)
    ball:    BallDRConfig     = field(default_factory=BallDRConfig)
    terrain: TerrainDRConfig  = field(default_factory=TerrainDRConfig)
    contact: ContactDRConfig  = field(default_factory=ContactDRConfig)

    # ── per-reset ────────────────────────────────────────────────
    init_state: InitialStateDRConfig = field(default_factory=InitialStateDRConfig)

    # ── per-step (stateful processors) ───────────────────────────
    push:        PushConfig         = field(default_factory=PushConfig)
    latency:     LatencyDRConfig    = field(default_factory=LatencyDRConfig)
    obs_noise:   ObsNoiseConfig     = field(default_factory=ObsNoiseConfig)
    actuator:    ActuatorDRConfig   = field(default_factory=ActuatorDRConfig)
    perception:  PerceptionDRConfig = field(default_factory=PerceptionDRConfig)
    obs_dropout: ObsDropoutConfig   = field(default_factory=ObsDropoutConfig)
    timing:      TimingDRConfig     = field(default_factory=TimingDRConfig)

    # Which build-time domains contribute to the teacher's privileged
    # observation. Order here is the concatenation order in
    # ``DRSample.as_privileged_obs``.
    privileged_domains: tuple = ("robot", "ball", "terrain", "contact")

    def __post_init__(self):
        if not self.enabled:
            for sub in (self.robot, self.ball, self.terrain, self.contact,
                        self.init_state, self.push, self.latency,
                        self.obs_noise, self.actuator, self.perception,
                        self.obs_dropout, self.timing):
                sub.enabled = False
            # nested channels
            self.latency.action.enabled = False
            self.latency.obs.enabled = False
            self.perception.latency.enabled = False


__all__ = ["DomainRandConfig"]
