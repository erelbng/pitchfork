"""Pitchfork — domain randomization for humanoid robot soccer.

A simulator-agnostic (pure-NumPy) sim-to-real toolkit. Configure once,
sample per scene build, apply the values through whatever simulator you
train in (Genesis, MuJoCo, Isaac, …) and the per-step / per-reset helpers in
your env loop.

Quick start
-----------
    import numpy as np
    import pitchfork as pf

    cfg = pf.DomainRandConfig()              # sane RoboCup-HSL defaults
    rng = np.random.default_rng(0)

    # Once per scene build:
    dr = pf.sample_dr(cfg, num_envs=1024, rng=rng)
    apply_to_sim(dr)                         # your simulator binding
    teacher_priv = dr.as_privileged_obs()    # (N, privileged_dim)

    # Per control step:
    pusher = pf.PushScheduler(cfg.push, 1024, control_dt=0.02, rng=rng)
    force, torque = pusher.step()

Domains
-------
  build-time  robot · ball · terrain · contact      (sample_dr)
  per-reset   init_state                             (sample_initial_state)
  per-step    push · latency · obs_noise · actuator · perception ·
              obs_dropout · timing                   (stateful processors)
  meta        curriculum.scaled / curriculum.AutoDR  (ramp / adapt ranges)
"""

from . import curriculum
from .actuator import ActuatorDRConfig, ActuatorModel
from .ball import BallDRConfig, BallDRSample, sample_ball_dr
from .config import DomainRandConfig
from .contact import ContactDRConfig, ContactDRSample, sample_contact_dr
from .curriculum import AutoDR, scaled
from .dropout import ObsDropout, ObsDropoutConfig
from .init_state import InitialState, InitialStateDRConfig, sample_initial_state
from .latency import DelayBuffer, LatencyConfig, LatencyDRConfig
from .obs_noise import GyroDrift, ObsNoiseConfig, SensorBias, add_obs_noise, sample_sensor_bias
from .perception import PerceptionDRConfig, PerceptionModel
from .push import PushConfig, PushScheduler
from .robot import RobotDRConfig, RobotDRSample, sample_robot_dr
from .sample import DRSample, sample_dr
from .terrain import TerrainDRConfig, TerrainDRSample, sample_terrain_dr
from .timing import ControlRateJitter, TimingDRConfig

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "curriculum",
    # top-level
    "DomainRandConfig",
    "DRSample",
    "sample_dr",
    # build-time: robot
    "RobotDRConfig", "RobotDRSample", "sample_robot_dr",
    # build-time: ball
    "BallDRConfig", "BallDRSample", "sample_ball_dr",
    # build-time: terrain
    "TerrainDRConfig", "TerrainDRSample", "sample_terrain_dr",
    # build-time: contact
    "ContactDRConfig", "ContactDRSample", "sample_contact_dr",
    # per-reset: initial state
    "InitialStateDRConfig", "InitialState", "sample_initial_state",
    # per-step: push perturbations
    "PushConfig", "PushScheduler",
    # per-step: latency
    "LatencyConfig", "LatencyDRConfig", "DelayBuffer",
    # per-step: observation noise / bias / drift
    "ObsNoiseConfig", "SensorBias", "sample_sensor_bias", "GyroDrift",
    "add_obs_noise",
    # per-step: actuator dynamics
    "ActuatorDRConfig", "ActuatorModel",
    # per-step: perception
    "PerceptionDRConfig", "PerceptionModel",
    # per-step: observation dropout
    "ObsDropoutConfig", "ObsDropout",
    # per-step: control-rate jitter
    "TimingDRConfig", "ControlRateJitter",
    # meta: curriculum / ADR
    "scaled", "AutoDR",
]
