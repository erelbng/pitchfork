"""Pitchfork — domain randomization for humanoid robot soccer.

A simulator-agnostic (pure-NumPy) sim-to-real toolkit. Configure once,
sample per scene build, apply the values through whatever simulator you
train in (Genesis, MuJoCo, Isaac, …) and the per-step helpers in your env
loop.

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

Domains: robot · ball · terrain · push · latency · obs_noise.
"""

from .ball import BallDRConfig, BallDRSample, sample_ball_dr
from .config import DomainRandConfig
from .latency import DelayBuffer, LatencyConfig, LatencyDRConfig
from .obs_noise import (ObsNoiseConfig, SensorBias, add_obs_noise,
                        sample_sensor_bias)
from .push import PushConfig, PushScheduler
from .robot import RobotDRConfig, RobotDRSample, sample_robot_dr
from .sample import DRSample, sample_dr
from .terrain import TerrainDRConfig, TerrainDRSample, sample_terrain_dr

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # top-level
    "DomainRandConfig",
    "DRSample",
    "sample_dr",
    # robot
    "RobotDRConfig", "RobotDRSample", "sample_robot_dr",
    # ball
    "BallDRConfig", "BallDRSample", "sample_ball_dr",
    # terrain
    "TerrainDRConfig", "TerrainDRSample", "sample_terrain_dr",
    # push perturbations
    "PushConfig", "PushScheduler",
    # latency
    "LatencyConfig", "LatencyDRConfig", "DelayBuffer",
    # observation noise / bias
    "ObsNoiseConfig", "SensorBias", "sample_sensor_bias", "add_obs_noise",
]
