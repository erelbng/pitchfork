"""Observation noise and sensor bias.

Two effects, applied to the RAW sensor channels (quaternion, linear/angular
velocity, joint position/velocity) *before* any downstream feature builder
(projected-gravity, body-frame velocities) runs — applying noise at the
source is closer to the real sensor model than perturbing derived features.

  * **Per-step Gaussian noise** — zero-mean jitter, redrawn every step.
  * **Persistent per-env bias** — a constant offset drawn once at scene
    build (IMU mounting error, encoder zero drift). The same env reads a
    consistently biased sensor for its whole lifetime, which is what forces
    a policy to be robust to *calibration* error rather than just jitter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ObsNoiseConfig:
    enabled: bool = True

    # Per-step Gaussian σ (additive).
    root_quat_sigma: float = 0.01
    lin_vel_sigma:   float = 0.05
    ang_vel_sigma:   float = 0.10
    dof_pos_sigma:   float = 0.01
    dof_vel_sigma:   float = 0.10

    # Persistent per-env bias σ (drawn once, constant for the episode/run).
    gyro_bias_sigma:    float = 0.02   # ang_vel zero offset (rad/s)
    accel_tilt_sigma:   float = 0.01   # root_quat (gravity-tilt) offset
    dof_pos_bias_sigma: float = 0.01   # encoder zero offset (rad)

    # Time-varying gyro drift (random walk on the ang_vel bias). Real gyros
    # wander *within* an episode; this is on top of the constant bias above.
    gyro_drift_sigma: float = 0.002    # per-step random-walk increment (rad/s)
    gyro_drift_clip:  float = 0.1      # |drift| clamp (rad/s)


@dataclass
class SensorBias:
    """Persistent per-env additive offsets, drawn once at scene build."""
    ang_vel:   np.ndarray   # (N, 3)
    root_quat: np.ndarray   # (N, 4) — small offset on the quaternion channel
    dof_pos:   np.ndarray   # (N, num_joints)


def sample_sensor_bias(cfg: ObsNoiseConfig, num_envs: int, num_joints: int,
                       rng: np.random.Generator) -> SensorBias:
    """Draw persistent per-env sensor biases. Disabled -> zeros."""
    if not cfg.enabled:
        return SensorBias(
            ang_vel=np.zeros((num_envs, 3), np.float32),
            root_quat=np.zeros((num_envs, 4), np.float32),
            dof_pos=np.zeros((num_envs, num_joints), np.float32),
        )
    g = lambda sig, shape: (rng.standard_normal(shape) * sig).astype(np.float32)
    return SensorBias(
        ang_vel=g(cfg.gyro_bias_sigma, (num_envs, 3)),
        root_quat=g(cfg.accel_tilt_sigma, (num_envs, 4)),
        dof_pos=g(cfg.dof_pos_bias_sigma, (num_envs, num_joints)),
    )


class GyroDrift:
    """Stateful random walk on the gyro (ang_vel) bias.

    ``step()`` advances the walk and returns the current (N, 3) drift to add
    to ``ang_vel`` — e.g. fold it into a :class:`SensorBias` each step, or add
    it to the ang_vel reading before :func:`add_obs_noise`.
    """

    def __init__(self, cfg: ObsNoiseConfig, num_envs: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.N = int(num_envs)
        self.rng = rng
        self._drift = np.zeros((self.N, 3), np.float32)

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        if env_mask is None:
            self._drift[:] = 0.0
        else:
            self._drift[env_mask] = 0.0

    def step(self) -> np.ndarray:
        if not self.cfg.enabled or self.cfg.gyro_drift_sigma <= 0.0:
            return self._drift
        self._drift = self._drift + (
            self.rng.standard_normal((self.N, 3)) * self.cfg.gyro_drift_sigma
        ).astype(np.float32)
        c = self.cfg.gyro_drift_clip
        np.clip(self._drift, -c, c, out=self._drift)
        return self._drift.copy()


def add_obs_noise(*, root_quat: np.ndarray, lin_vel: np.ndarray,
                  ang_vel: np.ndarray, dof_pos: np.ndarray,
                  dof_vel: np.ndarray, cfg: ObsNoiseConfig,
                  rng: np.random.Generator,
                  bias: Optional[SensorBias] = None) -> dict:
    """Return noisified copies of each obs component.

    Caller substitutes these in place of the clean readings before building
    its observation. Per-step Gaussian noise is always applied (when
    enabled); if ``bias`` is given, its persistent offsets are added too.
    """
    if not cfg.enabled:
        return dict(root_quat=root_quat, lin_vel=lin_vel, ang_vel=ang_vel,
                    dof_pos=dof_pos, dof_vel=dof_vel)

    def _n(x, sigma, b=None):
        out = x
        if sigma > 0.0:
            out = out + rng.standard_normal(x.shape).astype(np.float32) * sigma
        if b is not None:
            out = out + b
        return out.astype(np.float32)

    b_quat = bias.root_quat if bias is not None else None
    b_ang = bias.ang_vel if bias is not None else None
    b_dof = bias.dof_pos if bias is not None else None
    return dict(
        root_quat=_n(root_quat, cfg.root_quat_sigma, b_quat),
        lin_vel=_n(lin_vel,   cfg.lin_vel_sigma),
        ang_vel=_n(ang_vel,   cfg.ang_vel_sigma, b_ang),
        dof_pos=_n(dof_pos,   cfg.dof_pos_sigma, b_dof),
        dof_vel=_n(dof_vel,   cfg.dof_vel_sigma),
    )


__all__ = ["ObsNoiseConfig", "SensorBias", "sample_sensor_bias",
           "GyroDrift", "add_obs_noise"]
