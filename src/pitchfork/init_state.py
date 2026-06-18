"""Initial-state randomization (per episode reset).

Companion to the ball's spawn jitter, for the robot. Randomizing the reset
pose, base orientation, and base velocity stops a policy from overfitting one
canonical start and makes it robust to the messy mid-play states it actually
faces (and, for standup, gives a variety of fallen poses to recover from).

Unlike the build-time domains this is re-drawn on **every reset**, so call
:func:`sample_initial_state` from your env's ``reset`` for the resetting envs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ._util import uniform


@dataclass
class InitialStateDRConfig:
    enabled: bool = True
    joint_pos_noise_range: Tuple[float, float] = (-0.1, 0.1)   # rad, added to default pose
    base_height_offset_range: Tuple[float, float] = (-0.02, 0.05)  # m
    base_roll_range:  Tuple[float, float] = (-0.1, 0.1)   # rad
    base_pitch_range: Tuple[float, float] = (-0.1, 0.1)   # rad
    base_yaw_range:   Tuple[float, float] = (-np.pi, np.pi)  # rad (full heading)
    base_lin_vel_range: Tuple[float, float] = (-0.2, 0.2)  # m/s, per axis
    base_ang_vel_range: Tuple[float, float] = (-0.2, 0.2)  # rad/s, per axis


@dataclass
class InitialState:
    joint_pos_offset: np.ndarray  # (N, num_joints) add to default pose
    base_height_offset: np.ndarray  # (N,)
    base_rpy:    np.ndarray  # (N, 3) roll, pitch, yaw
    base_quat:   np.ndarray  # (N, 4) wxyz, from base_rpy
    base_lin_vel: np.ndarray  # (N, 3)
    base_ang_vel: np.ndarray  # (N, 3)


def _rpy_to_quat(rpy: np.ndarray) -> np.ndarray:
    """(N, 3) roll/pitch/yaw → (N, 4) wxyz quaternion."""
    r, p, y = rpy[:, 0] * 0.5, rpy[:, 1] * 0.5, rpy[:, 2] * 0.5
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    z = cr * cp * sy - sr * sp * cy
    yq = cr * sp * cy + sr * cp * sy
    return np.stack([w, x, yq, z], axis=1).astype(np.float32)


def sample_initial_state(cfg: InitialStateDRConfig, num_envs: int,
                         num_joints: int,
                         rng: np.random.Generator) -> InitialState:
    if not cfg.enabled:
        rpy = np.zeros((num_envs, 3), np.float32)
        return InitialState(
            joint_pos_offset=np.zeros((num_envs, num_joints), np.float32),
            base_height_offset=np.zeros(num_envs, np.float32),
            base_rpy=rpy,
            base_quat=_rpy_to_quat(rpy),
            base_lin_vel=np.zeros((num_envs, 3), np.float32),
            base_ang_vel=np.zeros((num_envs, 3), np.float32),
        )
    rpy = np.stack([
        uniform(rng, cfg.base_roll_range, num_envs),
        uniform(rng, cfg.base_pitch_range, num_envs),
        uniform(rng, cfg.base_yaw_range, num_envs),
    ], axis=1)
    return InitialState(
        joint_pos_offset=uniform(rng, cfg.joint_pos_noise_range,
                                 (num_envs, num_joints)),
        base_height_offset=uniform(rng, cfg.base_height_offset_range, num_envs),
        base_rpy=rpy,
        base_quat=_rpy_to_quat(rpy),
        base_lin_vel=uniform(rng, cfg.base_lin_vel_range, (num_envs, 3)),
        base_ang_vel=uniform(rng, cfg.base_ang_vel_range, (num_envs, 3)),
    )


__all__ = ["InitialStateDRConfig", "InitialState", "sample_initial_state"]
