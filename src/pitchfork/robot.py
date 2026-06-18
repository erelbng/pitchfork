"""Robot-actuator and rigid-body randomization.

Per-env physical parameters sampled ONCE at scene build: PD-gain scaling,
joint friction/damping, base/link mass scaling, trunk COM jitter, motor
strength, and encoder (joint-position) calibration offsets. These are
treated as constants within an episode and redrawn on the next scene
rebuild.

Defaults follow BoosterRobotics' T1 walking config — a battle-tested
biped reference. Override for your own platform.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from ._util import uniform


@dataclass
class RobotDRConfig:
    enabled: bool = True

    kp_scale_range:        Tuple[float, float] = (0.95, 1.05)
    kd_scale_range:        Tuple[float, float] = (0.95, 1.05)
    motor_strength_range:  Tuple[float, float] = (0.9, 1.1)   # torque output scale
    joint_friction_range:  Tuple[float, float] = (0.0, 0.4)   # additive N·m/(rad/s)
    joint_damping_range:   Tuple[float, float] = (0.0, 0.3)   # additive N·m·s/rad
    base_mass_scale_range: Tuple[float, float] = (0.8, 1.2)
    link_mass_scale_range: Tuple[float, float] = (0.98, 1.02)
    com_offset_range:      Tuple[float, float] = (-0.02, 0.02)  # trunk COM jitter (m, xyz)
    # Per-joint encoder/calibration offset (rad), added to the default pose.
    joint_pos_offset_range: Tuple[float, float] = (-0.02, 0.02)

    # How many actuated joints the platform has (only used to size the
    # per-joint calibration-offset array). The K1 humanoid has 22.
    num_joints: int = 22


@dataclass
class RobotDRSample:
    kp_scale:          np.ndarray   # (N,)
    kd_scale:          np.ndarray   # (N,)
    motor_strength:    np.ndarray   # (N,)
    joint_friction:    np.ndarray   # (N,)
    joint_damping:     np.ndarray   # (N,)
    base_mass_scale:   np.ndarray   # (N,)
    link_mass_scale:   np.ndarray   # (N,)
    com_offset:        np.ndarray   # (N, 3)
    joint_pos_offset:  np.ndarray   # (N, num_joints)

    # Privileged scalars exposed to a teacher policy (per-joint calibration
    # offsets are NOT included — they would balloon the privileged dim with
    # little signal; expose them yourself if your teacher needs them).
    def privileged(self) -> np.ndarray:
        """(N, 10) float32: kp, kd, motor, jfric, jdamp, base_m, link_m, com_xyz."""
        return np.concatenate([
            self.kp_scale[:, None],
            self.kd_scale[:, None],
            self.motor_strength[:, None],
            self.joint_friction[:, None],
            self.joint_damping[:, None],
            self.base_mass_scale[:, None],
            self.link_mass_scale[:, None],
            self.com_offset,
        ], axis=1).astype(np.float32)

    @staticmethod
    def privileged_dim() -> int:
        return 10


def sample_robot_dr(cfg: RobotDRConfig, num_envs: int,
                    rng: np.random.Generator) -> RobotDRSample:
    """Draw per-env robot params. Disabled -> nominal (1.0 / 0.0) values."""
    if not cfg.enabled:
        return RobotDRSample(
            kp_scale=np.ones(num_envs, np.float32),
            kd_scale=np.ones(num_envs, np.float32),
            motor_strength=np.ones(num_envs, np.float32),
            joint_friction=np.zeros(num_envs, np.float32),
            joint_damping=np.zeros(num_envs, np.float32),
            base_mass_scale=np.ones(num_envs, np.float32),
            link_mass_scale=np.ones(num_envs, np.float32),
            com_offset=np.zeros((num_envs, 3), np.float32),
            joint_pos_offset=np.zeros((num_envs, cfg.num_joints), np.float32),
        )
    return RobotDRSample(
        kp_scale=uniform(rng, cfg.kp_scale_range, num_envs),
        kd_scale=uniform(rng, cfg.kd_scale_range, num_envs),
        motor_strength=uniform(rng, cfg.motor_strength_range, num_envs),
        joint_friction=uniform(rng, cfg.joint_friction_range, num_envs),
        joint_damping=uniform(rng, cfg.joint_damping_range, num_envs),
        base_mass_scale=uniform(rng, cfg.base_mass_scale_range, num_envs),
        link_mass_scale=uniform(rng, cfg.link_mass_scale_range, num_envs),
        com_offset=uniform(rng, cfg.com_offset_range, (num_envs, 3)),
        joint_pos_offset=uniform(rng, cfg.joint_pos_offset_range,
                                 (num_envs, cfg.num_joints)),
    )


__all__ = ["RobotDRConfig", "RobotDRSample", "sample_robot_dr"]
