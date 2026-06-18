"""Aggregate per-env DR sample.

:func:`sample_dr` draws one fresh sample across every enabled domain for
``num_envs`` parallel envs — call it once at scene build. The returned
:class:`DRSample` bundles the per-domain samples and assembles the teacher's
privileged observation (``as_privileged_obs``) from the domains listed in
``cfg.privileged_domains``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ball import BallDRSample, sample_ball_dr
from .config import DomainRandConfig
from .contact import ContactDRSample, sample_contact_dr
from .robot import RobotDRSample, sample_robot_dr
from .terrain import TerrainDRSample, sample_terrain_dr


@dataclass
class DRSample:
    """All build-time per-env DR draws for one scene build."""
    robot:   RobotDRSample
    ball:    BallDRSample
    terrain: TerrainDRSample
    contact: ContactDRSample

    # Concatenation order of the privileged obs (mirrors cfg.privileged_domains).
    _privileged_domains: tuple = ("robot", "ball", "terrain", "contact")

    def as_privileged_obs(self) -> np.ndarray:
        """(N, privileged_dim) float32 — feed to a teacher policy's input.

        Concatenates the ``privileged()`` block of each domain named in
        ``cfg.privileged_domains`` (preserved on the sample at build time).
        """
        blocks = []
        for name in self._privileged_domains:
            blocks.append(getattr(self, name).privileged())
        return np.concatenate(blocks, axis=1).astype(np.float32)

    @staticmethod
    def privileged_dim(cfg: DomainRandConfig) -> int:
        dims = {
            "robot": RobotDRSample.privileged_dim(),
            "ball": BallDRSample.privileged_dim(),
            "terrain": TerrainDRSample.privileged_dim(),
            "contact": ContactDRSample.privileged_dim(),
        }
        return sum(dims[name] for name in cfg.privileged_domains)


def sample_dr(cfg: DomainRandConfig, num_envs: int,
              rng: np.random.Generator) -> DRSample:
    """Draw a fresh DR sample for ``num_envs`` parallel envs across all domains.

    Even with a domain disabled, its sub-sample is returned full of nominal
    values so the privileged-obs shape is stable across runs.
    """
    return DRSample(
        robot=sample_robot_dr(cfg.robot, num_envs, rng),
        ball=sample_ball_dr(cfg.ball, num_envs, rng),
        terrain=sample_terrain_dr(cfg.terrain, num_envs, rng),
        contact=sample_contact_dr(cfg.contact, num_envs, rng),
        _privileged_domains=tuple(cfg.privileged_domains),
    )


__all__ = ["DRSample", "sample_dr"]
