"""Field / terrain and world randomization.

Per-env world parameters sampled ONCE at scene build: ground friction and
restitution, a small field slope (artificial-turf pitches are never
perfectly level), and a gravity perturbation that absorbs unmodelled
mass/scale error. Ground friction lives here (not on the robot) because it
is a property of the *contact pair* dominated by the pitch surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ._util import uniform


@dataclass
class TerrainDRConfig:
    enabled: bool = True

    ground_friction_range:    Tuple[float, float] = (0.3, 2.0)   # dynamic (sliding) μ
    # Static μ as a multiplier on the sampled dynamic μ (≥1: stiction ≥ sliding).
    ground_static_ratio_range: Tuple[float, float] = (1.0, 1.4)
    ground_restitution_range: Tuple[float, float] = (0.0, 0.2)
    # Field tilt about a random horizontal axis (radians). ~0.02 rad ≈ 1.1°.
    slope_range:              Tuple[float, float] = (0.0, 0.02)
    # Gravity magnitude (m/s²) — small band around 9.81 for model slack.
    gravity_range:            Tuple[float, float] = (9.78, 9.83)


@dataclass
class TerrainDRSample:
    ground_friction:        np.ndarray   # (N,)  dynamic μ
    ground_static_friction: np.ndarray   # (N,)  static μ (≥ dynamic)
    ground_restitution:     np.ndarray   # (N,)
    slope:              np.ndarray   # (N,)  tilt magnitude (rad)
    slope_dir:          np.ndarray   # (N,)  azimuth of tilt axis (rad)
    gravity:            np.ndarray   # (N,)  magnitude (m/s²)

    def privileged(self) -> np.ndarray:
        """(N, 4) float32: ground_friction, ground_restitution, slope, gravity."""
        return np.concatenate([
            self.ground_friction[:, None],
            self.ground_restitution[:, None],
            self.slope[:, None],
            self.gravity[:, None],
        ], axis=1).astype(np.float32)

    @staticmethod
    def privileged_dim() -> int:
        return 4

    def gravity_vector(self) -> np.ndarray:
        """(N, 3) world gravity vectors tilted by ``slope`` about ``slope_dir``.

        Tilting the gravity vector is the cheap, simulator-agnostic way to
        emulate a sloped pitch without rebuilding terrain geometry.
        """
        g = self.gravity
        s, c = np.sin(self.slope), np.cos(self.slope)
        gx = g * s * np.cos(self.slope_dir)
        gy = g * s * np.sin(self.slope_dir)
        gz = -g * c
        return np.stack([gx, gy, gz], axis=1).astype(np.float32)


def sample_terrain_dr(cfg: TerrainDRConfig, num_envs: int,
                      rng: np.random.Generator) -> TerrainDRSample:
    if not cfg.enabled:
        ones = np.ones(num_envs, np.float32)
        return TerrainDRSample(
            ground_friction=ones,
            ground_static_friction=ones,
            ground_restitution=np.zeros(num_envs, np.float32),
            slope=np.zeros(num_envs, np.float32),
            slope_dir=np.zeros(num_envs, np.float32),
            gravity=np.full(num_envs, 9.81, np.float32),
        )
    dyn = uniform(rng, cfg.ground_friction_range, num_envs)
    static = dyn * uniform(rng, cfg.ground_static_ratio_range, num_envs)
    return TerrainDRSample(
        ground_friction=dyn,
        ground_static_friction=static,
        ground_restitution=uniform(rng, cfg.ground_restitution_range, num_envs),
        slope=uniform(rng, cfg.slope_range, num_envs),
        slope_dir=uniform(rng, (0.0, 2.0 * np.pi), num_envs),
        gravity=uniform(rng, cfg.gravity_range, num_envs),
    )


__all__ = ["TerrainDRConfig", "TerrainDRSample", "sample_terrain_dr"]
