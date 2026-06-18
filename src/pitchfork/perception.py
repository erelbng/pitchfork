"""Object-perception randomization (the #1 soccer sim-to-real gap).

In training, ball / teammate / opponent positions usually come from simulator
ground truth. On hardware they come from a vision pipeline that is noisy,
biased, laggy, and *intermittently blind* (the ball leaves the frame, is
occluded by another robot, or simply isn't detected). A policy that trusts a
perfect ball pose will flail the moment detection drops.

:class:`PerceptionModel` emulates that pipeline over a set of tracked objects.
Per env, per object it applies:

  * a persistent detection **bias** (extrinsic/calibration error),
  * per-step Gaussian **position noise**,
  * **detection latency** (a shared :class:`~pitchfork.latency.DelayBuffer`),
  * stochastic **dropout / occlusion** — when a detection is lost it stays
    lost for a sampled number of steps, during which the last seen position
    is held and a ``visible`` flag goes False.

Feed it true object positions each step; it returns the detected positions
plus a visibility mask so your obs builder can expose a "ball seen" bit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from .latency import DelayBuffer, LatencyConfig


@dataclass
class PerceptionDRConfig:
    enabled: bool = True
    pos_noise_sigma: float = 0.03   # m, per-step Gaussian on detected position
    pos_bias_sigma:  float = 0.02   # m, persistent per-env/per-object bias
    dropout_prob:    float = 0.02   # per-step chance of losing a visible object
    occlusion_steps_range: Tuple[int, int] = (1, 8)  # how long a loss persists
    latency: LatencyConfig = field(
        default_factory=lambda: LatencyConfig(delay_steps_range=(0, 3)))


class PerceptionModel:
    """Stateful per-env, per-object detection emulator. See module docstring.

    ``num_objects`` is the number of tracked entities (e.g. 1 ball + 3
    teammates + 4 opponents = 8). Positions are 3-D in whatever frame you
    track (world or body); the model is frame-agnostic.
    """

    def __init__(self, cfg: PerceptionDRConfig, num_envs: int,
                 num_objects: int, rng: np.random.Generator):
        self.cfg = cfg
        self.N, self.K = int(num_envs), int(num_objects)
        self.rng = rng
        if cfg.enabled:
            self.bias = (rng.standard_normal((self.N, self.K, 3))
                         * cfg.pos_bias_sigma).astype(np.float32)
        else:
            self.bias = np.zeros((self.N, self.K, 3), np.float32)
        self._occluded = np.zeros((self.N, self.K), np.int32)  # remaining steps
        self._last_seen = np.zeros((self.N, self.K, 3), np.float32)
        self._delay = DelayBuffer(cfg.latency, num_envs, self.K * 3, rng)

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        if env_mask is None:
            self._occluded[:] = 0
            self._last_seen[:] = 0.0
            self._delay.reset()
        else:
            self._occluded[env_mask] = 0
            self._last_seen[env_mask] = 0.0
            self._delay.reset(env_mask)

    def process(self, true_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``true_pos`` (N, K, 3) → (detected_pos (N, K, 3), visible (N, K) bool)."""
        true_pos = true_pos.astype(np.float32)
        if not self.cfg.enabled:
            return true_pos, np.ones((self.N, self.K), bool)

        # Advance occlusion timers, then roll new dropouts on visible objects.
        self._occluded = np.maximum(0, self._occluded - 1)
        visible = self._occluded == 0
        roll = (self.rng.random((self.N, self.K)) < self.cfg.dropout_prob) & visible
        n = int(roll.sum())
        if n > 0:
            lo, hi = self.cfg.occlusion_steps_range
            self._occluded[roll] = self.rng.integers(lo, hi + 1, size=n)
            visible = self._occluded == 0

        # Visible objects: biased + noisy detection; refresh last-seen.
        noise = (self.rng.standard_normal((self.N, self.K, 3))
                 * self.cfg.pos_noise_sigma).astype(np.float32)
        detected = true_pos + self.bias + noise
        vis3 = visible[..., None]
        out = np.where(vis3, detected, self._last_seen)
        self._last_seen = np.where(vis3, detected, self._last_seen)

        # Detection latency on the position stream.
        out = self._delay.push(out.reshape(self.N, self.K * 3)
                               ).reshape(self.N, self.K, 3)
        return out.astype(np.float32), visible


__all__ = ["PerceptionDRConfig", "PerceptionModel"]
