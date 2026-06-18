"""Action / observation latency randomization.

Real robots do not act on a command the instant the policy emits it, nor do
they observe the world with zero delay: serial buses, sensor fusion, and the
control stack all add a few-millisecond lag. A policy trained at zero latency
often oscillates or falls on hardware. Pitchfork models this with per-env
integer-step delay buffers, each env drawing its own latency at build time.

Use :class:`DelayBuffer` for either channel:

    obs_delay = DelayBuffer(cfg.obs, num_envs, obs_dim, rng)
    delayed_obs = obs_delay.push(fresh_obs)   # returns a stale view

The buffer holds the most recent ``max_steps`` frames and, per env, returns
the frame ``k`` steps in the past where ``k`` was sampled in
``[min_steps, max_steps]`` at construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class LatencyConfig:
    enabled: bool = True
    # Inclusive integer range (in control steps) of the per-env delay.
    delay_steps_range: Tuple[int, int] = (0, 2)


@dataclass
class LatencyDRConfig:
    """Bundles the action and observation latency channels."""
    enabled: bool = True
    action: LatencyConfig = None  # type: ignore[assignment]
    obs:    LatencyConfig = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.action is None:
            self.action = LatencyConfig(enabled=self.enabled)
        if self.obs is None:
            self.obs = LatencyConfig(enabled=self.enabled)


class DelayBuffer:
    """Per-env ring buffer that returns a stale frame.

    Each env is assigned a fixed delay ``k`` ∈ ``delay_steps_range`` at
    construction. ``push(x)`` records the newest frame and returns, per env,
    the frame from ``k`` steps ago (the current frame for envs with ``k=0``,
    and — before the buffer has filled — the oldest frame available).
    """

    def __init__(self, cfg: LatencyConfig, num_envs: int, feature_dim: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.N = int(num_envs)
        self.D = int(feature_dim)
        lo, hi = cfg.delay_steps_range
        if not cfg.enabled:
            self.delay = np.zeros(self.N, dtype=np.int32)
        else:
            self.delay = rng.integers(lo, hi + 1, size=self.N).astype(np.int32)
        self.max_steps = int(max(hi, 0)) + 1
        self._buf = np.zeros((self.max_steps, self.N, self.D), dtype=np.float32)
        self._filled = 0  # how many real frames pushed so far
        self._head = 0    # index of the most recent frame

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        """Clear buffered history (call on episode reset). ``env_mask`` is an
        optional (N,) boolean selecting which envs to reset; default all."""
        if env_mask is None:
            self._buf[:] = 0.0
            self._filled = 0
        else:
            self._buf[:, env_mask, :] = 0.0

    def push(self, x: np.ndarray) -> np.ndarray:
        """Record frame ``x`` (N, D); return the per-env delayed frame (N, D)."""
        if not self.cfg.enabled:
            return x
        self._head = (self._head + 1) % self.max_steps
        self._buf[self._head] = x
        self._filled = min(self._filled + 1, self.max_steps)

        # Clamp each env's delay to what we actually have buffered.
        eff = np.minimum(self.delay, self._filled - 1)
        idx = (self._head - eff) % self.max_steps
        out = self._buf[idx, np.arange(self.N), :]
        return out.astype(np.float32, copy=False)


__all__ = ["LatencyConfig", "LatencyDRConfig", "DelayBuffer"]
