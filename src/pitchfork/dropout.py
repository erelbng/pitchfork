"""Observation dropout / stale-frame randomization.

Real control loops drop packets: a Wi-Fi hiccup or a missed serial frame
means the policy re-reads its *previous* observation instead of a fresh one.
This is distinct from Gaussian noise (the value is exactly stale, not jittered)
and from fixed latency (the staleness is stochastic and variable-length).

:class:`ObsDropout` holds the last observation per env and, with probability
``dropout_prob`` each step, returns it again instead of the fresh frame — for
at most ``max_stale_steps`` consecutive steps (after which a refresh is forced,
so an env can never go permanently blind).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ObsDropoutConfig:
    enabled: bool = True
    dropout_prob:   float = 0.05   # per-step chance of re-using the last obs
    max_stale_steps: int = 4       # cap on consecutive stale steps


class ObsDropout:
    """Stateful per-env stale-frame mask. See module docstring."""

    def __init__(self, cfg: ObsDropoutConfig, num_envs: int, feature_dim: int,
                 rng: np.random.Generator):
        self.cfg = cfg
        self.N, self.D = int(num_envs), int(feature_dim)
        self.rng = rng
        self._last: Optional[np.ndarray] = None
        self._stale = np.zeros(self.N, np.int32)  # consecutive stale count

    def reset(self, env_mask: np.ndarray | None = None) -> None:
        if env_mask is None:
            self._last = None
            self._stale[:] = 0
        elif self._last is not None:
            self._stale[env_mask] = 0

    def push(self, x: np.ndarray) -> np.ndarray:
        """Record fresh obs ``x`` (N, D); return either it or a held stale copy."""
        x = x.astype(np.float32)
        if not self.cfg.enabled or self._last is None:
            self._last = x.copy()
            return x

        drop = self.rng.random(self.N) < self.cfg.dropout_prob
        # Force a refresh once an env has been stale too long.
        drop &= self._stale < self.cfg.max_stale_steps
        self._stale = np.where(drop, self._stale + 1, 0)

        out = np.where(drop[:, None], self._last, x)
        # Only fresh (non-dropped) frames update the held buffer.
        self._last = np.where(drop[:, None], self._last, x).astype(np.float32)
        return out.astype(np.float32)


__all__ = ["ObsDropoutConfig", "ObsDropout"]
