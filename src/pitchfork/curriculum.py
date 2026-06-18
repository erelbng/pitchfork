"""DR curriculum scheduling and Automatic Domain Randomization (ADR).

Starting at full randomization often prevents a policy from learning anything;
ramping the ranges from narrow to wide over training is frequently the
difference between divergence and a robust policy.

:func:`scaled` returns a *new* config with every randomization range shrunk
toward its midpoint (and every magnitude/sigma/probability scaled) by a single
``progress`` factor in ``[0, 1]``:

  * ``progress = 0`` → all ranges collapse to their midpoint, every
    magnitude → 0: effectively **no randomization** (nominal dynamics).
  * ``progress = 1`` → the configured ranges, unchanged.

:class:`AutoDR` adapts ``progress`` online: it widens when a performance metric
clears an upper threshold and narrows when it drops below a lower one — a
simple scalar take on OpenAI's Automatic Domain Randomization.

The scaler is generic: it walks dataclass fields by name convention, so it
keeps working as new domains are added.

Field conventions (by name suffix / membership):
  * ``*_range`` 2-tuples           → shrink toward midpoint by ``progress``
  * ``*_sigma``, ``*_prob``, ``*_frac``, ``*_max`` scalars → multiply by ``progress``
  * structural fields (``enabled``, ``num_*``, ``*_steps``, ``nominal_dt``,
    ``privileged_domains``) → left untouched
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

_MULTIPLY_SUFFIXES = ("_sigma", "_prob", "_frac", "_max")
_SKIP_NAMES = {"nominal_dt"}


def _scale_value(name: str, value: Any, progress: float) -> Any:
    # Recurse into nested dataclass sub-configs.
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _scale_dataclass(value, progress)

    if name in _SKIP_NAMES:
        return value

    # ``*_range`` 2-tuples: shrink toward the midpoint.
    if name.endswith("_range") and isinstance(value, tuple) and len(value) == 2:
        lo, hi = value
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            mid = (lo + hi) / 2.0
            nlo = mid + (lo - mid) * progress
            nhi = mid + (hi - mid) * progress
            if isinstance(lo, int) and isinstance(hi, int):
                return (int(round(nlo)), int(round(nhi)))
            return (type(lo)(nlo), type(hi)(nhi))
        return value

    # Magnitude scalars: scale linearly to zero.
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if name.endswith(_MULTIPLY_SUFFIXES):
            return type(value)(value * progress)

    return value


def _scale_dataclass(cfg, progress: float):
    out = copy.deepcopy(cfg)
    for f in dataclasses.fields(out):
        setattr(out, f.name,
                _scale_value(f.name, getattr(out, f.name), progress))
    return out


def scaled(cfg, progress: float):
    """Return a copy of ``cfg`` with all randomization scaled by ``progress``.

    ``progress`` is clamped to ``[0, 1]``. ``cfg`` is not mutated.
    """
    progress = float(min(1.0, max(0.0, progress)))
    if not dataclasses.is_dataclass(cfg):
        raise TypeError("scaled() expects a dataclass DR config")
    return _scale_dataclass(cfg, progress)


class AutoDR:
    """Online curriculum controller producing a scalar ``progress`` factor.

    Each :meth:`update` nudges ``progress`` up (toward 1, more randomization)
    when ``metric >= raise_threshold`` and down when ``metric <= lower_threshold``;
    otherwise it holds. Use :meth:`config` to get the scaled config for the
    current ``progress``.

    ``metric`` is whatever success signal you track (e.g. a success-rate EMA in
    ``[0, 1]``). Thresholds are in the same units.
    """

    def __init__(self, base_cfg, *, raise_threshold: float = 0.7,
                 lower_threshold: float = 0.4, step: float = 0.05,
                 init_progress: float = 0.0):
        self.base_cfg = base_cfg
        self.raise_threshold = float(raise_threshold)
        self.lower_threshold = float(lower_threshold)
        self.step = float(step)
        self.progress = float(min(1.0, max(0.0, init_progress)))

    def update(self, metric: float) -> float:
        """Advance the curriculum given the latest performance ``metric``.

        Returns the new ``progress``.
        """
        if metric >= self.raise_threshold:
            self.progress = min(1.0, self.progress + self.step)
        elif metric <= self.lower_threshold:
            self.progress = max(0.0, self.progress - self.step)
        return self.progress

    def config(self):
        """The base config scaled to the current ``progress``."""
        return scaled(self.base_cfg, self.progress)


__all__ = ["scaled", "AutoDR"]
