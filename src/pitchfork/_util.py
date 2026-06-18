"""Internal sampling helpers shared across DR domains."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def uniform(rng: np.random.Generator, rng_pair: Tuple[float, float],
            size) -> np.ndarray:
    """Draw float32 uniforms in ``[lo, hi]`` with the given shape."""
    lo, hi = rng_pair
    return rng.uniform(lo, hi, size=size).astype(np.float32)


__all__ = ["uniform"]
