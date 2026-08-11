"""Small, explicit score calibration helpers used by the first hybrid baseline."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def minmax(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return values
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.ones_like(values) if hi > 0 else np.zeros_like(values)
    return (values - lo) / (hi - lo)


def normalize_many(score_vectors: Iterable[Sequence[float]]) -> list[np.ndarray]:
    return [minmax(scores) for scores in score_vectors]
