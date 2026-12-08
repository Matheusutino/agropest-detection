"""Derived metrics (inputs in [0, 1]; outputs in percent / percentage points)."""
from __future__ import annotations

import math


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def recovered(map_fraction: float, map_full: float) -> float:
    """100 * map_fraction / map_full; NaN when the reference is 0 or missing."""
    if _bad(map_fraction) or _bad(map_full) or map_full == 0:
        return float("nan")
    return 100.0 * map_fraction / map_full


def absolute_drop(map_clean: float, map_degraded: float) -> float:
    """Percentage points; positive = degradation lowered mAP; negative values (improvements) are kept."""
    if _bad(map_clean) or _bad(map_degraded):
        return float("nan")
    return 100.0 * (map_clean - map_degraded)


def relative_drop(map_clean: float, map_degraded: float) -> float:
    """100 * (1 - degraded/clean); NaN when clean mAP is 0. Not clipped."""
    if _bad(map_clean) or _bad(map_degraded) or map_clean == 0:
        return float("nan")
    return 100.0 * (1.0 - map_degraded / map_clean)
