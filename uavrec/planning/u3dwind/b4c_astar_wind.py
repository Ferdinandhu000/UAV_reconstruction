"""Port of U3DWind B4c: Wind-energy-weighted A*."""
from __future__ import annotations

import numpy as np
from .b4b_astar import _astar_on_grid


def astar_wind_plan(case: dict, p_s: np.ndarray, p_e: np.ndarray) -> tuple[np.ndarray, dict]:
    return _astar_on_grid(case, p_s, p_e, wind_aware=True)
