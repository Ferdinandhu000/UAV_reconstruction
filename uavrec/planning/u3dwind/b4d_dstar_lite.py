"""Port of U3DWind B4d: D*-Lite periodic/progress-triggered replanning under refreshed wind."""
from __future__ import annotations

import numpy as np
from .b4b_astar import _astar_on_grid


def dstar_lite_replan_distance(waypoints_world: np.ndarray, replan_every: float = 0.20,
                               min_dist_m: float = 150.0, max_dist_m: float = 450.0) -> float:
    """Compute progress distance threshold matching U3DWind's ``replan_every`` fraction."""
    if waypoints_world is None or len(waypoints_world) < 2:
        return min_dist_m
    rem_len = float(np.linalg.norm(np.diff(waypoints_world, axis=0), axis=1).sum())
    return float(np.clip(replan_every * rem_len, min_dist_m, max_dist_m))


def dstar_lite_step_plan(case: dict, cur: np.ndarray, p_e: np.ndarray) -> tuple[np.ndarray, dict]:
    return _astar_on_grid(case, cur, p_e, wind_aware=True)
