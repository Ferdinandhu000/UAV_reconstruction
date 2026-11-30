"""Port of U3DWind B4j: Model Predictive Control with receding horizon."""
from __future__ import annotations

import time
import numpy as np

from ..energy import power
from ..grid import vec_world_to_local
from ._bridge import grid_shape, sample_wind


def _build_candidate_directions(goal_dir: np.ndarray, n_candidates: int, rng: np.random.Generator) -> list[np.ndarray]:
    # Deterministic climb/lateral basis around goal_dir + U3DWind stochastic perturbations
    # so steep mountain ridges always yield collision-free rollouts.
    horiz = np.array([goal_dir[0], goal_dir[1], 0.0], dtype=np.float64)
    hn = float(np.linalg.norm(horiz))
    if hn > 1e-6:
        right = np.array([-horiz[1] / hn, horiz[0] / hn, 0.0], dtype=np.float64)
    else:
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    candidates = []
    for lat in (-0.45, 0.0, 0.45):
        for vert in (-0.30, 0.0, 0.35, 0.70):
            d = goal_dir + lat * right + vert * up
            d /= max(float(np.linalg.norm(d)), 1e-6)
            candidates.append(d)
    while len(candidates) < n_candidates:
        jitter = rng.normal(0.0, 0.4, size=3)
        jitter /= max(float(np.linalg.norm(jitter)), 1e-6)
        d = goal_dir * 0.7 + jitter * 0.3
        d /= max(float(np.linalg.norm(d)), 1e-6)
        candidates.append(d)
    return candidates[:n_candidates]


def _mpc_step(
    case: dict,
    cur: np.ndarray,
    p_e: np.ndarray,
    horizon: int = 6,
    n_candidates: int = 24,
    step_size: float = 50.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Select the next local target position using vectorized U3DWind shooting MPC."""
    t0 = time.perf_counter()
    if rng is None:
        rng = np.random.default_rng(0)
    Z, Y, X = grid_shape(case)
    cur = np.asarray(cur, dtype=np.float32)
    p_e = np.asarray(p_e, dtype=np.float32)
    cfg = case.get("cfg")
    v_ref = float(case.get("v_ref") or 10.0)

    goal_dir = p_e - cur
    goal_dist = float(np.linalg.norm(goal_dir))
    if goal_dist <= step_size:
        return p_e.copy(), time.perf_counter() - t0
    goal_dir = goal_dir / max(goal_dist, 1e-6)

    candidates = _build_candidate_directions(goal_dir, n_candidates, rng)
    valid_rolls = []
    for d in candidates:
        roll = [cur.copy()]
        x = cur.copy()
        for h in range(horizon):
            mix = 0.5 + 0.5 * (h / max(horizon - 1, 1))
            gd = p_e - x
            gd = gd / max(float(np.linalg.norm(gd)), 1e-6)
            d_eff = (1.0 - mix) * d + mix * gd
            d_eff = d_eff / max(float(np.linalg.norm(d_eff)), 1e-6)
            x = (x + d_eff * step_size).astype(np.float32)
            xi = int(np.clip(x[0] / case["dx"], 0, X - 1))
            yi = int(np.clip(x[1] / case["dx"], 0, Y - 1))
            zi = int(np.clip(x[2] / case["dz"], 0, Z - 1))
            if case["solid_mask"][zi, yi, xi]:
                roll = None
                break
            roll.append(x.copy())
        if roll is not None:
            valid_rolls.append(np.stack(roll, axis=0))

    if not valid_rolls:
        return (cur + goal_dir.astype(np.float32) * step_size), time.perf_counter() - t0

    R = np.stack(valid_rolls, axis=0)  # (M, H+1, 3)
    M, Kp1, _ = R.shape
    H = Kp1 - 1
    winds = np.stack([[sample_wind(case["field"], R[m, k], case["dx"], case["dz"]) for k in range(Kp1)] for m in range(M)], axis=0)
    dr = np.diff(R, axis=1).astype(np.float64)  # (M, H, 3)
    dists = np.linalg.norm(dr, axis=-1)
    nz = dists > 1e-8
    dirs = np.zeros_like(dr)
    dirs[nz] = dr[nz] / dists[nz, None]
    vel = dirs * v_ref
    dt = np.where(nz, dists / max(v_ref, 1e-3), 0.0)
    w_mid = 0.5 * (winds[:, :-1, :] + winds[:, 1:, :]).astype(np.float64)

    watts, thrust = power(vec_world_to_local(vel.reshape(-1, 3)), np.zeros((M * H, 3)), vec_world_to_local(w_mid.reshape(-1, 3)))
    watts = np.where(np.isfinite(watts) & (watts >= 0.0), watts, 5000.0).reshape(M, H)
    thrust = thrust.reshape(M, H)
    airspeed = np.linalg.norm(vel - w_mid, axis=-1)
    seg_e = watts * dt
    if cfg is not None:
        max_air = float(cfg["uav"]["max_airspeed_m_s"])
        max_thrust = float(cfg["uav"]["max_thrust_N"])
        seg_e = seg_e + 1500.0 * (np.maximum(0.0, airspeed - max_air * 0.88) ** 2) + 250.0 * (np.maximum(0.0, thrust - max_thrust * 0.90) ** 2)
    total_cost = seg_e.sum(axis=1) + 55.0 * np.linalg.norm(R[:, -1, :] - p_e[None, :], axis=1)
    best_m = int(np.argmin(total_cost))
    return R[best_m, 1].astype(np.float32), time.perf_counter() - t0
