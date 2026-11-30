"""Port of U3DWind B4u2: Risk-averse MPC under spatially correlated wind uncertainty (CVaR)."""
from __future__ import annotations

import time
import numpy as np

from ..energy import power
from ..grid import vec_world_to_local
from ._bridge import grid_shape, sample_wind
from .b4j_mpc import _build_candidate_directions


def _gp_perturbation(shape: tuple[int, ...], ell: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Spatially smoothed wind error along the rollout trajectory (exact U3DWind helper)."""
    n, d = shape
    raw = rng.normal(0.0, sigma, size=(n, d)).astype(np.float32)
    if n > 1 and ell > 1:
        k = max(int(round(ell)), 1)
        kernel = np.ones(k, dtype=np.float32) / k
        smoothed = np.stack([np.convolve(raw[:, i], kernel, mode="same") for i in range(d)], axis=-1)
        return smoothed.astype(np.float32)
    return raw


def _batch_segment_energy(
    rollarr: np.ndarray,
    winds_s: np.ndarray,
    v_ref: float,
    cfg: dict | None,
) -> np.ndarray:
    """Vectorized evaluation of all S scenario rollouts over H segments."""
    S, K, _ = winds_s.shape
    dr = np.diff(rollarr, axis=0)  # (K-1, 3)
    dists = np.linalg.norm(dr, axis=1)  # (K-1,)
    H = len(dists)
    valid_seg = dists > 1e-8
    dirs = np.zeros_like(dr, dtype=np.float64)
    dirs[valid_seg] = dr[valid_seg] / dists[valid_seg, None]
    vel = dirs * float(v_ref)  # (H, 3)
    dt = np.where(valid_seg, dists / max(float(v_ref), 1e-3), 0.0)  # (H,)

    w_mid = 0.5 * (winds_s[:, :-1, :] + winds_s[:, 1:, :]).astype(np.float64)  # (S, H, 3)
    vel_sh = np.broadcast_to(vel[None, :, :], (S, H, 3))
    vel_flat = vel_sh.reshape(-1, 3)
    w_flat = w_mid.reshape(-1, 3)

    watts, thrust = power(vec_world_to_local(vel_flat), np.zeros((S * H, 3)), vec_world_to_local(w_flat))
    watts = np.where(np.isfinite(watts) & (watts >= 0.0), watts, 5000.0).reshape(S, H)
    thrust = thrust.reshape(S, H)
    airspeed = np.linalg.norm(vel_sh - w_mid, axis=-1)  # (S, H)

    seg_e = watts * dt[None, :]
    if cfg is not None:
        max_air = float(cfg["uav"]["max_airspeed_m_s"])
        max_thrust = float(cfg["uav"]["max_thrust_N"])
        air_viol = np.maximum(0.0, airspeed - max_air * 0.88)
        thrust_viol = np.maximum(0.0, thrust - max_thrust * 0.90)
        seg_e = seg_e + 1500.0 * (air_viol ** 2) + 250.0 * (thrust_viol ** 2)
    return seg_e.sum(axis=1)


def _risk_mpc_step(
    case: dict,
    cur: np.ndarray,
    p_e: np.ndarray,
    horizon: int = 6,
    n_scenarios: int = 12,
    alpha: float = 0.9,
    sigma_w: float = 1.2,
    ell: float = 3.0,
    n_candidates: int = 24,
    step_size: float = 45.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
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
    best_cvar = float("inf")
    best_next = cur + goal_dir.astype(np.float32) * step_size

    for d0 in candidates:
        roll = [cur.copy()]
        x = cur.copy()
        ok = True
        for h in range(horizon):
            mix = 0.5 + 0.5 * (h / max(horizon - 1, 1))
            goal = (p_e - x) / max(float(np.linalg.norm(p_e - x)), 1e-6)
            d_eff = (1.0 - mix) * d0 + mix * goal
            d_eff /= max(float(np.linalg.norm(d_eff)), 1e-6)
            x = (x + d_eff * step_size).astype(np.float32)
            xi = int(np.clip(x[0] / case["dx"], 0, X - 1))
            yi = int(np.clip(x[1] / case["dx"], 0, Y - 1))
            zi = int(np.clip(x[2] / case["dz"], 0, Z - 1))
            if case["solid_mask"][zi, yi, xi]:
                ok = False
                break
            roll.append(x.copy())
        if not ok:
            continue

        rollarr = np.stack(roll, axis=0)
        base_wind = np.stack([sample_wind(case["field"], p, case["dx"], case["dz"]) for p in rollarr], axis=0)
        winds_s = np.stack([base_wind + _gp_perturbation(base_wind.shape, ell, sigma_w, rng) for _ in range(n_scenarios)], axis=0)
        term_pen = 55.0 * float(np.linalg.norm(rollarr[-1] - p_e))
        scenario_costs = _batch_segment_energy(rollarr, winds_s, v_ref=v_ref, cfg=cfg) + term_pen
        thr = float(np.quantile(scenario_costs, alpha))
        tail = scenario_costs[scenario_costs >= thr]
        cvar = float(tail.mean()) if len(tail) else float(scenario_costs.mean())
        if cvar < best_cvar:
            best_cvar = cvar
            best_next = rollarr[1]

    return best_next.astype(np.float32), time.perf_counter() - t0
