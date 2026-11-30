"""Port of U3DWind B4e & B4f: RRT* and Informed RRT* with wind-energy edge costs."""
from __future__ import annotations

import time
import numpy as np

from ..energy import power
from ..grid import vec_world_to_local
from ._bridge import grid_shape, sample_wind


def _valid_point(case: dict, p: np.ndarray) -> bool:
    Z, Y, X = grid_shape(case)
    xi = int(p[0] / case["dx"])
    yi = int(p[1] / case["dx"])
    zi = int(p[2] / case["dz"])
    if not (0 <= xi < X and 0 <= yi < Y and 0 <= zi < Z):
        return False
    return not bool(case["solid_mask"][zi, yi, xi])


def _collision_free(case: dict, a: np.ndarray, b: np.ndarray, n: int = 5) -> bool:
    Z, Y, X = grid_shape(case)
    dx, dz = float(case["dx"]), float(case["dz"])
    solid = case["solid_mask"]
    ts = np.linspace(0.0, 1.0, n)[:, None]
    pts = a[None, :] * (1.0 - ts) + b[None, :] * ts
    xi = (pts[:, 0] / dx).astype(np.intp)
    yi = (pts[:, 1] / dx).astype(np.intp)
    zi = (pts[:, 2] / dz).astype(np.intp)
    if (xi < 0).any() or (xi >= X).any() or (yi < 0).any() or (yi >= Y).any() or (zi < 0).any() or (zi >= Z).any():
        return False
    return not bool(solid[zi, yi, xi].any())


def _batch_edge_costs(
    p0s: np.ndarray,
    p1s: np.ndarray,
    w0s: np.ndarray,
    w1s: np.ndarray,
    v_ref: float,
    cfg: dict | None,
) -> np.ndarray:
    """Vectorized physical edge energy + hard constraint check matching segment_energy()."""
    dr = p1s.astype(np.float64) - p0s.astype(np.float64)
    dists = np.linalg.norm(dr, axis=1)
    costs = np.full(len(dists), np.inf, dtype=np.float64)
    nz = dists > 1e-8
    costs[~nz] = 0.0
    if not nz.any():
        return costs

    vel = np.zeros_like(dr, dtype=np.float64)
    vel[nz] = (dr[nz] / dists[nz, None]) * float(v_ref)
    w_mid = 0.5 * (w0s[nz].astype(np.float64) + w1s[nz].astype(np.float64))
    airspeed = np.linalg.norm(vel[nz] - w_mid, axis=1)
    watts, thrust = power(vec_world_to_local(vel[nz]), np.zeros((int(nz.sum()), 3)), vec_world_to_local(w_mid))

    ok = np.isfinite(watts) & (watts >= 0.0)
    if cfg is not None:
        max_air = float(cfg["uav"]["max_airspeed_m_s"]) * 0.95
        max_thrust = float(cfg["uav"]["max_thrust_N"]) * 0.95
        ok &= (airspeed <= max_air) & (thrust <= max_thrust)
    e = np.where(ok, watts * (dists[nz] / max(float(v_ref), 1e-3)), np.inf)
    costs[nz] = e
    return costs


def _rrt_star(
    case: dict,
    p_s: np.ndarray,
    p_e: np.ndarray,
    n_samples: int = 1200,
    step: float = 120.0,
    goal_bias: float = 0.15,
    informed: bool = True,
    seed: int = 0,
    max_neighbors: int = 12,
) -> tuple[np.ndarray | None, dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    _, _, Lz = case["domain_m"]
    dx, dz = float(case["dx"]), float(case["dz"])
    cfg = case.get("cfg")
    v_ref = float(case.get("v_ref") or 10.0)
    fluid_zyx = np.argwhere(~case["solid_mask"])
    if not len(fluid_zyx):
        return None, dict(success=False, expanded_nodes=0, plan_seconds=time.perf_counter() - t0, waypoints=0)

    nodes = np.empty((n_samples + 2, 3), dtype=np.float32)
    node_winds = np.empty((n_samples + 2, 3), dtype=np.float32)
    nodes[0] = p_s.astype(np.float32)
    node_winds[0] = sample_wind(case["field"], nodes[0], dx, dz)
    w_goal = sample_wind(case["field"], p_e, dx, dz)
    n_nodes = 1
    parent = [-1]
    cost = [0.0]
    best_goal_idx = -1
    best_goal_cost = np.inf
    expanded = 0

    def sample_free() -> np.ndarray:
        if rng.random() < goal_bias:
            return p_e.astype(np.float32)
        if informed and best_goal_idx >= 0:
            centre = 0.5 * (p_s + p_e)
            radius_ell = max(0.55 * float(np.linalg.norm(p_e - p_s)), 150.0)
            for _ in range(15):
                off = rng.normal(0.0, 1.0, size=3)
                off = off / max(float(np.linalg.norm(off)), 1e-6) * radius_ell * rng.random()
                cand = (centre + off).astype(np.float32)
                cand[2] = np.clip(cand[2], 0.0, Lz - 1e-3)
                if _valid_point(case, cand):
                    return cand
        pick = fluid_zyx[int(rng.integers(len(fluid_zyx)))]
        return np.array([
            (pick[2] + rng.uniform(0.05, 0.95)) * dx,
            (pick[1] + rng.uniform(0.05, 0.95)) * dx,
            (pick[0] + rng.uniform(0.05, 0.95)) * dz,
        ], dtype=np.float32)

    radius = max(step * 1.6, 120.0)
    for _ in range(n_samples):
        x_rand = sample_free()
        arr = nodes[:n_nodes]
        dists_all = np.linalg.norm(arr - x_rand, axis=1)
        idx = int(np.argmin(dists_all))
        x_near = arr[idx]
        direction = x_rand - x_near
        dd = float(np.linalg.norm(direction))
        if dd < 1e-3:
            continue
        x_new = x_near + direction * (min(step, dd) / dd)
        if not _valid_point(case, x_new) or not _collision_free(case, x_near, x_new):
            continue

        w_new = sample_wind(case["field"], x_new, dx, dz)
        dists = np.linalg.norm(arr - x_new, axis=1)
        cand_ids = np.flatnonzero(dists < radius)
        if len(cand_ids) > max_neighbors:
            cand_ids = cand_ids[np.argpartition(dists[cand_ids], max_neighbors - 1)[:max_neighbors]]
        if idx not in cand_ids:
            cand_ids = np.append(cand_ids, idx)

        cf_ids = [int(ni) for ni in cand_ids if ni == idx or _collision_free(case, arr[ni], x_new)]
        p_new_tile = np.broadcast_to(x_new[None, :], (len(cf_ids), 3))
        w_new_tile = np.broadcast_to(w_new[None, :], (len(cf_ids), 3))
        in_edges = _batch_edge_costs(arr[cf_ids], p_new_tile, node_winds[cf_ids], w_new_tile, v_ref, cfg)

        best_parent = -1
        best_cost = np.inf
        for pos_k, ni in enumerate(cf_ids):
            ec = float(in_edges[pos_k])
            if np.isfinite(ec) and cost[ni] + ec < best_cost:
                best_cost = cost[ni] + ec
                best_parent = ni
        if best_parent < 0 or not np.isfinite(best_cost):
            continue

        new_idx = n_nodes
        nodes[new_idx] = x_new
        node_winds[new_idx] = w_new
        n_nodes += 1
        parent.append(best_parent)
        cost.append(best_cost)
        expanded += 1

        # Rewire nearby nodes in one batched energy call
        rw_ids = [ni for ni in cf_ids if ni != best_parent]
        if rw_ids:
            p_rw_tile = np.broadcast_to(x_new[None, :], (len(rw_ids), 3))
            w_rw_tile = np.broadcast_to(w_new[None, :], (len(rw_ids), 3))
            out_edges = _batch_edge_costs(p_rw_tile, arr[rw_ids], w_rw_tile, node_winds[rw_ids], v_ref, cfg)
            for pos_k, ni in enumerate(rw_ids):
                ec = float(out_edges[pos_k])
                if np.isfinite(ec) and best_cost + ec < cost[ni]:
                    cost[ni] = best_cost + ec
                    parent[ni] = new_idx

        # Try direct connection to goal
        if float(np.linalg.norm(x_new - p_e)) < step * 1.5 and _collision_free(case, x_new, p_e):
            ec_g = float(_batch_edge_costs(x_new[None, :], p_e[None, :], w_new[None, :], w_goal[None, :], v_ref, cfg)[0])
            if np.isfinite(ec_g) and best_cost + ec_g < best_goal_cost:
                best_goal_cost = best_cost + ec_g
                best_goal_idx = new_idx

    if best_goal_idx < 0:
        return None, dict(success=False, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=0)

    path_idx = [best_goal_idx]
    while parent[path_idx[-1]] != -1:
        path_idx.append(parent[path_idx[-1]])
    path_idx.reverse()
    pts = [nodes[i] for i in path_idx] + [p_e.astype(np.float32)]
    out = np.stack(pts, axis=0).astype(np.float32)
    return out, dict(success=True, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=len(out))


def informed_rrtstar_plan(
    case: dict,
    p_s: np.ndarray,
    p_e: np.ndarray,
    n_samples: int = 1200,
    step: float = 120.0,
    goal_bias: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray | None, dict]:
    return _rrt_star(case, p_s, p_e, n_samples=n_samples, step=step, goal_bias=goal_bias, informed=True, seed=seed)
