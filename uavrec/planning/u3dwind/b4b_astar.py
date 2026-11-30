"""Port of U3DWind B4b: A* with Euclidean heuristic (geometric or wind-energy)."""
from __future__ import annotations

import heapq
import time
import numpy as np

from ._bridge import _OFFSETS_26, batch_grid_edge_energies, grid_shape, to_metric, to_voxel


def _astar_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                   wind_aware: bool = False) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]
    field = case["field"]
    dx, dz = float(case["dx"]), float(case["dz"])
    cfg = case.get("cfg")
    v_ref = float(case.get("v_ref") or 10.0)
    src = to_voxel(p_s, case)
    tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0).astype(np.float32), dict(
            success=False, expanded_nodes=0, plan_seconds=time.perf_counter() - t0, waypoints=2
        )

    p_tgt_metric = to_metric(tgt, case).astype(np.float64)
    # Precompute voxel centers & euclidean step lengths for exact vectorization.
    geom_steps = np.sqrt(
        (_OFFSETS_26[:, 0] * dz) ** 2 + (_OFFSETS_26[:, 1] * dx) ** 2 + (_OFFSETS_26[:, 2] * dx) ** 2
    )

    g = {src: 0.0}
    prev: dict[tuple[int, int, int], tuple[int, int, int] | None] = {src: None}
    h0 = 0.0 if wind_aware else float(np.linalg.norm(to_metric(src, case) - p_tgt_metric))
    pq: list[tuple[float, tuple[int, int, int]]] = [(h0, src)]
    closed: set = set()
    expanded = 0

    while pq:
        _, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        expanded += 1
        if u == tgt:
            break

        uz, uy, ux = u
        nz = uz + _OFFSETS_26[:, 0]
        ny = uy + _OFFSETS_26[:, 1]
        nx = ux + _OFFSETS_26[:, 2]
        inb = (nz >= 0) & (nz < Z) & (ny >= 0) & (ny < Y) & (nx >= 0) & (nx < X)
        if not inb.any():
            continue
        nz, ny, nx = nz[inb], ny[inb], nx[inb]
        free = ~solid[nz, ny, nx]
        if not free.any():
            continue
        nz, ny, nx = nz[free], ny[free], nx[free]

        if wind_aware:
            pu = np.array([(ux + 0.5) * dx, (uy + 0.5) * dx, (uz + 0.5) * dz], dtype=np.float64)
            p_vs = np.column_stack([(nx + 0.5) * dx, (ny + 0.5) * dx, (nz + 0.5) * dz])
            w_u = field[:3, uz, uy, ux]
            w_vs = field[:3, nz, ny, nx].T
            steps = batch_grid_edge_energies(pu, p_vs, w_u, w_vs, v_ref=v_ref, cfg=cfg, rho=0.0)
        else:
            steps = geom_steps[inb][free]

        gu = g[u]
        for k in range(len(nz)):
            step = float(steps[k])
            if not np.isfinite(step):
                continue
            v = (int(nz[k]), int(ny[k]), int(nx[k]))
            nd = gu + step
            if nd < g.get(v, np.inf):
                g[v] = nd
                prev[v] = u
                if wind_aware:
                    heapq.heappush(pq, (nd, v))
                else:
                    pv = np.array([(nx[k] + 0.5) * dx, (ny[k] + 0.5) * dx, (nz[k] + 0.5) * dz], dtype=np.float64)
                    hv = float(np.linalg.norm(pv - p_tgt_metric))
                    heapq.heappush(pq, (nd + hv, v))

    if tgt not in g:
        return np.stack([p_s, p_e], axis=0).astype(np.float32), dict(
            success=False, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=2
        )

    path = [tgt]
    while path[-1] != src:
        nxt = prev[path[-1]]
        if nxt is None:
            break
        path.append(nxt)
    path.reverse()
    pts = [p_s] + [to_metric(v, case) for v in path[1:-1]] + [p_e]
    arr = np.stack(pts, axis=0).astype(np.float32)
    return arr, dict(success=True, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=len(arr))
