"""Port of U3DWind B4u3: Worst-case robust planner under bounded wind perturbation."""
from __future__ import annotations

import heapq
import time
import numpy as np

from ._bridge import _OFFSETS_26, batch_grid_edge_energies, grid_shape, to_metric, to_voxel


def _worst_case_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray, rho: float = 1.5) -> tuple[np.ndarray, dict]:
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

    dist: dict = {src: 0.0}
    prev: dict = {src: None}
    pq = [(0.0, src)]
    closed: set = set()
    expanded = 0
    while pq:
        d, u = heapq.heappop(pq)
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

        pu = np.array([(ux + 0.5) * dx, (uy + 0.5) * dx, (uz + 0.5) * dz], dtype=np.float64)
        p_vs = np.column_stack([(nx + 0.5) * dx, (ny + 0.5) * dx, (nz + 0.5) * dz])
        w_u = field[:3, uz, uy, ux]
        w_vs = field[:3, nz, ny, nx].T
        edges = batch_grid_edge_energies(pu, p_vs, w_u, w_vs, v_ref=v_ref, cfg=cfg, rho=rho)

        for k in range(len(nz)):
            e = float(edges[k])
            if not np.isfinite(e):
                continue
            v = (int(nz[k]), int(ny[k]), int(nx[k]))
            nd = d + e
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if tgt not in dist:
        return np.stack([p_s, p_e], axis=0).astype(np.float32), dict(
            success=False, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=2
        )

    path = [tgt]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    path.reverse()
    pts = [p_s] + [to_metric(v, case) for v in path[1:-1]] + [p_e]
    arr = np.stack(pts, axis=0).astype(np.float32)
    return arr, dict(success=True, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=len(arr))
