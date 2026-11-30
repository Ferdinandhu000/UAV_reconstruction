"""Port of U3DWind B4a: Dijkstra over a uniform-cost 3D grid ignoring wind."""
from __future__ import annotations

import heapq
import time
import numpy as np

from ._bridge import grid_shape, to_metric, to_voxel


def _dijkstra_on_grid(case: dict, p_s: np.ndarray, p_e: np.ndarray,
                      bbox_pad_m: float = 2_000.0) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    Z, Y, X = grid_shape(case)
    solid = case["solid_mask"]
    dx, dz = float(case["dx"]), float(case["dz"])
    src = to_voxel(p_s, case)
    tgt = to_voxel(p_e, case)
    if solid[src] or solid[tgt]:
        return np.stack([p_s, p_e], axis=0).astype(np.float32), dict(
            success=False, expanded_nodes=0, plan_seconds=time.perf_counter() - t0, waypoints=2
        )

    pad_xy = max(1, int(np.ceil(bbox_pad_m / dx)))
    zlo, zhi = 0, Z
    ylo = max(0, min(src[1], tgt[1]) - pad_xy)
    yhi = min(Y, max(src[1], tgt[1]) + pad_xy + 1)
    xlo = max(0, min(src[2], tgt[2]) - pad_xy)
    xhi = min(X, max(src[2], tgt[2]) + pad_xy + 1)

    offsets = [
        (dz_, dy_, dx_)
        for dz_ in (-1, 0, 1)
        for dy_ in (-1, 0, 1)
        for dx_ in (-1, 0, 1)
        if not (dz_ == 0 and dy_ == 0 and dx_ == 0)
    ]
    weights = np.array(
        [np.sqrt((dz_ * dz) ** 2 + (dy_ * dx) ** 2 + (dx__ * dx) ** 2) for dz_, dy_, dx__ in offsets],
        dtype=np.float32,
    )

    def enc(z: int, y: int, x: int) -> int:
        return (z * Y + y) * X + x

    dist_arr = np.full(Z * Y * X, np.inf, dtype=np.float32)
    prev_arr = np.full(Z * Y * X, -1, dtype=np.int64)
    src_i = enc(*src)
    tgt_i = enc(*tgt)
    dist_arr[src_i] = 0.0
    solid_flat = solid.ravel()
    pq: list[tuple[float, int]] = [(0.0, src_i)]
    hpop = heapq.heappop
    hpush = heapq.heappush
    expanded = 0

    while pq:
        d, ui = hpop(pq)
        if d > dist_arr[ui]:
            continue
        expanded += 1
        if ui == tgt_i:
            break
        yx = ui // X
        x = ui - yx * X
        z = yx // Y
        y = yx - z * Y
        for k, (dz_, dy_, dx_) in enumerate(offsets):
            nz = z + dz_
            if nz < zlo or nz >= zhi:
                continue
            ny = y + dy_
            if ny < ylo or ny >= yhi:
                continue
            nx = x + dx_
            if nx < xlo or nx >= xhi:
                continue
            vi = (nz * Y + ny) * X + nx
            if solid_flat[vi]:
                continue
            nd = d + weights[k]
            if nd < dist_arr[vi]:
                dist_arr[vi] = nd
                prev_arr[vi] = ui
                hpush(pq, (float(nd), vi))

    if not np.isfinite(dist_arr[tgt_i]):
        return np.stack([p_s, p_e], axis=0).astype(np.float32), dict(
            success=False, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=2
        )

    path_idx = [tgt_i]
    while path_idx[-1] != src_i:
        nxt = int(prev_arr[path_idx[-1]])
        if nxt < 0:
            break
        path_idx.append(nxt)
    path_idx.reverse()

    def _dec(idx: int) -> tuple[int, int, int]:
        yx = idx // X
        xi = idx - yx * X
        zi = yx // Y
        yi = yx - zi * Y
        return zi, yi, xi

    pts = [p_s] + [to_metric(_dec(i), case) for i in path_idx[1:-1]] + [p_e]
    arr = np.stack(pts, axis=0).astype(np.float32)
    return arr, dict(success=True, expanded_nodes=expanded, plan_seconds=time.perf_counter() - t0, waypoints=len(arr))
