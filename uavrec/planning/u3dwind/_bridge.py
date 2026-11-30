"""Bridge between NavigationEnv mountain terrain/aerodynamics and U3DWind Task-2 planners."""
from __future__ import annotations

import time
from typing import Iterable

import numpy as np

from ..energy import power
from ..grid import vec_world_to_local


def grid_shape(case: dict) -> tuple[int, int, int]:
    return case["solid_mask"].shape  # (Z, Y, X)


def to_voxel(pos: np.ndarray, case: dict) -> tuple[int, int, int]:
    Z, Y, X = grid_shape(case)
    xi = int(np.clip(pos[0] / case["dx"], 0, X - 1))
    yi = int(np.clip(pos[1] / case["dx"], 0, Y - 1))
    zi = int(np.clip(pos[2] / case["dz"], 0, Z - 1))
    return zi, yi, xi


def to_metric(vox: tuple[int, int, int], case: dict) -> np.ndarray:
    zi, yi, xi = vox
    return np.array(
        [(xi + 0.5) * case["dx"], (yi + 0.5) * case["dx"], (zi + 0.5) * case["dz"]],
        dtype=np.float32,
    )


def neighbours_26(z: int, y: int, x: int, Z: int, Y: int, X: int) -> Iterable[tuple[int, int, int]]:
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx_ in (-1, 0, 1):
                if dz == 0 and dy == 0 and dx_ == 0:
                    continue
                nz, ny, nx = z + dz, y + dy, x + dx_
                if 0 <= nz < Z and 0 <= ny < Y and 0 <= nx < X:
                    yield nz, ny, nx


def _trilinear(field: np.ndarray, zg: float, yg: float, xg: float) -> np.ndarray:
    _, Z, Y, X = field.shape
    zg = float(np.clip(zg, 0.0, Z - 1 - 1e-6))
    yg = float(np.clip(yg, 0.0, Y - 1 - 1e-6))
    xg = float(np.clip(xg, 0.0, X - 1 - 1e-6))
    z0, y0, x0 = int(zg), int(yg), int(xg)
    dz, dy, dx = zg - z0, yg - y0, xg - x0
    c00 = field[:, z0, y0, x0] * (1.0 - dx) + field[:, z0, y0, x0 + 1] * dx
    c01 = field[:, z0, y0 + 1, x0] * (1.0 - dx) + field[:, z0, y0 + 1, x0 + 1] * dx
    c10 = field[:, z0 + 1, y0, x0] * (1.0 - dx) + field[:, z0 + 1, y0, x0 + 1] * dx
    c11 = field[:, z0 + 1, y0 + 1, x0] * (1.0 - dx) + field[:, z0 + 1, y0 + 1, x0 + 1] * dx
    c0 = c00 * (1.0 - dy) + c01 * dy
    c1 = c10 * (1.0 - dy) + c11 * dy
    return c0 * (1.0 - dz) + c1 * dz


def sample_wind(field: np.ndarray, pos_m: np.ndarray, dx: float, dz: float) -> np.ndarray:
    """Interpolate wind (u, v, w) at a local metric position inside the U3DWind voxel grid."""
    xg = (float(pos_m[0]) / dx) - 0.5
    yg = (float(pos_m[1]) / dx) - 0.5
    zg = (float(pos_m[2]) / dz) - 0.5
    return _trilinear(field[:3], zg, yg, xg).astype(np.float32)


def segment_energy(
    p0: np.ndarray,
    p1: np.ndarray,
    wind0: np.ndarray,
    wind1: np.ndarray,
    v_ref: float | None = None,
    cfg: dict | None = None,
    hard_constraints: bool = True,
) -> float:
    """Physical multirotor electrical energy [J] for (p0 -> p1) matching NavigationEnv."""
    dr = np.asarray(p1, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    dist = float(np.linalg.norm(dr))
    if dist <= 1e-8:
        return 0.0
    cruise = float(v_ref if v_ref is not None else (cfg["planner"].get("cruise_speed_m_s", 10.0) if cfg else 10.0))
    vel = (dr / dist) * cruise
    w_mid = 0.5 * (np.asarray(wind0, dtype=np.float64) + np.asarray(wind1, dtype=np.float64))
    airspeed = float(np.linalg.norm(vel - w_mid))
    watts, thrust = power(vec_world_to_local(vel), np.zeros(3), vec_world_to_local(w_mid))
    watts_f, thrust_f = float(watts), float(thrust)

    if cfg is not None:
        limits = cfg["uav"]
        max_air = float(limits["max_airspeed_m_s"])
        max_thrust = float(limits["max_thrust_N"])
        if hard_constraints:
            if airspeed > max_air * 0.95 or not np.isfinite(watts_f) or watts_f < 0.0 or thrust_f > max_thrust * 0.95:
                return float("inf")
        else:
            if not np.isfinite(watts_f) or watts_f < 0.0:
                watts_f = 5000.0
            dt = dist / max(cruise, 1e-3)
            e = watts_f * dt
            air_viol = max(0.0, airspeed - max_air * 0.88)
            thrust_viol = max(0.0, thrust_f - max_thrust * 0.90)
            return float(e + 1500.0 * (air_viol ** 2) + 250.0 * (thrust_viol ** 2))

    if not np.isfinite(watts_f) or watts_f < 0.0:
        return float("inf") if hard_constraints else 1e6
    return float(watts_f * (dist / max(cruise, 1e-3)))


_OFFSETS_26 = np.array(
    [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if not (dz == 0 and dy == 0 and dx == 0)],
    dtype=np.intp,
)


def batch_grid_edge_energies(
    p_u: np.ndarray,
    p_vs: np.ndarray,
    w_u: np.ndarray,
    w_vs: np.ndarray,
    v_ref: float,
    cfg: dict | None = None,
    rho: float = 0.0,
) -> np.ndarray:
    """Exact vectorized edge energy + hard constraint check for 26-neighbor grid transitions."""
    dr = p_vs.astype(np.float64) - p_u[None, :].astype(np.float64)
    dists = np.linalg.norm(dr, axis=1)
    K = len(dists)
    costs = np.full(K, np.inf, dtype=np.float64)
    nz = dists > 1e-8
    costs[~nz] = 0.0
    if not nz.any():
        return costs

    vel = np.zeros((K, 3), dtype=np.float64)
    vel[nz] = (dr[nz] / dists[nz, None]) * float(v_ref)
    w0 = np.broadcast_to(w_u[None, :].astype(np.float64), (K, 3))
    w1 = w_vs.astype(np.float64)
    if rho > 0.0:
        u_rel0 = w0 - vel
        u_rel1 = w1 - vel
        w0 = w0 + float(rho) * np.sign(u_rel0)
        w1 = w1 + float(rho) * np.sign(u_rel1)
    w_mid = 0.5 * (w0 + w1)

    airspeed = np.linalg.norm(vel[nz] - w_mid[nz], axis=1)
    watts, thrust = power(
        vec_world_to_local(vel[nz]),
        np.zeros((int(nz.sum()), 3)),
        vec_world_to_local(w_mid[nz]),
    )
    ok = np.isfinite(watts) & (watts >= 0.0)
    if cfg is not None:
        max_air = float(cfg["uav"]["max_airspeed_m_s"]) * 0.95
        max_thrust = float(cfg["uav"]["max_thrust_N"]) * 0.95
        ok &= (airspeed <= max_air) & (thrust <= max_thrust)
    costs[nz] = np.where(ok, watts * (dists[nz] / max(float(v_ref), 1e-3)), np.inf)
    return costs


def trajectory_energy(
    traj: np.ndarray,
    winds: np.ndarray,
    v_ref: float | None = None,
    cfg: dict | None = None,
    hard_constraints: bool = False,
) -> float:
    if traj.shape[0] < 2:
        return 0.0
    total = 0.0
    for k in range(traj.shape[0] - 1):
        total += segment_energy(
            traj[k], traj[k + 1], winds[k], winds[k + 1],
            v_ref=v_ref, cfg=cfg, hard_constraints=hard_constraints,
        )
    return float(total)


class MountainVoxelAdapter:
    """Converts terrain + wind provider around a mission corridor into a U3DWind case dict."""

    def __init__(
        self,
        ground,
        top_z: float,
        start_world: np.ndarray,
        goal_world: np.ndarray,
        cfg: dict,
        dx_m: float = 100.0,
        dz_m: float = 30.0,
        margin_m: float = 450.0,
    ):
        self.ground = ground
        self.top_z = float(top_z)
        self.cfg = cfg
        self.dx = float(dx_m)
        self.dz = float(dz_m)
        self.start_world = np.asarray(start_world, dtype=np.float64)
        self.goal_world = np.asarray(goal_world, dtype=np.float64)

        c = cfg["constraints"]
        min_agl = max(c["clearance_m"] or 0.0, c["agl_min_m"] or 0.0) + 4.0
        max_agl = (c["agl_max_m"] - 4.0) if c["agl_max_m"] is not None else 250.0

        pts = np.vstack([self.start_world, self.goal_world])
        lo_xy = np.maximum(pts[:, :2].min(axis=0) - margin_m, ground.xy_min + 20.0)
        hi_xy = np.minimum(pts[:, :2].max(axis=0) + margin_m, ground.xy_max - 20.0)
        nx = max(2, int(np.ceil((hi_xy[0] - lo_xy[0]) / self.dx)))
        ny = max(2, int(np.ceil((hi_xy[1] - lo_xy[1]) / self.dx)))

        xs_c = lo_xy[0] + (np.arange(nx) + 0.5) * self.dx
        ys_c = lo_xy[1] + (np.arange(ny) + 0.5) * self.dx
        GX, GY = np.meshgrid(xs_c, ys_c, indexing="xy")  # (Y, X)
        gz_2d = ground(GX, GY)
        finite_g = gz_2d[np.isfinite(gz_2d)]
        if not len(finite_g):
            raise ValueError("MountainVoxelAdapter corridor has no finite terrain support")

        z_lo = float(min(finite_g.min() + min_agl - 0.5 * self.dz, self.start_world[2] - 0.5 * self.dz, self.goal_world[2] - 0.5 * self.dz))
        z_hi = float(min(self.top_z - 2.0, max(finite_g.max() + max_agl + 0.5 * self.dz, self.start_world[2] + 0.5 * self.dz, self.goal_world[2] + 0.5 * self.dz)))
        nz = max(3, int(np.ceil((z_hi - z_lo) / self.dz)))
        zs_c = z_lo + (np.arange(nz) + 0.5) * self.dz

        self.origin = np.array([lo_xy[0], lo_xy[1], z_lo], dtype=np.float64)
        agl_3d = zs_c[:, None, None] - gz_2d[None, :, :]  # (Z, Y, X)
        fluid = np.isfinite(agl_3d) & (agl_3d >= min_agl) & (agl_3d <= max_agl) & (zs_c[:, None, None] <= self.top_z - 2.0)
        if c.get("asl_min_m") is not None:
            fluid &= zs_c[:, None, None] >= float(c["asl_min_m"]) + 2.0

        solid_mask = ~fluid
        domain_m = (nx * self.dx, ny * self.dx, nz * self.dz)
        self.case = {
            "solid_mask": solid_mask,
            "field": np.zeros((3, nz, ny, nx), dtype=np.float32),
            "dx": self.dx,
            "dz": self.dz,
            "domain_m": domain_m,
            "cfg": self.cfg,
            "v_ref": float(cfg["planner"].get("cruise_speed_m_s", 10.0)),
        }

        # Guarantee start and goal voxels are fluid.
        s_vox = to_voxel(self.to_local(self.start_world), self.case)
        e_vox = to_voxel(self.to_local(self.goal_world), self.case)
        solid_mask[s_vox] = False
        solid_mask[e_vox] = False

        self.fluid_zyx = np.argwhere(~solid_mask)
        fz, fy, fx = self.fluid_zyx[:, 0], self.fluid_zyx[:, 1], self.fluid_zyx[:, 2]
        self.fluid_world = np.column_stack([
            self.origin[0] + (fx + 0.5) * self.dx,
            self.origin[1] + (fy + 0.5) * self.dx,
            self.origin[2] + (fz + 0.5) * self.dz,
        ])
        # Precompute vertical column fluid-fill lookup so trilinear wind near solid walls never sees zeros.
        self._col_fill_map = []
        for yi in range(ny):
            for xi in range(nx):
                f_rows = np.flatnonzero(~solid_mask[:, yi, xi])
                if len(f_rows):
                    s_rows = np.flatnonzero(solid_mask[:, yi, xi])
                    if len(s_rows):
                        nearest_f = f_rows[np.argmin(np.abs(s_rows[:, None] - f_rows[None, :]), axis=1)]
                        self._col_fill_map.append((yi, xi, s_rows, nearest_f))

    def to_local(self, pos_world: np.ndarray) -> np.ndarray:
        return (np.asarray(pos_world, dtype=np.float64) - self.origin).astype(np.float32)

    def to_world(self, pos_local: np.ndarray) -> np.ndarray:
        return np.asarray(pos_local, dtype=np.float64) + self.origin

    def path_to_world(self, path_local: np.ndarray) -> np.ndarray:
        return np.asarray(path_local, dtype=np.float64) + self.origin[None, :]

    def refresh_wind(self, wind_source, history, decision_time: float) -> tuple[float, int]:
        t0 = time.perf_counter()
        vals, ok = wind_source.query(self.fluid_world, history, decision_time)
        mean_w = vals[ok].mean(axis=0) if ok.any() else np.zeros(3, dtype=np.float32)
        filled_vals = np.where(ok[:, None], vals, mean_w[None, :]).astype(np.float32)

        old_field = self.case["field"]
        Z, Y, X = grid_shape(self.case)
        new_field = np.broadcast_to(mean_w[:, None, None, None], (3, Z, Y, X)).copy()
        fz, fy, fx = self.fluid_zyx[:, 0], self.fluid_zyx[:, 1], self.fluid_zyx[:, 2]
        new_field[:, fz, fy, fx] = filled_vals.T
        for yi, xi, s_rows, nearest_f in self._col_fill_map:
            new_field[:, s_rows, yi, xi] = new_field[:, nearest_f, yi, xi]

        changed_voxels = int((np.linalg.norm(new_field[:, fz, fy, fx] - old_field[:, fz, fy, fx], axis=0) > 0.15).sum())
        self.case["field"] = new_field
        return time.perf_counter() - t0, changed_voxels
