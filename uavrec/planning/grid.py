"""Mission-local regular grid bridging unstructured CFD nodes and the GeoWind planner.

Frames
------
world : (x, y, z) metres, z up (dataset frame of one case file).
local : (x - x0, z - z0, y - y0) metres, i.e. GeoWind axis order
        (axis 0 horizontal, axis 1 vertical, axis 2 horizontal) relative to
        the grid origin. Vectors (wind, velocity) use the same axis order.
Grid index = local / spacing.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree


def world_to_local(p, origin):
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0] - origin[0], p[..., 2] - origin[2], p[..., 1] - origin[1]], axis=-1)


def local_to_world(q, origin):
    q = np.asarray(q, dtype=np.float64)
    return np.stack([q[..., 0] + origin[0], q[..., 2] + origin[1], q[..., 1] + origin[2]], axis=-1)


def vec_world_to_local(v):
    v = np.asarray(v)
    return np.stack([v[..., 0], v[..., 2], v[..., 1]], axis=-1)


def vec_local_to_world(v):
    v = np.asarray(v)
    return np.stack([v[..., 0], v[..., 2], v[..., 1]], axis=-1)


class NodeTree:
    """KD-tree over the CFD nodes of a case, shared by all grids of that case."""

    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64)
        self.tree = cKDTree(self.points)


class MissionGrid:
    def __init__(self, case, xy_min, xy_max, cfg, node_tree=None):
        g = cfg["grid"]
        c = cfg["constraints"]
        self.cfg = cfg
        self.spacing = np.asarray(g["spacing_m"], dtype=float)          # (dx, dz, dy)
        dx, dz, dy = self.spacing
        ground = case.ground
        pts = case.points() if node_tree is None else node_tree.points
        self.node_tree = node_tree or NodeTree(pts)

        xy_min = np.maximum(np.asarray(xy_min, float), ground.xy_min)
        xy_max = np.minimum(np.asarray(xy_max, float), ground.xy_max)
        nx = int(np.floor((xy_max[0] - xy_min[0]) / dx)) + 1
        ny = int(np.floor((xy_max[1] - xy_min[1]) / dy)) + 1
        if min(nx, ny) < 2:
            raise ValueError("mission box needs at least two horizontal grid nodes")
        xs = xy_min[0] + dx * np.arange(nx)
        ys = xy_min[1] + dy * np.arange(ny)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        ground2d = ground(X, Y)                                          # (nx, ny), NaN outside domain
        known = np.isfinite(ground2d)
        if not known.any():
            raise ValueError("mission box lies outside the terrain domain")
        g_lo, g_hi = np.nanmin(ground2d), np.nanmax(ground2d)
        data_top = float(pts[:, 2].max())
        top_rel = c["agl_max_m"] if c["agl_max_m"] is not None else g["top_above_max_ground_m"]
        z0 = np.floor(g_lo / dz) * dz - dz
        z_top = min(g_hi + max(top_rel, 0.0) + 2 * dz, data_top)
        nz = int(np.floor((z_top - z0) / dz)) + 1
        if nz < 2 or nx*ny*nz > g["max_grid_points"]:
            raise ValueError(f"grid size {nx}x{nz}x{ny} invalid or exceeds max_grid_points")
        zs = z0 + dz * np.arange(nz)

        self.origin = np.array([xy_min[0], xy_min[1], z0])                # world x, y, z
        self.shape = (nx, nz, ny)
        self.xs, self.ys, self.zs = xs, ys, zs
        self.data_top = data_top
        # Unknown columns (outside the CFD domain) get a very high "ground".
        self.ground_unknown_height = z_top + 1000.0
        self.ground2d = np.where(known, ground2d, self.ground_unknown_height)
        self.known2d = known

        Z = zs[None, :, None]
        self.occupancy = Z <= self.ground2d[:, None, :]                   # (nx, nz, ny)
        self.sdf = (distance_transform_edt(~self.occupancy, sampling=self.spacing)
                    - distance_transform_edt(self.occupancy, sampling=self.spacing)).astype(np.float32)
        self.agl = (Z - self.ground2d[:, None, :]).astype(np.float32)
        self._air_index = None
        self.ground_model = ground
        # Estimate raster-vs-source-height discrepancy over source vertices and
        # cell centres; reserve that margin in constraints, then independently
        # validate against the source interpolator after solving.
        inside = np.all(ground.xy >= [xs[0], ys[0]], axis=1) & np.all(ground.xy <= [xs[-1], ys[-1]], axis=1)
        samples = ground.xy[inside]
        cx, cy = np.meshgrid((xs[:-1]+xs[1:])/2, (ys[:-1]+ys[1:])/2, indexing="ij")
        samples = np.r_[samples, np.c_[cx.ravel(), cy.ravel()]]
        original = ground(samples[:, 0], samples[:, 1])
        raster = self.ground_at(samples[:, 0], samples[:, 1])
        finite = np.isfinite(original) & (raster < self.ground_unknown_height)
        self.height_error_margin_m = float(np.max(np.abs(original[finite]-raster[finite]))) if finite.any() else 0.0
        self.height_error2d = np.zeros((nx, ny))
        cell = np.floor((samples[finite]-self.origin[:2])/[dx, dy]).astype(int)
        cell = np.clip(cell, [0, 0], [nx-2, ny-2])
        error = np.abs(original[finite]-raster[finite])
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            np.maximum.at(self.height_error2d, (cell[:, 0]+i, cell[:, 1]+j), error)

    # ------------------------------------------------------------------ geometry
    @property
    def map_upper_local(self):
        return (np.asarray(self.shape) - 1.0) * self.spacing

    def ground_at(self, x, y):
        """Bilinear ground height on the grid's 2-D raster (world x, y)."""
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((self.xs, self.ys), self.ground2d, bounds_error=False,
                                    fill_value=self.ground_unknown_height)
        return f(np.column_stack([np.ravel(x), np.ravel(y)])).reshape(np.shape(x))

    def feasible_field(self, margin=0.0):
        """Single distance-like field for RRT: > clearance iff every constraint holds
        (terrain clearance, AGL band, minimum ASL) with an extra margin."""
        c = self.cfg["constraints"]
        cl = c["clearance_m"]
        f = self.sdf - cl
        if c["agl_min_m"] is not None:
            f = np.minimum(f, self.agl - c["agl_min_m"] - self.height_error2d[:, None, :])
        if c["agl_max_m"] is not None:
            f = np.minimum(f, c["agl_max_m"] - self.agl - self.height_error2d[:, None, :])
        if c["asl_min_m"] is not None:
            f = np.minimum(f, self.zs[None, :, None] - c["asl_min_m"])
        self._air()
        f = np.where(self.support, f, -1e6)
        return (f - margin + cl).astype(np.float32)

    def world_to_index(self, p):
        return world_to_local(p, self.origin) / self.spacing

    def index_to_world(self, idx):
        return local_to_world(np.asarray(idx) * self.spacing, self.origin)

    # ------------------------------------------------------------------ wind
    def _air(self):
        if self._air_index is None:
            k = min(int(self.cfg["grid"]["idw_k"]), len(self.node_tree.points))
            air = ~self.occupancy
            ii, kk, jj = np.nonzero(air)
            q = np.column_stack([self.xs[ii], self.ys[jj], self.zs[kk]])
            dist, idx = self.node_tree.tree.query(q, k=k, workers=-1)
            dist, idx = dist.reshape(len(q), k), idx.reshape(len(q), k)
            w = 1.0 / np.maximum(dist, 1e-3) ** 2
            valid = dist <= self.cfg["grid"]["max_neighbor_distance_m"]
            for t in np.linspace(0, 1, self.cfg["grid"]["visibility_samples"] + 2)[1:-1]:
                mid = (1-t)*q[:, None, :] + t*self.node_tree.points[idx]
                h = self.ground_model(mid[..., 0], mid[..., 1])
                valid &= np.isfinite(h) & (mid[..., 2] >= h - 0.01)
            w *= valid
            total = w.sum(1, keepdims=True)
            w /= np.maximum(total, 1e-30)
            self.support = np.zeros(self.shape, dtype=bool)
            self.support[air] = total[:, 0] > 0
            self._air_index = (air, idx, w.astype(np.float32))
        return self._air_index

    def regrid(self, node_values_world, scale=1.0):
        """Node velocities (N, 3) world frame -> grid (nx, nz, ny, 3) local frame, zero in terrain.
        Inverse-distance weights are cached, so repeated calls (online updates) are cheap."""
        air, idx, w = self._air()
        vals = np.asarray(node_values_world, dtype=np.float32)
        if vals.shape != (len(self.node_tree.points), 3) or not np.isfinite(vals).all():
            raise ValueError("node wind must be finite N x 3 matching case order")
        field = np.zeros(self.shape + (3,), dtype=np.float32)
        field[air] = vec_world_to_local(np.einsum("nk,nkc->nc", w, vals[idx])) * scale
        return field

    def profile_from(self, wind_grid, bin_m=None):
        """Height-only baseline: horizontal mean of a wind field in AGL bins."""
        bin_m = bin_m or self.spacing[1]
        self._air()
        air = self.support & np.isfinite(self.agl) & (self.agl < 1e4)
        bins = np.floor(self.agl / bin_m).astype(int)
        out = np.zeros_like(wind_grid)
        b_air = bins[air]
        vals = wind_grid[air]
        sums = np.zeros((b_air.max() + 1, 3))
        counts = np.zeros(b_air.max() + 1)
        np.add.at(sums, b_air, vals)
        np.add.at(counts, b_air, 1)
        means = sums / np.maximum(counts, 1)[:, None]
        out[air] = means[b_air]
        return out.astype(np.float32)
