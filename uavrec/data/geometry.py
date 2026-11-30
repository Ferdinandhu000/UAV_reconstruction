"""Terrain geometry without vtk / torch_geometric dependencies."""
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree


def read_vtk_points(path):
    """POINTS block of a legacy ASCII VTK file, as (n, 3) float64."""
    path = Path(path)
    with path.open(encoding="ascii") as f:
        header = [f.readline() for _ in range(4)]
        if header[2].strip() != "ASCII":
            raise ValueError(f"{path}: only legacy ASCII VTK is supported")
        for line in f:
            if line.startswith("POINTS "):
                n = int(line.split()[1])
                values = np.fromstring(f.read(), sep=" ", count=3 * n)
                if values.size != 3 * n:
                    raise ValueError(f"{path}: truncated POINTS block")
                # The original loader converts VTK POINTS to float32.
                return values.reshape(n, 3).astype(np.float32).astype(np.float64)
    raise ValueError(f"{path}: no POINTS block")


def point_features(points, surface, tree=None):
    """Same 7 input channels as Patchsolver's get_sdf:
    [x, y, z, distance to nearest surface point, unit vector from that point]."""
    points = np.asarray(points, dtype=np.float64)
    if tree is None:
        tree = cKDTree(surface)
    dist, idx = tree.query(points, k=1, workers=-1)
    dirs = (points - surface[idx]) / (dist[:, None] + 1e-8)
    return np.concatenate([points, dist[:, None], dirs], axis=1)


class GroundModel:
    """Terrain height z_ground(x, y) from surface points.

    Stepped CFD surfaces can contain several heights at one xy; the upper
    envelope is used (conservative for flight clearance). Outside the convex
    hull of the surface the height is NaN, i.e. outside the known domain.
    """

    def __init__(self, surface):
        xy, inverse = np.unique(surface[:, :2], axis=0, return_inverse=True)
        height = np.full(len(xy), -np.inf)
        np.maximum.at(height, inverse.ravel(), surface[:, 2])
        self.xy = xy
        self.height = height
        self._lin = LinearNDInterpolator(xy, height, fill_value=np.nan)
        self.xy_min = xy.min(0)
        self.xy_max = xy.max(0)
        self.z_min = float(height.min())
        self.z_max = float(height.max())

    def __call__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return self._lin(x, y)

    def inside(self, x, y):
        return np.isfinite(self(x, y))
