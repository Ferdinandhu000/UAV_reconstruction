"""Geometry-only, visibility-filtered interpolation support for wind queries."""

import numpy as np
from scipy.spatial import cKDTree


class WindSupport:
    def __init__(self, points, ground, cfg, tree=None):
        if tree is None:
            large = len(points) > 1_000_000
            self.tree = cKDTree(points, compact_nodes=not large, balanced_tree=not large)
        else:
            self.tree = tree
        self.points = self.tree.data
        self.ground = ground
        self.settings = cfg["grid"]
        self.top = float(self.points[:, 2].max())

    def neighbors(self, xyz):
        xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
        count = min(self.settings["idw_k"], len(self.points))
        if not len(xyz):
            return np.empty((0, count), dtype=int), np.zeros((0, count)), np.empty(0, dtype=bool)
        distances, indices = self.tree.query(xyz, k=count)
        distances, indices = distances.reshape(-1, count), indices.reshape(-1, count)
        ground = self.ground(xyz[:, 0], xyz[:, 1])
        valid = np.isfinite(ground) & (xyz[:, 2] >= ground - 0.01) & (xyz[:, 2] <= self.top)
        visible = (distances <= self.settings["max_neighbor_distance_m"]) & valid[:, None]
        for fraction in np.linspace(0, 1, self.settings["visibility_samples"] + 2)[1:-1]:
            mid = (1 - fraction) * xyz[:, None, :] + fraction * self.points[indices]
            height = self.ground(mid[..., 0], mid[..., 1])
            visible &= np.isfinite(height) & (mid[..., 2] >= height - 0.01)
        weights = visible / np.maximum(distances, 1e-3) ** 2
        total = weights.sum(axis=1)
        valid = total > 0
        weights[valid] /= total[valid, None]
        return indices, weights, valid


class CFDWind:
    """Environment-owned labels; not passed to a learned wind source."""

    def __init__(self, support, values, scale=1.0):
        self.support, self.values, self.scale = support, values, scale

    def query(self, xyz, history=None, decision_time=0):
        indices, weights, valid = self.support.neighbors(xyz)
        values = np.einsum("nk,nkc->nc", weights, self.values[indices]) * self.scale
        return values, valid
