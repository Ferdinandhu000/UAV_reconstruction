"""Sparse wind observations as extra per-point input channels.

Following Patchsolver's get_sparse_data, every query point receives the wind
measured at its nearest observation point. Optionally (config
sparse.with_distance) a fourth channel holds the distance to that
observation, so the network can tell nearby from far-away information when
observations come only from a UAV track.
"""
import numpy as np
from scipy.spatial import cKDTree


def measurement_features(points, meas_xyz, meas_uvw, cfg):
    meas_xyz = np.asarray(meas_xyz, dtype=np.float64)
    meas_uvw = np.asarray(meas_uvw, dtype=np.float64)
    if len(meas_xyz) == 0:
        raise ValueError("sparse features need at least one measurement")
    if meas_xyz.ndim != 2 or meas_xyz.shape[1] != 3 or meas_uvw.shape != meas_xyz.shape:
        raise ValueError("observation positions and velocities must have matching N x 3 shapes")
    if not np.isfinite(meas_xyz).all() or not np.isfinite(meas_uvw).all():
        raise ValueError("observations must be finite")
    if cfg["sparse"]["distance_scale_m"] <= 0:
        raise ValueError("distance scale must be positive")
    dist, idx = cKDTree(meas_xyz).query(np.asarray(points, dtype=np.float64), k=1, workers=-1)
    feats = [meas_uvw[idx]]
    if cfg["sparse"]["with_distance"]:
        feats.append((dist / cfg["sparse"]["distance_scale_m"])[:, None])
    return np.concatenate(feats, axis=1)


def sample_from_nodes(node_tree, node_uvw, query_xyz, noise_std, rng):
    """'Measured' wind at query points: nearest CFD node value plus Gaussian noise."""
    _, idx = node_tree.query(query_xyz, k=1, workers=-1)
    values = node_uvw[idx].astype(np.float64)
    if noise_std > 0:
        values = values + rng.normal(0.0, noise_std, values.shape)
    return values


def _valid_xyz(ground, xy, agl):
    z = ground(xy[:, 0], xy[:, 1])
    agl = np.broadcast_to(np.asarray(agl, dtype=np.float64), z.shape)
    ok = np.isfinite(z)
    return np.column_stack([xy[ok], z[ok] + agl[ok]])


def track_points(ground, start_xy, heading, length, n, agl, rng, curvature=0.0):
    """A smooth UAV-like polyline at roughly constant height above ground."""
    t = np.linspace(0.0, 1.0, n)
    ang = heading + curvature * (t - 0.5)
    step = length / max(n - 1, 1)
    dx = np.cumsum(np.r_[0.0, np.cos(ang[:-1]) * step])
    dy = np.cumsum(np.r_[0.0, np.sin(ang[:-1]) * step])
    xy = np.column_stack([start_xy[0] + dx, start_xy[1] + dy])
    agl_t = agl + rng.normal(0.0, 0.1 * agl, n)
    return _valid_xyz(ground, xy, np.clip(agl_t, 10.0, None))


def layout_tracks(ground, rng, cfg):
    s = cfg["sparse"]
    out = []
    for _ in range(int(rng.integers(s["track_count_range"][0], s["track_count_range"][1] + 1))):
        start = rng.uniform(ground.xy_min, ground.xy_max)
        span = float(np.min(ground.xy_max - ground.xy_min))
        pts = track_points(ground, start, rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 0.8) * span,
                           int(rng.integers(s["track_samples_range"][0], s["track_samples_range"][1] + 1)),
                           rng.uniform(*s["track_agl_range_m"]), rng, curvature=rng.normal(0, 1.0))
        out.append(pts)
    if not out:
        raise ValueError("track_count_range must generate at least one track")
    pts = np.concatenate(out, axis=0)
    if len(pts) == 0:
        # Keep UAV-only semantics even when all sampled tracks miss an irregular hull.
        xy = ground.xy[rng.integers(len(ground.xy))][None]
        return _valid_xyz(ground, xy, rng.uniform(*s["track_agl_range_m"]))
    return pts


