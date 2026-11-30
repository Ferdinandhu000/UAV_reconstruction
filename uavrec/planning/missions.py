"""Fixed, reproducible mission list in the frame of each angle file."""
import numpy as np


def sample_missions(case, cfg, count=4, seed=None):
    rng = np.random.default_rng(cfg["train"]["seed"] if seed is None else seed)
    ground, m = case.ground, cfg["mission"]
    lo, hi = ground.xy_min+m["border_m"], ground.xy_max-m["border_m"]
    if (hi <= lo).any():
        raise ValueError(f"{case.id}: mission border leaves no horizontal sampling area")
    top = case.z_max()
    missions = []
    for _ in range(10000):
        start = rng.uniform(lo, hi)
        heading = rng.uniform(0, 2 * np.pi)
        distance = rng.uniform(m["min_distance_m"], m["max_distance_m"])
        goal = start + distance * np.array([np.cos(heading), np.sin(heading)])
        if (goal < lo).any() or (goal > hi).any():
            continue
        xy = np.stack((start, goal))
        z = ground(xy[:, 0], xy[:, 1])+m["start_agl_m"]
        if not np.isfinite(z).all() or np.max(z) >= top-10:
            continue
        endpoints = np.column_stack([xy, z])
        length = np.linalg.norm(endpoints[1]-endpoints[0])
        if m["min_distance_m"] <= length <= m["max_distance_m"]:
            missions.append(dict(mission=len(missions), start=endpoints[0].tolist(), goal=endpoints[1].tolist()))
            if len(missions) == count:
                return missions
    raise ValueError(f"could not sample {count} valid missions; check distances/terrain bounds")


def validate_endpoint(case, point, cfg):
    p = np.asarray(point, float)
    h = float(case.ground(p[0], p[1]))
    c = cfg["constraints"]
    agl = p[2]-h
    if not np.isfinite(p).all() or not np.isfinite(h):
        raise ValueError("endpoint outside known terrain")
    if c["agl_min_m"] is not None and agl < c["agl_min_m"]:
        raise ValueError("endpoint below minimum AGL")
    if c["agl_max_m"] is not None and agl > c["agl_max_m"]:
        raise ValueError("endpoint above maximum AGL")
    if c["asl_min_m"] is not None and p[2] < c["asl_min_m"]:
        raise ValueError("endpoint below minimum dataset-z height")
