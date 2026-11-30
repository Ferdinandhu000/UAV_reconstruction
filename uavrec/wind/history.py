"""Causal history contract: world xyz, task-speed m/s, elapsed seconds."""

import numpy as np


def causal_history(history, decision_time, limit=60):
    if not np.isfinite(decision_time) or decision_time < 0 or limit < 1:
        raise ValueError("expected a nonnegative decision time and positive history limit")
    history = {} if history is None else history
    if history and set(history) != {"uav_xyz", "uav_uvw", "uav_time_s"}:
        raise ValueError("history requires exactly uav_xyz, uav_uvw, uav_time_s (no fixed sensors)")
    xyz = np.asarray(history.get("uav_xyz", np.empty((0, 3))), dtype=np.float64)
    uvw = np.asarray(history.get("uav_uvw", np.empty((0, 3))), dtype=np.float64)
    times = np.asarray(history.get("uav_time_s", []), dtype=np.float64)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or uvw.shape != xyz.shape or times.shape != (len(xyz),)
            or not all(np.isfinite(array).all() for array in (xyz, uvw, times)) or (times < 0).any()):
        raise ValueError("invalid UAV history arrays")
    available = np.flatnonzero(times <= decision_time)
    selected = available[np.lexsort((*uvw[available].T, *xyz[available].T, times[available]))[-limit:]]
    canonical = np.lexsort((times[selected], *uvw[selected].T, *xyz[selected].T))
    selected = selected[canonical]
    return dict(uav_xyz=xyz[selected], uav_uvw=uvw[selected], uav_time_s=times[selected])


def flight_history(records):
    records = tuple(records)
    return dict(uav_xyz=np.asarray([record[0] for record in records], dtype=float).reshape(-1, 3),
                uav_uvw=np.asarray([record[1] for record in records], dtype=float).reshape(-1, 3),
                uav_time_s=np.asarray([record[2] for record in records], dtype=float))
