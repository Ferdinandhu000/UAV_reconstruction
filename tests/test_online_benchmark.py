"""Unit tests for the unified fair closed-loop online replanning benchmark (U3DWind ports)."""
import numpy as np
import pytest

from uavrec.data.geometry import GroundModel
from uavrec.data.wind_support import CFDWind, WindSupport
from uavrec.paths import load_config
from uavrec.planning.online_closed_loop import PLANNER_METHODS, run_closed_loop_mission


def _synthetic_wind_env():
    cfg = load_config("config/pipeline_smoke.json")
    cfg["uav"]["max_duration_s"] = 180.0
    cfg["online"]["measure_every_s"] = 5.0
    xs = np.linspace(-500.0, 500.0, 11)
    ys = np.linspace(-500.0, 500.0, 11)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z_g = 20.0 * np.sin(X / 250.0) * np.cos(Y / 250.0)
    surface = np.column_stack([X.ravel(), Y.ravel(), Z_g.ravel()])
    ground = GroundModel(surface)

    pts, winds = [], []
    for agl in (0.0, 40.0, 80.0, 140.0, 220.0):
        p = np.column_stack([X.ravel(), Y.ravel(), Z_g.ravel() + agl])
        w = np.tile([0.5, -5.0, 0.1], (len(p), 1))
        pts.append(p)
        winds.append(w)
    pts = np.vstack(pts)
    winds = np.vstack(winds).astype(np.float32)

    support = WindSupport(pts, ground, cfg)
    truth = CFDWind(support, winds, scale=1.0)
    est_winds = winds.copy()
    est_winds[:, 1] -= 0.8
    est = CFDWind(support, est_winds, scale=1.0)
    mission = dict(
        id="syn/0",
        case="syn@0.0",
        start=[-300.0, -300.0, float(ground(-300.0, -300.0)) + 70.0],
        goal=[300.0, 300.0, float(ground(300.0, 300.0)) + 70.0],
        noise_seed=7,
    )
    return cfg, mission, truth, est


NON_PPO_METHODS = [m for m in PLANNER_METHODS if m != "online_ppo"]


@pytest.mark.parametrize("method", NON_PPO_METHODS)
def test_all_closed_loop_planners_reach_goal_in_same_env(method):
    cfg, mission, truth, est = _synthetic_wind_env()
    rec = run_closed_loop_mission(method, mission, truth, est, cfg, replan_every_s=20.0, xy_step_m=80.0)
    assert rec["arrived"] is True, f"{method} failed: {rec}"
    assert rec["energy_J"] > 0 and np.isfinite(rec["energy_J"])
    assert rec["observations"] > 0
    if method == "static_astar_wind":
        assert rec["replans"] == 1
    elif method in ("online_astar_wind", "online_dstar_lite"):
        assert rec["replans"] >= 2
