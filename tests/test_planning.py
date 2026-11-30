import numpy as np
import casadi as ca
from uavrec.planning.grid import MissionGrid, world_to_local, local_to_world, vec_local_to_world, vec_world_to_local
from uavrec.planning.interpolants import build_wind_function, sample_function
from uavrec.planning.optimizer import optimize
from uavrec.planning.planner import Planner, validate_trajectory
from uavrec.planning.energy import power, symbolic_power
from uavrec.planning.online import run_online, remaining_trajectory


def test_grid_and_coordinate_roundtrip(synthetic):
    case, cfg = synthetic
    grid = MissionGrid(case, [0, 0], [300, 200], cfg)
    assert np.all(grid.sdf[grid.occupancy] <= 0)
    assert np.all(grid.sdf[~grid.occupancy] > 0)
    p = np.array([[25.3, 73.5, 60.1], [85, 40, 100]])
    np.testing.assert_allclose(local_to_world(world_to_local(p, grid.origin), grid.origin), p)
    np.testing.assert_array_equal(vec_world_to_local(vec_local_to_world(p)), p)
    field = grid.regrid(case.y())
    _, wind = build_wind_function(grid, field)
    local = world_to_local([[100, 100, 60]], grid.origin)
    np.testing.assert_allclose(sample_function(wind, local), [[0, 0.1, -2]], atol=1e-6)


def test_energy_symbolic_agrees():
    v, a, w = ca.MX.sym("v", 3), ca.MX.sym("a", 3), ca.MX.sym("w", 3)
    f = ca.Function("power_test", [v, a, w], list(symbolic_power(v, a, w)))
    vv, aa, ww = np.array([2, 1, 4]), np.array([0.1, 0, 0.2]), np.array([0, 0.4, -3])
    expected = power(vv, aa, ww)
    actual = f(vv, aa, ww)
    np.testing.assert_allclose([float(x) for x in actual], expected)


def test_height_limit_and_invalid_support_rejected(synthetic):
    import pytest
    case, cfg = synthetic
    with pytest.raises(ValueError, match="minimum AGL"):
        Planner(case, [20, 100, 2], [260, 100, 60], case.y(), cfg)
    grid = MissionGrid(case, [0, 0], [300, 200], cfg)
    # Queries near the terrain must not gain support from unknown or solid cells.
    grid._air()
    assert not grid.support[grid.occupancy].any()


def test_optimizer_and_causal_online(synthetic):
    case, cfg = synthetic
    planner = Planner(case, [20, 100, 60], [260, 100, 60], case.y(), cfg)
    trajectories, result = planner.plan(("ours", "agnostic"), seed=7)
    assert all(row["success"] for row in result["methods"].values()), result
    initial = trajectories["ours"]
    assert result["methods"]["ours"]["cfd"]["feasible"]
    np.testing.assert_allclose(initial.velocity[0], 0, atol=1e-6)
    remaining = remaining_trajectory(initial, initial.duration/4)
    optimized, info = optimize(planner.grid, remaining.position, planner.wind_fun["ours"], cfg,
                               initial_velocity=remaining.velocity[0], initial_acceleration=remaining.acceleration[0],
                               warm_start=remaining)
    assert optimized is not None, info
    np.testing.assert_allclose(optimized.velocity[0], remaining.velocity[0], atol=1e-5)
    class RecordingUpdater:
        def __init__(self):
            self.counts = []
            self.readings = []
        def update(self, case, history, decision_time):
            self.counts.append(len(history["uav_xyz"]))
            self.readings.append(history["uav_time_s"])
            assert np.all(history["uav_time_s"] <= decision_time)
            return np.broadcast_to(np.mean(history["uav_uvw"], axis=0) / planner.scale, (len(case.points()), 3)).copy()
    updater = RecordingUpdater()
    executed, online = run_online(planner, initial, updater, cfg)
    assert online["reached_goal"], online
    assert len(online["history"]) > 0 and updater.counts == sorted(updater.counts)
    assert all(h["latest_observation_time_s"] <= h["time_s"]+1e-8 for h in online["history"])
    assert np.all(np.diff(executed["time_s"]) > 0)
    assert online["energy_cfd_J"] > 0
    assert updater.counts == [entry["observations"] for entry in online["history"]]
    np.testing.assert_allclose(np.diff(executed["uav_time_s"]), cfg["online"]["measure_every_s"])
    assert len(executed["uav_xyz"]) == online["observations"]
