from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from uavrec.paths import load_config
from uavrec.planning.baselines import GridGraph, DStarLite, grid_graph_search, _waypoints_to_trajectory
from uavrec.planning.control_baselines import ilqr_optimize, mpc_optimize
from uavrec.planning.benchmark import aggregate_benchmarks
from uavrec.planning.planner import validate_trajectory, Planner


@pytest.fixture
def small_grid():
    cfg = load_config(overrides={"constraints": {"clearance_m": 0, "agl_min_m": 0, "agl_max_m": 100},
                                 "planner": {"safety_margin_m": .1, "control_knots": 8, "ilqr_max_iter": 3,
                                             "mpc_max_iter": 2, "mpc_horizon": 4}})
    shape = (6, 5, 4)
    grid = SimpleNamespace(shape=shape, spacing=np.array([10., 10., 10.]), origin=np.zeros(3),
                           map_upper_local=np.array([50., 40., 30.]), cfg=cfg,
                           sdf=np.full(shape, 50.), ground2d=np.zeros((6, 4)), height_error2d=np.zeros((6, 4)),
                           support=np.ones(shape, bool), ground_model=lambda x, y: np.zeros_like(x), _air=lambda: None)
    grid.feasible_field = lambda margin: grid.sdf - margin
    return grid, cfg


def constant_wind(value):
    p = ca.MX.sym("point", 3)
    return ca.Function("constant_wind", [p], [ca.DM(value)])


@pytest.mark.parametrize("algorithm", ["dijkstra", "astar", "astar_wind", "dstar_lite"])
def test_graph_search_exact_endpoints_and_consistent_curve(small_grid, algorithm):
    grid, cfg = small_grid
    start, goal = np.array([5., 20., 5.]), np.array([45., 20., 25.])
    trajectory, info = grid_graph_search(grid, start, goal, None, cfg, algorithm)
    assert info["success"], info
    np.testing.assert_allclose(trajectory.position[[0, -1]], [start, goal])
    p, v, _ = trajectory.sample(trajectory.time_s)
    np.testing.assert_allclose(p, trajectory.position, atol=1e-8)
    np.testing.assert_allclose(v, trajectory.velocity, atol=1e-8)
    assert validate_trajectory(trajectory, grid, None, cfg)["dynamics_residual"] < 1e-8


def test_blocked_endpoint_is_not_forced_free_and_edges_cannot_cut_wall(small_grid):
    grid, cfg = small_grid
    grid.sdf[2, :, :] = -50
    with pytest.raises(ValueError, match="endpoint"):
        grid_graph_search(grid, [20, 20, 10], [40, 20, 10], None, cfg)
    trajectory, info = grid_graph_search(grid, [0, 20, 10], [40, 20, 10], None, cfg)
    assert trajectory is None and not info["success"]


def test_directional_cost_and_incremental_dstar_matches_fresh_search(small_grid):
    grid, cfg = small_grid
    start, goal = np.array([5., 20., 5.]), np.array([45., 20., 25.])
    state = DStarLite(grid, start, goal, constant_wind([0, 0, 0]), cfg)
    first, info = state.path()
    assert info["success"]
    g_identity = id(state.g)
    wind = constant_wind([5, 0, 0])
    changed = state.update(wind, start=[15., 20., 5.])
    updated, info = state.path()
    assert info["success"] and changed > 0 and id(state.g) == g_identity
    fresh = DStarLite(grid, [15., 20., 5.], goal, wind, cfg)
    _, fresh_info = fresh.path()
    assert fresh_info["success"]
    assert state.g[state.graph.start] == pytest.approx(fresh.g[fresh.graph.start], rel=1e-9)
    graph = GridGraph(grid, start, goal, wind, cfg)
    u, v = int(np.ravel_multi_index((1, 2, 1), grid.shape)), int(np.ravel_multi_index((2, 2, 1), grid.shape))
    assert graph.cost(u, v) != pytest.approx(graph.cost(v, u))
    state.update(constant_wind([50, 0, 0]))
    blocked, blocked_info = state.path()
    assert blocked is None and not blocked_info["success"]
    state.update(wind)
    recovered, recovered_info = state.path()
    assert recovered is not None and recovered_info["success"]
    assert state.g[state.graph.start] == pytest.approx(fresh.g[fresh.graph.start], rel=1e-9)


@pytest.mark.parametrize("algorithm", ["ilqr", "mpc"])
def test_continuous_controls_follow_dynamics_and_report_soft_safety(small_grid, algorithm):
    grid, cfg = small_grid
    initial = _waypoints_to_trajectory([[5, 20, 5], [25, 20, 15], [45, 20, 25]], None, cfg)
    if algorithm == "ilqr":
        trajectory, info = ilqr_optimize(grid, initial, None, cfg)
        assert info["objective_J"] <= info["initial_objective_J"]
        assert info["algorithm"] == "riccati_ilqr"
    else:
        trajectory, info = mpc_optimize(grid, initial, None, cfg)
        assert len(info["windows"]) > 1
    np.testing.assert_allclose(trajectory.position[[0, -1]], initial.position[[0, -1]], atol=1e-6)
    np.testing.assert_allclose(trajectory.velocity[[0, -1]], initial.velocity[[0, -1]], atol=1e-6)
    assert info["endpoint_residual"] < 1e-6
    sampled, velocity, _ = trajectory.sample(trajectory.time_s)
    np.testing.assert_allclose(sampled, trajectory.position, atol=1e-6)
    np.testing.assert_allclose(velocity, trajectory.velocity, atol=1e-6)
    assert validate_trajectory(trajectory, grid, None, cfg)["dynamics_residual"] < 1e-6


def test_failed_missions_remain_in_summary_denominator():
    good = dict(success=True, cfd=dict(feasible=True, energy_J=100, distance_m=20), wall_s=1,
                regret_percent=10)
    unsafe = dict(success=True, cfd=dict(feasible=False, energy_J=1, distance_m=1))
    reports = [dict(baselines={"ours": {"astar": row}}) for row in (good, unsafe)]
    reports.append(dict(setup_failure="unsupported", planners=["astar"], wind_sources=["ours"]))
    row = aggregate_benchmarks(reports)[0]
    assert row["missions"] == 3 and row["feasibility"] == pytest.approx(1/3)
    assert row["energy_J"] == 100 and row["regret_pairs"] == 1


def test_planner_has_compatible_graph_baselines(small_grid):
    grid, cfg = small_grid
    planner = Planner.__new__(Planner)
    planner.grid, planner.cfg = grid, cfg
    planner.start, planner.goal = np.array([5., 20., 5.]), np.array([45., 20., 25.])
    planner.wind_fun = {"ours": None}
    planner.cfd_query = lambda p: np.zeros_like(p)
    paths, rows = planner.plan_baselines("ours", ("astar", "astar_wind"))
    assert "astar" in paths and rows["astar"]["success"]
    assert "astar_wind" in paths and rows["astar_wind"]["success"]


def test_static_cli_writes_baseline_trajectories_and_summary(small_grid, tmp_path, monkeypatch):
    import json
    from uavrec import cli
    grid, cfg = small_grid
    planner = Planner.__new__(Planner)
    planner.grid, planner.cfg, planner.scale = grid, cfg, 1.
    planner.start, planner.goal = np.array([5., 20., 5.]), np.array([45., 20., 25.])
    planner.wind_fun = {"ours": None}
    planner.cfd_query = lambda p: np.zeros_like(p)
    monkeypatch.setattr("uavrec.planning.planner.Planner", lambda *args, **kwargs: planner)
    monkeypatch.setattr("uavrec.viz.plots.trajectories", lambda *args: None)
    monkeypatch.setattr("uavrec.viz.plots.wind_slice", lambda *args: None)
    monkeypatch.setattr(cli, "planning_inputs", lambda *args: (
        cfg, SimpleNamespace(id="test"), [dict(mission=0, start=planner.start.tolist(), goal=planner.goal.tolist())],
        np.ones((2, 3)), {},))
    monkeypatch.setattr("sys.argv", ["plan_static.py", "--methods", "ours", "--planners", "astar,astar_wind", "--out", str(tmp_path)])
    cli.static_main()
    report = json.loads((tmp_path / "mission_0.json").read_text())
    assert report["baselines"]["ours"]["astar"]["success"]
    assert report["baselines"]["ours"]["astar_wind"]["success"]
    assert (tmp_path / "mission_0_ours__astar.npz").exists()
    assert (tmp_path / "planner_benchmarks.csv").exists()


def test_online_dstar_repairs_state_and_preserves_flight_handoff(synthetic):
    from uavrec.planning.online import run_online
    case, cfg = synthetic
    cfg["grid"].update(spacing_m=[10, 10, 10], margin_m=20)
    cfg["online"].update(planner="dstar_lite", max_replans=2, replan_every_s=2, measure_every_s=1)
    planner = Planner(case, [80, 100, 60], [120, 100, 60], case.y(), cfg)
    initial = _waypoints_to_trajectory([planner.start, planner.goal], planner.wind_fun["ours"], cfg, 5)
    class Updater:
        def __init__(self):
            self.count = 0
        def update(self, case, history, decision_time):
            self.count += 1
            return np.broadcast_to([.1 * self.count, -2., .1], (len(case.x()), 3)).copy()
    executed, report = run_online(planner, initial, Updater(), cfg)
    assert len(report["history"]) == 2
    assert all(h["optimizer"]["graph"]["incremental"] for h in report["history"])
    assert any(h["optimizer"]["graph"]["changed_edges"] > 0 for h in report["history"])
    assert all(h["optimizer"]["trajectory_refinement"] == "ipopt_measured_initial_state" for h in report["history"])
    assert np.all(np.diff(executed["time_s"]) > 0)
