"""RRT warm starts + wind-specific optimization, selected without CFD leakage."""
import time
import random
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from ..geowind2plan.rrt_path_search import RRTPlanner3DCorridor
from .grid import MissionGrid, NodeTree, world_to_local, local_to_world, vec_world_to_local
from .interpolants import build_wind_function, sample_function
from .optimizer import optimize
from .trajectory import resample_path
from .energy import evaluate
from .missions import validate_endpoint


class NodeWind:
    """Independent visibility-filtered IDW on source nodes; no grid extrapolation.

    This is an explicitly approximate CFD evaluator, not cell interpolation.
    """
    def __init__(self, node_tree, values, ground, cfg):
        self.nodes, self.values, self.ground, self.cfg = node_tree, np.asarray(values), ground, cfg

    def __call__(self, world):
        q = np.asarray(world, float).reshape(-1, 3)
        k = min(self.cfg["grid"]["idw_k"], len(self.nodes.points))
        d, idx = self.nodes.tree.query(q, k=k)
        d, idx = d.reshape(-1, k), idx.reshape(-1, k)
        ok = d <= self.cfg["grid"]["max_neighbor_distance_m"]
        for fraction in np.linspace(0, 1, self.cfg["grid"]["visibility_samples"]+2)[1:-1]:
            mid = (1-fraction)*q[:, None, :]+fraction*self.nodes.points[idx]
            h = self.ground(mid[..., 0], mid[..., 1])
            ok &= np.isfinite(h) & (mid[..., 2] >= h-0.01)
        weights = ok/np.maximum(d, 1e-3)**2
        total = weights.sum(1)
        if (total == 0).any():
            raise ValueError("trajectory/sensor queried outside supported CFD node field")
        weights /= total[:, None]
        return np.einsum("nk,nkc->nc", weights, self.values[idx])


def make_rrt(grid, cfg):
    """Reuse the source RRT algorithm through physical-coordinate overrides."""
    field = grid.feasible_field(cfg["planner"]["safety_margin_m"])
    axes = tuple(np.arange(n)*s for n, s in zip(grid.shape, grid.spacing))
    fun = RegularGridInterpolator(axes, field, bounds_error=False, fill_value=-1e6)
    upper = grid.map_upper_local

    class PhysicalRRT(RRTPlanner3DCorridor):
        def _sample_free(self):
            for _ in range(5000):
                p = np.random.uniform(0, upper)
                if not self._is_in_obstacle(p):
                    return p
            raise ValueError("RRT could not sample supported free space")

        def _is_in_obstacle(self, p):
            return bool(np.any(np.asarray(p) < 0) or np.any(np.asarray(p) > upper)
                        or float(fun(np.asarray(p).reshape(1, 3))[0]) <= self.clearance)

        def _steer(self, q_from, q_to):
            delta = q_to-q_from
            length = np.linalg.norm(delta)
            distance = float(fun(np.asarray(q_from).reshape(1, 3))[0])-self.clearance
            step = np.clip(distance*0.5, self.min_step_size, self.step_size)
            return q_to if length <= step else q_from+delta*step/length

        def _collision_free(self, p1, p2):
            n = max(2, int(np.ceil(np.linalg.norm(p2-p1)/min(grid.spacing)/0.5))+1)
            points = np.linspace(p1, p2, n)
            return bool(np.all(points >= 0) and np.all(points <= upper)
                        and np.all(fun(points) > self.clearance))

        def _sample_free_corridor(self, S, d_hat, d_perp, d_max, L_horiz, max_tries=5000):
            for _ in range(max_tries):
                t = np.random.uniform(-self.step_size, L_horiz+self.step_size)
                xy = S+t*d_hat+np.random.uniform(-d_max, d_max)*d_perp
                p = np.array([xy[0], np.random.uniform(0, upper[1]), xy[1]])
                if not self._is_in_obstacle(p):
                    return p
            raise ValueError("RRT corridor has no sampled free space")

    return PhysicalRRT(grid.occupancy, field, step_size=cfg["planner"]["rrt_step_m"],
                       min_step_size=cfg["planner"]["rrt_min_step_m"],
                       max_iters=cfg["planner"]["rrt_max_iters"], shortcut_iters=0, smooth_iters=0,
                       clearance=cfg["constraints"]["clearance_m"])


def validate_trajectory(trajectory, grid, wind_query, cfg):
    from .interpolants import build_sdf_function, scalar_field
    # Subdivide by both time and travel: the velocity bound used to choose dt is
    # checked again below, so excessive ground speed cannot quietly skip geometry.
    max_ground_speed = float(np.linalg.norm(trajectory.velocity, axis=1).max())
    dt = min(0.5, cfg["planner"]["validation_step_m"]/max(max_ground_speed*2, 1))
    ts = np.linspace(0, trajectory.duration, max(2, int(np.ceil(trajectory.duration/dt))+1))
    p, v, a = trajectory.sample(ts)
    world = local_to_world(p, grid.origin)
    agl = world[:, 2]-grid.ground_model(world[:, 0], world[:, 1])
    clearance = sample_function(build_sdf_function(grid), p)[:, 0]
    grid._air()
    support = sample_function(scalar_field(grid, grid.support.astype(float)), p)[:, 0]
    c, u = cfg["constraints"], cfg["uav"]
    residuals = [c["clearance_m"]-clearance.min(), 0.99999-support.min(),
                 -p.min(), (p-grid.map_upper_local).max(), trajectory.duration-u["max_duration_s"]]
    h = np.diff(trajectory.time_s)[:, None]
    next_v = trajectory.velocity[:-1] + .5*(trajectory.acceleration[:-1]+trajectory.acceleration[1:])*h
    next_p = trajectory.position[:-1] + trajectory.velocity[:-1]*h + (trajectory.acceleration[:-1]/3+trajectory.acceleration[1:]/6)*h*h
    dynamics_residual = float(max(np.abs(next_v-trajectory.velocity[1:]).max(),
                                  np.abs(next_p-trajectory.position[1:]).max()))
    residuals.append(dynamics_residual)
    alpha = cfg["planner"]["corridor_width"]
    delta = (trajectory.position[-1]-trajectory.position[0])[[0, 2]]
    if alpha is not None and np.linalg.norm(delta) > 1e-8:
        start = trajectory.position[0]
        cross = (p[:, 0]-start[0])*delta[1]-(p[:, 2]-start[2])*delta[0]
        residuals.append(float((np.abs(cross)/np.linalg.norm(delta)).max())
                         -.5*alpha*np.linalg.norm(trajectory.position[-1]-start))
    if c["agl_min_m"] is not None:
        residuals.append(c["agl_min_m"]-agl.min())
    if c["agl_max_m"] is not None:
        residuals.append(agl.max()-c["agl_max_m"])
    if c["asl_min_m"] is not None:
        residuals.append(c["asl_min_m"]-world[:, 2].min())
    energy = evaluate(trajectory, wind_query, sample_dt=dt)
    residuals.extend([energy["max_airspeed_m_s"]-u["max_airspeed_m_s"],
                      energy["max_thrust_N"]-u["max_thrust_N"],
                      energy["max_acceleration_m_s2"]-u["max_acceleration_m_s2"]])
    finite = np.isfinite(agl).all() and all(np.isfinite(residuals))
    violation = max(0, *residuals) if finite else float("inf")
    chord = float(np.linalg.norm(trajectory.position[-1]-trajectory.position[0]))
    return dict(**energy, energy_Wh_per_km_chord=energy["energy_J"]/max(chord*3.6, 1e-9),
                mean_ground_speed_m_s=float(np.linalg.norm(v, axis=1).mean()),
                min_agl_m=float(np.nanmin(agl)), mean_agl_m=float(np.nanmean(agl)),
                min_grid_clearance_m=float(clearance.min()), max_violation=float(violation),
                dynamics_residual=dynamics_residual,
                feasible=bool(finite and violation <= cfg["planner"]["constraint_tolerance"]))


class Planner:
    def __init__(self, case, start, goal, predicted_nodes, cfg):
        self.cfg, self.case = cfg, case
        validate_endpoint(case, start, cfg)
        validate_endpoint(case, goal, cfg)
        self.node_tree = NodeTree(case.points())
        margin = cfg["grid"]["margin_m"]
        xy = np.asarray([start, goal])[:, :2]
        self.grid = MissionGrid(case, xy.min(0)-margin, xy.max(0)+margin, cfg, self.node_tree)
        self.start, self.goal = world_to_local(np.asarray([start, goal]), self.grid.origin)
        scale = cfg["mission"]["wind_speed_m_s"]/cfg["dataset"]["reference_speed_m_s"]
        if scale <= 0:
            raise ValueError("task wind speed must be positive; use agnostic for zero-wind planning")
        self.scale = scale
        self.cfd_world = NodeWind(self.node_tree, case.y()*scale, case.ground, cfg)
        self.cfd_query = lambda p: vec_world_to_local(self.cfd_world(local_to_world(p, self.grid.origin)))
        self.wind_grid = {"cfd": self.grid.regrid(case.y(), scale)}
        if predicted_nodes is not None:
            self.wind_grid["ours"] = self.grid.regrid(predicted_nodes, scale)
            self.wind_grid["profile"] = self.grid.profile_from(self.wind_grid["ours"])
        self.wind_fun = {k: build_wind_function(self.grid, w)[1] for k, w in self.wind_grid.items()}
        self.wind_fun["agnostic"] = None
        self.rrt = make_rrt(self.grid, cfg)

    def plan_baselines(self, wind_source="ours", planners=("rrt_ipopt", "dijkstra", "astar", "astar_wind",
                                                           "dstar_lite", "ilqr", "mpc"), seed=0):
        """Compare planners without using CFD to select or reject candidates.

        success means a curve was produced; planning/cfd.feasible carry the
        independent safety verdict, including for soft-constraint baselines.
        """
        from .baselines import PLANNERS, grid_graph_search, ilqr_optimize, mpc_optimize
        if wind_source not in self.wind_fun or any(p not in PLANNERS for p in planners):
            raise ValueError("unknown wind source or planner baseline")
        wind = self.wind_fun[wind_source]
        own_query = None if wind is None else lambda p: sample_function(wind, p)
        results, trajectories = {}, {}
        for algorithm in planners:
            started = time.perf_counter()
            try:
                if algorithm == "rrt_ipopt":
                    selected, report = self.plan((wind_source,), seed)
                    row = report["methods"][wind_source]
                    row["wall_s"] = report["seconds"]
                    results[algorithm] = row
                    if wind_source in selected:
                        trajectories[algorithm] = selected[wind_source]
                    continue
                if algorithm in ("dijkstra", "astar", "astar_wind", "dstar_lite"):
                    trajectory, info = grid_graph_search(self.grid, self.start, self.goal, wind, self.cfg, algorithm)
                else:
                    initial, init_info = grid_graph_search(self.grid, self.start, self.goal, wind, self.cfg, "astar_wind")
                    if initial is None:
                        results[algorithm] = dict(success=False, failures=["init_failed"], optimizer=init_info,
                                                  wall_s=time.perf_counter()-started)
                        continue
                    if algorithm == "astar_ipopt":
                        trajectory, info = optimize(self.grid, resample_path(initial.position, self.cfg["planner"]["resample_m"]), wind, self.cfg)
                    elif algorithm == "ilqr":
                        trajectory, info = ilqr_optimize(self.grid, initial, wind, self.cfg)
                    else:
                        trajectory, info = mpc_optimize(self.grid, initial, wind, self.cfg)
                    info["initialization"] = init_info
                wall = time.perf_counter()-started
                if trajectory is None:
                    results[algorithm] = dict(success=False, optimizer=info, wall_s=wall)
                    continue
                def checked(query):
                    try:
                        return validate_trajectory(trajectory, self.grid, query, self.cfg)
                    except ValueError as exc:
                        return dict(feasible=False, evaluation_error=str(exc))
                results[algorithm] = dict(success=True, planning=checked(own_query), cfd=checked(self.cfd_query),
                                          optimizer=info, wall_s=wall)
                trajectories[algorithm] = trajectory
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                results[algorithm] = dict(success=False, failures=[str(exc)], wall_s=time.perf_counter()-started)
        reference = results.get("rrt_ipopt", {}).get("cfd", {})
        for row in results.values():
            energy = row.get("cfd", {}).get("energy_J")
            valid_ref = reference.get("feasible") and reference.get("energy_J", 0) > 0
            row["regret_reference"] = "rrt_ipopt" if valid_ref else None
            row["regret_percent"] = ((energy/reference["energy_J"]-1)*100
                                      if energy is not None and valid_ref and row.get("cfd", {}).get("feasible") else None)
        return trajectories, results

    def plan(self, methods=("cfd", "ours", "profile", "agnostic"), seed=0):
        if any(m not in self.wind_fun for m in methods):
            raise ValueError("ours/profile require a static prediction file")
        random.seed(seed)
        np.random.seed(seed)
        candidates = {method: [] for method in methods}
        failures = {method: [] for method in methods}
        alpha = self.cfg["planner"]["corridor_width"]
        started = time.perf_counter()
        for trial in range(self.cfg["planner"]["rrt_initializations"]):
            try:
                if trial == 0 and self.rrt._collision_free(self.start, self.goal):
                    path = np.asarray([self.start, self.goal])
                else:
                    path = self.rrt.plan(self.start, self.goal, corridor_alpha=-1 if alpha is None else alpha)
            except ValueError as exc:
                path = None
                reason = str(exc)
            else:
                reason = "RRT exhausted"
            if path is None:
                for method in methods:
                    failures[method].append(reason)
                continue
            path = resample_path(path, self.cfg["planner"]["resample_m"])
            for method in methods:
                trajectory, info = optimize(self.grid, path, self.wind_fun[method], self.cfg)
                if trajectory is None:
                    failures[method].append(info)
                    continue
                query = None if self.wind_fun[method] is None else lambda p, m=method: sample_function(self.wind_fun[m], p)
                try:
                    own = validate_trajectory(trajectory, self.grid, query, self.cfg)
                except ValueError as exc:
                    failures[method].append(str(exc))
                    continue
                if not own["feasible"]:
                    failures[method].append(own)
                    continue
                candidates[method].append((own["energy_J"], trajectory, info, own))
        selected, rows = {}, {}
        for method, items in candidates.items():
            if not items:
                rows[method] = {"success": False, "failures": failures[method]}
                continue
            _, trajectory, info, own = min(items, key=lambda item: item[0])
            selected[method] = trajectory
            try:
                truth = validate_trajectory(trajectory, self.grid, self.cfd_query, self.cfg)
            except ValueError as exc:
                truth = {"feasible": False, "evaluation_error": str(exc)}
            rows[method] = dict(success=True, planning=own, cfd=truth, optimizer=info,
                                n_candidates=len(items), failures=failures[method])
        result = dict(case=self.case.id, wind_speed_m_s=self.cfg["mission"]["wind_speed_m_s"],
                      scaled_cfd_assumption=bool(self.scale != 1), methods=rows,
                      origin_world_m=self.grid.origin.tolist(), seconds=time.perf_counter()-started,
                      geometry="raster SDF + independent source height interpolation",
                      height_error_margin_m=self.grid.height_error_margin_m,
                      wind_interpolation=self.cfg["grid"]["wind_interpolation"],
                      cfd_evaluator="visibility-filtered node IDW approximation")
        return selected, result
