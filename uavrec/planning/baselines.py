"""Geometry/energy graph search and persistent D* Lite on the mission grid.

All coordinates/vectors use the planner's local (x,z,y) frame. Returned curves
still require independent validation: graph feasibility is not curve feasibility.
"""
import heapq
import itertools
import time

import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator

from .energy import power
from .interpolants import sample_function
from .trajectory import Trajectory

PLANNERS = ("rrt_ipopt", "dijkstra", "astar", "astar_wind", "dstar_lite", "ilqr", "mpc", "astar_ipopt")
OFFSETS = tuple(o for o in itertools.product((-1, 0, 1), repeat=3) if any(o))


def _waypoints_to_trajectory(waypoints, wind_fun, cfg, cruise_speed=10.0):
    points = np.asarray(waypoints, float)
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]]
    if len(points) < 2 or cruise_speed <= 0:
        raise ValueError("need distinct waypoints and positive cruise speed")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    arc /= arc[-1]
    spline = CubicSpline(arc, points, axis=0, bc_type=((1, np.zeros(3)), (1, np.zeros(3))))
    ucfg = cfg["uav"]
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    duration = max(length / cruise_speed, 0.1 * (len(points) - 1))
    cap = float(ucfg["max_duration_s"])
    samples = np.unique(np.r_[arc, np.linspace(0, 1, max(101, len(points) * 8))])
    p = spline(samples)
    wind = np.zeros_like(p) if wind_fun is None else sample_function(wind_fun, p)
    best = None
    # Slowing does not always reduce airspeed in a strong wind. Search durations
    # explicitly, and retain a consistent curve even when no safe duration exists.
    durations = np.unique(np.clip(duration * 1.25 ** np.arange(-3, 24), 0.1, cap))
    for total in durations:
        v, a = spline(samples, 1) / total, spline(samples, 2) / total**2
        watts, thrust = power(v, a, wind)
        violation = max(np.linalg.norm(v - wind, axis=1).max() / ucfg["max_airspeed_m_s"],
                        np.linalg.norm(a, axis=1).max() / ucfg["max_acceleration_m_s2"],
                        thrust.max() / ucfg["max_thrust_N"])
        if not np.isfinite(watts).all() or (watts < 0).any():
            violation = float("inf")
        if best is None or violation < best[0]:
            best = (violation, total)
        if violation <= 0.98:
            best = (violation, total)
            break
    total = best[1]
    # Use the actual spline breakpoints, not arbitrary resampling: this exactly
    # matches Trajectory's piecewise-linear acceleration integration.
    return Trajectory(arc * total, spline(arc), spline(arc, 1) / total, spline(arc, 2) / total**2)


class GridGraph:
    def __init__(self, grid, start, goal, wind_fun, cfg, use_wind=True, cruise_speed=10.0):
        self.grid, self.cfg, self.wind_fun, self.use_wind = grid, cfg, wind_fun, use_wind
        self.speed = float(cruise_speed)
        if self.speed <= 0:
            raise ValueError("cruise speed must be positive")
        axes = tuple(np.arange(n) * s for n, s in zip(grid.shape, grid.spacing))
        self.field = RegularGridInterpolator(axes, grid.feasible_field(cfg["planner"]["safety_margin_m"]),
                                              bounds_error=False, fill_value=-1e6)
        self.start, self.goal = int(np.prod(grid.shape)), int(np.prod(grid.shape)) + 1
        self.positions = {self.start: np.asarray(start, float), self.goal: np.asarray(goal, float)}
        self.geometry, self.costs = {}, {}
        self.wind_samples = {}
        self.attachments = {}
        self._attach(self.start)
        self._attach(self.goal)

    def position(self, node):
        if node in self.positions:
            return self.positions[node]
        return np.asarray(np.unravel_index(node, self.grid.shape)) * self.grid.spacing

    def safe(self, points):
        points = np.asarray(points).reshape(-1, 3)
        ok = (points >= 0).all() and (points <= self.grid.map_upper_local).all()
        if not ok or not np.all(self.field(points) > self.cfg["constraints"]["clearance_m"]):
            return False
        width = self.cfg["planner"]["corridor_width"]
        if width is not None:
            start, goal = self.positions[self.start], self.positions[self.goal]
            delta = (goal - start)[[0, 2]]
            cross = (points[:, 0] - start[0]) * delta[1] - (points[:, 2] - start[2]) * delta[0]
            if np.linalg.norm(delta) > 1e-8 and np.any(np.abs(cross) > .5 * width * np.linalg.norm(goal - start) * np.linalg.norm(delta)):
                return False
        return True

    def segment_safe(self, p, q):
        count = max(3, int(np.ceil(np.linalg.norm(q - p) / min(self.grid.spacing) * 2)) + 1)
        return self.safe(np.linspace(p, q, count))

    def _attach(self, node):
        point = self.positions[node]
        if not self.safe(point):
            raise ValueError("graph endpoint violates clearance, altitude, support or bounds")
        centre = np.rint(point / self.grid.spacing).astype(int)
        links = []
        for offset in itertools.product((-1, 0, 1), repeat=3):
            idx = centre + offset
            if (idx < 0).any() or (idx >= self.grid.shape).any():
                continue
            other = int(np.ravel_multi_index(tuple(idx), self.grid.shape))
            if self.segment_safe(point, self.position(other)):
                links.append(other)
        if not links:
            raise ValueError("endpoint has no safe connection to grid")
        self.attachments[node] = links

    def neighbors(self, node):
        if node in self.attachments:
            return self.attachments[node]
        if node not in self.geometry:
            idx, p, links = np.asarray(np.unravel_index(node, self.grid.shape)), self.position(node), []
            for offset in OFFSETS:
                other = idx + offset
                if (other < 0).any() or (other >= self.grid.shape).any():
                    continue
                q = other * self.grid.spacing
                if self.segment_safe(p, q):
                    links.append(int(np.ravel_multi_index(tuple(other), self.grid.shape)))
            self.geometry[node] = links
        return self.geometry[node] + [v for v, links in self.attachments.items() if node in links]

    def cost(self, source, target, sampled_wind=None):
        key = (source, target)
        if key in self.costs:
            return self.costs[key]
        p, q = self.position(source), self.position(target)
        delta = q - p
        distance = float(np.linalg.norm(delta))
        cost = distance
        if self.use_wind and distance > 1e-8:
            wind = (sampled_wind if sampled_wind is not None else
                    np.zeros(3) if self.wind_fun is None else sample_function(self.wind_fun, [(p + q) / 2])[0])
            self.wind_samples[key] = wind
            velocity = self.speed * delta / distance
            watts, thrust = power(velocity, np.zeros(3), wind)
            if (not np.isfinite(watts) or watts < 0 or np.linalg.norm(velocity - wind) > self.cfg["uav"]["max_airspeed_m_s"]
                    or thrust > self.cfg["uav"]["max_thrust_N"]):
                cost = float("inf")
            else:
                cost = float(watts) * distance / self.speed
        self.costs[key] = cost
        return cost

    def heuristic(self, source, target):
        # The power model has no established strictly positive global lower
        # bound under arbitrary winds; zero is the admissible energy heuristic.
        return 0.0 if self.use_wind else float(np.linalg.norm(self.position(source) - self.position(target)))


class DStarLite:
    """Persistent backward g/rhs search with changed directed-edge repair.

    Uses h=0 (an admissible energy heuristic); the D* Lite km increment is
    consequently also zero. A fresh search is never substituted for a repair.
    """
    def __init__(self, grid, start, goal, wind_fun, cfg, cruise_speed=10.0):
        self.graph = GridGraph(grid, start, goal, wind_fun, cfg, True, cruise_speed)
        self.g, self.rhs = {}, {self.graph.goal: 0.0}
        self.queue, self.pending = [], {}
        self.expanded_total = 0
        self.push(self.graph.goal)

    def key(self, node):
        value = min(self.g.get(node, np.inf), self.rhs.get(node, np.inf))
        return (value, value)

    def push(self, node):
        self.pending.pop(node, None)
        if self.g.get(node, np.inf) != self.rhs.get(node, np.inf):
            key = self.key(node)
            self.pending[node] = key
            heapq.heappush(self.queue, (key, node))

    def update_vertex(self, node):
        if node != self.graph.goal:
            self.rhs[node] = min((self.graph.cost(node, v) + self.g.get(v, np.inf)
                                  for v in self.graph.neighbors(node)), default=np.inf)
        self.push(node)

    def update(self, wind_fun, start=None):
        affected, changed = set(), 0
        if start is not None and not np.allclose(start, self.graph.position(self.graph.start)):
            affected.update(self.graph.attachments[self.graph.start])
            old_start = self.graph.positions[self.graph.start]
            self.graph.positions[self.graph.start] = np.asarray(start, float)
            try:
                self.graph._attach(self.graph.start)
            except ValueError:
                self.graph.positions[self.graph.start] = old_start
                raise
            affected.update(self.graph.attachments[self.graph.start])
            affected.add(self.graph.start)
            for edge in list(self.graph.costs):
                if self.graph.start in edge:
                    del self.graph.costs[edge]
                    self.graph.wind_samples.pop(edge, None)
        self.graph.wind_fun = wind_fun
        # All previously evaluated edges can affect the current shortest-path
        # tree. Compare those costs; untouched edges remain lazy.
        edges = list(self.graph.wind_samples)
        mids = np.array([(self.graph.position(u) + self.graph.position(v)) / 2 for u, v in edges])
        winds = (np.zeros_like(mids) if wind_fun is None else sample_function(wind_fun, mids)) if edges else []
        for (u, v), wind in zip(edges, winds):
            if np.allclose(wind, self.graph.wind_samples[u, v], rtol=1e-10, atol=1e-10):
                continue
            value = self.graph.costs.pop((u, v))
            current = self.graph.cost(u, v, sampled_wind=wind)
            if not np.isclose(current, value, rtol=1e-10, atol=1e-10):
                affected.add(u)
                changed += 1
        for node in affected:
            self.update_vertex(node)
        return changed

    def path(self):
        start, goal = self.graph.start, self.graph.goal
        count, limit = 0, int(self.graph.cfg["planner"].get("graph_max_expansions", 2000000))
        while self.queue:
            key, u = self.queue[0]
            if self.pending.get(u) != key:
                heapq.heappop(self.queue)
                continue
            if key >= self.key(start) and self.rhs.get(start, np.inf) == self.g.get(start, np.inf):
                break
            heapq.heappop(self.queue)
            del self.pending[u]
            if self.g.get(u, np.inf) > self.rhs.get(u, np.inf):
                self.g[u] = self.rhs[u]
                for pred in self.graph.neighbors(u):
                    self.update_vertex(pred)
            else:
                self.g[u] = np.inf
                self.update_vertex(u)
                for pred in self.graph.neighbors(u):
                    self.update_vertex(pred)
            count += 1
            if count >= limit:
                return None, {"success": False, "status": "expansion_limit", "expanded_nodes": count}
        self.expanded_total += count
        info = dict(expanded_nodes=count, expanded_total=self.expanded_total)
        if not np.isfinite(self.g.get(start, np.inf)):
            return None, dict(info, success=False, status="dstar_lite_no_path")
        nodes, seen = [start], {start}
        while nodes[-1] != goal:
            u = nodes[-1]
            options = [(self.graph.cost(u, v) + self.g.get(v, np.inf), v)
                       for v in self.graph.neighbors(u) if v not in seen]
            value, v = min(options, default=(np.inf, None))
            if not np.isfinite(value):
                return None, dict(info, success=False, status="dstar_lite_no_path")
            nodes.append(v)
            seen.add(v)
        return np.array([self.graph.position(n) for n in nodes]), dict(info, success=True, status="dstar_lite_converged")


def grid_graph_search(grid, start_local, goal_local, wind_fun, cfg, algorithm="astar_wind",
                      cruise_speed=None, state=None):
    started = time.perf_counter()
    speed = float(cfg["planner"].get("cruise_speed_m_s", 10.0) if cruise_speed is None else cruise_speed)
    if algorithm not in ("dijkstra", "astar", "astar_wind", "dstar_lite"):
        raise ValueError(f"unknown graph algorithm: {algorithm}")
    if algorithm == "dstar_lite":
        search = state if state is not None else DStarLite(grid, start_local, goal_local, wind_fun, cfg, speed)
        changed = search.update(wind_fun, start_local) if state is not None else 0
        waypoints, info = search.path()
        info.update(changed_edges=changed, incremental=state is not None)
    else:
        graph = GridGraph(grid, start_local, goal_local, wind_fun, cfg, algorithm == "astar_wind", speed)
        scores, parent, queue = {graph.start: 0.}, {}, [(0., 0., graph.start)]
        count, found = 0, False
        while queue:
            _, score, u = heapq.heappop(queue)
            if score > scores[u]:
                continue
            count += 1
            if u == graph.goal:
                found = True
                break
            if count >= cfg["planner"].get("graph_max_expansions", 2000000):
                break
            for v in graph.neighbors(u):
                candidate = score + graph.cost(u, v)
                if candidate < scores.get(v, np.inf):
                    scores[v], parent[v] = candidate, u
                    h = 0 if algorithm == "dijkstra" else graph.heuristic(v, graph.goal)
                    heapq.heappush(queue, (candidate + h, candidate, v))
        info = dict(success=found, expanded_nodes=count, status=f"{algorithm}_{'converged' if found else 'no_path'}",
                    graph_cost=scores.get(graph.goal), energy_heuristic="zero_admissible" if graph.use_wind else None)
        waypoints = None
        if found:
            chain = [graph.goal]
            while chain[-1] != graph.start:
                chain.append(parent[chain[-1]])
            waypoints = np.array([graph.position(u) for u in chain[::-1]])
    trajectory = None if waypoints is None else _waypoints_to_trajectory(waypoints, wind_fun, cfg, speed)
    info.update(seconds=time.perf_counter() - started,
                corridor_nodes=0 if waypoints is None else len(waypoints))
    return trajectory, info


# Kept here as the public baseline API; optimal-control implementation is separate.
from .control_baselines import ilqr_optimize, mpc_optimize  # noqa: E402
