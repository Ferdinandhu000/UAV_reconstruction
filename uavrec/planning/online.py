"""Optional classical replanning with executed UAV measurements."""
import copy
import time
import numpy as np
from ..wind.model import load_checkpoint
from ..wind.history import causal_history, flight_history
from ..wind.predict import predict_case
from .grid import local_to_world
from .interpolants import build_wind_function, sample_function
from .optimizer import optimize
from .trajectory import Trajectory
from .energy import evaluate
from .planner import validate_trajectory


class SparseUpdater:
    def __init__(self, checkpoint, cfg, device):
        self.model, self.state = load_checkpoint(checkpoint, device, cfg)
        if self.model.mode not in ("sparse_uav", "set", "time"):
            raise ValueError("online assimilation requires a UAV-only checkpoint")
        self.cfg = copy.deepcopy(cfg)
        for section in ("sparse", "deeponet", "dataset"):
            self.cfg[section] = self.state["config"].get(section, cfg[section])
        self.device = device

    def update(self, case, history, decision_time):
        if self.model.mode in ("set", "time"):
            return predict_case(self.model, case, self.cfg, self.device,
                                observations=history, decision_time=decision_time)
        history = causal_history(history, decision_time, self.cfg["deeponet"]["history_limit"])
        scale = self.cfg["mission"]["wind_speed_m_s"] / self.cfg["dataset"]["reference_speed_m_s"]
        return predict_case(self.model, case, self.cfg, self.device, history["uav_xyz"], history["uav_uvw"] / scale)


def remaining_trajectory(trajectory, offset):
    ts = np.r_[offset, trajectory.time_s[trajectory.time_s > offset+1e-7]]
    if len(ts) < 2:
        raise ValueError("no remaining trajectory")
    p, v, a = trajectory.sample(ts)
    return Trajectory(ts-offset, p, v, a)


def run_online(planner, initial, updater, cfg, seed=0):
    """Ideal tracking in a steady (possibly scaled) CFD field, with causal sensing.

    If reoptimization fails, continue the previous plan and report the failure.
    Never use CFD energy or future measurements to choose replacement candidates.
    """
    rng = np.random.default_rng(seed)
    ocfg = cfg["online"]
    algorithm = ocfg.get("planner", "rrt_ipopt")
    graph_state = None
    if algorithm == "dstar_lite":
        from .baselines import DStarLite
        graph_state = DStarLite(planner.grid, initial.position[0], initial.position[-1],
                                planner.wind_fun["ours"], cfg, cfg["planner"].get("cruise_speed_m_s", 10.))
        graph_state.path()
    if min(ocfg["replan_every_s"], ocfg["measure_every_s"]) <= 0:
        raise ValueError("measurement/replan intervals must be positive")
    elapsed, next_measure = 0.0, ocfg["measure_every_s"]
    current = initial
    observations, observed_values, measurement_times = [], [], []
    segments, history = [], []
    total_energy, reached = 0.0, False
    failure = None
    for cycle in range(ocfg["max_replans"]+1):
        run_until = min(current.duration, ocfg["replan_every_s"])
        if elapsed+run_until > cfg["uav"]["max_duration_s"]:
            failure = "maximum total mission duration reached"
            break
        # Refuse to count infeasible truth dynamics as a successful flight.
        truth = evaluate(current, planner.cfd_query, end_s=run_until)
        if (truth["max_airspeed_m_s"] > cfg["uav"]["max_airspeed_m_s"]+0.01 or
                truth["max_thrust_N"] > cfg["uav"]["max_thrust_N"]+0.01):
            failure = "executed segment infeasible in CFD wind under ideal tracking"
            break
        end_global = elapsed+run_until
        while next_measure <= end_global+1e-8:
            p, _, _ = current.sample([next_measure-elapsed])
            world = local_to_world(p, planner.grid.origin)[0]
            value = planner.cfd_world(world[None])[0]
            value += rng.normal(0, ocfg["measurement_noise_m_s"], 3)
            observations.append(world)
            observed_values.append(value)
            measurement_times.append(next_measure)
            next_measure += ocfg["measure_every_s"]
        # Save actual executed samples and integrate only the executed interval.
        times = np.linspace(0, run_until, max(2, int(np.ceil(run_until/0.5))+1))
        pp, vv, aa = current.sample(times)
        segments.append(dict(time_s=elapsed+times, position=pp, velocity=vv, acceleration=aa))
        total_energy += truth["energy_J"]
        elapsed = end_global
        if current.duration-run_until <= 1e-6:
            reached = True
            break
        if cycle >= ocfg["max_replans"]:
            failure = "maximum replan cycles reached before arrival"
            break
        remainder = remaining_trajectory(current, run_until)
        if not observations:
            current = remainder
            continue
        update_start = time.perf_counter()
        log = flight_history(zip(observations, observed_values, measurement_times))
        predicted = updater.update(planner.case, log, elapsed)
        field = planner.grid.regrid(predicted, planner.scale)
        _, wind_fun = build_wind_function(planner.grid, field)
        update_seconds = time.perf_counter()-update_start
        solve_cfg = copy.deepcopy(cfg)
        solve_cfg["planner"]["ipopt_max_iter"] = ocfg["ipopt_max_iter"]
        try:
            if algorithm in ("ilqr", "mpc"):
                from .baselines import ilqr_optimize, mpc_optimize
                if algorithm == "ilqr":
                    trajectory, info = ilqr_optimize(planner.grid, remainder, wind_fun, solve_cfg)
                else:
                    trajectory, info = mpc_optimize(planner.grid, remainder, wind_fun, solve_cfg)
            else:
                path, graph_info = remainder.position, None
                if algorithm in ("dijkstra", "astar", "astar_wind", "dstar_lite", "astar_ipopt"):
                    from .baselines import grid_graph_search
                    candidate, graph_info = grid_graph_search(planner.grid, remainder.position[0], remainder.position[-1],
                                                              wind_fun, solve_cfg,
                                                              "astar_wind" if algorithm == "astar_ipopt" else algorithm,
                                                              state=graph_state)
                    path = None if candidate is None else candidate.position
                if path is None:
                    trajectory, info = None, dict(success=False, graph=graph_info, status="graph_no_path")
                else:
                    # Preserve the measured p/v/a at the handoff. Graph replan is
                    # followed by explicit IPOPT refinement, recorded as a hybrid.
                    from .trajectory import resample_path
                    if graph_info is not None:
                        path = resample_path(path, cfg["planner"]["resample_m"])
                    trajectory, info = optimize(planner.grid, path, wind_fun, solve_cfg,
                                                initial_velocity=remainder.velocity[0],
                                                initial_acceleration=remainder.acceleration[0], warm_start=remainder)
                    if graph_info is not None:
                        info.update(graph=graph_info, trajectory_refinement="ipopt_measured_initial_state")
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
            trajectory, info = None, dict(success=False, status="replan_error", error=str(exc))
        own_query = lambda p: sample_function(wind_fun, p)
        accepted = False
        if trajectory is not None:
            try:
                check = validate_trajectory(trajectory, planner.grid, own_query, cfg)
                accepted = check["feasible"]
            except ValueError as exc:
                info["validation_error"] = str(exc)
        current = trajectory if accepted else remainder
        # Offline diagnostic only: never fed back to the update or selection.
        diagnostic_p, _, _ = current.sample(np.linspace(0, min(60, current.duration), 64))
        error = own_query(diagnostic_p)-planner.cfd_query(diagnostic_p)
        history.append(dict(time_s=elapsed, observations=len(observations),
                            latest_observation_time_s=measurement_times[-1] if measurement_times else None,
                            update_seconds=update_seconds, optimizer=info, accepted=accepted,
                            forward_route_rmse_m_s=float(np.sqrt(np.mean(error**2)))))
    executed = {}
    for key in ("time_s", "position", "velocity", "acceleration"):
        if segments:
            executed[key] = np.concatenate([s[key] if i == 0 else s[key][1:] for i, s in enumerate(segments)])
        else:
            executed[key] = np.empty((0,)) if key == "time_s" else np.empty((0, 3))
    result = dict(case=planner.case.id, planner=algorithm, reached_goal=reached,
                  failure=failure, energy_cfd_J=total_energy, duration_s=elapsed,
                  history=history, observations=len(observations),
                  measurement_times_s=measurement_times, ideal_tracking=True,
                  scaled_cfd_assumption=bool(planner.scale != 1),
                  latency_model="synchronous updates; compute delays recorded but no flight-time delay model")
    executed.update(flight_history(zip(observations, observed_values, measurement_times)))
    return executed, result
