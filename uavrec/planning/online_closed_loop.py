"""Unified fair closed-loop online replanning benchmark powered by U3DWind Task-2 baselines.

Every planner executes inside the exact same NavigationEnv simulator with identical:
  - start/goal mission list and ground-truth CFD aerodynamics/constraints,
  - causal noisy onboard wind sensing every `measure_every_s` along executed flight,
  - real-time neural-operator wind field updates (except wind-agnostic / static / oracle baselines).

Classical, sampling, MPC, and robust baselines strictly port the algorithms from
`U3DWind-Benchmark-main/models/task2_planners/`, adapted onto mountain corridors via
`uavrec.planning.u3dwind.MountainVoxelAdapter`.
"""
import time

import numpy as np

from .env import NavigationEnv, bounded
from .u3dwind import (
    MountainVoxelAdapter,
    _astar_on_grid,
    _dijkstra_on_grid,
    _mpc_step,
    _risk_mpc_step,
    _worst_case_on_grid,
    astar_wind_plan,
    dstar_lite_replan_distance,
    dstar_lite_step_plan,
    informed_rrtstar_plan,
)

PLANNER_METHODS = (
    "dijkstra",
    "astar",
    "static_astar_wind",
    "online_astar_wind",
    "online_dstar_lite",
    "online_informed_rrtstar",
    "online_mpc",
    "online_risk_averse_mpc",
    "online_worst_case_robust",
    "online_ppo",
    "oracle_astar_wind",
)


def _track_waypoints_action(env: NavigationEnv, waypoints: np.ndarray, wind_est: np.ndarray | None,
                            cruise_speed: float = 10.0, lookahead_m: float = 95.0):
    """Map current 3D polyline path (or local target) to a NavigationEnv [-1, 1]^3 velocity action."""
    pos = env.position
    goal = env.goal
    if waypoints is None or len(waypoints) < 2:
        target = goal
    else:
        dists = np.linalg.norm(waypoints - pos[None, :], axis=1)
        nearest = int(np.argmin(dists))
        target = waypoints[-1]
        accum = 0.0
        for i in range(nearest, len(waypoints) - 1):
            seg = waypoints[i + 1] - waypoints[i]
            seg_len = float(np.linalg.norm(seg))
            if accum + seg_len >= lookahead_m and seg_len > 1e-6:
                frac = (lookahead_m - accum) / seg_len
                target = waypoints[i] + frac * seg
                break
            accum += seg_len

    delta = target - pos
    dist = float(np.linalg.norm(delta))
    max_v = float(env.settings["max_groundspeed_m_s"])
    speed = min(cruise_speed, max_v, max(3.5, dist / max(env.settings["control_dt_s"], 1.0)))
    desired_v = (delta / max(dist, 1e-8)) * speed

    # Altitude safety shaping using static terrain DEM (always known to all planners).
    c = env.cfg["constraints"]
    min_agl = max(c["clearance_m"] or 0.0, c["agl_min_m"] or 0.0)
    max_agl = c["agl_max_m"] if c["agl_max_m"] is not None else 250.0
    agl_now = float(env.clearance(pos[None, :])[0])
    next_xy = pos[:2] + desired_v[:2] * env.settings["control_dt_s"]
    g_next = float(env.truth.support.ground(next_xy[0], next_xy[1]))
    if np.isfinite(g_next):
        pred_agl = (pos[2] + desired_v[2] * env.settings["control_dt_s"]) - g_next
        if pred_agl < min_agl + 12.0:
            desired_v[2] = max(desired_v[2], (g_next + min_agl + 18.0 - pos[2]) / env.settings["control_dt_s"])
        elif pred_agl > max_agl - 12.0:
            desired_v[2] = min(desired_v[2], (g_next + max_agl - 18.0 - pos[2]) / env.settings["control_dt_s"])
    elif np.isfinite(agl_now) and agl_now < min_agl + 12.0:
        desired_v[2] = max(desired_v[2], 3.0)

    # Wind-aware airspeed guard: strictly inactive for wind-agnostic planners (dijkstra, astar).
    if wind_est is not None:
        safe_air = float(env.cfg["uav"]["max_airspeed_m_s"]) * 0.90
        va = desired_v - wind_est
        va_norm = float(np.linalg.norm(va))
        if va_norm > safe_air and va_norm > 1e-8:
            desired_v = wind_est + va * (safe_air / va_norm)

    desired_v = bounded(desired_v, max_v)
    local_v = env.frame() @ desired_v
    return np.clip(local_v / max_v, -1.0, 1.0).astype(np.float32)


def _plan_u3dwind_global(method: str, adapter: MountainVoxelAdapter, cur_world: np.ndarray,
                         cfg: dict, seed: int, is_initial: bool) -> tuple[np.ndarray | None, dict]:
    p_s = adapter.to_local(cur_world)
    p_e = adapter.to_local(adapter.goal_world)
    pl_cfg = cfg["planner"]
    if method == "dijkstra":
        path_l, info = _dijkstra_on_grid(adapter.case, p_s, p_e, bbox_pad_m=float(pl_cfg.get("dijkstra_pad_m", 2000.0)))
    elif method == "astar":
        path_l, info = _astar_on_grid(adapter.case, p_s, p_e, wind_aware=False)
    elif method in ("static_astar_wind", "online_astar_wind", "oracle_astar_wind"):
        path_l, info = astar_wind_plan(adapter.case, p_s, p_e)
    elif method == "online_dstar_lite":
        path_l, info = dstar_lite_step_plan(adapter.case, p_s, p_e)
    elif method == "online_informed_rrtstar":
        n_samp = int(pl_cfg.get("rrtstar_samples", 1500) if is_initial else pl_cfg.get("rrtstar_online_samples", 900))
        step_m = float(pl_cfg.get("rrtstar_step_m", 120.0))
        path_l, info = informed_rrtstar_plan(adapter.case, p_s, p_e, n_samples=n_samp, step=step_m, goal_bias=0.15, seed=seed)
        if not info["success"] and is_initial:
            # One higher-budget retry on initial plan before giving up.
            path_l, info = informed_rrtstar_plan(
                adapter.case, p_s, p_e, n_samples=max(n_samp, 2200), step=step_m, goal_bias=0.18, seed=seed + 1009
            )
    elif method == "online_worst_case_robust":
        rho = float(pl_cfg.get("robust_rho_m_s", 1.5))
        path_l, info = _worst_case_on_grid(adapter.case, p_s, p_e, rho=rho)
    else:
        raise ValueError(f"not a global U3DWind planner: {method}")

    if not info.get("success", False) or path_l is None or len(path_l) < 2:
        return None, info
    return adapter.path_to_world(path_l), info


def run_closed_loop_mission(method: str, mission: dict, truth_wind, est_wind, cfg: dict,
                            policy=None, replan_every_s: float = 25.0,
                            xy_step_m: float = 100.0, return_trace: bool = False):
    """Execute one mission inside NavigationEnv with any supported planner method."""
    if method not in PLANNER_METHODS:
        raise ValueError(f"unknown planner method: {method}. Valid: {PLANNER_METHODS}")
    if method == "online_ppo" and policy is None:
        raise ValueError("online_ppo requires a trained SB3 PPO policy")

    active_wind = truth_wind if method == "oracle_astar_wind" else est_wind
    env_cfg = cfg
    if method == "online_ppo":
        from .ppo import _align_env_cfg_for_policy
        env_cfg = _align_env_cfg_for_policy(cfg, policy)

    env = NavigationEnv(env_cfg, lambda *_: (mission, truth_wind, active_wind), (method,))
    t_wall0 = time.perf_counter()
    obs, _ = env.reset(seed=mission["noise_seed"])

    plan_time_s = 0.0
    wind_update_s = 0.0
    replan_count = 0
    expanded_total = 0
    changed_voxels_total = 0

    if method == "online_ppo":
        while True:
            t_p = time.perf_counter()
            action, _ = policy.predict(obs, deterministic=True)
            plan_time_s += time.perf_counter() - t_p
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    else:
        pl_cfg = cfg["planner"]
        dx_m = float(pl_cfg.get("voxel_dx_m", xy_step_m))
        dz_m = float(pl_cfg.get("voxel_dz_m", 30.0))
        adapter = MountainVoxelAdapter(
            ground=truth_wind.support.ground,
            top_z=truth_wind.support.top,
            start_world=mission["start"],
            goal_world=mission["goal"],
            cfg=cfg,
            dx_m=dx_m,
            dz_m=dz_m,
        )
        uses_wind = method not in ("dijkstra", "astar")
        online_wind_updates = method not in ("dijkstra", "astar", "static_astar_wind", "oracle_astar_wind")
        is_mpc = method in ("online_mpc", "online_risk_averse_mpc")
        cruise = float(pl_cfg.get("cruise_speed_m_s", 10.0))

        # Initial wind refresh at t=0 (empty history for learned methods => B(x); full CFD for oracle).
        if uses_wind:
            dt_w, _ = adapter.refresh_wind(active_wind, env.history, 0.0)
            wind_update_s += dt_w

        if is_mpc:
            mpc_rng = np.random.default_rng(mission["noise_seed"])
            next_wind_refresh = float(replan_every_s)
            horizon = int(pl_cfg.get("u3d_mpc_horizon", 5))
            n_cand = int(pl_cfg.get("u3d_mpc_candidates", 24))
            step_m = float(pl_cfg.get("u3d_mpc_step_m", 45.0))
            n_scen = int(pl_cfg.get("risk_mpc_scenarios", 8))
            alpha = float(pl_cfg.get("risk_mpc_alpha", 0.9))
            sigma_w = float(pl_cfg.get("risk_mpc_sigma_w", 1.2))
            ell = float(pl_cfg.get("risk_mpc_ell", 3.0))

            while True:
                if env.elapsed + 1e-8 >= next_wind_refresh:
                    if len(env.records) > 0:
                        dt_w, chg = adapter.refresh_wind(active_wind, env.history, env.elapsed)
                        wind_update_s += dt_w
                        changed_voxels_total += chg
                    next_wind_refresh += float(replan_every_s)

                cur_local = adapter.to_local(env.position)
                goal_local = adapter.to_local(adapter.goal_world)
                if method == "online_mpc":
                    next_l, dt_p = _mpc_step(
                        adapter.case, cur_local, goal_local,
                        horizon=horizon, n_candidates=n_cand, step_size=step_m, rng=mpc_rng,
                    )
                else:
                    next_l, dt_p = _risk_mpc_step(
                        adapter.case, cur_local, goal_local,
                        horizon=horizon, n_scenarios=n_scen, alpha=alpha, sigma_w=sigma_w, ell=ell,
                        n_candidates=n_cand, step_size=step_m, rng=mpc_rng,
                    )
                plan_time_s += dt_p
                replan_count += 1
                next_world = adapter.to_world(next_l)

                w_now, ok_now = active_wind.query(env.position[None, :], env.history, env.elapsed)
                wind_est_now = w_now[0] if ok_now[0] else None
                action = _track_waypoints_action(
                    env, np.vstack([env.position, next_world]), wind_est_now, cruise_speed=cruise, lookahead_m=step_m
                )
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
        else:
            # Global U3DWind planners (Dijkstra, A*, Static-A*-Wind, Online-A*-Wind, D*-Lite, Informed-RRT*, Robust)
            waypoints, pinfo = _plan_u3dwind_global(method, adapter, env.position, cfg, seed=mission["noise_seed"], is_initial=True)
            plan_time_s += pinfo["plan_seconds"]
            expanded_total += pinfo["expanded_nodes"]
            replan_count += 1
            next_replan_t = float(replan_every_s)
            last_replan_dist = env.distance
            last_replan_t = env.elapsed

            while True:
                do_replan = False
                if method == "online_dstar_lite":
                    # U3DWind progress-triggered replanning (with min/max time guard)
                    prog_thresh = dstar_lite_replan_distance(waypoints, replan_every=0.20, min_dist_m=150.0, max_dist_m=450.0)
                    dist_moved = env.distance - last_replan_dist
                    if (dist_moved >= prog_thresh and env.elapsed - last_replan_t >= 15.0) or (env.elapsed - last_replan_t >= 45.0):
                        do_replan = True
                elif method != "static_astar_wind" and env.elapsed + 1e-8 >= next_replan_t:
                    do_replan = True

                if do_replan:
                    if online_wind_updates and len(env.records) > 0:
                        dt_w, chg = adapter.refresh_wind(active_wind, env.history, env.elapsed)
                        wind_update_s += dt_w
                        changed_voxels_total += chg
                    new_wp, pinfo = _plan_u3dwind_global(
                        method, adapter, env.position, cfg, seed=mission["noise_seed"] + replan_count, is_initial=False
                    )
                    plan_time_s += pinfo["plan_seconds"]
                    expanded_total += pinfo["expanded_nodes"]
                    replan_count += 1
                    if new_wp is not None:
                        waypoints = new_wp
                    last_replan_dist = env.distance
                    last_replan_t = env.elapsed
                    next_replan_t += float(replan_every_s)

                wind_est_now = None
                if uses_wind:
                    q_hist = (
                        env.history
                        if online_wind_updates
                        else {"uav_xyz": np.empty((0, 3)), "uav_uvw": np.empty((0, 3)), "uav_time_s": np.empty((0,))}
                    )
                    w_now, ok_now = active_wind.query(env.position[None, :], q_hist, env.elapsed)
                    if ok_now[0]:
                        wind_est_now = w_now[0]

                action = _track_waypoints_action(env, waypoints, wind_est_now, cruise_speed=cruise)
                obs, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break

    wall_s = time.perf_counter() - t_wall0
    chord_m = float(np.linalg.norm(np.asarray(mission["goal"]) - np.asarray(mission["start"])))
    record = dict(
        mission=mission["id"],
        case=mission["case"],
        method=method,
        arrived=bool(info["arrived"]),
        reason=info["reason"],
        duration_s=float(info["duration_s"]),
        energy_J=float(info["energy_J"]),
        energy_Wh_per_km_chord=float(info["energy_J"]) / max(chord_m * 3.6, 1e-9),
        distance_m=float(info["distance_m"]),
        chord_m=chord_m,
        min_agl_m=float(info["min_agl_m"]),
        max_airspeed_m_s=float(info["max_airspeed_m_s"]),
        max_thrust_N=float(info["max_thrust_N"]),
        observations=int(info["observations"]),
        replans=int(replan_count),
        expanded_nodes=int(expanded_total),
        changed_edges=int(changed_voxels_total),
        plan_seconds=float(plan_time_s),
        wind_update_seconds=float(wind_update_s),
        wall_seconds=float(wall_s),
    )
    if return_trace:
        traj = np.asarray(env.trajectory, dtype=np.float64)
        obs_xyz = np.asarray([r[0] for r in env.records], dtype=np.float64) if env.records else np.empty((0, 3))
        obs_uvw = np.asarray([r[1] for r in env.records], dtype=np.float64) if env.records else np.empty((0, 3))
        obs_t = np.asarray([r[2] for r in env.records], dtype=np.float64) if env.records else np.empty((0,))
        trace = dict(trajectory=traj, obs_xyz=obs_xyz, obs_uvw=obs_uvw, obs_t=obs_t)
        return record, trace
    return record
