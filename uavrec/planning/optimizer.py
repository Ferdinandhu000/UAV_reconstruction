"""Energy minimization with geometry, AGL, dynamics and measured initial state."""
import time
import casadi as ca
import numpy as np
from .interpolants import build_sdf_function, build_ground_function, scalar_field, height_function
from .energy import symbolic_power
from .trajectory import Trajectory


def optimize(grid, path, wind_fun, cfg, initial_velocity=None, initial_acceleration=None,
             warm_start=None):
    path = np.asarray(path, float)
    n = len(path)
    if n < 2:
        raise ValueError("need at least two initial path nodes")
    opt = ca.Opti()
    p, v, a, dt = opt.variable(3, n), opt.variable(3, n), opt.variable(3, n), opt.variable()
    c, u, settings = cfg["constraints"], cfg["uav"], cfg["planner"]
    margin = settings["safety_margin_m"]
    sdf, ground = build_sdf_function(grid), build_ground_function(grid)
    height_error = height_function(grid, grid.height_error2d, "terrainerror")
    grid._air()
    support = scalar_field(grid, grid.support.astype(float), "support")
    opt.subject_to(opt.bounded(0.05, dt, min(500, u["max_duration_s"]/(n-1))))
    opt.subject_to(p[:, 0] == path[0])
    opt.subject_to(p[:, -1] == path[-1])
    opt.subject_to(v[:, 0] == (np.zeros(3) if initial_velocity is None else initial_velocity))
    opt.subject_to(v[:, -1] == 0)
    if initial_acceleration is not None:
        opt.subject_to(a[:, 0] == initial_acceleration)
    upper = grid.map_upper_local
    for j in range(3):
        opt.subject_to(opt.bounded(0, p[j, :], upper[j]))
    start, goal = path[0], path[-1]
    delta = (goal-start)[[0, 2]]
    alpha = settings["corridor_width"]

    def constraints(pi, vi, ai):
        opt.subject_to(sdf(pi) >= c["clearance_m"]+margin)
        opt.subject_to(support(pi) >= 0.99999)
        agl = pi[1]-ground(pi)
        if c["agl_min_m"] is not None:
            opt.subject_to(agl >= c["agl_min_m"]+margin+height_error(pi))
        if c["agl_max_m"] is not None:
            opt.subject_to(agl <= c["agl_max_m"]-margin-height_error(pi))
        if c["asl_min_m"] is not None:
            opt.subject_to(pi[1]+grid.origin[2] >= c["asl_min_m"]+margin)
        if alpha is not None and np.linalg.norm(delta) > 1e-8:
            cross = (pi[0]-start[0])*delta[1]-(pi[2]-start[2])*delta[0]
            limit = 0.5*alpha*np.linalg.norm(goal-start)*np.linalg.norm(delta)
            opt.subject_to(cross*cross <= limit*limit)
        wind = ca.DM.zeros(3) if wind_fun is None else wind_fun(pi)
        power, thrust = symbolic_power(vi, ai, wind)
        opt.subject_to(ca.sumsqr(vi-wind) <= u["max_airspeed_m_s"]**2)
        opt.subject_to(ca.sumsqr(ai) <= u["max_acceleration_m_s2"]**2)
        opt.subject_to(thrust <= u["max_thrust_N"])
        opt.subject_to(power >= 0)
        return power

    watts = [constraints(p[:, i], v[:, i], a[:, i]) for i in range(n)]
    for i in range(n-1):
        # Exact integration of linearly varying acceleration; the same cubic
        # is used for segment constraints, execution and independent evaluation.
        opt.subject_to(v[:, i+1] == v[:, i]+0.5*(a[:, i]+a[:, i+1])*dt)
        opt.subject_to(p[:, i+1] == p[:, i]+v[:, i]*dt+(a[:, i]/3+a[:, i+1]/6)*dt**2)
        for fraction in np.linspace(0, 1, settings["segment_samples"]+2)[1:-1]:
            s = fraction*dt
            jerk = (a[:, i+1]-a[:, i])/dt
            pi = p[:, i]+v[:, i]*s+a[:, i]*s*s/2+jerk*s**3/6
            vi = v[:, i]+a[:, i]*s+jerk*s*s/2
            constraints(pi, vi, a[:, i]+jerk*s)
    objective = sum(0.5*(watts[i]+watts[i+1])*dt for i in range(n-1))
    opt.minimize(objective/1000)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    dt0 = max(u["initial_time_step_s"], length/(max(1, n-1)*8))
    # Solve the linear kinematic boundary problem instead of starting from
    # inconsistent finite-difference velocities/accelerations on a curved RRT.
    def consistent_guess(step):
        matrix, rhs = np.zeros((2*n, 2*n)), np.zeros((2*n, 3))
        row = 0
        for i in range(n-1):
            matrix[row, i+1], matrix[row, i] = 1, -1
            matrix[row, n+i:n+i+2] = -step/2
            row += 1
            matrix[row, i] = step
            matrix[row, n+i], matrix[row, n+i+1] = step*step/3, step*step/6
            rhs[row] = path[i+1]-path[i]
            row += 1
        matrix[row, 0] = 1
        rhs[row] = 0 if initial_velocity is None else initial_velocity
        matrix[row+1, n-1] = 1
        solution = np.linalg.solve(matrix, rhs)
        return solution[:n], solution[n:]
    guess_v, guess_a = consistent_guess(dt0)
    for _ in range(12):
        if np.linalg.norm(guess_a, axis=1).max() <= u["max_acceleration_m_s2"] and np.linalg.norm(guess_v, axis=1).max() <= u["max_airspeed_m_s"]*0.7:
            break
        dt0 *= 1.3
        guess_v, guess_a = consistent_guess(dt0)
    opt.set_initial(p, path.T)
    opt.set_initial(dt, min(dt0, u["max_duration_s"]/(n-1)))
    opt.set_initial(v, guess_v.T)
    opt.set_initial(a, guess_a.T)
    if warm_start is not None:
        ts = np.linspace(0, warm_start.duration, n)
        pp, vv, aa = warm_start.sample(ts)
        opt.set_initial(p, pp.T)
        opt.set_initial(v, vv.T)
        opt.set_initial(a, aa.T)
        opt.set_initial(dt, warm_start.duration/(n-1))
    opt.solver("ipopt", {"expand": False, "print_time": False},
               {"print_level": 0, "sb": "yes", "max_iter": settings["ipopt_max_iter"],
                "tol": 1e-6, "acceptable_tol": 1e-2, "acceptable_iter": 5,
                "acceptable_constr_viol_tol": 1e-3, "acceptable_obj_change_tol": 1e-4,
                "hessian_approximation": "limited-memory"})
    started = time.perf_counter()
    try:
        sol = opt.solve()
    except RuntimeError:
        try:
            gv = np.asarray(opt.debug.value(opt.g)).reshape(-1)
            lb, ub = np.asarray(opt.debug.value(opt.lbg)).reshape(-1), np.asarray(opt.debug.value(opt.ubg)).reshape(-1)
            violation = float(max(0, np.max(lb-gv), np.max(gv-ub)))
        except RuntimeError:
            violation = None
        return None, {"success": False, "status": opt.stats().get("return_status", "solver_error"),
                      "constraint_violation": violation,
                      "seconds": time.perf_counter()-started}
    stats = sol.stats()
    gval = np.asarray(sol.value(opt.g)).reshape(-1)
    lower, upper_g = np.asarray(sol.value(opt.lbg)).reshape(-1), np.asarray(sol.value(opt.ubg)).reshape(-1)
    violation = float(max(np.max(lower-gval), np.max(gval-upper_g), 0))
    success = bool(stats["success"]) and np.isfinite(gval).all() and violation <= settings["constraint_tolerance"]
    info = dict(success=success, status=stats["return_status"], constraint_violation=violation,
                seconds=time.perf_counter()-started, objective_J=float(sol.value(objective)),
                iterations=stats.get("iter_count"))
    if not success:
        return None, info
    trajectory = Trajectory(np.arange(n)*float(sol.value(dt)), np.asarray(sol.value(p)).T,
                            np.asarray(sol.value(v)).T, np.asarray(sol.value(a)).T)
    return trajectory, info
