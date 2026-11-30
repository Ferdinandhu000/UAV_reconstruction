"""iLQR Riccati sweeps and receding-horizon MPC with soft spatial constraints.

State is (position, velocity, acceleration); control is the next acceleration.
First-order hold gives exactly the same cubic segments as Trajectory.sample.
Endpoint projection acts on controls through the linear dynamics, never by
overwriting position/velocity after rollout. Safety is evaluated independently.
"""
import time
import itertools

import casadi as ca
import numpy as np

from .energy import symbolic_power
from .interpolants import build_sdf_function, build_ground_function, height_function, scalar_field
from .trajectory import Trajectory

_ids = itertools.count()


def dynamics_matrices(dt):
    eye = np.eye(3)
    A = np.eye(9)
    A[:3, 3:6], A[:3, 6:9], A[3:6, 6:9] = dt * eye, dt**2 / 3 * eye, dt / 2 * eye
    A[6:9, 6:9] = 0
    B = np.vstack([dt**2 / 6 * eye, dt / 2 * eye, eye])
    return A, B


def rollout(initial, controls, A, B):
    states = [np.asarray(initial, float)]
    for control in controls:
        states.append(A @ states[-1] + B @ control)
    return np.asarray(states)


def _endpoint_projector(A, B, n):
    influence = np.concatenate([np.linalg.matrix_power(A, n - k - 1)[:6] @ B for k in range(n)], axis=1)
    if np.linalg.matrix_rank(influence) < 6:
        raise ValueError("continuous control requires at least two intervals")
    return influence.T @ np.linalg.pinv(influence @ influence.T)


def _cost_function(grid, wind_fun, cfg, dt, barrier_weight):
    x, u = ca.MX.sym("x", 9), ca.MX.sym("u", 3)
    variables = ca.vertcat(x, u)
    sdf, ground = build_sdf_function(grid), build_ground_function(grid)
    height_error = height_function(grid, grid.height_error2d, "control_height_error")
    grid._air()
    support = scalar_field(grid, grid.support.astype(float), "control_support")
    pcfg, limits, constraints = cfg["planner"], cfg["uav"], cfg["constraints"]
    margin = pcfg["safety_margin_m"]
    A, B = dynamics_matrices(dt)
    next_state = ca.DM(A) @ x + ca.DM(B) @ u
    middle = ca.vertcat(x[:3] + x[3:6] * dt / 2 + x[6:9] * dt**2 / 8 + (u - x[6:9]) * dt**2 / 48,
                        x[3:6] + x[6:9] * dt / 2 + (u - x[6:9]) * dt / 8,
                        (x[6:9] + u) / 2)

    def point_cost(state):
        p, v, a = state[:3], state[3:6], state[6:9]
        wind = ca.DM.zeros(3) if wind_fun is None else wind_fun(p)
        watts, thrust = symbolic_power(v, a, wind)
        agl = p[1] - ground(p)
        spatial = [constraints["clearance_m"] + margin - sdf(p),
                   10 * (0.99999 - support(p))]
        if constraints["agl_min_m"] is not None:
            spatial.append(constraints["agl_min_m"] + margin + height_error(p) - agl)
        if constraints["agl_max_m"] is not None:
            spatial.append(agl - constraints["agl_max_m"] + margin + height_error(p))
        if constraints["asl_min_m"] is not None:
            spatial.append(constraints["asl_min_m"] + margin - p[1] - grid.origin[2])
        spatial.extend([-p[d] for d in range(3)])
        spatial.extend([p[d] - grid.map_upper_local[d] for d in range(3)])
        barrier = sum(ca.exp(ca.fmin(15, ca.fmax(-30, value / 5))) for value in spatial)
        dynamic = [ca.sqrt(ca.sumsqr(v - wind) + 1e-9) - limits["max_airspeed_m_s"],
                   ca.sqrt(ca.sumsqr(a) + 1e-9) - limits["max_acceleration_m_s2"],
                   (thrust - limits["max_thrust_N"]) / 5, -watts / 100]
        penalty = sum(ca.fmax(0, value)**2 for value in dynamic)
        return watts + barrier_weight * (barrier + penalty)

    cost = dt / 6 * (point_cost(x) + 4 * point_cost(middle) + point_cost(next_state))
    hessian, gradient = ca.hessian(cost, variables)
    return ca.Function(f"ilqr_cost_{next(_ids)}", [x, u], [cost, gradient, hessian])


def _solve(initial, controls, target, dt, cost_fun, max_iter, terminal_weight=5000):
    A, B = dynamics_matrices(dt)
    projector = _endpoint_projector(A, B, len(controls))

    def project(candidate):
        candidate = np.asarray(candidate, float).copy()
        residual = target[:6] - rollout(initial, candidate, A, B)[-1, :6]
        return candidate + (projector @ residual).reshape(-1, 3)

    def objective(states, inputs):
        values = np.asarray(cost_fun.map(len(inputs))(states[:-1].T, inputs.T)[0]).reshape(-1)
        terminal = states[-1, :6] - target[:6]
        return float(values.sum() + terminal_weight * terminal @ terminal)

    controls = project(controls)
    states = rollout(initial, controls, A, B)
    best = objective(states, controls)
    initial_cost = best
    if not np.isfinite(best):
        raise FloatingPointError("nonfinite initial control objective")
    regularization, accepted, converged = 1e-3, 0, False
    for iteration in range(max_iter):
        _, gradients, hessians = cost_fun.map(len(controls))(states[:-1].T, controls.T)
        gradients = np.asarray(gradients).T
        hessians = np.asarray(hessians)
        Vx, Vxx = np.zeros(9), np.zeros((9, 9))
        Vx[:6] = 2 * terminal_weight * (states[-1, :6] - target[:6])
        Vxx[:6, :6] = 2 * terminal_weight * np.eye(6)
        feedforward, feedback = [], []
        try:
            for k in range(len(controls) - 1, -1, -1):
                grad, hess = gradients[k], hessians[:, 12 * k:12 * (k + 1)]
                Qx, Qu = grad[:9] + A.T @ Vx, grad[9:] + B.T @ Vx
                Qxx = hess[:9, :9] + A.T @ Vxx @ A
                Qux = hess[9:, :9] + B.T @ Vxx @ A
                Quu = hess[9:, 9:] + B.T @ Vxx @ B
                Quu = (Quu + Quu.T) / 2
                shift = max(regularization, regularization - np.linalg.eigvalsh(Quu).min())
                Quu = Quu + shift * np.eye(3)
                step, gain = -np.linalg.solve(Quu, Qu), -np.linalg.solve(Quu, Qux)
                feedforward.append(step)
                feedback.append(gain)
                Vx = Qx + gain.T @ Quu @ step + gain.T @ Qu + Qux.T @ step
                Vxx = Qxx + gain.T @ Quu @ gain + gain.T @ Qux + Qux.T @ gain
                Vxx = (Vxx + Vxx.T) / 2
            feedforward, feedback = feedforward[::-1], feedback[::-1]
        except np.linalg.LinAlgError:
            regularization *= 10
            if regularization > 1e12:
                break
            continue
        improved = False
        for alpha in (1., .5, .25, .1, .03, .01):
            candidate, current = [], initial.copy()
            for k in range(len(controls)):
                control = controls[k] + alpha * feedforward[k] + feedback[k] @ (current - states[k])
                candidate.append(control)
                current = A @ current + B @ control
            candidate = project(candidate)
            trial = rollout(initial, candidate, A, B)
            value = objective(trial, candidate)
            if np.isfinite(value) and value < best - 1e-7:
                reduction = best - value
                states, controls, best = trial, candidate, value
                accepted += 1
                improved = True
                regularization = max(1e-6, regularization / 3)
                converged = reduction < 1e-6 * max(1., abs(best))
                break
        if converged:
            break
        if not improved:
            regularization *= 10
            if regularization > 1e8:
                break
    return states, controls, dict(success=True, iterations=iteration + 1, accepted_steps=accepted,
                                 objective_J=best, initial_objective_J=initial_cost, converged=converged,
                                 endpoint_residual=float(np.linalg.norm(states[-1, :6] - target[:6])))


def _initial_controls(initial_traj, cfg):
    n = int(cfg["planner"].get("control_knots", 25))
    if n < 4:
        raise ValueError("control_knots must be >=4")
    ts = np.linspace(0, initial_traj.duration, n)
    p, v, a = initial_traj.sample(ts)
    states = np.column_stack([p, v, a])
    return ts, states, a[1:]


def ilqr_optimize(grid, initial_traj, wind_fun, cfg, max_iter=None, barrier_weight=None):
    started = time.perf_counter()
    settings = cfg["planner"]
    iterations = int(settings.get("ilqr_max_iter", 35) if max_iter is None else max_iter)
    if iterations < 1:
        raise ValueError("ilqr_max_iter must be positive")
    ts, reference, controls = _initial_controls(initial_traj, cfg)
    dt = ts[1] - ts[0]
    cost = _cost_function(grid, wind_fun, cfg, dt,
                          settings.get("barrier_weight", 250.) if barrier_weight is None else barrier_weight)
    states, _, info = _solve(reference[0], controls, reference[-1], dt, cost, iterations)
    info.update(status="ilqr_finished", seconds=time.perf_counter() - started, algorithm="riccati_ilqr")
    return Trajectory(ts, states[:, :3], states[:, 3:6], states[:, 6:9]), info


def mpc_optimize(grid, initial_traj, wind_fun, cfg):
    """Solve each finite horizon and execute one control before shifting the window."""
    started = time.perf_counter()
    settings = cfg["planner"]
    horizon = int(settings.get("mpc_horizon", 10))
    iterations = int(settings.get("mpc_max_iter", 12))
    if horizon < 3 or iterations < 1:
        raise ValueError("mpc_horizon must be >=3 and mpc_max_iter positive")
    ts, reference, controls = _initial_controls(initial_traj, cfg)
    dt = ts[1] - ts[0]
    A, B = dynamics_matrices(dt)
    # First make the common seed dynamically consistent and endpoint-exact.
    controls += (_endpoint_projector(A, B, len(controls)) @
                 (reference[-1, :6] - rollout(reference[0], controls, A, B)[-1, :6])).reshape(-1, 3)
    reference = rollout(reference[0], controls, A, B)
    cost = _cost_function(grid, wind_fun, cfg, dt, settings.get("barrier_weight", 250.))
    current, executed, windows = reference[0], [reference[0]], []
    k = 0
    while k < len(controls):
        end = min(len(controls), k + horizon)
        if end - k >= 2:
            _, updated, info = _solve(current, controls[k:end], reference[end], dt, cost, iterations)
            controls[k:end] = updated
            windows.append(dict(start_step=k, horizon=end - k, **info))
        current = A @ current + B @ controls[k]
        executed.append(current)
        k += 1
    states = np.asarray(executed)
    return Trajectory(ts, states[:, :3], states[:, 3:6], states[:, 6:9]), dict(
        success=True, status="mpc_finished", seconds=time.perf_counter() - started,
        windows=windows, horizon=horizon,
        endpoint_residual=float(np.linalg.norm(states[-1, :6] - reference[-1, :6])))
