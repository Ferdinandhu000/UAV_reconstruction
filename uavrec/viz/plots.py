import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..planning.grid import local_to_world


def trajectories(grid, paths, output, observations=None, sensors=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].contour(grid.xs, grid.ys, grid.ground2d.T, levels=15, colors="0.65", linewidths=0.5)
    for label, trajectory in paths.items():
        p, _, _ = trajectory.sample(np.linspace(0, trajectory.duration, 500))
        world = local_to_world(p, grid.origin)
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(world, axis=0), axis=1))]
        axes[0].plot(world[:, 0], world[:, 1], label=label)
        axes[1].plot(dist, world[:, 2], label=label)
        axes[1].plot(dist, grid.ground_model(world[:, 0], world[:, 1]), color="0.7", linewidth=0.6)
    if observations is not None and len(observations):
        observations = np.asarray(observations)
        axes[0].scatter(observations[:, 0], observations[:, 1], s=5, c="black", marker="o", label="UAV measurements")
    if sensors is not None and len(sensors):
        sensors = np.asarray(sensors)
        axes[0].scatter(sensors[:, 0], sensors[:, 1], s=25, c="orangered", marker="^", label="Fixed sensors")
    axes[0].set(xlabel="World x (m)", ylabel="World y (m)", title="Terrain and flight routes", aspect="equal")
    axes[1].set(xlabel="Flight distance (m)", ylabel="Dataset z (m)", title="Flight height and terrain")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def online_history(result, output):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    modes = result.get("modes", {result.get("online_mode", "online"): result})
    for name, report in modes.items():
        h = report["history"]
        ax.plot([r["time_s"] for r in h], [r["forward_route_rmse_m_s"] for r in h], "o-", label=name)
    ax.legend()
    ax.set(xlabel="Executed time (s)", ylabel="Forward route RMSE (m/s)", title="Offline diagnostic after sparse updates")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def wind_slice(grid, wind_functions, output, agl_m=60):
    from ..planning.interpolants import sample_function
    x, y = np.meshgrid(grid.xs, grid.ys, indexing="ij")
    z = grid.ground2d+agl_m
    world = np.c_[x.ravel(), y.ravel(), z.ravel()]
    from ..planning.grid import world_to_local
    q = world_to_local(world, grid.origin)
    valid = np.all(q >= 0, axis=1) & np.all(q <= grid.map_upper_local, axis=1)
    safe_q = np.clip(q, 0, grid.map_upper_local)
    fields = {name: sample_function(fun, safe_q) for name, fun in wind_functions.items() if fun is not None}
    columns = len(fields)
    if not columns:
        return
    fig, axes = plt.subplots(1, columns, figsize=(5*columns, 4), squeeze=False)
    speed_max = max(float(np.linalg.norm(w[valid], axis=1).max()) for w in fields.values())
    for ax, (name, w) in zip(axes[0], fields.items()):
        speed = np.linalg.norm(w, axis=1)
        speed[~valid] = np.nan
        mesh = ax.pcolormesh(grid.xs, grid.ys, speed.reshape(x.shape).T, shading="auto", vmin=0, vmax=speed_max)
        ax.set(title=f"{name}: {agl_m:g}m AGL", xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
        fig.colorbar(mesh, ax=ax, label="Wind speed (m/s)")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
