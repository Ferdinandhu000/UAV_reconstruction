"""CasADi fields, evaluated in local physical metres (x,z,y)."""
import itertools
import casadi as ca
import numpy as np

_ids = itertools.count()


def scalar_field(grid, values, prefix="field", method="linear"):
    axes = [(np.arange(n)*s).tolist() for n, s in zip(grid.shape, grid.spacing)]
    return ca.interpolant(f"{prefix}_{next(_ids)}", method, axes,
                          np.asarray(values, float).ravel(order="F").tolist())


def build_wind_function(grid, wind_grid, cfg=None):
    p = ca.MX.sym("p", 3)
    method = (cfg or grid.cfg)["grid"]["wind_interpolation"]
    if method != "linear":
        raise ValueError("this planner supports linear wind interpolation")
    components = [scalar_field(grid, wind_grid[..., i], "wind", method)(p) for i in range(3)]
    return build_sdf_function(grid), ca.Function(f"wind_{next(_ids)}", [p], [ca.vertcat(*components)])


def build_sdf_function(grid, cfg=None):
    return scalar_field(grid, grid.sdf, "sdf")


def build_ground_function(grid):
    return height_function(grid, grid.ground2d-grid.origin[2], "ground")


def height_function(grid, values, prefix="height"):
    axes = [(np.arange(grid.shape[i])*grid.spacing[i]).tolist() for i in (0, 2)]
    lin = ca.interpolant(f"{prefix}_{next(_ids)}", "linear", axes,
                         np.asarray(values).ravel(order="F").tolist())
    p = ca.MX.sym("p", 3)
    return ca.Function(f"groundfun_{next(_ids)}", [p], [lin(ca.vertcat(p[0], p[2]))])


def sample_function(fun, positions):
    p = np.asarray(positions, float).reshape(-1, 3)
    return np.asarray(fun(p.T)).T
