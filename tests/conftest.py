import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import numpy as np
from uavrec.paths import load_config
from uavrec.data.geometry import GroundModel


@pytest.fixture
def synthetic():
    class Case:
        id = "synthetic@0.0"
        def points(self):
            return self._x[:, :3]
        def x(self):
            return self._x
        def y(self):
            return np.broadcast_to([0.0, -2.0, 0.1], (len(self._x), 3)).copy()
    case = Case()
    xy = np.stack(np.meshgrid(np.arange(0, 301, 10), np.arange(0, 201, 10), indexing="ij"), -1).reshape(-1, 2)
    h = 5*np.exp(-((xy[:, 0]-150)**2+(xy[:, 1]-100)**2)/3000)
    case.ground = GroundModel(np.column_stack([xy, h]))
    pts = np.concatenate([np.column_stack([xy, h+height]) for height in range(0, 151, 10)])
    case._x = np.column_stack([pts, np.zeros((len(pts), 4))])
    cfg = load_config(overrides={
        "grid": {"spacing_m": [10, 5, 10], "margin_m": 40},
        "mission": {"wind_speed_m_s": 10, "min_distance_m": 100, "max_distance_m": 250, "border_m": 20},
        "constraints": {"agl_min_m": 20, "agl_max_m": 100, "clearance_m": 10},
        "planner": {"rrt_initializations": 1, "rrt_step_m": 70, "rrt_min_step_m": 20,
                    "resample_m": 60, "ipopt_max_iter": 250},
        "online": {"replan_every_s": 5, "measure_every_s": 2, "max_replans": 20}})
    return case, cfg
