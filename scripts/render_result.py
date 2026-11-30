"""Render saved trajectories/measurements without re-running optimization."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import numpy as np
from uavrec.paths import load_config
from uavrec.data.cases import get_case
from uavrec.planning.planner import Planner
from uavrec.planning.trajectory import Trajectory
from uavrec.viz.plots import trajectories, wind_slice

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report")
    p.add_argument("--prediction")
    a = p.parse_args()
    path = Path(a.report)
    report = json.loads(path.read_text(encoding="utf-8"))
    cfg = load_config(path.parent/"config.json")
    case = get_case(cfg, report["case"])
    mission = report["mission"]
    predicted = np.load(a.prediction, allow_pickle=False) if a.prediction else None
    planner = Planner(case, mission["start"], mission["goal"], predicted, cfg)
    paths, observations = {}, None
    if "reached_goal" in report:
        data = np.load(path.with_suffix(".npz"), allow_pickle=False)
        if len(data["time_s"]) > 1:
            paths["online"] = Trajectory(*(data[key] for key in ("time_s", "position", "velocity", "acceleration")))
        observations = data["measurement_world_m"]
    else:
        for method in report["methods"]:
            file = path.with_name(f"{path.stem}_{method}.npz")
            if file.exists():
                data = np.load(file, allow_pickle=False)
                paths[method] = Trajectory(*(data[key] for key in ("time_s", "position", "velocity", "acceleration")))
    if paths:
        trajectories(planner.grid, paths, path.with_name(path.stem+"_routes.png"), observations)
    wind_slice(planner.grid, {k: v for k, v in planner.wind_fun.items() if k in ("cfd", "ours")},
               path.with_name(path.stem+"_wind.png"), cfg["mission"]["start_agl_m"])
    print(f"rendered {path}")
