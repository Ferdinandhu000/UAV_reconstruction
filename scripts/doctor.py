"""Read-only environment inventory; does not allocate GPU training memory."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.metadata
import json
import argparse
import torch
from uavrec.paths import load_config, resolve
from uavrec.wind.model import select_device

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    cfg = load_config(args.config)
    from uavrec.models.Patch_solver import Model
    from uavrec.geowind2plan.rrt_path_search import RRTPlanner3DCorridor
    report = dict(python=sys.version, packages={name: importlib.metadata.version(name) for name in
                  ("numpy", "scipy", "torch", "casadi", "timm", "einops", "matplotlib", "pytest")},
                  cuda_available=torch.cuda.is_available(), auto_device=select_device())
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        report["gpu"] = dict(name=torch.cuda.get_device_name(), total_gib=total/2**30, free_gib=free/2**30)
    report["internal_modules"] = {"model": Model.__module__, "rrt": RRTPlanner3DCorridor.__module__}
    report["paths"] = {k: dict(path=str(resolve(v)), exists=resolve(v).exists()) for k, v in cfg["paths"].items()}
    print(json.dumps(report, indent=2))
