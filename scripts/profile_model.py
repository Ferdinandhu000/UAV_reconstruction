"""One bounded GPU training step; no dataset training or source changes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import json
import time
import numpy as np
import torch
from uavrec.paths import load_config
from uavrec.data.cases import get_case
from uavrec.wind.model import WindModel, select_device, VALID_MODES, is_sparse_mode, autocast_dtype

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config")
    p.add_argument("--case", default="chatou-1@22.5")
    p.add_argument("--points", type=int, default=12000)
    p.add_argument("--mode", choices=VALID_MODES, default="static")
    p.add_argument("--inference", action="store_true")
    p.add_argument("--out")
    a = p.parse_args()
    cfg = load_config(a.config)
    device = select_device("cuda")
    torch.set_num_threads(2)
    case = get_case(cfg, a.case)
    ids = np.arange(len(case.x())) if a.points == 0 else np.random.default_rng(0).choice(len(case.x()), a.points, replace=False)
    features = case.x()[ids].astype(np.float32)
    if is_sparse_mode(a.mode):
        # Representative dense features; performance profiling, not an experiment.
        features = np.c_[features, case.y()[ids], np.ones(len(ids))].astype(np.float32)
    model = WindModel(cfg, a.mode).to(device)
    model.set_stats(features.mean(0), np.maximum(features.std(0), 1e-6), case.y().mean(0), case.y().std(0))
    x = torch.as_tensor(features, device=device)
    y = torch.as_tensor(case.y()[ids], device=device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    dtype = autocast_dtype(device)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=dtype == torch.float16)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.set_grad_enabled(not a.inference):
        with torch.autocast("cuda", dtype=dtype):
            pred = model(x)
        loss = ((pred.float()-y)**2).mean()
        if not a.inference:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    torch.cuda.synchronize()
    report = dict(gpu=torch.cuda.get_device_name(), mode=a.mode, points=len(ids),
                  operation="inference" if a.inference else "training_step",
                  architecture=cfg["model"], seconds=time.perf_counter()-started,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                  loss=float(loss), finite_gradients=all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
