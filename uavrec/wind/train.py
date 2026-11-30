"""Training Patch_solver on mountain CFD cases (static or sparse-observation mode).

Laptop-scale defaults: each step uses a random subset of the mesh nodes
(train.points_per_step) and bf16 autocast. On a server set
points_per_step to 0 (= all nodes) and increase epochs.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..data.cases import split_cases
from .model import WindModel, predict, save_checkpoint, STATIC_CHANNELS, is_sparse_mode, autocast_dtype
from .sparse import layout_tracks, measurement_features, sample_from_nodes


def should_preload(cases, policy="auto", max_gib=1.0, max_cases=32):
    """Decide whether to hold train/val arrays in RAM using both count and byte budget."""
    if isinstance(policy, bool):
        est = sum(c.estimated_resident_bytes(STATIC_CHANNELS) for c in cases) / 2**30
        return policy, est
    if policy != "auto":
        raise ValueError("preload_cases must be auto, true, or false")
    if not np.isfinite(max_gib) or max_gib < 0:
        raise ValueError("preload_max_gib must be finite and nonnegative")
    est = sum(c.estimated_resident_bytes(STATIC_CHANNELS) for c in cases) / 2**30
    return (len(cases) <= max_cases and est <= max_gib), est


class TrainCase:
    """Resident arrays or lazy memory maps; release active spatial caches per case."""

    def __init__(self, case, need_tree, preload=True):
        self.id = case.id
        self.case, self.need_tree, self.preload = case, need_tree, preload
        self._resident = {}
        self._mmap = {}
        if preload:
            x_mm = np.load(case.np_dir / "x.npy", mmap_mode="r", allow_pickle=False)
            y_mm = np.load(case.np_dir / "y.npy", mmap_mode="r", allow_pickle=False)
            self._resident["x"] = np.asarray(x_mm[:, :STATIC_CHANNELS], dtype=np.float32)
            self._resident["y"] = np.asarray(y_mm, dtype=np.float32)
            self._resident["z_max"] = float(self._resident["x"][:, 2].max())
            self._resident["ground"] = case.ground
            if need_tree:
                self._resident["tree"] = cKDTree(self._resident["x"][:, :3])
        self.release()

    @property
    def x(self):
        if self.preload:
            return self._resident["x"]
        if "x" not in self._mmap:
            self._mmap["x"] = np.load(self.case.np_dir / "x.npy", mmap_mode="r", allow_pickle=False)[:, :STATIC_CHANNELS]
        return self._mmap["x"]

    @property
    def y(self):
        if self.preload:
            return self._resident["y"]
        if "y" not in self._mmap:
            self._mmap["y"] = np.load(self.case.np_dir / "y.npy", mmap_mode="r", allow_pickle=False)
        return self._mmap["y"]

    @property
    def z_max(self):
        if self.preload:
            return self._resident["z_max"]
        return self.case.z_max()

    @property
    def ground(self):
        return self._resident["ground"] if self.preload else self.case.ground

    @property
    def tree(self):
        if not self.need_tree:
            return None
        if "tree" not in self._resident:
            self._resident["tree"] = cKDTree(self.x[:, :3])
        return self._resident["tree"]

    def release(self):
        self._mmap.clear()
        self.case.release()
        if not self.preload:
            self._resident.clear()
            self.case.__dict__.pop("ground", None)


def sparse_inputs(tc, idx, rng, cfg, layout=None):
    if layout is None:
        layout = layout_tracks(tc.ground, rng, cfg)
    layout = layout[layout[:, 2] <= tc.z_max]
    if not len(layout):
        raise ValueError("no sparse observations inside vertical data extent")
    values = sample_from_nodes(tc.tree, tc.y, layout, cfg["sparse"]["noise_std_m_s"], rng)
    return measurement_features(tc.x[idx, :3], layout, values, cfg).astype(np.float32)


def build_features(tc, idx, mode, rng, cfg, layout=None):
    x = np.asarray(tc.x[idx], dtype=np.float32)
    if is_sparse_mode(mode):
        x = np.concatenate([x, sparse_inputs(tc, idx, rng, cfg, layout)], axis=1)
    return x


def compute_stats(cases, mode, cfg):
    def moments(arrays):
        n, total, squares = 0, 0, 0
        for a in arrays:
            a = np.asarray(a, np.float64)
            n += len(a)
            total = total + a.sum(0)
            squares = squares + (a*a).sum(0)
        mean = total / n
        return mean, np.sqrt(np.maximum(squares/n - mean*mean, 0))
    def blocks(attr):
        for c in cases:
            arr = getattr(c, attr)
            for start in range(0, len(arr), 65536):
                yield arr[start:start+65536]
            c.release()
    mi, si = moments(blocks("x"))
    mean_out, std_out = moments(blocks("y"))
    mean_in, std_in = list(mi), list(si)
    if is_sparse_mode(mode):
        rng = np.random.default_rng(cfg["train"]["seed"])
        def extra_features():
            for tc in cases:
                ids = np.sort(rng.choice(len(tc.x), min(4096, len(tc.x)), replace=False))
                yield sparse_inputs(tc, ids, rng, cfg)
                tc.release()
        ms, ss = moments(extra_features())
        mean_in += list(ms)
        std_in += list(ss)
    return np.array(mean_in), np.array(std_in), mean_out, std_out


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - b) ** 2)))


def validate(model, cases, mode, cfg, device, seed):
    rng = np.random.default_rng(seed)
    scores = []
    for tc in cases:
        try:
            cap = int(cfg["train"]["validation_points"])
            idx = np.arange(len(tc.x)) if cap <= 0 or cap >= len(tc.x) else np.sort(rng.choice(len(tc.x), cap, replace=False))
            layout = None
            if is_sparse_mode(mode):  # fixed, reproducible observation layout for validation
                layout = layout_tracks(tc.ground, np.random.default_rng(seed), cfg)
            feats = build_features(tc, idx, mode, rng, cfg, layout)
            scores.append(rmse(predict(model, feats, device, cfg["train"]["amp"],
                                      cfg["train"]["inference_points"],
                                      cfg["train"].get("inference_context_points", 1024)), tc.y[idx]))
        finally:
            tc.release()
    return float(np.mean(scores))


def train(cfg, mode, out_dir, device="cuda", log=print, resume=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "last.pt").exists() and resume is None:
        raise FileExistsError(f"{out_dir} already has a run; use --resume or a new output directory")
    tcfg = cfg["train"]
    rng = np.random.default_rng(tcfg["seed"])
    torch.manual_seed(tcfg["seed"])

    need_tree = is_sparse_mode(mode)
    raw_train, raw_val = split_cases(cfg, "train"), split_cases(cfg, "validation")
    policy = tcfg.get("preload_cases", "auto")
    max_gib = float(tcfg.get("preload_max_gib", 1.0))
    preload, estimated_gib = should_preload(raw_train + raw_val, policy, max_gib=max_gib)
    train_cases = [TrainCase(c, need_tree, preload) for c in raw_train]
    val_cases = [TrainCase(c, need_tree, preload) for c in raw_val]
    if not train_cases or not val_cases:
        raise ValueError("training and validation splits must both be nonempty")
    log(f"train cases: {[c.id for c in train_cases]}  validation: {[c.id for c in val_cases]}  "
        f"preload={preload} (policy={policy}, est_ram={estimated_gib:.3f}GiB, limit={max_gib:.3f}GiB)")

    model = WindModel(cfg, mode)
    model.set_stats(*compute_stats(train_cases, mode, cfg))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    epochs = int(tcfg["epochs"])
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    steps_per_epoch = math.ceil(len(train_cases) / grad_accum)
    steps = epochs * steps_per_epoch
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr"], total_steps=steps,
                                                final_div_factor=1000.0)
    use_amp = bool(tcfg["amp"]) and device.startswith("cuda")
    amp_dtype = autocast_dtype(device) if use_amp else torch.float16
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:  # PyTorch 2.2 compatibility
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
    n_pts = int(tcfg["points_per_step"])

    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    history, best, first_epoch = [], math.inf, 1
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if "optimizer" not in state or "scheduler" not in state:
            raise ValueError("resume requires last.pt with optimizer/scheduler state, not the inference-only best.pt")
        if state["mode"] != mode or state["config"]["model"] != cfg["model"]:
            raise ValueError("resume mode/model differs from checkpoint")
        if state["config"]["splits"] != cfg["splits"] or state["config"]["sparse"] != cfg["sparse"]:
            raise ValueError("resume splits/sparse feature settings differ")
        if state["config"]["train"]["epochs"] != epochs:
            raise ValueError("OneCycle resume requires the original total epochs; use a new run for a new schedule")
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if device.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best = state["history"], state["best"]
        first_epoch = state["epoch"] + 1
    t0 = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        losses = []
        perm = rng.permutation(len(train_cases))
        for start_c in range(0, len(perm), grad_accum):
            window = perm[start_c:start_c + grad_accum]
            opt.zero_grad(set_to_none=True)
            for ci in window:
                tc = train_cases[ci]
                try:
                    idx = np.arange(len(tc.x)) if n_pts <= 0 or n_pts >= len(tc.x) else \
                        np.sort(rng.choice(len(tc.x), n_pts, replace=False))
                    x = torch.from_numpy(build_features(tc, idx, mode, rng, cfg)).to(device)
                    y = torch.from_numpy(np.asarray(tc.y[idx], dtype=np.float32)).to(device)
                    x_n = (x - model.mean_in) / (model.std_in + 1e-8)
                    y_n = (y - model.mean_out) / (model.std_out + 1e-8)
                    with torch.autocast(device_type=str(device).split(":")[0], dtype=amp_dtype,
                                        enabled=use_amp):
                        out = model.normalized_forward(x_n)
                    if out.shape != y_n.shape or out.shape[1] != 3:
                        raise ValueError("all three velocity components must be supervised")
                    loss = torch.mean((out.float() - y_n) ** 2)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at epoch {epoch} on {tc.id}")
                    backward_loss = loss if len(window) == 1 else (loss / len(window))
                    scaler.scale(backward_loss).backward()
                    losses.append(loss.item())
                finally:
                    tc.release()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["gradient_clip"], error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()
        record = {"epoch": epoch, "train_mse_normalized": float(np.mean(losses)),
                  "seconds": time.perf_counter() - t0}
        if epoch % int(tcfg["val_every"]) == 0 or epoch == epochs:
            model.eval()
            score = validate(model, val_cases, mode, cfg, device, tcfg["seed"] + 1)
            record["val_rmse_m_s"] = score
            if score < best:
                best = score
                save_checkpoint(out_dir / "best.pt", model, cfg, {"epoch": epoch, "val_rmse_m_s": score})
        if device.startswith("cuda"):
            record["peak_cuda_gib"] = torch.cuda.max_memory_allocated() / 2**30
        history.append(record)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        log(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        save_checkpoint(out_dir / "last.pt", model, cfg, {
            "epoch": epoch, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
            "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None,
            "history": history, "best": best})
    summary = {"mode": mode, "parameters": int(n_params), "best_val_rmse_m_s": best,
               "seconds": time.perf_counter() - t0, "points_per_step": n_pts, "epochs": epochs}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
