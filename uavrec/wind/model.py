"""Self-contained wrapper around the original Patch_solver model.

The vendored network forward only reads ``cfd_data.x``, so a SimpleNamespace replaces the
torch_geometric Data object. Input/output normalisation is stored inside the
wrapper so a checkpoint fully defines raw-features -> m/s.
"""
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from ..models.Patch_solver import Model as PatchModel

STATIC_CHANNELS = 7
VALID_MODES = ("static", "sparse_uav")


def is_sparse_mode(mode):
    if mode not in VALID_MODES:
        raise ValueError(f"unknown training mode: {mode}")
    return mode != "static"


def autocast_dtype(device):
    if str(device).startswith("cuda"):
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        return torch.float16
    return torch.bfloat16


def sparse_channels(cfg):
    return 3 + (1 if cfg["sparse"]["with_distance"] else 0)


def input_channels(mode, cfg):
    return STATIC_CHANNELS + (sparse_channels(cfg) if is_sparse_mode(mode) else 0)


class WindModel(nn.Module):
    """raw features (N, C) -> velocity (N, 3) in m/s at the dataset reference inflow."""

    def __init__(self, cfg, mode="static"):
        super().__init__()

        m = cfg["model"]
        self.mode = mode
        self.in_ch = input_channels(mode, cfg)
        self.net = PatchModel(n_hidden=m["n_hidden"], n_layers=m["n_layers"], space_dim=self.in_ch,
                              fun_dim=0, n_head=m["n_head"], mlp_ratio=m["mlp_ratio"], out_dim=3,
                              slice_num=m["slice_num"], unified_pos=0)
        self.register_buffer("mean_in", torch.zeros(self.in_ch))
        self.register_buffer("std_in", torch.ones(self.in_ch))
        self.register_buffer("mean_out", torch.zeros(3))
        self.register_buffer("std_out", torch.ones(3))

    def set_stats(self, mean_in, std_in, mean_out, std_out):
        for name, value in dict(mean_in=mean_in, std_in=std_in, mean_out=mean_out, std_out=std_out).items():
            getattr(self, name).copy_(torch.as_tensor(np.asarray(value), dtype=torch.float32))

    def normalized_forward(self, x_norm):
        return self.net((SimpleNamespace(x=x_norm), None, None))

    def forward(self, features):
        x = (features - self.mean_in) / (self.std_in + 1e-8)
        out = self.normalized_forward(x)
        return out * self.std_out + self.mean_out

    def encode(self, features):
        """Return physical wind and geometry features in original node order."""
        x = (features - self.mean_in) / (self.std_in + 1e-8)
        out, hidden = self.net((SimpleNamespace(x=x), None, None), return_features=True)
        return out * self.std_out + self.mean_out, hidden


def save_checkpoint(path, model, cfg, extra=None):
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save({"state_dict": model.state_dict(), "mode": model.mode, "config": cfg,
                **(extra or {})}, temporary)
    temporary.replace(path)


def load_checkpoint(path, device="cpu", cfg=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    # Repository locations can change when a checkpoint moves to the server.
    from copy import deepcopy
    model_cfg = deepcopy(state["config"])
    if cfg is not None:
        model_cfg["paths"] = cfg["paths"]
    if state["mode"] in ("set", "time"):
        from .deeponet import UAVDeepONet
        model = UAVDeepONet(model_cfg, state["mode"])
    elif state["mode"] not in VALID_MODES:
        raise ValueError(f"incompatible legacy checkpoint mode {state['mode']!r}; retrain with UAV-only inputs")
    else:
        model = WindModel(model_cfg, state["mode"])
    model.load_state_dict(state["state_dict"])
    if state["mode"] in ("set", "time"):
        model.background_sha256 = state["background_sha256"]
    return model.to(device).eval(), state


@torch.no_grad()
def predict(model, features, device, amp=True, max_points=0, context_points=1024):
    """Predict every node. A positive cap uses approximate, shared-context shards.

    Set max_points=0 on a sufficiently large server for one exact full-cloud
    forward. Shards change attention context and are never labelled exact.
    """
    device = str(device)
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != model.in_ch or not len(features):
        raise ValueError(f"expected nonempty N x {model.in_ch} features")
    if max_points and max_points < 2:
        raise ValueError("inference point cap must be 0 or >=2")
    def forward(f):
        x = torch.as_tensor(f, device=device)
        dtype = autocast_dtype(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=dtype,
                            enabled=amp and device.startswith("cuda")):
            out = model(x)
        result = out.float().cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite wind prediction")
        return result
    if not max_points or len(features) <= max_points:
        return forward(features)
    context_n = min(context_points, max_points // 4)
    context = np.linspace(0, len(features) - 1, context_n, dtype=int)
    step = max_points - context_n
    output = np.empty((len(features), 3), dtype=np.float32)
    for start in range(0, len(features), step):
        stop = min(start + step, len(features))
        ids = np.r_[np.arange(start, stop), context]
        output[start:stop] = forward(features[ids])[:stop-start]
    if not np.isfinite(output).all():
        raise FloatingPointError("nonfinite wind prediction")
    return output


def select_device(request="auto", min_free_gib=1.0):
    if request == "cpu":
        return request
    if not torch.cuda.is_available():
        if request != "auto":
            raise RuntimeError("CUDA requested but unavailable")
        return "cpu"
    target = "cuda:0" if request in ("auto", "cuda") else request
    free, _ = torch.cuda.mem_get_info(torch.device(target))
    if free < min_free_gib * 2**30:
        if request == "auto":
            return "cpu"
        raise RuntimeError(f"{target}: only {free / 2**30:.2f} GiB free; another process may own the GPU")
    return target
