"""Geometry-only cache and shared probe adapter for UAV DeepONet."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from .model import autocast_dtype
from .history import causal_history


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def geometry_cache(background, case, cfg, device, directory, background_hash):
    """Only geometry is read. Metadata commits atomically after both arrays."""
    directory = Path(directory) / case.id
    directory.mkdir(parents=True, exist_ok=True)
    features = case.x(mmap_mode="r")
    cap = int(cfg["train"]["inference_points"])
    if cap < 0 or cap == 1:
        raise ValueError("inference_points must be 0 or >=2")
    context_n = min(int(cfg["train"]["inference_context_points"]), cap // 4) if cap else 0
    signature = dict(background_sha256=background_hash,
                     geometry_sha256=file_hash(case.np_dir / "x.npy"),
                     cap=cap, context_points=context_n, cache_version=2)
    metadata = directory / "metadata.json"
    paths = {key: directory / (key + ".npy") for key in ("hidden", "background")}
    if metadata.exists() and json.loads(metadata.read_text()) == signature and all(p.exists() for p in paths.values()):
        return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}
    # Invalidate before touching arrays, including on an interrupted rebuild.
    metadata.unlink(missing_ok=True)
    background.eval()
    step = cap - context_n if cap and len(features) > cap else len(features)
    context = np.linspace(0, len(features) - 1, context_n, dtype=int)
    temps = {key: path.with_suffix(".tmp") for key, path in paths.items()}
    wind = np.lib.format.open_memmap(temps["background"], "w+", dtype=np.float32, shape=(len(features), 3))
    hidden = np.lib.format.open_memmap(temps["hidden"], "w+", dtype=np.float16,
                                       shape=(len(features), background.net.n_hidden))
    for start in range(0, len(features), step):
        stop = min(start + step, len(features))
        ids = np.arange(start, stop)
        if step < len(features):
            ids = np.r_[ids, context]
        values = torch.as_tensor(features[ids], dtype=torch.float32, device=device)
        with torch.autocast(device_type=str(device).split(":")[0], dtype=autocast_dtype(device),
                            enabled=cfg["train"]["amp"] and str(device).startswith("cuda")):
            out, representation = background.encode(values)
        wind[start:stop] = out[:stop-start].float().cpu().numpy()
        hidden[start:stop] = representation[:stop-start].float().cpu().numpy()
        if not np.isfinite(wind[start:stop]).all() or not np.isfinite(hidden[start:stop]).all():
            raise FloatingPointError("nonfinite background wind/features")
    wind.flush()
    hidden.flush()
    del wind, hidden
    for key, path in paths.items():
        temps[key].replace(path)
    temporary = metadata.with_suffix(".tmp")
    temporary.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    temporary.replace(metadata)
    return {key: np.load(path, mmap_mode="r") for key, path in paths.items()}


class _LazyField:
    """Array-like slice/index view backed by OnTheFlyGeometryCache."""

    def __init__(self, cache, kind):
        self.cache = cache
        self.kind = kind

    def __len__(self):
        return len(self.cache.geometry)

    def __getitem__(self, indices):
        bg, hidden = self.cache.encode_nodes(indices)
        tensor = bg if self.kind == "background" else hidden
        return tensor.detach().cpu().numpy()


class OnTheFlyGeometryCache:
    """Zero-disk chunked GPU background encoder with deterministic global context."""

    def __init__(self, background, geometry, cfg, device):
        self.background = background.eval()
        self.geometry = geometry
        self.cfg = cfg
        self.device = str(device)
        self.amp = bool(cfg["train"]["amp"]) and self.device.startswith("cuda")
        self.amp_dtype = autocast_dtype(self.device)
        cap = int(cfg["train"]["inference_points"])
        if cap < 0 or cap == 1:
            raise ValueError("inference_points must be 0 or >=2")
        self.cap = cap
        self.context_n = min(int(cfg["train"]["inference_context_points"]), cap // 4) if cap else 0
        self.total_nodes = len(geometry)
        self.context_geom = None
        self._full_bg = None
        self._full_hidden = None
        if self.cap and self.total_nodes > self.cap and self.context_n > 0:
            context_ids = np.linspace(0, self.total_nodes - 1, self.context_n, dtype=int)
            self.context_geom = np.asarray(geometry[context_ids, :7], dtype=np.float32)

    def __getitem__(self, key):
        if key not in ("background", "hidden"):
            raise KeyError(key)
        return _LazyField(self, key)

    @torch.no_grad()
    def _encode_batch(self, batch_np):
        values = torch.as_tensor(np.array(batch_np, dtype=np.float32, copy=True), device=self.device)
        with torch.autocast(
            device_type=self.device.split(":")[0],
            dtype=self.amp_dtype,
            enabled=self.amp,
        ):
            out, hidden = self.background.encode(values)
        bg = out.float()
        # Match float16 storage precision of disk geometry_cache.
        hid = hidden.to(torch.float16).float()
        if not torch.isfinite(bg).all() or not torch.isfinite(hid).all():
            raise FloatingPointError("nonfinite background wind/features")
        return bg, hid

    @torch.no_grad()
    def encode_nodes(self, indices):
        if isinstance(indices, slice):
            indices = np.arange(*indices.indices(self.total_nodes))
        else:
            indices = np.asarray(indices, dtype=int)
        if not len(indices):
            return (
                torch.empty((0, 3), dtype=torch.float32, device=self.device),
                torch.empty((0, self.background.net.n_hidden), dtype=torch.float32, device=self.device),
            )
        if not self.cap or self.total_nodes <= self.cap:
            if self._full_bg is None:
                bg, hid = self._encode_batch(np.asarray(self.geometry[:, :7], dtype=np.float32))
                self._full_bg = bg.cpu()
                self._full_hidden = hid.cpu()
            return self._full_bg[indices].to(self.device), self._full_hidden[indices].to(self.device)

        ctx_n = len(self.context_geom) if self.context_geom is not None else 0
        step = max(1, self.cap - ctx_n)
        # Deterministically shuffle before chunking so contiguous mesh-index slices
        # do not cluster into a single oversized voxel patch in Patch_solver.
        if len(indices) > step:
            seed = int(self.cfg["train"].get("seed", 0))
            perm = np.random.default_rng(seed).permutation(len(indices))
            work_indices = indices[perm]
        else:
            perm = None
            work_indices = indices
        bg_parts, hid_parts = [], []
        for start in range(0, len(work_indices), step):
            sub = work_indices[start:start + step]
            sub_geom = np.asarray(self.geometry[sub, :7], dtype=np.float32)
            batch_np = np.vstack([sub_geom, self.context_geom]) if ctx_n else sub_geom
            bg_b, hid_b = self._encode_batch(batch_np)
            bg_parts.append(bg_b[:len(sub)])
            hid_parts.append(hid_b[:len(sub)])
        bg_out = bg_parts[0] if len(bg_parts) == 1 else torch.cat(bg_parts, dim=0)
        hid_out = hid_parts[0] if len(hid_parts) == 1 else torch.cat(hid_parts, dim=0)
        if perm is not None:
            inv = torch.as_tensor(np.argsort(perm), dtype=torch.long, device=bg_out.device)
            bg_out = bg_out.index_select(0, inv)
            hid_out = hid_out.index_select(0, inv)
        return bg_out, hid_out


class SupportCache:
    """Precomputed WindSupport.neighbors + AGL heights for fixed UAV flight logs."""

    def __init__(self, xyz, indices, weights, valid, agl):
        self.xyz = np.asarray(xyz, dtype=np.float64)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.valid = np.asarray(valid, dtype=bool)
        self.agl = np.asarray(agl, dtype=np.float64)
        self._lookup = {row.tobytes(): i for i, row in enumerate(self.xyz)}

    def lookup(self, query_xyz):
        query_xyz = np.asarray(query_xyz, dtype=np.float64).reshape(-1, 3)
        if not len(query_xyz):
            k = self.indices.shape[1]
            return (
                np.empty((0, k), dtype=np.int64),
                np.zeros((0, k), dtype=np.float64),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.float64),
            )
        rows = []
        for row in query_xyz:
            pos = self._lookup.get(row.tobytes())
            if pos is None:
                return None
            rows.append(pos)
        idx = np.asarray(rows, dtype=np.int64)
        return self.indices[idx], self.weights[idx], self.valid[idx], self.agl[idx]


def precompute_log_support(case, log_files, cfg, out_path, support=None):
    """Compute and atomically save neighbor indices/weights and AGL heights for all log points of a case."""
    from ..data.wind_support import WindSupport

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xyz_parts = []
    for path in log_files:
        with np.load(path, allow_pickle=False) as data:
            if len(data["uav_xyz"]):
                xyz_parts.append(np.asarray(data["uav_xyz"], dtype=np.float64))
    if xyz_parts:
        uniq_xyz = np.unique(np.vstack(xyz_parts), axis=0)
    else:
        uniq_xyz = np.empty((0, 3), dtype=np.float64)
    if support is None:
        support = WindSupport(case.x(mmap_mode="r")[:, :3], case.ground, cfg)
    indices, weights, valid = support.neighbors(uniq_xyz)
    agl = uniq_xyz[:, 2] - support.ground(uniq_xyz[:, 0], uniq_xyz[:, 1]) if len(uniq_xyz) else np.empty(0)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        xyz=uniq_xyz.astype(np.float64),
        indices=indices.astype(np.int64),
        weights=weights.astype(np.float64),
        valid=valid.astype(bool),
        agl=agl.astype(np.float64),
    )
    tmp.replace(out_path)
    return SupportCache(uniq_xyz, indices, weights, valid, agl)


def load_support_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return SupportCache(data["xyz"], data["indices"], data["weights"], data["valid"], data["agl"])


def task_scale(cfg):
    scale = cfg["mission"]["wind_speed_m_s"] / cfg["dataset"]["reference_speed_m_s"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("reference and mission inflow speeds must be finite and positive")
    return scale


class CaseFeatures:
    """Read-only geometry and background predictions, in dataset reference units."""

    def __init__(self, geometry, cache, support, cfg, device, support_cache=None):
        self.geometry, self.cache, self.support = geometry, cache, support
        self.support_cache = support_cache
        self.cfg, self.device, self.scale = cfg, device, task_scale(cfg)

    def tensor(self, array):
        return torch.as_tensor(np.array(array, dtype=np.float32, copy=True), device=self.device)

    def nodes(self, indices):
        if isinstance(self.cache, OnTheFlyGeometryCache):
            bg, hid = self.cache.encode_nodes(indices)
            return self.tensor(self.geometry[indices, :7]), hid, bg
        return tuple(self.tensor(array[indices]) for array in
                     (self.geometry, self.cache["hidden"], self.cache["background"]))

    def observations(self, history, decision_time):
        settings = self.cfg["deeponet"]
        history = causal_history(history, decision_time, settings["history_limit"])
        xyz, uvw, times = (history[key] for key in ("uav_xyz", "uav_uvw", "uav_time_s"))
        cached = self.support_cache.lookup(xyz) if self.support_cache is not None else None
        if cached is not None:
            indices, weights, valid, agl = cached
        else:
            indices, weights, valid = self.support.neighbors(xyz)
            agl = xyz[:, 2] - self.support.ground(xyz[:, 0], xyz[:, 1]) if len(xyz) else np.empty(0)
        if not valid.all():
            raise ValueError("UAV history contains a position outside supported geometry")
        nearest = indices[np.arange(len(xyz)), np.argmax(weights, axis=1)]
        if isinstance(self.cache, OnTheFlyGeometryCache):
            if len(indices):
                uniq_idx, inverse = np.unique(indices.ravel(), return_inverse=True)
                bg_u, hid_u = self.cache.encode_nodes(uniq_idx)
                bg_np = bg_u.detach().cpu().numpy()[inverse].reshape(indices.shape + (3,))
                base = np.einsum("nk,nkc->nc", weights, bg_np)
                nearest_pos = np.searchsorted(uniq_idx, nearest)
                hidden_t = hid_u[nearest_pos]
            else:
                base = np.empty((0, 3), dtype=np.float32)
                hidden_t = torch.empty((0, self.cache.background.net.n_hidden), dtype=torch.float32, device=self.device)
        else:
            base = np.einsum("nk,nkc->nc", weights, self.cache["background"][indices])
            hidden_t = self.tensor(self.cache["hidden"][nearest])
        age = np.minimum((decision_time - times) / settings["age_scale_s"], 1.0)
        obs = {key: self.tensor(array) for key, array in dict(
            xyz=xyz, uvw=uvw / self.scale, agl=agl[:, None], background=base, age=age[:, None]
        ).items()}
        obs["hidden"] = hidden_t
        return obs, np.unique(indices[weights > 0])

    def context(self, model):
        if not model.trunk.nonlocal_operator:
            return None
        count = min(model.context_points or len(self.geometry), len(self.geometry))
        indices = np.linspace(0, len(self.geometry) - 1, count, dtype=int)
        geometry, hidden, _ = self.nodes(indices)
        return model.prepare_context(geometry, hidden)


class ReconstructedWind:
    """Policy-facing provider. Holds no CFD labels or environment state."""

    def __init__(self, model, features):
        self.model, self.features = model.eval(), features
        self.context = None
        self.context_ready = False

    @torch.no_grad()
    def node_prediction(self, indices, history, decision_time, chunk=32768):
        if not self.context_ready:
            self.context = self.features.context(self.model)
            self.context_ready = True
        observations, _ = self.features.observations(history, decision_time)
        encoded = self.model.encode_history(observations)
        return np.concatenate([
            self.model.decode(*self.features.nodes(indices[start:start + chunk]), encoded, self.context).cpu().numpy()
            for start in range(0, len(indices), chunk)
        ]) if len(indices) else np.empty((0, 3), dtype=np.float32)

    def query(self, xyz, history, decision_time):
        indices, weights, valid = self.features.support.neighbors(xyz)
        unique, inverse = np.unique(indices[valid], return_inverse=True)
        values = np.zeros((len(valid), 3), dtype=np.float32)
        if valid.any():
            predicted = self.node_prediction(unique, history, decision_time)
            predicted = predicted[inverse.ravel()].reshape(indices[valid].shape + (3,))
            values[valid] = np.einsum("nk,nkc->nc", weights[valid], predicted) * self.features.scale
            valid &= np.isfinite(values).all(axis=1)
            values[~valid] = 0
        return values, valid


