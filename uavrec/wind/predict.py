"""Node-level inference and evaluation on CFD cases."""
import numpy as np

from .model import predict, STATIC_CHANNELS, is_sparse_mode
from .sparse import measurement_features


def static_features(case):
    return np.asarray(case.x(mmap_mode="r")[:, :STATIC_CHANNELS], dtype=np.float32)


def predict_case(model, case, cfg, device, meas_xyz=None, meas_uvw=None, observations=None, decision_time=0.):
    """Velocity at all CFD nodes of a case, at the dataset reference inflow (m/s)."""
    if model.mode in ("set", "time"):
        from ..paths import outputs_dir
        from ..data.wind_support import WindSupport
        from .deeponet_data import CaseFeatures, ReconstructedWind, geometry_cache
        if meas_xyz is not None or meas_uvw is not None:
            raise ValueError("UAV DeepONet requires timestamped UAV history")
        cache = geometry_cache(model.background, case, cfg, device,
                               outputs_dir(cfg, "geometry_cache", model.background_sha256), model.background_sha256)
        geometry = case.x(mmap_mode="r")
        features = CaseFeatures(geometry, cache, WindSupport(geometry[:, :3], case.ground, cfg), cfg, device)
        return ReconstructedWind(model, features).node_prediction(np.arange(len(geometry)), observations, decision_time)
    feats = static_features(case)
    if is_sparse_mode(model.mode):
        if meas_xyz is None or len(meas_xyz) == 0:
            raise ValueError("the sparse model needs measurements")
        feats = np.concatenate([feats, measurement_features(feats[:, :3], meas_xyz, meas_uvw, cfg)
                                .astype(np.float32)], axis=1)
    return predict(model, feats, device, cfg["train"]["amp"], cfg["train"]["inference_points"],
                   cfg["train"]["inference_context_points"])


def metrics(pred, true):
    pred = np.asarray(pred, np.float64)
    true = np.asarray(true, np.float64)
    d = pred - true
    return {
        "component_rmse_m_s": np.sqrt(np.mean(d * d, axis=0)).tolist(),
        "rmse_m_s": float(np.sqrt(np.mean(d * d))),
        "relative_l2": float(np.linalg.norm(d) / max(np.linalg.norm(true), 1e-12)),
        "speed_rmse_m_s": float(np.sqrt(np.mean((np.linalg.norm(pred, axis=1) - np.linalg.norm(true, axis=1)) ** 2))),
        "points": int(len(true)),
    }


def evaluate_case(pred, case, cfg):
    true = case.y(mmap_mode="r")
    air = np.asarray(case.x(mmap_mode="r")[:, 3] > 1.0)
    uniform = np.broadcast_to([0.0, -cfg["dataset"]["reference_speed_m_s"], 0.0], true.shape)
    return {
        "case": case.id,
        "model": metrics(pred, true),
        "uniform_inflow": metrics(uniform, true),
        "air_distance_above_1m": {"model": metrics(pred[air], true[air]),
                             "uniform_inflow": metrics(uniform[air], true[air])},
    }
