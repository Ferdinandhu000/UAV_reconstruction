"""Unit tests for SparsePatchWind baseline wrapper and idempotent CSV/JSON merges."""
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_patch_sparse import (
    SparsePatchWind,
    merge_closed_loop_results,
    merge_reconstruction_results,
)
from uavrec.data.geometry import GroundModel
from uavrec.data.wind_support import WindSupport
from uavrec.paths import load_config
from uavrec.pipeline import write_csv, write_json
from uavrec.wind.deeponet_data import CaseFeatures
from uavrec.wind.history import flight_history
from uavrec.wind.model import WindModel


def _synthetic_sparse_provider(tmp_path):
    cfg = load_config("config/pipeline_smoke.json")
    cfg["mission"]["wind_speed_m_s"] = 6.0
    cfg["dataset"]["reference_speed_m_s"] = 10.0
    cfg["train"]["amp"] = False
    cfg["train"]["inference_points"] = 64
    cfg["train"]["inference_context_points"] = 16

    xs = np.linspace(-400.0, 400.0, 7)
    ys = np.linspace(-400.0, 400.0, 7)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z_g = 15.0 * np.sin(X / 200.0)
    ground = GroundModel(np.column_stack([X.ravel(), Y.ravel(), Z_g.ravel()]))

    pts = np.vstack([np.column_stack([X.ravel(), Y.ravel(), Z_g.ravel() + agl]) for agl in (10.0, 70.0, 150.0)])
    # 7 static channels: x, y, z, sdf, dx, dy, dz
    geom = np.column_stack([
        pts,
        np.maximum(pts[:, 2] - ground(pts[:, 0], pts[:, 1]), 1.0),
        np.zeros((len(pts), 2), dtype=np.float32),
        np.ones((len(pts), 1), dtype=np.float32),
    ]).astype(np.float32)

    bg = np.tile([1.0, -9.0, 0.2], (len(pts), 1)).astype(np.float32)
    cache = dict(background=bg, hidden=np.zeros((len(pts), cfg["model"]["n_hidden"]), dtype=np.float32))
    support = WindSupport(pts, ground, cfg)
    features = CaseFeatures(geom, cache, support, cfg, device="cpu")

    model = WindModel(cfg, mode="sparse_uav").eval()
    # Set non-trivial normalization stats to test mission->ref->mission scaling
    mean_in = np.zeros(11, dtype=np.float64)
    std_in = np.ones(11, dtype=np.float64)
    model.set_stats(mean_in, std_in, np.zeros(3), np.array([2.0, 3.0, 1.0]))

    # Track exact feature rows passed into WindModel
    captured_inputs = []
    orig_forward = model.forward

    def spy_forward(x):
        captured_inputs.append(x.detach().cpu().numpy().copy())
        return orig_forward(x)

    model.forward = spy_forward
    provider = SparsePatchWind(model, features, cfg, device="cpu")
    return provider, features, captured_inputs


def test_sparse_patch_obs0_falls_back_to_background(tmp_path):
    provider, features, captured = _synthetic_sparse_provider(tmp_path)
    empty_hist = flight_history([])
    ids = np.array([0, 5, 12])
    pred = provider.node_prediction(ids, empty_hist, decision_time=0.0)
    assert pred.shape == (3, 3)
    np.testing.assert_allclose(pred, features.cache["background"][ids])
    assert len(captured) == 0


def test_sparse_patch_scale_conversion_and_query_shapes(tmp_path):
    provider, features, captured = _synthetic_sparse_provider(tmp_path)
    assert np.isclose(features.scale, 0.6)

    # Mission-scale onboard reading (6.0 m/s scale): [3.0, -6.0, 0.6] -> ref scale should be [5.0, -10.0, 1.0]
    hist = flight_history([
        (np.array([0.0, 0.0, 70.0]), np.array([3.0, -6.0, 0.6]), 5.0),
        (np.array([50.0, 0.0, 70.0]), np.array([3.0, -6.0, 0.6]), 10.0),
    ])

    # Single point query with append_global_context=True (via .query)
    q1 = np.array([[10.0, 5.0, 70.0]], dtype=np.float64)
    v1, ok1 = provider.query(q1, hist, decision_time=10.0)
    assert v1.shape == (1, 3) and ok1.shape == (1,) and bool(ok1[0]) is True and np.isfinite(v1).all()
    # Verify last forward appended global context points (> number of unique neighbors <= 8)
    assert captured[-1].shape[1] == 11
    assert captured[-1].shape[0] > 8
    # Channels 7:10 must hold reference-scaled measurements (uav_uvw / 0.6)
    np.testing.assert_allclose(captured[-1][:, 7:10], np.broadcast_to([5.0, -10.0, 1.0], (captured[-1].shape[0], 3)), atol=1e-5)

    # Multi-point batch query + scaling verification via monkeypatched constant model
    provider.model.forward = lambda x: torch.tile(torch.tensor([[5.0, -10.0, 1.0]], dtype=torch.float32), (len(x), 1))
    q_batch = np.array([[0.0, 0.0, 70.0], [100.0, -50.0, 80.0], [0.0, 100.0, 60.0]], dtype=np.float64)
    vb, okb = provider.query(q_batch, hist, decision_time=10.0)
    assert vb.shape == (3, 3) and okb.all()
    np.testing.assert_allclose(vb, np.tile([3.0, -6.0, 0.6], (3, 1)), atol=1e-5)


def test_sparse_patch_chunked_global_context_when_exceeding_max_points(tmp_path):
    provider, features, _ = _synthetic_sparse_provider(tmp_path)
    provider.max_points = 32  # context has 16 points -> step=16 per chunk
    provider.model.forward = lambda x: torch.tile(torch.tensor([[2.0, -4.0, 0.5]], dtype=torch.float32), (len(x), 1))
    hist = flight_history([(np.array([0.0, 0.0, 70.0]), np.array([1.2, -2.4, 0.3]), 5.0)])
    ids = np.arange(45)
    out = provider.node_prediction(ids, hist, decision_time=5.0, append_global_context=True)
    assert out.shape == (45, 3)
    np.testing.assert_allclose(out, np.tile([2.0, -4.0, 0.5], (45, 1)), atol=1e-5)


def test_idempotent_csv_json_merge_preserves_other_operators(tmp_path):
    op_dir = tmp_path / "operators"
    pl_dir = tmp_path / "planners"
    op_dir.mkdir()
    pl_dir.mkdir()

    def mk_rec(op, obs, rmse):
        return dict(
            operator=op, split="test_direction", scene="chatou-1", case="chatou-1@0.0",
            observations=obs, points=100, rmse_m_s=rmse, rmse_ref_m_s=rmse / 0.6,
            rmse_u_m_s=rmse, rmse_v_m_s=rmse, rmse_w_m_s=rmse, relative_l2_pct=20.0, seconds=0.01,
        )

    write_csv(op_dir / "operator_reconstruction.csv", [mk_rec("mlp", 30, 1.2), mk_rec("patch_sparse", 30, 9.9)])
    write_json(op_dir / "operator_summary.json", dict(operators={"mlp": {"best_val_rmse_m_s": 1.3}}, evaluation={}))

    op_rep = merge_reconstruction_results(op_dir, [mk_rec("patch_sparse", 30, 1.05)], {"best_val_rmse_m_s": 1.15})
    assert set(op_rep["operators"]) == {"mlp", "patch_sparse"}
    assert op_rep["evaluation"]["by_split"]["patch_sparse"]["test_direction"]["30"]["rmse_m_s"] == 1.05
    assert op_rep["evaluation"]["by_split"]["mlp"]["test_direction"]["30"]["rmse_m_s"] == 1.2

    def mk_cl(op, arrived, energy):
        return dict(
            mission="test_direction/chatou-1@0.0/0", case="chatou-1@0.0", method="online_wind_astar",
            arrived=arrived, reason="arrived" if arrived else "airspeed", duration_s=100.0, energy_J=energy,
            energy_Wh_per_km_chord=energy / 3600.0, distance_m=1000.0, chord_m=1000.0, min_agl_m=40.0,
            max_airspeed_m_s=15.0, max_thrust_N=60.0, observations=20, replans=4, expanded_nodes=100,
            changed_edges=0, plan_seconds=0.5, wind_update_seconds=0.2, wall_seconds=0.8,
            split="test_direction", scene="chatou-1", operator=op,
        )

    # Deliberately verify boolean string parsing ("False" in CSV must NOT be treated as arrived=True!)
    write_csv(pl_dir / "operator_closed_loop_missions.csv", [
        mk_cl("background_only", True, 200000.0),
        mk_cl("mlp", False, 150000.0),
        mk_cl("patch_sparse", True, 999999.0),
    ])
    write_json(pl_dir / "operator_closed_loop_summary.json", dict(planner="online_wind_astar", summary={}))

    cl_rep = merge_closed_loop_results(pl_dir, [mk_cl("patch_sparse", True, 180000.0)])
    assert cl_rep["summary"]["test_direction"]["mlp"]["arrived"] == 0
    assert cl_rep["summary"]["test_direction"]["patch_sparse"]["arrived"] == 1
    assert np.isclose(cl_rep["summary"]["test_direction"]["patch_sparse"]["energy_regret_vs_ref_pct"], -10.0)
