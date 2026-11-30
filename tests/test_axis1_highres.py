"""Tests for full-resolution Axis 1 server scaling, batch conversion, splits, FP16, and caching."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from uavrec.data.cases import Case, auto_build_splits, discover_cases
from uavrec.data.geometry import GroundModel
from uavrec.data.prepare import check_case
from uavrec.data.wind_support import WindSupport
from uavrec.paths import load_config
from uavrec.planning.ppo import CasePool
from uavrec.wind.deeponet import UAVDeepONet
from uavrec.wind.deeponet_data import (
    CaseFeatures,
    OnTheFlyGeometryCache,
    ReconstructedWind,
    file_hash,
    geometry_cache,
    load_support_cache,
    precompute_log_support,
)
from uavrec.wind.history import flight_history
from uavrec.wind.model import WindModel
from uavrec.wind.trunk_operators import PointSpectralTrunk


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_raw_angle(path: Path, inflow_u=12.0, n_xy=5, n_z=3):
    path.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(-2000.0, 2000.0, n_xy)
    ys = np.linspace(-2000.0, 2000.0, n_xy)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    surf_x = np.column_stack([
        X.ravel(), Y.ravel(), 100.0 + 10.0 * np.sin(X.ravel() / 500.0),
        np.zeros(n_xy * n_xy), np.zeros(n_xy * n_xy), np.zeros(n_xy * n_xy), np.ones(n_xy * n_xy),
    ])
    air_parts = []
    for k in range(1, n_z + 1):
        d = k * 80.0
        air_parts.append(np.column_stack([
            X.ravel(), Y.ravel(), surf_x[:, 2] + d,
            np.full(n_xy * n_xy, d), np.zeros(n_xy * n_xy), np.zeros(n_xy * n_xy), np.ones(n_xy * n_xy),
        ]))
    # Outside core domain (must be cropped out)
    out_box = np.array([
        [3500.0, 0.0, 200.0, 50.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 1500.0, 950.0, 0.0, 0.0, 1.0],
    ])
    raw_x = np.vstack([surf_x, *air_parts, out_box]).astype(np.float64)
    raw_y = np.zeros((len(raw_x), 7), dtype=np.float32)
    n_surf = len(surf_x)
    raw_y[n_surf:, 0] = inflow_u
    raw_y[n_surf:, 1] = 1.0
    raw_y[n_surf:, 2] = -0.25
    raw_y[:, 3:] = 42.0
    np.save(path / "x.npy", raw_x)
    np.save(path / "y.npy", raw_y)
    return len(surf_x) + sum(len(a) for a in air_parts)


def test_convert_highres_preserve_resolution_and_src_root(tmp_path):
    src_root = tmp_path / "raw_terrains"
    exp_1 = _make_raw_angle(src_root / "1" / "result" / "0.0", inflow_u=12.0)
    exp_10 = _make_raw_angle(src_root / "10" / "result" / "22.5", inflow_u=10.0)
    (src_root / "download.log").write_text("log", encoding="utf-8")

    dst = tmp_path / "converted"
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "convert_highres_dataset.py"),
        "--src-root", str(src_root),
        "--dst", str(dst),
        "--scene-prefix", "terrain-",
        "--preserve-resolution",
        "--workers", "1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "PRESERVED" in res.stdout

    cases = discover_cases(dst, strict=True)
    assert [c.id for c in cases] == ["terrain-1@0.0", "terrain-10@22.5"]
    assert check_case(cases[0])["points"] == exp_1
    assert check_case(cases[1])["points"] == exp_10
    # Verify CW90 rotation: +x inflow -> -y inflow
    air_y = cases[0].y()[cases[0].x()[:, 3] > 0]
    np.testing.assert_allclose(air_y[:, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(air_y[:, 1], -12.0, atol=1e-5)

    meta = json.loads((dst / "metadata.json").read_text(encoding="utf-8"))
    assert meta["preserve_resolution"] is True
    assert meta["scenes"] == ["terrain-1", "terrain-10"]

    # Skip-existing should succeed cleanly
    res2 = subprocess.run([*cmd, "--skip-existing"], capture_output=True, text=True, check=True)
    assert "skipped existing" in res2.stdout


@pytest.mark.parametrize("n_scenes,expected_held_out", [(5, 1), (25, 5)])
def test_auto_build_splits_zero_shot_fraction(tmp_path, n_scenes, expected_held_out):
    angles = [0.0, 22.5, 90.0, 180.0, 270.0, 315.0, 337.5]
    synthetic_cases = []
    for i in range(1, n_scenes + 1):
        scene = f"terrain-{i}"
        for a in angles:
            if i == 1 and a == 337.5:
                continue  # verify multi-angle validation covers missing angle
            np_dir = tmp_path / "np_files" / scene / "result" / f"{a:.1f}" / "VTK"
            surf = tmp_path / "vtk_files" / scene / "result" / f"{a:.1f}" / "VTK" / "bottom" / "bottom_cutted.vtk"
            synthetic_cases.append(Case(scene=scene, angle=a, np_dir=np_dir, surface_path=surf))

    splits = auto_build_splits(
        tmp_path,
        val_angles=(315.0, 337.5),
        test_angles=(0.0, 90.0, 180.0, 270.0),
        cases=synthetic_cases,
        zero_shot_fraction=0.2,
    )
    assert len(splits["test_terrain"]) == expected_held_out
    held = list(splits["test_terrain"].keys())
    expected_tail = [f"terrain-{k}" for k in range(n_scenes - expected_held_out + 1, n_scenes + 1)]
    assert held == expected_tail
    assert set(splits["train"]).isdisjoint(set(splits["test_terrain"]))
    assert set(splits["validation"]).isdisjoint(set(splits["test_terrain"]))
    assert len(splits["validation"]) == n_scenes - expected_held_out


@pytest.mark.parametrize("variant", ["fno3d", "afno3d"])
def test_point_spectral_trunk_fp16_amp(variant):
    torch.manual_seed(7)
    trunk = PointSpectralTrunk(15, 8, 4, variant=variant, n_layers=2, grid_size=(8, 8, 4), modes=(3, 3, 2), afno_blocks=2)
    if torch.cuda.is_available():
        trunk = trunk.cuda()
        x = torch.randn(32, 15, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = trunk(x)
        loss = out.float().square().mean()
    else:
        # Exercise half-precision scatter path on CPU
        trunk = trunk.half()
        x = torch.randn(32, 15, dtype=torch.float16, requires_grad=True)
        out = trunk(x)
        loss = out.float().square().mean()
    loss.backward()
    assert out.shape == (32, 4) and torch.isfinite(out).all()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_on_the_fly_cache_and_support_cache_equivalence(synthetic, tmp_path):
    syn_case, cfg = synthetic
    np_dir = tmp_path / "case_data" / "np_files" / "syn" / "result" / "0.0" / "VTK"
    np_dir.mkdir(parents=True)
    np.save(np_dir / "x.npy", syn_case.x().astype(np.float32))
    np.save(np_dir / "y.npy", syn_case.y().astype(np.float32))
    surf_path = tmp_path / "case_data" / "vtk_files" / "syn" / "result" / "0.0" / "VTK" / "bottom" / "bottom_cutted.vtk"
    surf_path.parent.mkdir(parents=True, exist_ok=True)
    surf_pts = np.column_stack([syn_case.ground.xy, syn_case.ground.height])
    surf_text = f"# vtk DataFile Version 3.0\nsyn\nASCII\nDATASET POLYDATA\nPOINTS {len(surf_pts)} float\n" + "\n".join(
        f"{p[0]} {p[1]} {p[2]}" for p in surf_pts
    ) + "\n"
    surf_path.write_text(surf_text, encoding="ascii")
    case = Case(scene="syn", angle=0.0, np_dir=np_dir, surface_path=surf_path)

    cfg["model"].update(n_hidden=8, n_layers=1, n_head=2, slice_num=4)
    cfg["deeponet"].update(trunk_type="transolver", width=8, rank=4, trunk_heads=2, trunk_slices=4, trunk_context_points=31)
    cfg["train"]["inference_points"] = 0
    cfg["train"]["amp"] = False

    torch.manual_seed(3)
    bg = WindModel(cfg, "static").eval()
    bg_path = tmp_path / "bg.pt"
    torch.save({"state_dict": bg.state_dict()}, bg_path)
    bg_hash = file_hash(bg_path)

    model = UAVDeepONet(cfg, "time").eval()
    model.background.load_state_dict(bg.state_dict())

    disk_cache = geometry_cache(bg, case, cfg, "cpu", tmp_path / "disk_cache", bg_hash)
    fly_cache = OnTheFlyGeometryCache(bg, case.x(mmap_mode="r"), cfg, "cpu")
    support = WindSupport(case.x()[:, :3], case.ground, cfg)

    pts = case.x()[::17, :3]
    pts = pts[pts[:, 2] > case.ground(pts[:, 0], pts[:, 1]) + 10.0][:6]
    history = flight_history(zip(pts, np.tile([2.0, -3.0, 0.4], (len(pts), 1)), np.arange(1, len(pts) + 1) * 5.0))
    log_path = tmp_path / "log.npz"
    np.savez_compressed(log_path, **history)
    sup_cache_path = tmp_path / "sup_cache.npz"
    precompute_log_support(case, [log_path], cfg, sup_cache_path, support=support)
    loaded_sc = load_support_cache(sup_cache_path)

    feat_disk = CaseFeatures(case.x(mmap_mode="r"), disk_cache, support, cfg, "cpu")
    # Support intentionally forbidden on fly features to prove 100% cache hit
    class _ForbiddenSupport:
        def neighbors(self, *_):
            raise AssertionError("support.neighbors should not be called when support_cache matches")
        def ground(self, *_):
            raise AssertionError("support.ground should not be called when support_cache matches")

    feat_fly = CaseFeatures(case.x(mmap_mode="r"), fly_cache, _ForbiddenSupport(), cfg, "cpu", support_cache=loaded_sc)

    idx = np.arange(0, len(case.x()), 5)
    pred_disk = ReconstructedWind(model, feat_disk).node_prediction(idx, history, decision_time=30.0)
    pred_fly = ReconstructedWind(model, feat_fly).node_prediction(idx, history, decision_time=30.0)
    np.testing.assert_allclose(pred_fly, pred_disk, atol=1e-5, rtol=1e-5)


def test_run_axis1_end_to_end_and_resume(tmp_path):
    raw_dir = tmp_path / "raw_terrains"
    angles = [0.0, 22.5, 45.0, 90.0, 337.5]
    for t in ("1", "2"):
        for a in angles:
            _make_raw_angle(raw_dir / t / "result" / f"{a:.1f}", inflow_u=10.0, n_xy=5, n_z=4)

    conv_dir = tmp_path / "uav_data"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "convert_highres_dataset.py"),
            "--src-root", str(raw_dir),
            "--dst", str(conv_dir),
            "--preserve-resolution",
            "--workers", "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    splits_path = tmp_path / "splits.json"
    subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "prepare_server_data.py"),
            "--data-root", str(conv_dir),
            "--val-angles", "337.5",
            "--test-angles", "0", "90",
            "--zero-shot-scenes", "terrain-2",
            "--out", str(splits_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    tiny_cfg = load_config(PROJECT_ROOT / "config" / "server_axis1_v100.json")
    tiny_cfg["model"].update(n_hidden=16, n_layers=1, n_head=2, mlp_ratio=2, slice_num=4)
    tiny_cfg["train"].update(
        epochs=2, val_every=1, points_per_step=32, validation_points=32,
        eval_points=0, inference_points=48, inference_context_points=8,
        min_free_cuda_gib=0.0, amp=False,
    )
    tiny_cfg["deeponet"].update(
        width=16, rank=4, trunk_layers=2, trunk_heads=2, trunk_slices=4,
        trunk_grid_size=[6, 6, 4], trunk_modes=[2, 2, 2], trunk_afno_blocks=2,
        trunk_context_points=32, geometry_cache_mode="on_the_fly",
        epochs=2, lr_schedule="cosine", warmup_epochs=1, amp=False,
        train_logs_per_case=1, eval_histories=[0, 4], history_limit=8,
    )
    tiny_cfg["sparse"].update(track_count_range=[1, 2], track_samples_range=[8, 12])
    tiny_cfg_path = tmp_path / "axis1_tiny.json"
    tiny_cfg_path.write_text(json.dumps(tiny_cfg, indent=2), encoding="utf-8")

    out_dir = tmp_path / "axis1_run"
    run_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_axis1.py"),
        "--config", str(tiny_cfg_path),
        "--splits-config", str(splits_path),
        "--out", str(out_dir),
        "--operators", "fno3d", "afno3d", "transolver",
        "--device", "cpu",
        "--threads", "2",
        "--workers", "1",
    ]
    subprocess.run(run_cmd, check=True, capture_output=True, text=True)

    rec_csv = out_dir / "operators" / "operator_reconstruction.csv"
    sum_json = out_dir / "operators" / "operator_summary.json"
    rep_md = out_dir / "axis1_report.md"
    assert rec_csv.is_file() and sum_json.is_file() and rep_md.is_file()

    with rec_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ops_seen = {r["operator"] for r in rows}
    assert ops_seen == {"background_only", "patch_sparse", "fno3d", "afno3d", "transolver"}
    assert all(np.isfinite(float(r["rmse_m_s"])) for r in rows)

    # Verify --resume skips completed stages cleanly without error
    res_resume = subprocess.run([*run_cmd, "--resume"], check=True, capture_output=True, text=True)
    assert "skipped completed" in res_resume.stdout
