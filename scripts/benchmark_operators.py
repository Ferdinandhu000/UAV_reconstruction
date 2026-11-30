"""Axis 1 Benchmark: Matched comparison of 3D neural operator trunks (MLP, FNO-3D, AFNO-3D, Transolver).

Reuses the exact frozen background Patch-solver, fixed training/validation/test
UAV histories, geometry cache, and 3-terrain dataset split from a base run so
every neural operator is compared strictly apple-to-apple.
"""
import argparse
import copy
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavrec.data.cases import discover_cases
from uavrec.pipeline import case_groups, read_json, stage_artifact, write_csv, write_json
from uavrec.planning.ppo import CasePool
from uavrec.wind.assimilation import decision_for_count, read_logs, train_operator, unobserved_points
from uavrec.wind.deeponet_data import ReconstructedWind, file_hash
from uavrec.wind.model import load_checkpoint, select_device


class BackgroundOnlyWind:
    """Zero-assimilation reference returning the frozen background B(x) for all histories."""

    def __init__(self, features):
        self.features = features

    def node_prediction(self, indices, history=None, decision_time=0.0):
        return np.array(self.features.cache["background"][indices], dtype=np.float32, copy=True)


def evaluate_operator_detailed(cfg, pool, groups, logs, name, model):
    """Evaluate one operator (or background_only) with RMSE, component RMSE, relative L2, and latency."""
    rows = []
    for split, case_ids in groups.items():
        for case_index, case_id in enumerate(case_ids):
            features = pool.features(case_id)
            truth = pool.cases[case_id].y(mmap_mode="r")
            history = read_logs(logs / split / case_id)[0]
            provider = BackgroundOnlyWind(features) if model is None else ReconstructedWind(model, features)
            counts = sorted({min(count, len(history["uav_time_s"])) for count in cfg["deeponet"]["eval_histories"]})
            for count in counts:
                decision = decision_for_count(history, count)
                rng = np.random.default_rng(np.random.SeedSequence([cfg["train"]["seed"], 715, case_index, count]))
                _, used = features.observations(history, decision)
                ids = unobserved_points(features, used, rng, cfg["train"]["validation_points"])
                t0 = time.perf_counter()
                pred = provider.node_prediction(ids, history, decision)
                elapsed = time.perf_counter() - t0

                # Chunked exact metric accumulation (mission scale = true * scale)
                sse_vec = np.zeros(3, dtype=np.float64)
                true_ss = 0.0
                n_pts = len(ids)
                for start in range(0, n_pts, 65536):
                    stop = min(start + 65536, n_pts)
                    p_blk = pred[start:stop].astype(np.float64) * features.scale
                    t_blk = truth[ids[start:stop]].astype(np.float64) * features.scale
                    diff = p_blk - t_blk
                    sse_vec += np.sum(diff * diff, axis=0)
                    true_ss += float(np.sum(t_blk * t_blk))
                comp_rmse = np.sqrt(sse_vec / max(n_pts, 1))
                total_rmse = float(np.sqrt(sse_vec.sum() / max(3 * n_pts, 1)))
                rel_l2 = float(np.sqrt(sse_vec.sum() / max(true_ss, 1e-12)))
                rows.append(dict(
                    operator=name,
                    split=split,
                    scene=case_id.split("@")[0],
                    case=case_id,
                    observations=int(count),
                    points=int(n_pts),
                    rmse_m_s=total_rmse,
                    rmse_ref_m_s=total_rmse / features.scale,
                    rmse_u_m_s=float(comp_rmse[0]),
                    rmse_v_m_s=float(comp_rmse[1]),
                    rmse_w_m_s=float(comp_rmse[2]),
                    relative_l2_pct=100.0 * rel_l2,
                    seconds=float(elapsed),
                ))
    return rows


def summarize_rows(rows):
    by_op_split_obs = defaultdict(list)
    by_op_scene_obs = defaultdict(list)
    for r in rows:
        by_op_split_obs[(r["operator"], r["split"], r["observations"])].append(r)
        by_op_scene_obs[(r["operator"], r["scene"], r["observations"])].append(r)

    def agg(group):
        return dict(
            cases=len(group),
            rmse_m_s=float(np.mean([x["rmse_m_s"] for x in group])),
            rmse_ref_m_s=float(np.mean([x["rmse_ref_m_s"] for x in group])),
            rmse_u_m_s=float(np.mean([x["rmse_u_m_s"] for x in group])),
            rmse_v_m_s=float(np.mean([x["rmse_v_m_s"] for x in group])),
            rmse_w_m_s=float(np.mean([x["rmse_w_m_s"] for x in group])),
            relative_l2_pct=float(np.mean([x["relative_l2_pct"] for x in group])),
            mean_ms=float(np.mean([x["seconds"] * 1000.0 for x in group])),
        )

    summary = {"by_split": {}, "by_scene": {}}
    for (op, sp, obs), grp in sorted(by_op_split_obs.items()):
        summary["by_split"].setdefault(op, {}).setdefault(sp, {})[str(obs)] = agg(grp)
    for (op, sc, obs), grp in sorted(by_op_scene_obs.items()):
        summary["by_scene"].setdefault(op, {}).setdefault(sc, {})[str(obs)] = agg(grp)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", required=True, help="Completed base run providing frozen background & histories")
    p.add_argument("--out", required=True, help="Output directory for operator benchmark artifacts")
    p.add_argument("--operators", nargs="+", default=["mlp", "fno3d", "afno3d", "transolver"])
    p.add_argument("--include-patch-sparse", action="store_true", help="Also evaluate Patch-solver (sparse_uav) baseline")
    p.add_argument("--seed-ops-dir", default=None, help="Optional directory containing pre-trained <op>/best.pt checkpoints to reuse")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()

    base_run = Path(a.base_run).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    descriptor = read_json(base_run / "experiment.json")
    state = read_json(base_run / "stages.json")
    cfg = copy.deepcopy(descriptor["config"])
    root = Path(cfg["paths"]["data_root"])
    cases = discover_cases(root, strict=True)
    groups_obj = case_groups(cases, cfg)
    ids = {split: [c.id for c in group] for split, group in groups_obj.items()}
    eval_ids = {sp: ids[sp] for sp in ("validation", "test_direction", "test_terrain") if ids.get(sp)}

    torch.set_num_threads(a.threads)
    device = select_device(a.device, cfg["train"]["min_free_cuda_gib"])
    bg_path = stage_artifact(base_run, state, "background")
    logs_path = stage_artifact(base_run, state, "histories")
    bg_hash = file_hash(bg_path)

    pool = CasePool(cases, cfg, base_run / "geometry_cache", device)
    pool.set_background(load_checkpoint(bg_path, device)[0], bg_hash)

    op_meta = {}
    checkpoints = {}

    for op in a.operators:
        op_dir = out / op
        op_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = op_dir / "best.pt"
        hist_path = op_dir / "history.json"

        # Reuse pre-trained checkpoint from seed-ops-dir or base_run if matching
        if a.seed_ops_dir and not ckpt_path.exists():
            seed_sub = Path(a.seed_ops_dir).resolve() / op
            if (seed_sub / "best.pt").exists() and (seed_sub / "history.json").exists():
                ckpt_path.write_bytes((seed_sub / "best.pt").read_bytes())
                hist_path.write_bytes((seed_sub / "history.json").read_bytes())
                print(f"[{op}] reused checkpoint from seed-ops-dir: {seed_sub / 'best.pt'}", flush=True)

        base_trunk = cfg["deeponet"].get("trunk_type", "mlp")
        if op == base_trunk and "time" in state["stages"] and not ckpt_path.exists():
            src_ckpt = stage_artifact(base_run, state, "time")
            src_hist = src_ckpt.parent / "history.json"
            ckpt_path.write_bytes(src_ckpt.read_bytes())
            if src_hist.exists():
                hist_path.write_bytes(src_hist.read_bytes())
            print(f"[{op}] reused matched checkpoint from base run: {src_ckpt}", flush=True)

        op_cfg = copy.deepcopy(cfg)
        op_cfg["deeponet"]["trunk_type"] = op
        if (a.skip_existing or bool(a.seed_ops_dir)) and ckpt_path.exists() and hist_path.exists():
            history = read_json(hist_path)
            train_s = 0.0
            print(f"[{op}] skipped existing checkpoint: {ckpt_path}", flush=True)
        elif ckpt_path.exists() and hist_path.exists() and op == base_trunk:
            history = read_json(hist_path)
            train_s = 0.0
        else:
            print(f"\n=== Training operator: {op} (device={device}, epochs={op_cfg['deeponet']['epochs']}) ===", flush=True)
            t0 = time.perf_counter()
            artifact, history = train_operator(op_cfg, pool, ids, logs_path, "time", op_dir)
            train_s = time.perf_counter() - t0
            write_json(hist_path, history)
            assert artifact == ckpt_path

        model, ckpt_state = load_checkpoint(ckpt_path, device)
        model.eval().requires_grad_(False)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad or True) - sum(
            p.numel() for p in model.background.parameters()
        )
        val_curve = [(r["epoch"], r["val_rmse_m_s"]) for r in history if "val_rmse_m_s" in r]
        best_ep, best_val = min(val_curve, key=lambda x: x[1])
        op_meta[op] = dict(
            trunk_type=op,
            checkpoint=str(ckpt_path),
            sha256=file_hash(ckpt_path),
            residual_parameters=int(trainable_params),
            best_epoch=int(best_ep),
            best_val_rmse_m_s=float(best_val),
            train_seconds=round(float(train_s), 2),
        )
        checkpoints[op] = model

    # Evaluate background_only + all trained operators on validation, test_direction, test_terrain.
    print("\n=== Evaluating all operators on validation + held-out test splits ===", flush=True)
    all_rows = []
    all_rows.extend(evaluate_operator_detailed(cfg, pool, eval_ids, logs_path, "background_only", None))
    for op, model in checkpoints.items():
        all_rows.extend(evaluate_operator_detailed(cfg, pool, eval_ids, logs_path, op, model))
        print(f"  evaluated {op}", flush=True)

    eval_ops = [*a.operators]
    if a.include_patch_sparse:
        from scripts.benchmark_patch_sparse import SparsePatchWind, train_sparse_patch_on_logs
        ps_dir = out / "patch_sparse"
        ps_dir.mkdir(parents=True, exist_ok=True)
        ps_ckpt = ps_dir / "best.pt"
        ps_hist = ps_dir / "history.json"
        if a.seed_ops_dir and not ps_ckpt.exists():
            seed_ps = Path(a.seed_ops_dir).resolve() / "patch_sparse"
            if (seed_ps / "best.pt").exists() and (seed_ps / "history.json").exists():
                ps_ckpt.write_bytes((seed_ps / "best.pt").read_bytes())
                ps_hist.write_bytes((seed_ps / "history.json").read_bytes())
        if ps_ckpt.exists() and ps_hist.exists():
            ps_history = read_json(ps_hist)
            ps_train_s = 0.0
            print(f"[patch_sparse] reusing checkpoint: {ps_ckpt}", flush=True)
        else:
            ps_ckpt, ps_history, ps_train_s = train_sparse_patch_on_logs(cfg, pool, ids, logs_path, ps_dir)
        ps_model, _ = load_checkpoint(ps_ckpt, device)
        ps_model.eval().requires_grad_(False)
        ps_params = sum(p.numel() for p in ps_model.parameters())
        val_curve = [(r["epoch"], r["val_rmse_m_s"]) for r in ps_history if "val_rmse_m_s" in r]
        best_ep, best_val = min(val_curve, key=lambda x: x[1])
        op_meta["patch_sparse"] = dict(
            trunk_type="patch_sparse",
            model_mode="sparse_uav",
            checkpoint=str(ps_ckpt),
            sha256=file_hash(ps_ckpt),
            residual_parameters=int(ps_params),
            best_epoch=int(best_ep),
            best_val_rmse_m_s=float(best_val),
            train_seconds=round(float(ps_train_s), 2),
        )
        # Evaluate with identical metric function & unobserved points seed
        for split, case_ids in eval_ids.items():
            for case_index, case_id in enumerate(case_ids):
                features = pool.features(case_id)
                truth = pool.cases[case_id].y(mmap_mode="r")
                history_log = read_logs(logs_path / split / case_id)[0]
                provider = SparsePatchWind(ps_model, features, cfg, device)
                counts = sorted({min(c, len(history_log["uav_time_s"])) for c in cfg["deeponet"]["eval_histories"]})
                for count in counts:
                    decision = decision_for_count(history_log, count)
                    rng = np.random.default_rng(np.random.SeedSequence([cfg["train"]["seed"], 715, case_index, count]))
                    _, used = features.observations(history_log, decision)
                    pts_ids = unobserved_points(features, used, rng, cfg["train"]["validation_points"])
                    t0 = time.perf_counter()
                    pred = provider.node_prediction(pts_ids, history_log, decision, append_global_context=True)
                    elapsed = time.perf_counter() - t0
                    sse_vec = np.zeros(3, dtype=np.float64)
                    true_ss = 0.0
                    n_pts = len(pts_ids)
                    for start in range(0, n_pts, 65536):
                        stop = min(start + 65536, n_pts)
                        p_blk = pred[start:stop].astype(np.float64) * features.scale
                        t_blk = truth[pts_ids[start:stop]].astype(np.float64) * features.scale
                        diff = p_blk - t_blk
                        sse_vec += np.sum(diff * diff, axis=0)
                        true_ss += float(np.sum(t_blk * t_blk))
                    comp_rmse = np.sqrt(sse_vec / max(n_pts, 1))
                    total_rmse = float(np.sqrt(sse_vec.sum() / max(3 * n_pts, 1)))
                    rel_l2 = float(np.sqrt(sse_vec.sum() / max(true_ss, 1e-12)))
                    all_rows.append(dict(
                        operator="patch_sparse",
                        split=split,
                        scene=case_id.split("@")[0],
                        case=case_id,
                        observations=int(count),
                        points=int(n_pts),
                        rmse_m_s=total_rmse,
                        rmse_ref_m_s=total_rmse / features.scale,
                        rmse_u_m_s=float(comp_rmse[0]),
                        rmse_v_m_s=float(comp_rmse[1]),
                        rmse_w_m_s=float(comp_rmse[2]),
                        relative_l2_pct=100.0 * rel_l2,
                        seconds=float(elapsed),
                    ))
        eval_ops.append("patch_sparse")
        print("  evaluated patch_sparse", flush=True)

    write_csv(out / "operator_reconstruction.csv", all_rows)
    summary = summarize_rows(all_rows)
    deep_ops = [k for k in op_meta if k != "patch_sparse"]
    best_op = min(deep_ops or list(op_meta), key=lambda k: op_meta[k]["best_val_rmse_m_s"])
    report = dict(
        base_run=str(base_run),
        background_sha256=bg_hash,
        best_operator_by_validation=best_op,
        operators=op_meta,
        evaluation=summary,
    )
    write_json(out / "operator_summary.json", report)

    print("\n=== Axis 1 Summary (Test RMSE in mission scale / ref scale, obs=30) ===", flush=True)
    for op in ["background_only", *eval_ops]:
        td = summary["by_split"][op].get("test_direction", {}).get("30")
        tt = summary["by_split"][op].get("test_terrain", {}).get("30")
        val_r = op_meta[op]["best_val_rmse_m_s"] if op in op_meta else float("nan")
        params = op_meta[op]["residual_parameters"] if op in op_meta else 0
        print(
            f"  {op:15s} | params={params:7,d} | val={val_r:.4f} | "
            f"test_dir={td['rmse_m_s']:.4f} ({td['rmse_ref_m_s']:.4f}, L2={td['relative_l2_pct']:.2f}%) | "
            f"test_ter={tt['rmse_m_s']:.4f} ({tt['rmse_ref_m_s']:.4f}, L2={tt['relative_l2_pct']:.2f}%) | "
            f"ms={tt['mean_ms']:.1f}",
            flush=True,
        )
    print(f"Best operator on validation: {best_op}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
