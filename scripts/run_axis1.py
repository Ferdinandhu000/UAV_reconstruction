"""Standalone, publication-grade Axis 1 runner (5 wind reconstruction baselines).

Trains and evaluates without requiring PPO rollouts:
  1. background_only : Patch-solver (static, 7 channels)
  2. patch_sparse    : Patch-solver with causal UAV measurements (sparse_uav, 11 channels)
  3. fno3d           : Residual UAV-DeepONet with 3D Fourier Neural Operator trunk
  4. afno3d          : Residual UAV-DeepONet with 3D Adaptive Fourier Neural Operator trunk
  5. transolver      : Residual UAV-DeepONet with Physics-Attention (Transolver) trunk
  (plus optional mlp trunk via --operators)

Designed for full-resolution 6x6 km high-resolution CFD meshes on V100-SXM2-32GB using
OnTheFlyGeometryCache (zero hidden.npy disk bloat), precomputed log support_cache
(zero 30M-pt KD-tree rebuilds during training/evaluation), and single-pass chunked eval.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_operators import summarize_rows
from scripts.benchmark_patch_sparse import _sparse_features_from_tree, train_sparse_patch_on_logs
from uavrec.data.cases import discover_cases
from uavrec.data.wind_support import CFDWind, WindSupport
from uavrec.paths import PROJECT_ROOT, _merge, data_root, load_config, validate_splits
from uavrec.pipeline import case_groups, dataset_identity, read_json, write_csv, write_json
from uavrec.planning.ppo import CasePool
from uavrec.wind.assimilation import decision_for_count, geometric_log, read_logs, train_operator
from uavrec.wind.deeponet_data import file_hash, precompute_log_support, task_scale
from uavrec.wind.model import (
    STATIC_CHANNELS,
    load_checkpoint,
    predict,
    select_device,
)
from uavrec.wind.train import train as train_background


def _prepare_case_history_worker(task):
    case, cfg, split_index, split_name, case_index, n_logs, log_dir, support_path, resume = task
    log_dir = Path(log_dir)
    support_path = Path(support_path)
    expected_logs = [log_dir / f"{i:03d}-geometry.npz" for i in range(n_logs)]
    if resume and support_path.is_file() and all(p.is_file() for p in expected_logs):
        return f"[histories] skipped existing {split_name}/{case.id}"

    log_dir.mkdir(parents=True, exist_ok=True)
    geom = case.x(mmap_mode="r")
    support = WindSupport(geom[:, :3], case.ground, cfg)
    truth = CFDWind(support, case.y(mmap_mode="r"), task_scale(cfg))
    try:
        for i in range(n_logs):
            target = expected_logs[i]
            if resume and target.is_file():
                continue
            seed = np.random.SeedSequence([cfg["train"]["seed"], 401, split_index, case_index, i])
            log = geometric_log(support.ground, truth, cfg, seed)
            if not len(log["uav_time_s"]):
                raise ValueError(f"{case.id}: no supported UAV measurements for {split_name}")
            tmp = target.with_name(target.stem + ".tmp.npz")
            np.savez_compressed(tmp, **log)
            tmp.replace(target)
        precompute_log_support(case, expected_logs, cfg, support_path, support=support)
    finally:
        case.release()
        case.__dict__.pop("ground", None)
    return f"[histories] built {split_name}/{case.id} ({n_logs} log(s))"


def stage_histories(cfg, groups_obj, out_dir, workers=4, resume=False):
    logs_root = out_dir / "histories"
    support_root = out_dir / "support_cache"
    support_root.mkdir(parents=True, exist_ok=True)

    tasks = []
    n_train_logs = int(cfg["deeponet"]["train_logs_per_case"])
    for split_index, (split_name, case_list) in enumerate(groups_obj.items()):
        n_logs = n_train_logs if split_name == "train" else 1
        for case_index, case in enumerate(case_list):
            tasks.append((
                case,
                cfg,
                split_index,
                split_name,
                case_index,
                n_logs,
                logs_root / split_name / case.id,
                support_root / f"{case.id}.npz",
                resume,
            ))

    t0 = time.perf_counter()
    n_workers = max(1, min(int(workers), len(tasks) or 1))
    print(f"=== Stage histories: {len(tasks)} cases (workers={n_workers}) ===", flush=True)
    if n_workers == 1:
        for task in tasks:
            print(" ", _prepare_case_history_worker(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            for msg in executor.map(_prepare_case_history_worker, tasks):
                print(" ", msg, flush=True)
    print(f"Stage histories finished in {time.perf_counter() - t0:.1f}s", flush=True)


def _op_summary_from_history(history, ckpt_path, model_params, train_s, residual_params=None):
    val_curve = [(r["epoch"], r["val_rmse_m_s"]) for r in history if "val_rmse_m_s" in r]
    if val_curve:
        best_ep, best_val = min(val_curve, key=lambda x: x[1])
    else:
        best_ep, best_val = len(history), float("nan")
    peaks = [r["peak_cuda_gib"] for r in history if "peak_cuda_gib" in r]
    return dict(
        checkpoint=str(ckpt_path),
        sha256=file_hash(ckpt_path),
        total_parameters=int(model_params),
        residual_parameters=int(model_params if residual_params is None else residual_params),
        best_epoch=int(best_ep),
        best_val_rmse_m_s=float(best_val),
        train_seconds=round(float(train_s), 2),
        peak_cuda_gib=max(peaks) if peaks else None,
    )


def stage_background(cfg, out_dir, device, resume=False):
    bg_dir = out_dir / "background"
    best_ckpt = bg_dir / "best.pt"
    last_ckpt = bg_dir / "last.pt"
    summary_path = bg_dir / "summary.json"
    if resume and best_ckpt.is_file() and summary_path.is_file():
        print(f"=== Stage background: skipped completed ({best_ckpt}) ===", flush=True)
        return best_ckpt
    resume_arg = last_ckpt if (resume and last_ckpt.is_file()) else None
    print(f"\n=== Stage background: Patch-solver static (device={device}, resume={bool(resume_arg)}) ===", flush=True)
    summary = train_background(cfg, "static", bg_dir, device=device, resume=resume_arg)
    write_json(summary_path, summary)
    return best_ckpt


def stage_patch_sparse(cfg, pool, ids, out_dir, resume=False):
    ps_dir = out_dir / "operators" / "patch_sparse"
    best_ckpt = ps_dir / "best.pt"
    last_ckpt = ps_dir / "last.pt"
    summary_path = ps_dir / "summary.json"
    if resume and best_ckpt.is_file() and summary_path.is_file():
        print(f"=== Stage patch_sparse: skipped completed ({best_ckpt}) ===", flush=True)
        return best_ckpt
    resume_arg = last_ckpt if (resume and last_ckpt.is_file()) else None
    epochs = int(cfg["train"]["epochs"])
    print(f"\n=== Stage patch_sparse: sparse_uav (epochs={epochs}, device={pool.device}, resume={bool(resume_arg)}) ===", flush=True)
    train_sparse_patch_on_logs(cfg, pool, ids, out_dir / "histories", ps_dir, epochs=epochs, resume=resume_arg)
    return best_ckpt


def stage_operators(cfg, pool, ids, out_dir, operators, resume=False):
    logs_dir = out_dir / "histories"
    built = {}
    for op in operators:
        op_dir = out_dir / "operators" / op
        best_ckpt = op_dir / "best.pt"
        last_ckpt = op_dir / "last.pt"
        summary_path = op_dir / "summary.json"
        hist_path = op_dir / "history.json"
        if resume and best_ckpt.is_file() and summary_path.is_file() and hist_path.is_file():
            print(f"=== Stage operator [{op}]: skipped completed ({best_ckpt}) ===", flush=True)
            built[op] = best_ckpt
            continue
        op_cfg = copy.deepcopy(cfg)
        op_cfg["deeponet"]["trunk_type"] = op
        resume_arg = last_ckpt if (resume and last_ckpt.is_file()) else None
        print(
            f"\n=== Stage operator [{op}]: epochs={op_cfg['deeponet']['epochs']}, "
            f"lr_schedule={op_cfg['deeponet'].get('lr_schedule', 'none')}, "
            f"amp={op_cfg['deeponet'].get('amp', False)}, resume={bool(resume_arg)} ===",
            flush=True,
        )
        t0 = time.perf_counter()
        ckpt, history = train_operator(op_cfg, pool, ids, logs_dir, "time", op_dir, resume=resume_arg)
        train_s = time.perf_counter() - t0
        write_json(hist_path, history)
        model, _ = load_checkpoint(ckpt, "cpu")
        total_p = sum(p.numel() for p in model.parameters())
        bg_p = sum(p.numel() for p in model.background.parameters())
        summary = dict(
            mode="time",
            trunk_type=op,
            **_op_summary_from_history(history, ckpt, total_p, train_s, residual_params=total_p - bg_p),
        )
        write_json(summary_path, summary)
        built[op] = ckpt
    return built


def _eval_node_pool(size, cfg, case_index):
    eval_cap = int(cfg["train"].get("eval_points", 0))
    rng = np.random.default_rng(np.random.SeedSequence([cfg["train"]["seed"], 715, case_index]))
    if not eval_cap or eval_cap >= size:
        # Deterministic shuffle avoids spatial clustering in contiguous mesh chunks,
        # which otherwise causes huge voxel patches and O(n^2) local-attention OOM.
        return rng.permutation(size).astype(np.int64)
    return rng.choice(size, eval_cap, replace=False).astype(np.int64)


def _finalize_metric_row(op_name, split, case_id, count, n_pts, sse_vec, true_ss, elapsed, scale):
    comp_rmse = np.sqrt(sse_vec / max(n_pts, 1))
    total_rmse = float(np.sqrt(sse_vec.sum() / max(3 * n_pts, 1)))
    rel_l2 = float(np.sqrt(sse_vec.sum() / max(true_ss, 1e-12)))
    return dict(
        operator=op_name,
        split=split,
        scene=case_id.split("@")[0],
        case=case_id,
        observations=int(count),
        points=int(n_pts),
        rmse_m_s=total_rmse,
        rmse_ref_m_s=total_rmse / scale,
        rmse_u_m_s=float(comp_rmse[0]),
        rmse_v_m_s=float(comp_rmse[1]),
        rmse_w_m_s=float(comp_rmse[2]),
        relative_l2_pct=100.0 * rel_l2,
        seconds=float(elapsed),
    )


@torch.no_grad()
def stage_evaluate(cfg, pool, ids, out_dir, device, operators, include_patch_sparse=True, resume=False):
    logs_dir = out_dir / "histories"
    eval_ids = {sp: ids[sp] for sp in ("validation", "test_direction", "test_terrain") if ids.get(sp)}
    cap = int(cfg["train"]["inference_points"])
    ctx_n = int(cfg["train"]["inference_context_points"])
    amp_bg = bool(cfg["train"]["amp"]) and str(device).startswith("cuda")

    # Load all trained DeepONet operators
    deeponet_models = {}
    op_meta = {}
    for op in operators:
        op_dir = out_dir / "operators" / op
        ckpt_path = op_dir / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing operator checkpoint: {ckpt_path}")
        model, _ = load_checkpoint(ckpt_path, device)
        model.eval().requires_grad_(False)
        deeponet_models[op] = model
        summary_file = op_dir / "summary.json"
        if summary_file.is_file():
            op_meta[op] = read_json(summary_file)
        else:
            total_p = sum(p.numel() for p in model.parameters())
            bg_p = sum(p.numel() for p in model.background.parameters())
            hist = read_json(op_dir / "history.json") if (op_dir / "history.json").is_file() else []
            op_meta[op] = dict(trunk_type=op, **_op_summary_from_history(hist, ckpt_path, total_p, 0.0, total_p - bg_p))

    # Optionally load patch_sparse
    ps_model = None
    if include_patch_sparse:
        ps_dir = out_dir / "operators" / "patch_sparse"
        ps_ckpt = ps_dir / "best.pt"
        if ps_ckpt.is_file():
            ps_model, _ = load_checkpoint(ps_ckpt, device)
            ps_model.eval().requires_grad_(False)
            ps_hist = read_json(ps_dir / "history.json") if (ps_dir / "history.json").is_file() else []
            ps_params = sum(p.numel() for p in ps_model.parameters())
            op_meta["patch_sparse"] = dict(
                trunk_type="patch_sparse",
                model_mode="sparse_uav",
                **_op_summary_from_history(
                    ps_hist, ps_ckpt, ps_params,
                    read_json(ps_dir / "summary.json").get("train_seconds", 0.0) if (ps_dir / "summary.json").is_file() else 0.0,
                ),
            )

    # Background summary metadata
    bg_dir = out_dir / "background"
    if (bg_dir / "best.pt").is_file():
        bg_hist = read_json(bg_dir / "history.json") if (bg_dir / "history.json").is_file() else []
        bg_sum = read_json(bg_dir / "summary.json") if (bg_dir / "summary.json").is_file() else {}
        bg_params = bg_sum.get("parameters", sum(p.numel() for p in pool.background.parameters()))
        op_meta["background_only"] = dict(
            trunk_type="background_only",
            **_op_summary_from_history(bg_hist, bg_dir / "best.pt", bg_params, bg_sum.get("seconds", 0.0)),
        )

    total_eval_cases = sum(len(v) for v in eval_ids.values())
    print(
        f"\n=== Stage evaluate: {total_eval_cases} held-out cases, eval_points={cfg['train'].get('eval_points', 0)} (0=ALL nodes) ===",
        flush=True,
    )
    eval_cache_dir = out_dir / "operators" / "eval_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    done_cases = 0
    for split, case_ids in eval_ids.items():
        for case_index, case_id in enumerate(case_ids):
            case_cache = eval_cache_dir / f"{split}__{case_id}.json"
            if resume and case_cache.is_file():
                rows.extend(read_json(case_cache))
                done_cases += 1
                print(f"  [{done_cases}/{total_eval_cases}] {split}/{case_id} loaded from cache", flush=True)
                continue
            case_rows = []
            t_case = time.perf_counter()
            features = pool.features(case_id)
            truth = pool.cases[case_id].y(mmap_mode="r")
            geom_mm = features.geometry
            history_log = read_logs(logs_dir / split / case_id)[0]
            counts = sorted({min(c, len(history_log["uav_time_s"])) for c in cfg["deeponet"]["eval_histories"]})
            base_ids = _eval_node_pool(len(geom_mm), cfg, case_index)

            # Prepare observations, used-node masks, trunk contexts, and encoded histories per count
            used_by_count = {}
            obs_by_count = {}
            decisions = {}
            for count in counts:
                decision = decision_for_count(history_log, count)
                decisions[count] = decision
                obs, used = features.observations(history_log, decision)
                obs_by_count[count] = obs
                used_by_count[count] = used

            trunk_ctx = {}
            encoded_hist = {op: {} for op in deeponet_models}
            init_time = {op: 0.0 for op in deeponet_models}
            for op, model in deeponet_models.items():
                t0 = time.perf_counter()
                trunk_ctx[op] = features.context(model)
                ctx_dt = time.perf_counter() - t0
                init_time[op] = ctx_dt
                for count in counts:
                    t1 = time.perf_counter()
                    encoded_hist[op][count] = model.encode_history(obs_by_count[count])
                    init_time[(op, count)] = ctx_dt + (time.perf_counter() - t1)

            # Accumulators keyed by (op_name, count)
            acc = {}
            all_ops = ["background_only", *deeponet_models.keys()]
            for op in all_ops:
                for count in counts:
                    acc[(op, count)] = dict(
                        sse=np.zeros(3, dtype=np.float64),
                        true_ss=0.0,
                        n_pts=0,
                        seconds=init_time.get((op, count), 0.0),
                    )

            chunk_size = cap if cap > 0 else len(base_ids)
            if cap > 0 and ctx_n > 0 and len(geom_mm) > cap:
                chunk_step = max(1, cap - min(ctx_n, cap // 4))
            else:
                chunk_step = chunk_size

            # Single-pass over base_ids for background_only + all DeepONet models
            for start in range(0, len(base_ids), chunk_step):
                stop = min(start + chunk_step, len(base_ids))
                sub_ids = base_ids[start:stop]

                t0 = time.perf_counter()
                geom_t, hid_t, bg_t = features.nodes(sub_ids)
                if str(device).startswith("cuda"):
                    torch.cuda.synchronize()
                bg_dt = time.perf_counter() - t0
                bg_np = bg_t.detach().cpu().numpy().astype(np.float64) * features.scale
                true_np = np.asarray(truth[sub_ids], dtype=np.float64) * features.scale

                for count in counts:
                    used = used_by_count[count]
                    mask = ~np.isin(sub_ids, used) if len(used) else slice(None)
                    t_masked = true_np[mask]
                    b_masked = bg_np[mask]
                    n_valid = len(t_masked)
                    if n_valid == 0:
                        continue
                    diff_bg = b_masked - t_masked
                    sse_bg = np.sum(diff_bg * diff_bg, axis=0)
                    tss = float(np.sum(t_masked * t_masked))

                    a_bg = acc[("background_only", count)]
                    a_bg["sse"] += sse_bg
                    a_bg["true_ss"] += tss
                    a_bg["n_pts"] += n_valid
                    a_bg["seconds"] += bg_dt

                    for op, model in deeponet_models.items():
                        a_op = acc[(op, count)]
                        if count == 0:
                            a_op["sse"] += sse_bg
                            a_op["true_ss"] += tss
                            a_op["n_pts"] += n_valid
                            a_op["seconds"] += bg_dt
                            continue
                        t1 = time.perf_counter()
                        pred_t = model.decode(geom_t, hid_t, bg_t, encoded_hist[op][count], trunk_ctx[op])
                        if str(device).startswith("cuda"):
                            torch.cuda.synchronize()
                        dec_dt = time.perf_counter() - t1
                        pred_np = pred_t.detach().cpu().numpy().astype(np.float64) * features.scale
                        diff_op = pred_np[mask] - t_masked
                        a_op["sse"] += np.sum(diff_op * diff_op, axis=0)
                        a_op["true_ss"] += tss
                        a_op["n_pts"] += n_valid
                        a_op["seconds"] += bg_dt + dec_dt

            for op in all_ops:
                for count in counts:
                    a_rec = acc[(op, count)]
                    case_rows.append(_finalize_metric_row(
                        op, split, case_id, count, a_rec["n_pts"], a_rec["sse"], a_rec["true_ss"], a_rec["seconds"], features.scale
                    ))

            # Chunked full-cloud evaluation for patch_sparse
            if ps_model is not None:
                from uavrec.wind.history import causal_history

                ps_limit = int(cfg["deeponet"]["history_limit"])
                ctx_count = min(ctx_n if ctx_n > 0 else 1024, len(geom_mm))
                ctx_ids = np.linspace(0, len(geom_mm) - 1, ctx_count, dtype=int)
                ctx_geom = np.asarray(geom_mm[ctx_ids, :STATIC_CHANNELS], dtype=np.float32)
                ctx_xyz = np.asarray(geom_mm[ctx_ids, :3], dtype=np.float64)

                for count in counts:
                    if count == 0:
                        a_bg = acc[("background_only", 0)]
                        case_rows.append(_finalize_metric_row(
                            "patch_sparse", split, case_id, 0, a_bg["n_pts"], a_bg["sse"], a_bg["true_ss"], 0.0, features.scale
                        ))
                        continue

                    hist = causal_history(history_log, decisions[count], ps_limit)
                    meas_uvw_ref = np.asarray(hist["uav_uvw"], dtype=np.float64) / features.scale
                    t_prep = time.perf_counter()
                    from scipy.spatial import cKDTree
                    tree = cKDTree(np.asarray(hist["uav_xyz"], dtype=np.float64))
                    ctx_sparse = _sparse_features_from_tree(ctx_xyz, tree, meas_uvw_ref, cfg)
                    ctx_feats = np.concatenate([ctx_geom, ctx_sparse], axis=1).astype(np.float32)
                    ps_seconds = time.perf_counter() - t_prep

                    sse_ps = np.zeros(3, dtype=np.float64)
                    tss_ps = 0.0
                    n_ps = 0
                    used = used_by_count[count]
                    ps_step = max(1, cap - len(ctx_feats)) if (cap > 0 and len(base_ids) + len(ctx_feats) > cap) else len(base_ids)

                    for start in range(0, len(base_ids), ps_step):
                        stop = min(start + ps_step, len(base_ids))
                        sub_ids = base_ids[start:stop]
                        mask = ~np.isin(sub_ids, used) if len(used) else slice(None)
                        eval_sub = sub_ids[mask]
                        if not len(eval_sub):
                            continue
                        t1 = time.perf_counter()
                        sub_geom = np.asarray(geom_mm[eval_sub, :STATIC_CHANNELS], dtype=np.float32)
                        sub_sparse = _sparse_features_from_tree(sub_geom[:, :3], tree, meas_uvw_ref, cfg)
                        feats = np.concatenate([sub_geom, sub_sparse], axis=1).astype(np.float32)
                        append_ctx = bool(cap > 0 and len(geom_mm) > cap)
                        inp = np.vstack([feats, ctx_feats]) if append_ctx else feats
                        pred_np = predict(ps_model, inp, device, amp=amp_bg, max_points=0)[:len(eval_sub)].astype(np.float64) * features.scale
                        ps_seconds += time.perf_counter() - t1
                        true_np = np.asarray(truth[eval_sub], dtype=np.float64) * features.scale
                        diff_ps = pred_np - true_np
                        sse_ps += np.sum(diff_ps * diff_ps, axis=0)
                        tss_ps += float(np.sum(true_np * true_np))
                        n_ps += len(eval_sub)

                    case_rows.append(_finalize_metric_row(
                        "patch_sparse", split, case_id, count, n_ps, sse_ps, tss_ps, ps_seconds, features.scale
                    ))

            write_json(case_cache, case_rows)
            rows.extend(case_rows)
            pool.cases[case_id].release()
            done_cases += 1
            print(f"  [{done_cases}/{total_eval_cases}] {split}/{case_id} evaluated in {time.perf_counter() - t_case:.1f}s", flush=True)

    op_out = out_dir / "operators"
    op_out.mkdir(parents=True, exist_ok=True)
    write_csv(op_out / "operator_reconstruction.csv", rows)
    summary = summarize_rows(rows)
    bg_path = out_dir / "background" / "best.pt"
    deep_ops = [k for k in operators if k in op_meta]
    best_op = min(deep_ops, key=lambda k: op_meta[k]["best_val_rmse_m_s"]) if deep_ops else None
    report = dict(
        axis="axis1_wind_reconstruction",
        config=cfg,
        background_sha256=file_hash(bg_path) if bg_path.is_file() else None,
        best_operator_by_validation=best_op,
        operators=op_meta,
        evaluation=summary,
    )
    write_json(op_out / "operator_summary.json", report)

    ordered_ops = ["background_only"]
    if ps_model is not None:
        ordered_ops.append("patch_sparse")
    ordered_ops.extend(op for op in operators if op in summary["by_split"])
    _write_axis1_report(out_dir / "axis1_report.md", report, ordered_ops)
    print(f"\nAxis 1 report written to {out_dir / 'axis1_report.md'}", flush=True)
    return report


def _write_axis1_report(path, report, ordered_ops):
    summary = report["evaluation"]["by_split"]
    op_meta = report["operators"]
    counts = sorted({int(c) for op in ordered_ops for sp in summary.get(op, {}).values() for c in sp})
    ref_obs = 30 if 30 in counts else (counts[-1] if counts else 0)

    lines = [
        "# Axis 1 Wind-Field Reconstruction Benchmark Report\n",
        f"- Best DeepONet operator on validation: `{report['best_operator_by_validation']}`",
        f"- Reference obs count for summary table: `obs={ref_obs}`\n",
        f"## Summary at `obs={ref_obs}`\n",
        "| Model | Residual/Model Params | Best Epoch | Val RMSE (m/s) | Test-Dir RMSE (m/s) | Test-Dir L2 (%) | Test-Ter RMSE (m/s) | Test-Ter L2 (%) | Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for op in ordered_ops:
        meta = op_meta.get(op, {})
        params = meta.get("residual_parameters", meta.get("total_parameters", 0))
        best_ep = meta.get("best_epoch", "-")
        val_r = meta.get("best_val_rmse_m_s", float("nan"))
        td = summary.get(op, {}).get("test_direction", {}).get(str(ref_obs))
        tt = summary.get(op, {}).get("test_terrain", {}).get(str(ref_obs))
        td_r = f"{td['rmse_m_s']:.4f}" if td else "-"
        td_l2 = f"{td['relative_l2_pct']:.2f}%" if td else "-"
        tt_r = f"{tt['rmse_m_s']:.4f}" if tt else "-"
        tt_l2 = f"{tt['relative_l2_pct']:.2f}%" if tt else "-"
        lat = f"{(tt or td)['mean_ms']:.1f}" if (tt or td) else "-"
        val_str = f"{val_r:.4f}" if isinstance(val_r, (int, float)) and math.isfinite(val_r) else "-"
        lines.append(f"| `{op}` | {params:,} | {best_ep} | {val_str} | {td_r} | {td_l2} | {tt_r} | {tt_l2} | {lat} |")

    for split in ("test_direction", "test_terrain", "validation"):
        if not any(split in summary.get(op, {}) for op in ordered_ops):
            continue
        lines.append(f"\n## `{split}` RMSE (m/s) vs Observation Count\n")
        header = "| Model | " + " | ".join(f"obs={c}" for c in counts) + " |"
        sep = "| --- | " + " | ".join("---:" for _ in counts) + " |"
        lines.extend([header, sep])
        for op in ordered_ops:
            sp_map = summary.get(op, {}).get(split, {})
            vals = [f"{sp_map[str(c)]['rmse_m_s']:.4f}" if str(c) in sp_map else "-" for c in counts]
            lines.append(f"| `{op}` | " + " | ".join(vals) + " |")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(PROJECT_ROOT / "config" / "server_axis1_v100.json"))
    p.add_argument("--splits-config", default=None, help="JSON file from prepare_server_data.py providing splits/data_root")
    p.add_argument("--data-root", default=None, help="Override paths.data_root")
    p.add_argument("--out", required=True, help="Output directory for Axis 1 run artifacts")
    p.add_argument("--operators", nargs="*", default=["fno3d", "afno3d", "transolver"],
                   help="DeepONet trunk operators to train/evaluate")
    p.add_argument("--no-patch-sparse", action="store_true", help="Exclude patch_sparse baseline")
    p.add_argument("--stage", choices=["all", "histories", "background", "patch_sparse", "operators", "evaluate"],
                   default="all")
    p.add_argument("--eval-points", type=int, default=None, help="Override train.eval_points (0 = ALL CFD nodes)")
    p.add_argument("--epochs", type=int, default=None, help="Optional epoch count override for all models")
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--workers", type=int, default=4, help="Worker processes for stage_histories")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    out_dir = Path(a.out).resolve()
    manifest_path = out_dir / "axis1_manifest.json"
    if (a.stage == "all") and manifest_path.is_file() and not a.resume:
        raise FileExistsError(f"{out_dir} already has a run; pass --resume or use a new --out directory")

    cfg = load_config(a.config)
    if a.splits_config:
        sc = read_json(Path(a.splits_config))
        if "splits" in sc:
            cfg["splits"] = sc["splits"]
        if a.data_root is None and isinstance(sc.get("paths"), dict) and sc["paths"].get("data_root"):
            cfg["paths"]["data_root"] = sc["paths"]["data_root"]
    if a.data_root:
        cfg["paths"]["data_root"] = str(Path(a.data_root).resolve())
    if a.epochs is not None:
        cfg["train"]["epochs"] = int(a.epochs)
        cfg["deeponet"]["epochs"] = int(a.epochs)
    if a.eval_points is not None:
        cfg["train"]["eval_points"] = int(a.eval_points)
    cfg["paths"]["outputs"] = str(out_dir)
    validate_splits(cfg)

    root = data_root(cfg)
    cases = discover_cases(root, strict=True)
    groups_obj = case_groups(cases, cfg)
    ids = {split: [c.id for c in group] for split, group in groups_obj.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        schema=1,
        axis="axis1_wind_reconstruction",
        splits=cfg["splits"],
        operators=list(a.operators),
        include_patch_sparse=not a.no_patch_sparse,
        dataset=dataset_identity(cases, root),
    )
    if a.resume and manifest_path.is_file():
        saved = read_json(manifest_path)
        if saved.get("splits") != cfg["splits"]:
            raise ValueError("resume splits differ from saved axis1_manifest.json")
    else:
        write_json(manifest_path, manifest)

    torch.set_num_threads(a.threads)

    if a.stage in ("all", "histories"):
        stage_histories(cfg, groups_obj, out_dir, workers=a.workers, resume=a.resume)
    if a.stage == "histories":
        return 0

    device = select_device(a.device, cfg["train"]["min_free_cuda_gib"])
    print(
        f"Preflight: {len(cases)} cases, splits={{ {', '.join(f'{k}:{len(v)}' for k, v in ids.items())} }}, "
        f"device={device}, geometry_cache_mode={cfg['deeponet'].get('geometry_cache_mode', 'disk')}",
        flush=True,
    )

    if a.stage in ("all", "background"):
        bg_ckpt = stage_background(cfg, out_dir, device, resume=a.resume)
    else:
        bg_ckpt = out_dir / "background" / "best.pt"
        if not bg_ckpt.is_file():
            raise FileNotFoundError(f"Missing background checkpoint: {bg_ckpt}")
    if a.stage == "background":
        return 0

    bg_model, _ = load_checkpoint(bg_ckpt, device)
    pool = CasePool(cases, cfg, out_dir / "geometry_cache", device, support_cache_dir=out_dir / "support_cache")
    pool.set_background(bg_model, file_hash(bg_ckpt))

    if a.stage in ("all", "patch_sparse") and not a.no_patch_sparse:
        stage_patch_sparse(cfg, pool, ids, out_dir, resume=a.resume)
    if a.stage == "patch_sparse":
        return 0

    if a.stage in ("all", "operators"):
        stage_operators(cfg, pool, ids, out_dir, a.operators, resume=a.resume)
    if a.stage == "operators":
        return 0

    if a.stage in ("all", "evaluate"):
        stage_evaluate(cfg, pool, ids, out_dir, device, a.operators, include_patch_sparse=not a.no_patch_sparse, resume=a.resume)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
