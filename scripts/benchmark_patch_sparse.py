"""Axis 1 + Cross-Axis Fair Baseline: Original Patch-solver (sparse_uav) on UAV wind logs.

Trains WindModel(cfg, mode="sparse_uav") — 11-channel KD-Tree nearest-observation wind + distance
concatenation derived from 3D-Wind-Field-Prediction-Terrain/Patchsolver — on the exact same
3-terrain dataset split and fixed training/validation/test UAV histories (`histories/attempt-001`)
used by MLP / FNO-3D / AFNO-3D / Transolver, then evaluates:
  1) Axis 1: Offline wind reconstruction RMSE / relative L2 across obs = 0, 6, 12, 30, 60.
  2) Cross-Axis: Online closed-loop flight inside NavigationEnv under Online-Wind-A* (48 test missions).

Results are stored cleanly under `<benchmark_dir>/operators/patch_sparse/` and idempotently
merged into `operator_reconstruction.csv`, `operator_summary.json`,
`operator_closed_loop_missions.csv`, and `operator_closed_loop_summary.json` without modifying
any existing operator checkpoints or results.
"""
import argparse
import copy
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_operators import summarize_rows as summarize_reconstruction_rows
from scripts.benchmark_planners import select_missions, summarize_missions
from uavrec.data.cases import discover_cases
from uavrec.pipeline import case_groups, read_json, stage_artifact, write_csv, write_json
from uavrec.planning.online_closed_loop import run_closed_loop_mission
from uavrec.planning.ppo import CasePool
from uavrec.wind.assimilation import decision_for_count, read_logs, unobserved_points
from uavrec.wind.deeponet_data import file_hash
from uavrec.wind.history import causal_history
from uavrec.wind.model import (
    STATIC_CHANNELS,
    WindModel,
    autocast_dtype,
    load_checkpoint,
    predict,
    save_checkpoint,
    select_device,
)
from uavrec.wind.sparse import measurement_features


def _sparse_features_from_tree(points, tree, meas_uvw_ref, cfg):
    """KD-Tree nearest-observation wind + normalized distance channels (workers=1 for low overhead)."""
    if cfg["sparse"]["distance_scale_m"] <= 0:
        raise ValueError("distance scale must be positive")
    dist, idx = tree.query(np.asarray(points, dtype=np.float64), k=1, workers=1)
    feats = [meas_uvw_ref[idx]]
    if cfg["sparse"]["with_distance"]:
        feats.append((dist / cfg["sparse"]["distance_scale_m"])[:, None])
    return np.concatenate(feats, axis=1).astype(np.float32)


class SparsePatchWind:
    """Provider exposing WindModel(mode='sparse_uav') via the ReconstructedWind interface."""

    def __init__(self, model, features, cfg, device):
        self.model = model.eval()
        self.features = features
        self.cfg = cfg
        self.device = str(device)
        self.amp = bool(cfg["train"]["amp"])
        self.limit = int(cfg["deeponet"]["history_limit"])
        self.max_points = int(cfg["train"]["inference_points"])
        self.context_points = int(cfg["train"]["inference_context_points"])

        n_geo = len(features.geometry)
        ctx_count = min(self.context_points if self.context_points > 0 else 1024, n_geo)
        self.context_ids = np.linspace(0, n_geo - 1, ctx_count, dtype=int)
        self.context_geom = np.asarray(features.geometry[self.context_ids, :STATIC_CHANNELS], dtype=np.float32)
        self.context_xyz = np.asarray(features.geometry[self.context_ids, :3], dtype=np.float64)

        self._obs_cache_key = None
        self._obs_cache_val = None

    def _prepare_obs(self, hist):
        xyz = hist["uav_xyz"]
        uvw = hist["uav_uvw"]
        key = (len(xyz), xyz.tobytes(), uvw.tobytes())
        if self._obs_cache_key == key and self._obs_cache_val is not None:
            return self._obs_cache_val

        # Convert mission-scale onboard measurements (e.g. 6 m/s) to dataset reference scale (10 m/s).
        meas_uvw_ref = np.asarray(uvw, dtype=np.float64) / self.features.scale
        tree = cKDTree(np.asarray(xyz, dtype=np.float64))
        ctx_sparse = _sparse_features_from_tree(self.context_xyz, tree, meas_uvw_ref, self.cfg)
        ctx_feats = np.concatenate([self.context_geom, ctx_sparse], axis=1).astype(np.float32)
        val = (tree, meas_uvw_ref, ctx_feats)
        self._obs_cache_key = key
        self._obs_cache_val = val
        return val

    @torch.no_grad()
    def node_prediction(self, indices, history, decision_time, append_global_context=False):
        indices = np.asarray(indices, dtype=int)
        if not len(indices):
            return np.empty((0, 3), dtype=np.float32)

        hist = causal_history(history, decision_time, self.limit)
        if not len(hist["uav_xyz"]):
            return np.array(self.features.cache["background"][indices], dtype=np.float32, copy=True)

        tree, meas_uvw_ref, ctx_feats = self._prepare_obs(hist)
        geom = np.asarray(self.features.geometry[indices, :STATIC_CHANNELS], dtype=np.float32)
        sparse_f = _sparse_features_from_tree(geom[:, :3], tree, meas_uvw_ref, self.cfg)
        feats = np.concatenate([geom, sparse_f], axis=1).astype(np.float32)

        if not append_global_context:
            return predict(self.model, feats, self.device, amp=self.amp,
                           max_points=self.max_points, context_points=self.context_points)

        if not self.max_points or len(feats) + len(ctx_feats) <= self.max_points:
            full = np.vstack([feats, ctx_feats])
            return predict(self.model, full, self.device, amp=self.amp, max_points=0)[:len(feats)]

        step = max(1, self.max_points - len(ctx_feats))
        out = np.empty((len(feats), 3), dtype=np.float32)
        for start in range(0, len(feats), step):
            stop = min(start + step, len(feats))
            full = np.vstack([feats[start:stop], ctx_feats])
            out[start:stop] = predict(self.model, full, self.device, amp=self.amp, max_points=0)[:stop - start]
        return out

    def query(self, xyz, history, decision_time):
        indices, weights, valid = self.features.support.neighbors(xyz)
        unique, inverse = np.unique(indices[valid], return_inverse=True)
        values = np.zeros((len(valid), 3), dtype=np.float32)
        if valid.any():
            predicted = self.node_prediction(unique, history, decision_time, append_global_context=True)
            predicted = predicted[inverse.ravel()].reshape(indices[valid].shape + (3,))
            values[valid] = np.einsum("nk,nkc->nc", weights[valid], predicted) * self.features.scale
            valid &= np.isfinite(values).all(axis=1)
            values[~valid] = 0
        return values, valid


def compute_log_stats(pool, train_case_ids, logs_path, cfg):
    """Streaming float64 normalization stats matching WindModel(sparse_uav) inputs & reference outputs."""
    def moments(arrays):
        n, total, squares = 0, None, None
        for a in arrays:
            a = np.asarray(a, np.float64)
            if not len(a):
                continue
            n += len(a)
            s = a.sum(0)
            sq = (a * a).sum(0)
            total = s if total is None else total + s
            squares = sq if squares is None else squares + sq
        mean = total / n
        return mean, np.sqrt(np.maximum(squares / n - mean * mean, 0.0))

    def geom_blocks():
        for cid in train_case_ids:
            x_mm = pool.cases[cid].x(mmap_mode="r")
            for start in range(0, len(x_mm), 65536):
                yield x_mm[start:start + 65536, :STATIC_CHANNELS]
            pool.cases[cid].release()

    def target_blocks():
        for cid in train_case_ids:
            y_mm = pool.cases[cid].y(mmap_mode="r")
            for start in range(0, len(y_mm), 65536):
                yield y_mm[start:start + 65536]
            pool.cases[cid].release()

    mi, si = moments(geom_blocks())
    mean_out, std_out = moments(target_blocks())

    rng = np.random.default_rng(cfg["train"]["seed"])
    limit = int(cfg["deeponet"]["history_limit"])

    def sparse_blocks():
        for cid in train_case_ids:
            geom_mm = pool.cases[cid].x(mmap_mode="r")
            scale = float(cfg["mission"]["wind_speed_m_s"]) / float(cfg["dataset"]["reference_speed_m_s"])
            records = read_logs(logs_path / "train" / cid)
            for _ in range(3):
                rec = records[int(rng.integers(len(records)))]
                n_rec = len(rec["uav_time_s"])
                count = int(rng.integers(max(1, n_rec // 4), n_rec + 1))
                decision = decision_for_count(rec, count)
                hist = causal_history(rec, decision, limit)
                ids = np.sort(rng.choice(len(geom_mm), min(4096, len(geom_mm)), replace=False))
                pts = np.asarray(geom_mm[ids, :3], dtype=np.float64)
                yield measurement_features(pts, hist["uav_xyz"], hist["uav_uvw"] / scale, cfg)
            pool.cases[cid].release()

    ms, ss = moments(sparse_blocks())
    mean_in = np.array(list(mi) + list(ms), dtype=np.float64)
    std_in = np.array(list(si) + list(ss), dtype=np.float64)
    return mean_in, std_in, mean_out, std_out


def evaluate_provider(cfg, pool, groups, logs_path, name, provider_factory):
    """Exact replica of benchmark_operators.evaluate_operator_detailed for any node_prediction provider."""
    rows = []
    for split, case_ids in groups.items():
        for case_index, case_id in enumerate(case_ids):
            features = pool.features(case_id)
            truth = pool.cases[case_id].y(mmap_mode="r")
            history = read_logs(logs_path / split / case_id)[0]
            provider = provider_factory(features)
            counts = sorted({min(count, len(history["uav_time_s"])) for count in cfg["deeponet"]["eval_histories"]})
            for count in counts:
                decision = decision_for_count(history, count)
                rng = np.random.default_rng(np.random.SeedSequence([cfg["train"]["seed"], 715, case_index, count]))
                _, used = features.observations(history, decision)
                ids = unobserved_points(features, used, rng, cfg["train"]["validation_points"])
                t0 = time.perf_counter()
                pred = provider.node_prediction(ids, history, decision)
                elapsed = time.perf_counter() - t0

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


def train_sparse_patch_on_logs(cfg, pool, groups, logs_path, out_dir, epochs=None, resume=None):
    """Train WindModel(mode='sparse_uav') on fixed UAV logs with matched split, budget, and seed."""
    import math

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "last.pt").exists() and resume is None:
        raise FileExistsError(f"{out_dir} already has a run; use --resume or a new output directory")
    seed = int(cfg["train"]["seed"])
    epochs = int(cfg["deeponet"]["epochs"] if epochs is None else epochs)
    lr = float(cfg["deeponet"]["lr"])
    n_pts = int(cfg["train"]["points_per_step"])
    limit = int(cfg["deeponet"]["history_limit"])
    tcfg = cfg["train"]
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    train_cases = groups["train"]
    val_groups = {"validation": groups["validation"]}

    model = WindModel(cfg, "sparse_uav")
    mean_in, std_in, mean_out, std_out = compute_log_stats(pool, train_cases, logs_path, cfg)
    model.set_stats(mean_in, std_in, mean_out, std_out)
    model.to(pool.device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[patch_sparse] parameters={n_params:,d}, epochs={epochs}, lr={lr}, device={pool.device}", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_cases) / grad_accum))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps_per_epoch, final_div_factor=1000.0
    )
    dev_str = str(pool.device)
    use_amp = bool(tcfg["amp"]) and dev_str.startswith("cuda")
    amp_dtype = autocast_dtype(pool.device) if use_amp else torch.float16
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    best, best_epoch = float("inf"), 0
    history, first_epoch = [], 1
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if dev_str.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best = state["history"], float(state["best"])
        best_epoch = int(state.get("best_epoch", 0))
        first_epoch = int(state["epoch"]) + 1

    log_cache = {cid: read_logs(logs_path / "train" / cid) for cid in train_cases}
    t0 = time.perf_counter()
    if dev_str.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        losses = []
        perm = rng.permutation(len(train_cases))
        for start_c in range(0, len(perm), grad_accum):
            window = perm[start_c:start_c + grad_accum]
            opt.zero_grad(set_to_none=True)
            for idx_c in window:
                case_id = train_cases[idx_c]
                records = log_cache[case_id]
                rec = records[int(rng.integers(len(records)))]
                n_rec = len(rec["uav_time_s"])
                count = int(rng.integers(max(1, n_rec // 4), n_rec + 1))
                decision = decision_for_count(rec, count)
                hist = causal_history(rec, decision, limit)

                features = pool.features(case_id)
                _, used = features.observations(rec, decision)
                ids = unobserved_points(features, used, rng, n_pts)
                if not len(ids):
                    raise ValueError(f"{case_id}: no unobserved training nodes")

                geom = np.asarray(features.geometry[ids, :STATIC_CHANNELS], dtype=np.float32)
                sparse_f = measurement_features(geom[:, :3], hist["uav_xyz"], hist["uav_uvw"] / features.scale, cfg).astype(np.float32)
                x_np = np.concatenate([geom, sparse_f], axis=1)
                y_np = np.asarray(pool.cases[case_id].y(mmap_mode="r")[ids], dtype=np.float32)

                x_t = torch.from_numpy(x_np).to(pool.device)
                y_t = torch.from_numpy(y_np).to(pool.device)
                x_n = (x_t - model.mean_in) / (model.std_in + 1e-8)
                y_n = (y_t - model.mean_out) / (model.std_out + 1e-8)

                with torch.autocast(device_type=dev_str.split(":")[0], dtype=amp_dtype, enabled=use_amp):
                    out = model.normalized_forward(x_n)
                loss = torch.mean((out.float() - y_n) ** 2)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite patch_sparse training loss at epoch {epoch} on {case_id}")
                backward_loss = loss if len(window) == 1 else (loss / len(window))
                scaler.scale(backward_loss).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["gradient_clip"], error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

        entry = dict(epoch=epoch, train_mse_normalized=float(np.mean(losses)), seconds=round(time.perf_counter() - t0, 2))
        if dev_str.startswith("cuda"):
            entry["peak_cuda_gib"] = round(float(torch.cuda.max_memory_allocated() / 2**30), 3)
        if epoch % int(tcfg["val_every"]) == 0 or epoch == epochs:
            model.eval()
            val_rows = evaluate_provider(
                cfg, pool, val_groups, logs_path, "patch_sparse",
                lambda f: SparsePatchWind(model, f, cfg, pool.device),
            )
            score = float(np.mean([r["rmse_m_s"] for r in val_rows]))
            entry["val_rmse_m_s"] = score
            if score < best:
                best = score
                best_epoch = epoch
                save_checkpoint(
                    out_dir / "best.pt",
                    model,
                    cfg,
                    dict(background_sha256=pool.background_hash, val_rmse_m_s=score, epoch=epoch),
                )
        history.append(entry)
        write_json(out_dir / "history.json", history)
        save_checkpoint(
            out_dir / "last.pt",
            model,
            cfg,
            dict(
                background_sha256=pool.background_hash,
                epoch=epoch,
                best_epoch=best_epoch,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),
                numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if dev_str.startswith("cuda") else None,
                history=history,
                best=best,
            ),
        )
        print(f"patch_sparse: {entry}", flush=True)

    train_s = time.perf_counter() - t0
    write_json(out_dir / "summary.json", dict(
        mode="sparse_uav",
        parameters=int(n_params),
        best_epoch=int(best_epoch),
        best_val_rmse_m_s=float(best),
        train_seconds=round(float(train_s), 2),
        epochs=epochs,
    ))
    return out_dir / "best.pt", history, train_s


def _parse_reconstruction_row(row):
    return dict(
        operator=str(row["operator"]),
        split=str(row["split"]),
        scene=str(row["scene"]),
        case=str(row["case"]),
        observations=int(row["observations"]),
        points=int(row["points"]),
        rmse_m_s=float(row["rmse_m_s"]),
        rmse_ref_m_s=float(row["rmse_ref_m_s"]),
        rmse_u_m_s=float(row["rmse_u_m_s"]),
        rmse_v_m_s=float(row["rmse_v_m_s"]),
        rmse_w_m_s=float(row["rmse_w_m_s"]),
        relative_l2_pct=float(row["relative_l2_pct"]),
        seconds=float(row["seconds"]),
    )


def _parse_closed_loop_row(row):
    arrived = row["arrived"] if isinstance(row["arrived"], bool) else str(row["arrived"]).strip().lower() == "true"
    return dict(
        mission=str(row["mission"]),
        case=str(row["case"]),
        method=str(row["method"]),
        arrived=bool(arrived),
        reason=str(row["reason"]),
        duration_s=float(row["duration_s"]),
        energy_J=float(row["energy_J"]),
        energy_Wh_per_km_chord=float(row["energy_Wh_per_km_chord"]),
        distance_m=float(row["distance_m"]),
        chord_m=float(row["chord_m"]),
        min_agl_m=float(row["min_agl_m"]),
        max_airspeed_m_s=float(row["max_airspeed_m_s"]),
        max_thrust_N=float(row["max_thrust_N"]),
        observations=int(float(row["observations"])),
        replans=int(float(row["replans"])),
        expanded_nodes=int(float(row["expanded_nodes"])),
        changed_edges=int(float(row["changed_edges"])),
        plan_seconds=float(row["plan_seconds"]),
        wind_update_seconds=float(row["wind_update_seconds"]),
        wall_seconds=float(row["wall_seconds"]),
        split=str(row["split"]),
        scene=str(row["scene"]),
        operator=str(row["operator"]),
    )


def merge_reconstruction_results(op_dir: Path, new_rows: list[dict], op_meta_entry: dict, op_name: str = "patch_sparse"):
    csv_path = op_dir / "operator_reconstruction.csv"
    existing = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            existing = [_parse_reconstruction_row(r) for r in csv.DictReader(f) if r["operator"] != op_name]
    merged = existing + [_parse_reconstruction_row(r) for r in new_rows]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    write_csv(tmp_csv, merged)
    tmp_csv.replace(csv_path)

    sum_path = op_dir / "operator_summary.json"
    if sum_path.exists():
        report = read_json(sum_path)
    else:
        report = dict(operators={}, evaluation={})
    report["operators"][op_name] = op_meta_entry
    report["evaluation"] = summarize_reconstruction_rows(merged)
    write_json(sum_path, report)
    return report


def merge_closed_loop_results(planners_dir: Path, new_rows: list[dict], op_name: str = "patch_sparse"):
    csv_path = planners_dir / "operator_closed_loop_missions.csv"
    existing = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            existing = [_parse_closed_loop_row(r) for r in csv.DictReader(f) if r["operator"] != op_name]
    merged = existing + [_parse_closed_loop_row(r) for r in new_rows]
    tmp_csv = csv_path.with_suffix(".csv.tmp")
    write_csv(tmp_csv, merged)
    tmp_csv.replace(csv_path)

    sum_path = planners_dir / "operator_closed_loop_summary.json"
    if sum_path.exists():
        report = read_json(sum_path)
    else:
        report = dict(planner="online_astar_wind", replan_every_s=25.0, xy_step_m=100.0, missions_per_case=2, summary={})
    report["summary"] = summarize_missions(merged, group_key="operator", reference_group="background_only")
    write_json(sum_path, report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", default=r"d:\hj\Y-3 S-1\UAV\UAV_Reconstruction\outputs\combined_3terrains_mlp_20261120")
    p.add_argument("--benchmark-dir", default=r"d:\hj\Y-3 S-1\UAV\UAV_Reconstruction\outputs\benchmark_3terrains_20261120")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--missions-per-case", type=int, default=2)
    p.add_argument("--replan-every-s", type=float, default=25.0)
    p.add_argument("--xy-step-m", type=float, default=100.0)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-closed-loop", action="store_true")
    a = p.parse_args()

    base_run = Path(a.base_run).resolve()
    bench_dir = Path(a.benchmark_dir).resolve()
    op_dir = bench_dir / "operators"
    planners_dir = bench_dir / "planners"
    ps_dir = op_dir / "patch_sparse"
    ps_dir.mkdir(parents=True, exist_ok=True)
    planners_dir.mkdir(parents=True, exist_ok=True)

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

    ckpt_path = ps_dir / "best.pt"
    hist_path = ps_dir / "history.json"
    if a.skip_train and ckpt_path.exists() and hist_path.exists():
        history = read_json(hist_path)
        sum_meta = read_json(ps_dir / "summary.json") if (ps_dir / "summary.json").exists() else {}
        train_s = float(sum_meta.get("train_seconds", 0.0))
        print(f"[patch_sparse] reusing checkpoint: {ckpt_path}", flush=True)
    else:
        print(f"\n=== Training patch_sparse (WindModel mode='sparse_uav', device={device}) ===", flush=True)
        ckpt_path, history, train_s = train_sparse_patch_on_logs(cfg, pool, ids, logs_path, ps_dir)

    model, _ = load_checkpoint(ckpt_path, device)
    model.eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    val_curve = [(r["epoch"], r["val_rmse_m_s"]) for r in history if "val_rmse_m_s" in r]
    best_ep, best_val = min(val_curve, key=lambda x: x[1])

    # 1) Axis 1 Evaluation
    print("\n=== Axis 1 Evaluation: patch_sparse across obs = 0, 6, 12, 30, 60 ===", flush=True)
    ps_rows = evaluate_provider(
        cfg, pool, eval_ids, logs_path, "patch_sparse",
        lambda f: SparsePatchWind(model, f, cfg, device),
    )
    write_csv(ps_dir / "reconstruction.csv", ps_rows)
    op_meta_entry = dict(
        trunk_type="patch_sparse",
        model_mode="sparse_uav",
        checkpoint=str(ckpt_path),
        sha256=file_hash(ckpt_path),
        trainable_parameters=int(n_params),
        residual_parameters=int(n_params),
        frozen_background_parameters=0,
        best_epoch=int(best_ep),
        best_val_rmse_m_s=float(best_val),
        train_seconds=round(float(train_s), 2),
    )
    op_report = merge_reconstruction_results(op_dir, ps_rows, op_meta_entry, op_name="patch_sparse")
    for sp in ("test_direction", "test_terrain"):
        curve = op_report["evaluation"]["by_split"]["patch_sparse"][sp]
        msg = " | ".join(f"obs={k}:{curve[k]['rmse_m_s']:.4f}" for k in ("0", "6", "12", "30", "60") if k in curve)
        print(f"  [patch_sparse {sp}] {msg}", flush=True)

    # 2) Cross-Axis Closed-Loop Evaluation under Online-Wind-A*
    if not a.skip_closed_loop:
        all_missions = read_json(base_run / "missions.json")
        eval_missions = select_missions(
            {sp: all_missions[sp] for sp in ("test_direction", "test_terrain") if sp in all_missions},
            a.missions_per_case,
        )
        print("\n=== Cross-Axis Closed-Loop Evaluation: patch_sparse under online_astar_wind (48 missions) ===", flush=True)
        flight_rows = []
        t0 = time.perf_counter()
        for split, mlist in eval_missions.items():
            by_case = defaultdict(list)
            for m in mlist:
                by_case[m["case"]].append(m)
            for case_id, c_missions in by_case.items():
                truth_w = pool.truth(case_id)
                est_w = SparsePatchWind(model, pool.features(case_id), cfg, device)
                for m in c_missions:
                    rec = run_closed_loop_mission(
                        method="online_astar_wind",
                        mission=m,
                        truth_wind=truth_w,
                        est_wind=est_w,
                        cfg=cfg,
                        replan_every_s=a.replan_every_s,
                        xy_step_m=a.xy_step_m,
                    )
                    rec["split"] = split
                    rec["scene"] = case_id.split("@")[0]
                    rec["operator"] = "patch_sparse"
                    flight_rows.append(rec)
            print(f"  completed cross-axis split={split} ({len(mlist)} missions) in {time.perf_counter() - t0:.1f}s", flush=True)

        write_csv(planners_dir / "patch_sparse_closed_loop_missions.csv", flight_rows)
        cl_report = merge_closed_loop_results(planners_dir, flight_rows, op_name="patch_sparse")
        for sp in ("test_direction", "test_terrain"):
            s = cl_report["summary"][sp]["patch_sparse"]
            reg = f"{s['energy_regret_vs_ref_pct']:+.2f}%" if s["energy_regret_vs_ref_pct"] is not None else "n/a"
            print(
                f"  [patch_sparse {sp}] arr={s['arrived']}/{s['missions']} ({s['feasible_arrival_rate']*100:.1f}%) | "
                f"dE_vs_bg={reg} | wind_upd_s={s['mean_wind_update_s']:.2f}s | wall_s={s['mean_wall_s']:.2f}s | "
                f"fails={s['failure_counts']}",
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
