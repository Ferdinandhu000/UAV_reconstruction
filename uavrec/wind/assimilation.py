"""Matched supervised training and fixed-log evaluation of both UAV operators."""

import math
import time

import numpy as np
import torch

from .deeponet import UAVDeepONet
from .deeponet_data import ReconstructedWind
from .history import flight_history
from .model import autocast_dtype, save_checkpoint
from .sparse import layout_tracks


def geometric_log(ground, truth, cfg, seed):
    rng = np.random.default_rng(seed)
    interval = cfg["online"]["measure_every_s"]
    step = cfg["planner"]["cruise_speed_m_s"] * interval
    best = flight_history([])
    for _ in range(12):
        track = layout_tracks(ground, rng, cfg)
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]
        distances = np.arange(0., arc[-1] + 1e-9, step)[:cfg["deeponet"]["history_limit"]]
        xyz = np.column_stack([np.interp(distances, arc, track[:, axis]) for axis in range(3)])
        values, valid = truth.query(xyz)
        if valid.sum() <= len(best["uav_time_s"]):
            continue
        stamps = (np.arange(len(xyz)) + 1) * interval
        noise = rng.normal(0., cfg["online"]["measurement_noise_m_s"], values.shape)
        best = flight_history(zip(xyz[valid], (values + noise)[valid], stamps[valid]))
        if len(best["uav_time_s"]) >= min(12, cfg["deeponet"]["history_limit"]):
            break
    return best


def prepare_logs(cfg, pool, groups, missions, policy, target):
    from ..planning.ppo import rollout

    for split_index, (split, case_ids) in enumerate(groups.items()):
        for case_index, case_id in enumerate(case_ids):
            logs = []
            for index in range(cfg["deeponet"]["train_logs_per_case"] if split == "train" else 1):
                seed = np.random.SeedSequence([cfg["train"]["seed"], 401, split_index, case_index, index])
                truth = pool.truth(case_id)
                log = geometric_log(truth.support.ground, truth, cfg, seed)
                if len(log["uav_time_s"]):
                    logs.append(("geometry", log))
            if split == "train":
                executed = [mission for group in ("train_short", "train") for mission in missions[group]
                            if mission["case"] == case_id][:2 * cfg["deeponet"]["train_logs_per_case"]]
                for mission in executed:
                    _, history, _ = rollout(policy, cfg, pool, mission, "cfd")
                    if len(history["uav_time_s"]):
                        logs.append(("cfd-ppo", history))
            if not logs:
                raise ValueError(f"{case_id}: no supported UAV measurements for {split} histories")
            destination = target / split / case_id
            destination.mkdir(parents=True, exist_ok=True)
            for index, (source, log) in enumerate(logs):
                np.savez_compressed(destination / f"{index:03d}-{source}.npz", **log)


def read_logs(path):
    records = []
    for filename in sorted(path.glob("*.npz")):
        with np.load(filename, allow_pickle=False) as data:
            records.append(dict(data))
    if not records:
        raise ValueError(f"no fixed histories under {path}")
    return records


def decision_for_count(history, count):
    times = history["uav_time_s"]
    return float(times[min(count, len(times)) - 1]) if count and len(times) else 0.


def unobserved_points(features, used, rng, cap):
    size = len(features.geometry)
    if not cap or cap >= size - len(used):
        mask = np.ones(size, dtype=bool)
        if len(used):
            mask[used] = False
        return np.flatnonzero(mask)
    candidates = rng.choice(size, min(size, cap + len(used)), replace=False)
    return np.sort(candidates[~np.isin(candidates, used)][:cap])


def evaluate_reconstruction(cfg, pool, groups, logs, models):
    rows = []
    for split, case_ids in groups.items():
        for case_index, case_id in enumerate(case_ids):
            features = pool.features(case_id)
            truth = pool.cases[case_id].y(mmap_mode="r")
            history = read_logs(logs / split / case_id)[0]
            sources = {name: ReconstructedWind(model, features) for name, model in models.items()}
            counts = sorted({min(count, len(history["uav_time_s"])) for count in cfg["deeponet"]["eval_histories"]})
            for count in counts:
                decision = decision_for_count(history, count)
                rng = np.random.default_rng(np.random.SeedSequence([cfg["train"]["seed"], 715, case_index, count]))
                _, used = features.observations(history, decision)
                ids = unobserved_points(features, used, rng, cfg["train"]["validation_points"])
                if not len(ids):
                    raise ValueError(f"{case_id}: no unobserved validation nodes")
                for name, provider in sources.items():
                    started = time.perf_counter()
                    prediction = provider.node_prediction(ids, history, decision)
                    sse, total = 0.0, 0
                    for start in range(0, len(ids), 65536):
                        stop = min(start + 65536, len(ids))
                        diff = (prediction[start:stop].astype(np.float64) - truth[ids[start:stop]]) * features.scale
                        sse += float(np.sum(diff * diff))
                        total += diff.size
                    score = float(np.sqrt(sse / max(total, 1)))
                    if not np.isfinite(score):
                        raise FloatingPointError(f"nonfinite {name} validation error on {case_id}")
                    rows.append(dict(split=split, case=case_id, source=name, observations=count, points=len(ids),
                                     rmse_m_s=score, seconds=time.perf_counter() - started))
    return rows


def _build_operator_scheduler(opt, settings, epochs, steps_per_epoch):
    kind = str(settings.get("lr_schedule", "none")).lower()
    if kind == "none":
        return None
    total_steps = max(1, epochs * steps_per_epoch)
    if kind == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=settings["lr"], total_steps=total_steps, final_div_factor=1000.0
        )
    if kind == "cosine":
        warmup_epochs = max(0, int(settings.get("warmup_epochs", 0)))
        warmup_steps = min(total_steps, warmup_epochs * steps_per_epoch)
        min_ratio = float(settings.get("min_lr_ratio", 0.01))

        def lr_lambda(step):
            if warmup_steps and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            denom = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    raise ValueError(f"unknown deeponet.lr_schedule: {kind!r}")


def train_operator(cfg, pool, groups, logs, mode, out, resume=None):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "last.pt").exists() and resume is None:
        raise FileExistsError(f"{out} already has a run; use --resume or a new output directory")
    settings = cfg["deeponet"]
    seed = cfg["train"]["seed"]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = UAVDeepONet(cfg, mode).to(pool.device)
    model.background.load_state_dict(pool.background.state_dict())
    epochs = int(settings["epochs"])
    grad_accum = max(1, int(settings.get("grad_accum_steps", 1)))
    train_cases = groups["train"]
    steps_per_epoch = max(1, math.ceil(len(train_cases) / grad_accum))
    opt = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=settings["lr"],
        weight_decay=float(settings.get("weight_decay", 0.01)),
    )
    sched = _build_operator_scheduler(opt, settings, epochs, steps_per_epoch)
    dev_str = str(pool.device)
    use_amp = bool(settings.get("amp", False)) and dev_str.startswith("cuda")
    amp_dtype = autocast_dtype(dev_str) if use_amp else torch.float16
    scaler_enabled = use_amp and amp_dtype == torch.float16
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    best, history, first_epoch = float("inf"), [], 1
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        opt.load_state_dict(state["optimizer"])
        if sched is not None and state.get("scheduler") is not None:
            sched.load_state_dict(state["scheduler"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if dev_str.startswith("cuda") and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best = state["history"], float(state["best"])
        first_epoch = int(state["epoch"]) + 1

    log_cache = {cid: read_logs(logs / "train" / cid) for cid in train_cases}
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
            for index in window:
                case_id = train_cases[index]
                records = log_cache[case_id]
                record = records[int(rng.integers(len(records)))]
                count = int(rng.integers(max(1, len(record["uav_time_s"]) // 4), len(record["uav_time_s"]) + 1))
                decision = decision_for_count(record, count)
                features = pool.features(case_id)
                obs, used = features.observations(record, decision)
                ids = unobserved_points(features, used, rng, cfg["train"]["points_per_step"])
                if not len(ids):
                    raise ValueError(f"{case_id}: no unobserved training nodes")
                truth = features.tensor(pool.cases[case_id].y(mmap_mode="r")[ids])
                with torch.autocast(device_type=dev_str.split(":")[0], dtype=amp_dtype, enabled=use_amp):
                    prediction = model(*features.nodes(ids), obs, features.context(model))
                loss = ((prediction.float() - truth) / (model.background.std_out + 1e-8)).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite {mode} training loss on {case_id}")
                backward_loss = loss if len(window) == 1 else (loss / len(window))
                scaler.scale(backward_loss).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad),
                cfg["train"]["gradient_clip"],
                error_if_nonfinite=not scaler.is_enabled(),
            )
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if sched is not None and scaler.get_scale() >= old_scale:
                sched.step()
        entry = dict(
            epoch=epoch,
            train_mse_normalized=float(np.mean(losses)),
            seconds=round(time.perf_counter() - t0, 2),
        )
        if dev_str.startswith("cuda"):
            entry["peak_cuda_gib"] = round(float(torch.cuda.max_memory_allocated() / 2**30), 3)
        if epoch % cfg["train"]["val_every"] == 0 or epoch == epochs:
            rows = evaluate_reconstruction(cfg, pool, {"validation": groups["validation"]}, logs, {mode: model.eval()})
            score = float(np.mean([row["rmse_m_s"] for row in rows]))
            entry["val_rmse_m_s"] = score
            if score < best:
                save_checkpoint(
                    out / "best.pt",
                    model,
                    cfg,
                    dict(background_sha256=pool.background_hash, val_rmse_m_s=score, epoch=epoch),
                )
                best = score
        history.append(entry)
        save_checkpoint(
            out / "last.pt",
            model,
            cfg,
            dict(
                background_sha256=pool.background_hash,
                epoch=epoch,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict() if sched is not None else None,
                scaler=scaler.state_dict(),
                numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if dev_str.startswith("cuda") else None,
                history=history,
                best=best,
            ),
        )
        print(f"{mode}: {entry}", flush=True)
    return out / "best.pt", history
