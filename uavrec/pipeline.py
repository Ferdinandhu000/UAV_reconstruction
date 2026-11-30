"""Reproducible end-to-end experiment orchestration; simulation only."""

from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import torch
from stable_baselines3 import PPO

from .data.cases import auto_build_splits, discover_cases
from .data.prepare import check_case, prepare_arrays
from .paths import PROJECT_ROOT, _merge, load_config, validate_splits
from .planning.ppo import CasePool, adapt_shared, mission_manifest, rollout, train_cfd
from .wind.assimilation import evaluate_reconstruction, prepare_logs, train_operator
from .wind.deeponet_data import file_hash, task_scale
from .wind.model import load_checkpoint, select_device
from .wind.train import train as train_background


STAGES = ("cfd", "background", "histories", "set", "time", "shared")
SPLITS = ("train", "validation", "test_direction", "test_terrain")
DEPENDENCIES = {"cfd": (), "background": (), "histories": ("cfd",),
                "set": ("background", "histories"), "time": ("background", "histories"),
                "shared": ("cfd", "set", "time")}
PROFILE_FILES = {"server": "server.json", "smoke": "pipeline_smoke.json"}


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset_identity(cases, root):
    def signature(path):
        stat = path.stat()
        return [str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns]

    return {case.id: [signature(path) for path in (case.np_dir / "x.npy", case.np_dir / "y.npy", case.surface_path)]
            for case in cases}


def case_groups(cases, cfg):
    lookup = {(case.scene, case.angle): case for case in cases}
    groups = {}
    for name in SPLITS:
        group = []
        for scene, angles in cfg["splits"][name].items():
            for angle in angles:
                case = lookup.get((scene, float(angle)))
                if case is None:
                    raise ValueError(f"{name}: case {scene}@{angle} not found in the dataset")
                group.append(case)
        groups[name] = group
    if not groups["train"] or not groups["validation"] or not (groups["test_direction"] or groups["test_terrain"]):
        raise ValueError("provide nonempty train, validation and at least one held-out test split")
    fitted = groups["train"] + groups["validation"]
    if {case.angle for case in fitted} & {case.angle for case in groups["test_direction"]}:
        raise ValueError("test_direction angles must be absent from training and validation")
    if {case.scene for case in fitted + groups["test_direction"]} & {case.scene for case in groups["test_terrain"]}:
        raise ValueError("test_terrain scenes must be disjoint from all other splits")
    return groups


def config_for_run(args, cases, root):
    cfg = load_config(PROJECT_ROOT / "config" / PROFILE_FILES[args.profile])
    overrides = read_json(Path(args.config)) if args.config else {}
    _merge(cfg, {key: val for key, val in overrides.items() if key != "splits"})
    cfg["paths"].update(data_root=str(root), outputs=str(Path(args.out).resolve()))
    cfg["splits"] = overrides.get("splits", auto_build_splits(root, cases=cases))
    if set(cfg["splits"]) != set(SPLITS):
        raise ValueError(f"splits must contain {', '.join(SPLITS)} (an unavailable test split can be empty)")
    validate_splits(cfg)
    groups = case_groups(cases, cfg)
    if args.profile == "smoke":
        cfg["splits"] = {name: {group[0].scene: [group[0].angle]} if group else {} for name, group in groups.items()}
    if args.trunk:
        cfg["deeponet"]["trunk_type"] = args.trunk
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    validate_training_config(cfg)
    return cfg


def validate_training_config(cfg):
    ppo, wind = cfg["ppo"], cfg["deeponet"]
    for name in ("short_steps", "long_steps", "adapt_steps", "batch_size", "n_steps", "n_epochs",
                 "selection_checks", "train_missions", "validation_missions", "test_missions", "case_cache_size"):
        if not isinstance(ppo[name], int) or ppo[name] < 1:
            raise ValueError(f"ppo.{name} must be a positive integer")
    if ppo["batch_size"] < 2 or ppo["n_steps"] % ppo["batch_size"]:
        raise ValueError("ppo.batch_size must divide ppo.n_steps and be >= 2")
    for key in ("epochs", "history_limit", "train_logs_per_case"):
        if not isinstance(wind[key], int) or wind[key] < 1:
            raise ValueError(f"deeponet.{key} must be a positive integer")
    positives = [wind["age_scale_s"], cfg["train"]["epochs"], cfg["train"]["val_every"], cfg["online"]["measure_every_s"],
                 cfg["uav"]["max_duration_s"], cfg["uav"]["max_acceleration_m_s2"], cfg["dataset"]["reference_speed_m_s"],
                 *[ppo[key] for key in ("control_dt_s", "check_dt_s", "max_groundspeed_m_s", "goal_scale_m", "agl_scale_m",
                                        "wind_scale_m_s", "reference_power_w", "goal_radius_m")]]
    if not all(np.isfinite(value) and value > 0 for value in positives):
        raise ValueError("time steps, durations, reference speeds, normalization scales and epoch counts must be positive")
    if not wind["eval_histories"] or any(not isinstance(count, int) or count < 0 for count in wind["eval_histories"]):
        raise ValueError("deeponet.eval_histories must be a nonempty list of nonnegative integers")
    if cfg["train"]["seed"] < 0 or not 0 <= cfg["online"]["measurement_noise_m_s"] < np.inf:
        raise ValueError("seed and measurement noise must be nonnegative")
    task_scale(cfg)


def content_hash(path):
    if path.is_file():
        return file_hash(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*.npz")):
        digest.update(child.relative_to(path).as_posix().encode())
        digest.update(file_hash(child).encode())
    return digest.hexdigest()


def stage_artifact(run, state, stage):
    if stage not in state["stages"]:
        raise ValueError(f"stage {stage!r} is missing; run training first")
    record = state["stages"][stage]
    path = run / record["artifact"]
    if not path.exists() or content_hash(path) != record["sha256"]:
        raise ValueError(f"{stage}: saved artifact missing or changed: {path}")
    return path


def load_frozen_operators(run, state, pool):
    for mode in ("set", "time"):
        model, checkpoint = load_checkpoint(stage_artifact(run, state, mode), pool.device)
        if model.mode != mode or checkpoint["background_sha256"] != pool.background_hash:
            raise ValueError(f"{mode}: checkpoint does not belong to this experiment background")
        pool.models[mode] = model.requires_grad_(False)


def train_experiment(args):
    run, root = Path(args.out).resolve(), Path(args.data_root).resolve()
    cases = discover_cases(root, strict=True)
    raw = prepare_arrays(root)
    if raw:
        raise ValueError(f"{raw[0]['target']}: missing prepared arrays; run scripts/prepare_server_data.py")
    cfg = config_for_run(args, cases, root)
    device = select_device(args.device, cfg["train"]["min_free_cuda_gib"])
    groups = case_groups(cases, cfg)
    ids = {split: [case.id for case in group] for split, group in groups.items()}
    descriptor = dict(schema=1, profile=args.profile, device=device, threads=args.threads,
                      config=cfg, dataset=dataset_identity(cases, root))
    torch.set_num_threads(args.threads)
    if args.resume:
        if read_json(run / "experiment.json") != descriptor:
            raise ValueError("resume config, profile, device, thread count or dataset differs from saved run")
        state = read_json(run / "stages.json")
        missions = read_json(run / "missions.json")
        if state["missions_sha256"] != file_hash(run / "missions.json"):
            raise ValueError("saved mission manifest changed")
        for stage in state["stages"]:
            stage_artifact(run, state, stage)
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f"{run} is not empty; use --resume or a fresh output directory")
        if run.is_relative_to(root):
            raise ValueError("--out must not be inside the dataset root")
        if args.stage not in ("all", "cfd", "background"):
            raise ValueError("on a fresh run start with --stage cfd, --stage background or all")
        print(f"Preflight: {len(cases)} cases; selected split sizes { {key: len(value) for key, value in groups.items()} }", flush=True)
        for case in cases:
            check_case(case)
        missions = mission_manifest(groups, cfg)
        run.mkdir(parents=True, exist_ok=True)
        write_json(run / "experiment.json", descriptor)
        write_json(run / "missions.json", missions)
        state = dict(stages={}, missions_sha256=file_hash(run / "missions.json"))
        write_json(run / "stages.json", state)
    pool = CasePool(cases, cfg, run / "geometry_cache", device)
    for stage in STAGES if args.stage == "all" else (args.stage,):
        if stage in state["stages"]:
            print(f"{stage}: already completed", flush=True)
            continue
        prerequisites = {name: stage_artifact(run, state, name) for name in DEPENDENCIES[stage]}
        phase = run / stage
        phase.mkdir(exist_ok=True)
        attempt = phase / f"attempt-{1 + len(list(phase.glob('attempt-*'))):03d}"
        attempt.mkdir()
        print(f"Stage {stage}: {attempt}", flush=True)
        if stage == "cfd":
            artifact = train_cfd(cfg, pool, missions, attempt)
        elif stage == "background":
            pool.clear()
            train_background(cfg, "static", attempt, device)
            artifact = attempt / "best.pt"
        elif stage == "histories":
            policy = PPO.load(prerequisites["cfd"], device="cpu")
            prepare_logs(cfg, pool, ids, missions, policy, attempt)
            artifact = attempt
        else:
            if not hasattr(pool, "background"):
                background = stage_artifact(run, state, "background")
                pool.set_background(load_checkpoint(background, device)[0], file_hash(background))
            if stage in ("set", "time"):
                artifact, history = train_operator(cfg, pool, ids, prerequisites["histories"], stage, attempt)
            else:
                load_frozen_operators(run, state, pool)
                artifact, history = adapt_shared(cfg, pool, missions, prerequisites["cfd"], attempt)
            write_json(attempt / "history.json", history)
        state["stages"][stage] = dict(artifact=artifact.relative_to(run).as_posix(), sha256=content_hash(artifact))
        write_json(run / "stages.json", state)
    print(f"Training artifacts: {run}", flush=True)


def paired_summary(rows):
    results = {}
    for split in sorted({row["split"] for row in rows}):
        by_source = {source: {row["mission"]: row for row in rows if row["split"] == split and row["source"] == source}
                     for source in ("set", "time")}
        baseline, ours = by_source["set"], by_source["time"]
        if set(baseline) != set(ours):
            raise ValueError("unpaired mission records")
        for field in ("policy_sha256", "normalization_sha256", "missions_sha256"):
            if len({row.get(field) for group in by_source.values() for row in group.values()}) != 1:
                raise ValueError(f"mismatched {field} in paired evaluation")
        pairs = [name for name in baseline if baseline[name]["arrived"] and ours[name]["arrived"]]
        differences = [ours[name]["energy_J"] - baseline[name]["energy_J"] for name in pairs]
        stats = {source: dict(missions=len(group), arrived=sum(row["arrived"] for row in group.values()),
                              feasible_arrival_rate=sum(row["arrived"] for row in group.values()) / len(group),
                              failure_counts={reason: sum(row["reason"] == reason for row in group.values())
                                              for reason in sorted({row["reason"] for row in group.values() if not row["arrived"]})},
                              mean_wall_seconds=float(np.mean([row["wall_seconds"] for row in group.values()])),
                              paired_mean_energy_J=float(np.mean([group[name]["energy_J"] for name in pairs])) if pairs else None,
                              paired_mean_duration_s=float(np.mean([group[name]["duration_s"] for name in pairs])) if pairs else None)
                 for source, group in by_source.items()}
        results[split] = dict(**stats, paired_feasible=len(pairs),
                              paired_energy_delta_J=float(np.mean(differences)) if pairs else None)
    return results


def classical_rows(cfg, pool, groups, missions):
    from .planning.planner import Planner

    for split in groups:
        for mission in missions[split]:
            case = pool.cases[mission["case"]]
            try:
                planner = Planner(case, mission["start"], mission["goal"], None, cfg)
                _, records = planner.plan_baselines("cfd", ("dijkstra", "astar", "astar_wind"), mission["noise_seed"])
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                records = {name: dict(success=False, failures=[str(exc)]) for name in ("dijkstra", "astar", "astar_wind")}
            for name, row in records.items():
                cfd = row.get("cfd", {})
                yield dict(split=split, mission=mission["id"], planner=name, wind="cfd", planned=row["success"],
                           feasible=cfd.get("feasible", False), energy_J=cfd.get("energy_J"),
                           duration_s=cfd.get("duration_s"), wall_seconds=row.get("wall_s"),
                           failure="; ".join(row.get("failures", [])))
            case.release()
            case.__dict__.pop("ground", None)


def evaluate_experiment(args):
    run = Path(args.run).resolve()
    descriptor, state = read_json(run / "experiment.json"), read_json(run / "stages.json")
    cfg, root = descriptor["config"], Path(descriptor["config"]["paths"]["data_root"])
    cases = discover_cases(root, strict=True)
    if dataset_identity(cases, root) != descriptor["dataset"] or state["missions_sha256"] != file_hash(run / "missions.json"):
        raise ValueError("dataset or evaluation mission manifest changed")
    missions = read_json(run / "missions.json")
    groups = {split: [case.id for case in group] for split, group in case_groups(cases, cfg).items()
              if split in ("test_direction", "test_terrain") and group}
    torch.set_num_threads(args.threads)
    device = select_device(args.device or descriptor["device"], cfg["train"]["min_free_cuda_gib"])
    policy_stage = "cfd" if args.cfd_only else "shared"
    policy_path = stage_artifact(run, state, policy_stage)
    background = stage_artifact(run, state, "background")
    logs = stage_artifact(run, state, "histories")
    pool = CasePool(cases, cfg, run / "geometry_cache", device)
    pool.set_background(load_checkpoint(background, device)[0], file_hash(background))
    load_frozen_operators(run, state, pool)
    model = PPO.load(policy_path, device="cpu")
    model.policy.set_training_mode(False)
    model.policy.requires_grad_(False)
    target = run / ("evaluation_cfd_only" if args.cfd_only else "evaluation")
    target.mkdir(exist_ok=True)
    reconstruction = evaluate_reconstruction(cfg, pool, groups, logs, pool.models)
    write_csv(target / "reconstruction.csv", reconstruction)
    rows = []
    normalizer = {key: cfg["ppo"][key] for key in ("goal_scale_m", "agl_scale_m", "wind_scale_m_s", "max_groundspeed_m_s")}
    normalizer["max_duration_s"] = cfg["uav"]["max_duration_s"]
    write_json(target / "normalization.json", normalizer)
    normalization_hash = file_hash(target / "normalization.json")
    for split in groups:
        for mission in missions[split]:
            for source in ("set", "time"):
                row, history, trajectory = rollout(model, cfg, pool, mission, source)
                row.update(split=split, policy_sha256=state["stages"][policy_stage]["sha256"],
                           normalization_sha256=normalization_hash, missions_sha256=state["missions_sha256"])
                rows.append(row)
                np.savez_compressed(target / f"flight_{len(rows):05d}.npz", **history, trajectory=trajectory)
    write_csv(target / "missions.csv", rows)
    write_json(target / "summary.json", paired_summary(rows))
    if args.classical:
        write_csv(target / "classical.csv", list(classical_rows(cfg, pool, groups, missions)))
    print(f"Evaluation: {target}", flush=True)
