"""Command entry points; all paths work from any current directory."""
import argparse
import json
from pathlib import Path
import numpy as np
from .paths import load_config, outputs_dir


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def base(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config")
    return p


def train_main():
    from .wind.train import train
    from .wind.model import select_device, VALID_MODES
    p = base("Train original Patch_solver: static 7 channels or sparse wind assimilation 11 channels")
    p.add_argument("--mode", choices=VALID_MODES, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--auto-splits", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--points", type=int, help="0 = full point cloud")
    p.add_argument("--resume")
    p.add_argument("--out")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.auto_splits:
        from .data.cases import auto_build_splits
        from .paths import data_root
        cfg["splits"] = auto_build_splits(data_root(cfg))
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.points is not None:
        cfg["train"]["points_per_step"] = a.points
    if cfg["train"]["epochs"] < 1 or cfg["train"]["points_per_step"] < 0:
        p.error("epochs must be positive; points must be nonnegative")
    device = select_device(a.device, cfg["train"]["min_free_cuda_gib"])
    out = Path(a.out) if a.out else outputs_dir(cfg, "checkpoints", a.mode)
    print(f"device={device}; mode={a.mode}; points={cfg['train']['points_per_step']}; output={out}", flush=True)
    print(json.dumps(train(cfg, a.mode, out, device, resume=a.resume), indent=2))


def predict_main():
    from .data.cases import get_case, split_cases
    from .wind.model import select_device, load_checkpoint
    from .wind.predict import predict_case, evaluate_case
    p = base("Predict every CFD node and report node-level wind errors")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--case")
    p.add_argument("--split", default="test_direction,test_terrain")
    p.add_argument("--observations", help="UAV log npz with uav_xyz, uav_uvw, uav_time_s")
    p.add_argument("--cutoff-time", type=float, help="required with observations; elapsed decision time in seconds")
    p.add_argument("--out")
    a = p.parse_args()
    cfg = load_config(a.config)
    device = select_device(a.device, cfg["train"]["min_free_cuda_gib"])
    model, state = load_checkpoint(a.checkpoint, device, cfg)
    # Feature semantics and reference speed come from the checkpoint.
    cfg["sparse"] = state["config"]["sparse"]
    cfg["dataset"] = state["config"]["dataset"]
    cases = [get_case(cfg, a.case)] if a.case else [c for s in a.split.split(",") for c in split_cases(cfg, s)]
    if a.observations and len(cases) != 1:
        p.error("explicit observations must refer to one --case")
    if a.observations and (a.cutoff_time is None or model.mode == "static"):
        p.error("observations require --cutoff-time and a UAV-only assimilation checkpoint")
    cfg["deeponet"] = state["config"].get("deeponet", cfg["deeponet"])
    observations = {}
    if a.observations:
        with np.load(a.observations, allow_pickle=False) as data:
            observations = {key: data[key] for key in data.files if key != "trajectory"}
    decision_time = 0. if a.cutoff_time is None else a.cutoff_time
    out = Path(a.out) if a.out else outputs_dir(cfg, "predictions", model.mode)
    out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        if model.mode == "sparse_uav":
            from .wind.deeponet_data import task_scale
            from .wind.history import causal_history
            history = causal_history(observations, decision_time, cfg["deeponet"]["history_limit"])
            pred = predict_case(model, case, cfg, device, history["uav_xyz"], history["uav_uvw"] / task_scale(cfg))
        else:
            pred = predict_case(model, case, cfg, device, observations=observations, decision_time=decision_time)
        target = out/f"{case.id}.npy"
        np.save(target, pred)
        report = evaluate_case(pred, case, cfg)
        cap = cfg["train"]["inference_points"]
        report.update(checkpoint=str(Path(a.checkpoint).resolve()), mode=model.mode,
                      reference_speed_m_s=cfg["dataset"]["reference_speed_m_s"],
                      inference="full_cloud" if not cap or len(pred) <= cap else "approximate_shared_context_shards",
                      inference_point_cap=cap, observations_file=a.observations)
        write_json(target.with_suffix(".json"), report)
        print(f"{case.id}: RMSE={report['model']['rmse_m_s']:.4f} m/s; saved {target}", flush=True)
        case.release()


def planning_parser(description):
    p = base(description)
    p.add_argument("--case", default="chenzhou-1@0.0")
    p.add_argument("--prediction", help="static node prediction npy with matching json provenance")
    p.add_argument("--missions-file", help="JSON array of {mission,start,goal} world xyz in metres")
    p.add_argument("--missions", type=int, default=4)
    p.add_argument("--mission", type=int)
    p.add_argument("--start", nargs=3, type=float)
    p.add_argument("--goal", nargs=3, type=float)
    p.add_argument("--wind-speed", type=float)
    p.add_argument("--v-max", type=float)
    p.add_argument("--agl-min", type=float)
    p.add_argument("--agl-max", type=float, help="negative = disabled")
    p.add_argument("--asl-min", type=float)
    p.add_argument("--out")
    return p


def planning_inputs(a, p):
    from .data.cases import get_case
    from .planning.missions import sample_missions
    cfg = load_config(a.config)
    for arg, section, key in (("wind_speed", "mission", "wind_speed_m_s"), ("v_max", "uav", "max_airspeed_m_s"),
                              ("agl_min", "constraints", "agl_min_m"), ("agl_max", "constraints", "agl_max_m"),
                              ("asl_min", "constraints", "asl_min_m")):
        value = getattr(a, arg)
        if value is not None:
            cfg[section][key] = None if arg == "agl_max" and value < 0 else value
    case = get_case(cfg, a.case)
    if bool(a.start is not None) != bool(a.goal is not None):
        p.error("--start and --goal must be provided together")
    if a.start is not None:
        missions = [dict(mission=0, start=a.start, goal=a.goal)]
    elif a.missions_file:
        missions = json.loads(Path(a.missions_file).read_text(encoding="utf-8"))
    else:
        missions = sample_missions(case, cfg, max(a.missions, (a.mission or 0)+1))
    if a.mission is not None:
        missions = [m for m in missions if m["mission"] == a.mission]
        if not missions:
            p.error("mission id not found")
    predicted, provenance = None, None
    if a.prediction:
        target = Path(a.prediction)
        provenance = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
        if provenance["case"] != case.id:
            p.error("prediction case/frame does not match --case")
        if provenance.get("reference_speed_m_s") != cfg["dataset"]["reference_speed_m_s"]:
            p.error("prediction reference speed differs from dataset config")
        if provenance.get("mode") not in ("static", "set", "time", "sparse_uav"):
            p.error("prediction must use static or UAV-only inference")
        predicted = np.load(target, allow_pickle=False)
    return cfg, case, missions, predicted, provenance




def static_main():
    from .planning.planner import Planner
    from .viz.plots import trajectories, wind_slice
    p = planning_parser("Mountain RRT + energy optimization under selected winds")
    p.add_argument("--methods", default="cfd,ours,profile,agnostic")
    from .planning.baselines import PLANNERS
    p.add_argument("--planners", default="rrt_ipopt", help="comma-separated: " + ",".join(PLANNERS))
    a = p.parse_args()
    cfg, case, missions, predicted, provenance = planning_inputs(a, p)
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    algorithms = list(dict.fromkeys(m.strip() for m in a.planners.split(",") if m.strip()))
    if not algorithms or any(m not in PLANNERS for m in algorithms):
        p.error("invalid --planners; choose from " + ",".join(PLANNERS))
    if not methods or any(m not in ("cfd", "ours", "profile", "agnostic") for m in methods):
        p.error("--methods supports cfd,ours,profile,agnostic")
    if any(m in methods for m in ("ours", "profile")) and predicted is None:
        p.error("ours/profile require --prediction; use --methods cfd,agnostic for CFD-only verification")
    out = Path(a.out) if a.out else outputs_dir(cfg, "results", "static", case.id)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"missions.json", missions)
    write_json(out/"config.json", cfg)
    reports = []
    for mission in missions:
        prefix = out/f"mission_{mission['mission']}"
        try:
            planner = Planner(case, mission["start"], mission["goal"], predicted, cfg)
            seed = cfg["train"]["seed"]+mission["mission"]
            if algorithms == ["rrt_ipopt"]:
                selected, report = planner.plan(methods, seed)
            else:
                selected, rows = {}, {}
                for method in methods:
                    paths, rows[method] = planner.plan_baselines(method, algorithms, seed)
                    selected.update({method + "__" + name: path for name, path in paths.items()})
                report = dict(case=case.id, baselines=rows, planners=algorithms, wind_sources=methods,
                              origin_world_m=planner.grid.origin.tolist(),
                              scaled_cfd_assumption=bool(planner.scale != 1),
                              cfd_evaluator="visibility-filtered node IDW approximation",
                              regret_reference="rrt_ipopt (CFD-evaluated reference, not global optimum)")
            for key, trajectory in selected.items():
                np.savez_compressed(f"{prefix}_{key}.npz", **trajectory.arrays(), origin_world_m=planner.grid.origin)
            if selected:
                trajectories(planner.grid, selected, f"{prefix}.png")
                wind_slice(planner.grid, {k: v for k, v in planner.wind_fun.items() if k in ("cfd", "ours")},
                           f"{prefix}_wind.png", cfg["mission"]["start_agl_m"])
        except ValueError as exc:
            report = dict(case=case.id, methods={}, setup_failure=str(exc), planners=algorithms, wind_sources=methods)
        report.update(mission=mission, prediction=provenance)
        reports.append(report)
        write_json(f"{prefix}.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    from .planning.benchmark import aggregate_benchmarks, write_benchmark_csv
    summary = aggregate_benchmarks(reports)
    write_benchmark_csv(out/"planner_benchmarks.csv", summary)
    write_json(out/"planner_benchmarks.json", summary)


def online_main():
    from .planning.baselines import PLANNERS
    from .planning.online import SparseUpdater, run_online
    from .planning.planner import Planner
    from .wind.model import select_device
    p = planning_parser("UAV-only classical replanning (supplementary experiment)")
    p.add_argument("--assimilation-checkpoint", "--sparse-checkpoint", required=True)
    p.add_argument("--planner", choices=PLANNERS, default="rrt_ipopt")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg, case, missions, predicted, provenance = planning_inputs(args, p)
    if predicted is None:
        p.error("classical online planning needs an initial --prediction")
    cfg["online"]["planner"] = args.planner
    updater = SparseUpdater(args.assimilation_checkpoint, cfg, select_device(args.device))
    out = Path(args.out) if args.out else outputs_dir(cfg, "online", case.id)
    out.mkdir(parents=True, exist_ok=True)
    for mission in missions:
        seed = cfg["train"]["seed"] + mission["mission"]
        planner = Planner(case, mission["start"], mission["goal"], predicted, cfg)
        paths, rows = planner.plan_baselines("ours", (args.planner,), seed)
        row = rows[args.planner]
        target = out / f"mission_{mission['mission']}"
        if args.planner not in paths or not row.get("planning", {}).get("feasible", False):
            write_json(target.with_suffix(".json"), dict(case=case.id, reached_goal=False,
                       failure="initial plan failed", initial=row))
            continue
        executed, report = run_online(planner, paths[args.planner], updater, cfg, seed)
        report.update(mission=mission, initial=row, prediction=provenance)
        np.savez_compressed(target.with_suffix(".npz"), **executed, origin_world_m=planner.grid.origin)
        write_json(target.with_suffix(".json"), report)


def summarize_main():
    import glob
    p = argparse.ArgumentParser(description="Summarize saved static/online JSON reports, keeping failures visible")
    p.add_argument("files", nargs="+")
    p.add_argument("--csv", help="write aggregate planner benchmark CSV")
    a = p.parse_args()
    reports = []
    print("file,method,planned,truth_feasible,energy_J")
    for pattern in a.files:
        for filename in sorted(glob.glob(pattern)):
            report = json.loads(Path(filename).read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                continue
            reports.append(report)
            if "baselines" in report:
                from .planning.benchmark import benchmark_rows
                for wind, algorithm, row in benchmark_rows(report):
                    truth = row.get("cfd", {})
                    print(f"{filename},{wind}/{algorithm},{row['success']},{truth.get('feasible', False)},{truth.get('energy_J', '')}")
                continue
            if "modes" in report:
                for mode, row in report["modes"].items():
                    print(f"{filename},{mode},{row['reached_goal']},{row['reached_goal']},{row.get('energy_cfd_J', '')}")
            elif "reached_goal" in report:
                print(f"{filename},online,{report['reached_goal']},{report['reached_goal']},{report.get('energy_cfd_J', '')}")
            elif "methods" in report:
                if not report["methods"]:
                    print(f"{filename},setup,False,False,")
                for method, row in report["methods"].items():
                    truth = row.get("cfd", {})
                    print(f"{filename},{method},{row['success']},{truth.get('feasible', False)},{truth.get('energy_J', '')}")
    if a.csv:
        from .planning.benchmark import aggregate_benchmarks, write_benchmark_csv
        write_benchmark_csv(a.csv, aggregate_benchmarks(reports))
