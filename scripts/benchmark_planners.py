"""Axis 2 & Cross-Axis Benchmark: Fair real-time online replanning inside NavigationEnv.

Powered strictly by U3DWind-Benchmark-main Task-2 planner algorithms (`uavrec/planning/u3dwind/`):
  1) All 11 planners (Dijkstra, A*, Static-A*-Wind, Online-A*-Wind, Online-D*-Lite,
     Online-Informed-RRT*, Online-MPC, Online-Risk-Averse-MPC, Online-Worst-Case-Robust,
     Online-PPO [enhanced], and CFD Oracle) running in the exact same NavigationEnv.
  2) Cross-axis closed-loop flight performance of all wind models
     (background_only, patch_sparse, MLP, FNO-3D, AFNO-3D, Transolver) under Online-A*-Wind.
"""
import argparse
import copy
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uavrec.data.cases import discover_cases
from uavrec.pipeline import case_groups, read_json, stage_artifact, write_csv, write_json
from uavrec.planning.online_closed_loop import PLANNER_METHODS, run_closed_loop_mission
from uavrec.planning.ppo import CasePool, _align_env_cfg_for_policy, environment, rollout
from uavrec.wind.deeponet_data import file_hash
from uavrec.wind.model import load_checkpoint, select_device


class BackgroundOnlyProvider:
    """Policy/planner-facing wind provider that ignores online measurements (returns frozen B(x))."""

    def __init__(self, features):
        self.features = features

    def query(self, xyz, history=None, decision_time=0.0):
        indices, weights, valid = self.features.support.neighbors(xyz)
        values = np.zeros((len(valid), 3), dtype=np.float32)
        if valid.any():
            bg = self.features.cache["background"][indices[valid]]
            values[valid] = np.einsum("nk,nkc->nc", weights[valid], bg) * self.features.scale
            valid &= np.isfinite(values).all(axis=1)
            values[~valid] = 0
        return values, valid


def classify_wind_regime(mission: dict) -> str:
    """Classify relative horizontal mission direction vs -y reference inflow (GeoWind2Plan Sec 3.1)."""
    s = np.asarray(mission["start"][:2], dtype=np.float64)
    g = np.asarray(mission["goal"][:2], dtype=np.float64)
    d = g - s
    norm = float(np.linalg.norm(d))
    if norm <= 1e-8:
        return "crosswind"
    # Reference inflow points along (0, -1) -> cos(psi) = dot(d/norm, [0, -1]) = -d[1]/norm.
    cos_psi = float(-d[1] / norm)
    cos45 = math.cos(math.radians(45.0))
    if cos_psi >= cos45:
        return "tailwind"
    if cos_psi <= -cos45:
        return "headwind"
    return "crosswind"


def adapt_ppo_for_operator(cfg, pool, missions, cfd_path, op_name, out_dir):
    """Adapt the frozen CFD-pretrained PPO onto the chosen single operator."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"ppo_{op_name}.zip"
    hist_path = out_dir / f"ppo_{op_name}_history.json"
    if target.exists() and hist_path.exists():
        print(f"[PPO] reusing adapted policy: {target}", flush=True)
        return target
    settings = cfg["ppo"]
    base_model = PPO.load(cfd_path, device="cpu")
    env_cfg = _align_env_cfg_for_policy(cfg, base_model)
    env = environment(env_cfg, pool, missions["train"], (op_name,))
    model = PPO.load(cfd_path, env=env, device="cpu", learning_rate=settings["adapt_learning_rate"],
                     seed=cfg["train"]["seed"] + 2)
    for group in model.policy.optimizer.param_groups:
        group["lr"] = settings["adapt_learning_rate"]
    if env_cfg["ppo"]["enhanced"]:
        model.ent_coef = float(settings.get("adapt_ent_coef", 0.001))
        model.target_kl = settings.get("target_kl", 0.03)
    count = int(np.ceil(settings["adapt_steps"] / settings["n_steps"]))
    checks = np.array_split(np.arange(count), min(count, settings["selection_checks"]))
    best, history = None, []
    for chunk in checks:
        model.learn(len(chunk) * settings["n_steps"], reset_num_timesteps=False)
        rows = [rollout(model, env_cfg, pool, m, op_name)[0] for m in missions["validation"]]
        succ = [r["energy_J"] for r in rows if r["arrived"]]
        mean_e = float(np.mean(succ)) if succ else None
        score = (len(succ) / len(rows), -mean_e if mean_e is not None else -np.inf)
        selected = best is None or score > best
        if selected:
            model.save(target)
            best = score
        history.append(dict(steps=int(model.num_timesteps), feasible_arrival_rate=score[0],
                            feasible_mean_energy_J=mean_e, selected=selected))
        print(f"  [PPO adapt {op_name}] steps={model.num_timesteps}: val_arrival={score[0]*100:.1f}%, "
              f"mean_E={mean_e if mean_e is None else round(mean_e)}J, selected={selected}", flush=True)
    write_json(hist_path, history)
    return target


def summarize_missions(rows, group_key="method", reference_group="oracle_astar_wind", bucket_key="split"):
    """Summarize arrival rate, failure breakdown, latency, and paired energy vs reference."""
    by_bucket = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_bucket[r[bucket_key]][r[group_key]][r["mission"]] = r

    summary = {}
    for bucket, methods_map in sorted(by_bucket.items()):
        ref_map = methods_map.get(reference_group, {})
        bucket_out = {}
        deployable = [k for k in methods_map if k != reference_group]
        common_all = set.intersection(
            *(set(m for m, r in methods_map[k].items() if r["arrived"]) for k in deployable)
        ) if deployable else set()

        for name, m_map in sorted(methods_map.items()):
            vals = list(m_map.values())
            arr = [r for r in vals if r["arrived"]]
            fails = defaultdict(int)
            for r in vals:
                if not r["arrived"]:
                    fails[r["reason"]] += 1

            paired_ref = [m for m, r in m_map.items() if r["arrived"] and ref_map.get(m, {}).get("arrived")]
            regret_pct = None
            if paired_ref and name != reference_group:
                e_m = np.mean([m_map[m]["energy_J"] for m in paired_ref])
                e_r = np.mean([ref_map[m]["energy_J"] for m in paired_ref])
                regret_pct = float(100.0 * (e_m - e_r) / max(e_r, 1e-9))

            bucket_out[name] = dict(
                missions=len(vals),
                arrived=len(arr),
                feasible_arrival_rate=len(arr) / max(len(vals), 1),
                failure_counts=dict(sorted(fails.items())),
                mean_energy_J=float(np.mean([r["energy_J"] for r in arr])) if arr else None,
                mean_energy_Wh_per_km=float(np.mean([r["energy_Wh_per_km_chord"] for r in arr])) if arr else None,
                mean_duration_s=float(np.mean([r["duration_s"] for r in arr])) if arr else None,
                common_feasible_count=len(common_all),
                common_mean_energy_J=(
                    float(np.mean([m_map[m]["energy_J"] for m in common_all]))
                    if common_all and name in deployable else None
                ),
                paired_vs_ref_count=len(paired_ref),
                energy_regret_vs_ref_pct=regret_pct,
                mean_replans=float(np.mean([r["replans"] for r in vals])),
                mean_expanded_nodes=float(np.mean([r["expanded_nodes"] for r in vals])),
                mean_plan_ms_per_replan=float(
                    1000.0 * np.sum([r["plan_seconds"] for r in vals]) / max(np.sum([r["replans"] for r in vals]), 1)
                ),
                mean_plan_total_s=float(np.mean([r["plan_seconds"] for r in vals])),
                mean_wind_update_s=float(np.mean([r["wind_update_seconds"] for r in vals])),
                mean_wall_s=float(np.mean([r["wall_seconds"] for r in vals])),
            )
        summary[bucket] = bucket_out
    return summary


def select_missions(all_missions, max_per_case):
    if max_per_case <= 0:
        return all_missions
    out = {}
    for split, items in all_missions.items():
        counts = defaultdict(int)
        kept = []
        for m in items:
            if counts[m["case"]] < max_per_case:
                kept.append(m)
                counts[m["case"]] += 1
        out[split] = kept
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-run", required=True)
    p.add_argument("--operators-dir", required=True, help="Directory with operator_summary.json from benchmark_operators.py")
    p.add_argument("--out", required=True)
    p.add_argument("--operator", default=None, help="Override operator for Axis 2 (default: validation-best DeepONet)")
    p.add_argument("--ppo-ckpt", default=None, help="Optional pre-trained PPO zip path to evaluate for online_ppo")
    p.add_argument("--planners", nargs="+", default=list(PLANNER_METHODS), help="Subset of planners to run in Axis 2")
    p.add_argument("--missions-per-case", type=int, default=2, help="Missions per test case (2 => 16 test_dir + 32 test_ter = 48)")
    p.add_argument("--replan-every-s", type=float, default=25.0)
    p.add_argument("--xy-step-m", type=float, default=100.0)
    p.add_argument("--max-airspeed", type=float, default=None, help="Optional override for cfg['uav']['max_airspeed_m_s']")
    p.add_argument("--skip-axis2", action="store_true")
    p.add_argument("--skip-cross-axis", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()

    base_run = Path(a.base_run).resolve()
    op_dir = Path(a.operators_dir).resolve()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    descriptor = read_json(base_run / "experiment.json")
    state = read_json(base_run / "stages.json")
    op_report = read_json(op_dir / "operator_summary.json")
    cfg = copy.deepcopy(descriptor["config"])
    if a.max_airspeed is not None:
        cfg["uav"]["max_airspeed_m_s"] = float(a.max_airspeed)
    root = Path(cfg["paths"]["data_root"])
    cases = discover_cases(root, strict=True)
    all_missions = read_json(base_run / "missions.json")
    eval_missions = select_missions(
        {sp: all_missions[sp] for sp in ("test_direction", "test_terrain") if sp in all_missions},
        a.missions_per_case,
    )

    torch.set_num_threads(a.threads)
    device = select_device(a.device, cfg["train"]["min_free_cuda_gib"])
    bg_path = stage_artifact(base_run, state, "background")
    cfd_ppo_path = stage_artifact(base_run, state, "cfd")
    bg_hash = file_hash(bg_path)

    pool = CasePool(cases, cfg, base_run / "geometry_cache", device)
    pool.set_background(load_checkpoint(bg_path, device)[0], bg_hash)

    patch_sparse_model = None
    for op_name, meta in op_report["operators"].items():
        m, _ = load_checkpoint(Path(meta["checkpoint"]), device)
        m.eval().requires_grad_(False)
        if op_name == "patch_sparse":
            patch_sparse_model = m
        else:
            pool.models[op_name] = m

    best_op = a.operator or op_report["best_operator_by_validation"]
    print(f"Selected operator for Axis 2 planner comparison: {best_op} (max_airspeed={cfg['uav']['max_airspeed_m_s']} m/s)", flush=True)

    planner_list = list(a.planners)
    ppo_policy = None
    if not a.skip_axis2 and "online_ppo" in planner_list:
        if a.ppo_ckpt:
            ppo_path = Path(a.ppo_ckpt).resolve()
            print(f"[PPO] loading provided policy: {ppo_path}", flush=True)
        else:
            ppo_path = adapt_ppo_for_operator(cfg, pool, all_missions, cfd_ppo_path, best_op, out / "ppo_policy")
        ppo_policy = PPO.load(ppo_path, device="cpu")
        ppo_policy.policy.set_training_mode(False)
        ppo_policy.policy.requires_grad_(False)

    # --- Axis 2: 11-Planner Comparison (powered by U3DWind + Enhanced PPO) ---
    if not a.skip_axis2:
        print(f"\n=== Axis 2: Evaluating {len(planner_list)} U3DWind-based planners with operator={best_op} ===", flush=True)
        planner_rows = []
        t0 = time.perf_counter()
        for split, mlist in eval_missions.items():
            by_case = defaultdict(list)
            for m in mlist:
                by_case[m["case"]].append(m)
            for idx, (case_id, c_missions) in enumerate(by_case.items(), 1):
                truth_w = pool.truth(case_id)
                est_w = pool.source(case_id, best_op)
                for m in c_missions:
                    regime = classify_wind_regime(m)
                    for method in planner_list:
                        rec = run_closed_loop_mission(
                            method=method,
                            mission=m,
                            truth_wind=truth_w,
                            est_wind=est_w,
                            cfg=cfg,
                            policy=ppo_policy if method == "online_ppo" else None,
                            replan_every_s=a.replan_every_s,
                            xy_step_m=a.xy_step_m,
                        )
                        rec["split"] = split
                        rec["regime"] = regime
                        rec["scene"] = case_id.split("@")[0]
                        rec["operator"] = "cfd_oracle" if method == "oracle_astar_wind" else best_op
                        planner_rows.append(rec)
                print(f"  [Axis 2 {split}] case {idx}/{len(by_case)}: {case_id} ({time.perf_counter()-t0:.1f}s)", flush=True)

        write_csv(out / "planner_missions.csv", planner_rows)
        planner_summary = summarize_missions(planner_rows, group_key="method", reference_group="oracle_astar_wind", bucket_key="split")
        planner_regime_summary = summarize_missions(planner_rows, group_key="method", reference_group="oracle_astar_wind", bucket_key="regime")
        write_json(out / "planner_summary.json", dict(
            operator=best_op,
            max_airspeed_m_s=float(cfg["uav"]["max_airspeed_m_s"]),
            replan_every_s=a.replan_every_s,
            xy_step_m=a.xy_step_m,
            missions_per_case=a.missions_per_case,
            summary=planner_summary,
            by_regime=planner_regime_summary,
        ))

        print("\n=== Axis 2 Summary (Planners with operator=" + best_op + ") ===", flush=True)
        for split in ("test_direction", "test_terrain"):
            if split not in planner_summary:
                continue
            print(f"\n[{split}]", flush=True)
            for name in planner_list:
                s = planner_summary[split][name]
                ce = f"{s['common_mean_energy_J']:.0f}J" if s["common_mean_energy_J"] is not None else "n/a"
                reg = f"{s['energy_regret_vs_ref_pct']:+.2f}%" if s["energy_regret_vs_ref_pct"] is not None else "ref"
                print(
                    f"  {name:24s} | arr={s['arrived']:2d}/{s['missions']:2d} ({s['feasible_arrival_rate']*100:5.1f}%) | "
                    f"common_E={ce:>8s} (n={s['common_feasible_count']}) | regret={reg:>7s} | "
                    f"wall={s['mean_wall_s']:5.2f}s | fails={s['failure_counts']}",
                    flush=True,
                )

    # --- Axis 3 / Cross-Axis: Closed-Loop Wind Operator Impact under U3DWind online_astar_wind ---
    if not a.skip_cross_axis:
        from scripts.benchmark_patch_sparse import SparsePatchWind
        op_sources = ["background_only"]
        if patch_sparse_model is not None:
            op_sources.append("patch_sparse")
        op_sources.extend(k for k in op_report["operators"].keys() if k != "patch_sparse")

        print(f"\n=== Axis 3 (Cross-Axis): Evaluating {len(op_sources)} wind models under online_astar_wind ===", flush=True)
        op_flight_rows = []
        t1 = time.perf_counter()
        for split, mlist in eval_missions.items():
            by_case = defaultdict(list)
            for m in mlist:
                by_case[m["case"]].append(m)
            for idx, (case_id, c_missions) in enumerate(by_case.items(), 1):
                truth_w = pool.truth(case_id)
                feats = pool.features(case_id)
                bg_provider = BackgroundOnlyProvider(feats)
                ps_provider = SparsePatchWind(patch_sparse_model, feats, cfg, device) if patch_sparse_model is not None else None
                for m in c_missions:
                    regime = classify_wind_regime(m)
                    for op_name in op_sources:
                        if op_name == "background_only":
                            est_w = bg_provider
                        elif op_name == "patch_sparse":
                            est_w = ps_provider
                        else:
                            est_w = pool.source(case_id, op_name)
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
                        rec["regime"] = regime
                        rec["scene"] = case_id.split("@")[0]
                        rec["operator"] = op_name
                        op_flight_rows.append(rec)
                print(f"  [Axis 3 {split}] case {idx}/{len(by_case)}: {case_id} ({time.perf_counter()-t1:.1f}s)", flush=True)

        write_csv(out / "operator_closed_loop_missions.csv", op_flight_rows)
        op_flight_summary = summarize_missions(op_flight_rows, group_key="operator", reference_group="background_only", bucket_key="split")
        op_regime_summary = summarize_missions(op_flight_rows, group_key="operator", reference_group="background_only", bucket_key="regime")
        write_json(out / "operator_closed_loop_summary.json", dict(
            planner="online_astar_wind",
            max_airspeed_m_s=float(cfg["uav"]["max_airspeed_m_s"]),
            replan_every_s=a.replan_every_s,
            xy_step_m=a.xy_step_m,
            missions_per_case=a.missions_per_case,
            summary=op_flight_summary,
            by_regime=op_regime_summary,
        ))

        print("\n=== Axis 3 Summary (Wind Operators under online_astar_wind) ===", flush=True)
        for split in ("test_direction", "test_terrain"):
            if split not in op_flight_summary:
                continue
            print(f"\n[{split}]", flush=True)
            for op_name in op_sources:
                s = op_flight_summary[split][op_name]
                ce = f"{s['common_mean_energy_J']:.0f}J" if s["common_mean_energy_J"] is not None else "n/a"
                reg = f"{s['energy_regret_vs_ref_pct']:+.2f}%" if s["energy_regret_vs_ref_pct"] is not None else "ref"
                print(
                    f"  {op_name:18s} | arr={s['arrived']:2d}/{s['missions']:2d} ({s['feasible_arrival_rate']*100:5.1f}%) | "
                    f"common_E={ce:>8s} (n={s['common_feasible_count']}) | dE_vs_bg={reg:>7s} | wind_s={s['mean_wind_update_s']:4.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    raise SystemExit(main())
