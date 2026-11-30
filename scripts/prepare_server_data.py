"""Check full server dataset and generate a complete local training config."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uavrec.paths import load_config, data_root
from uavrec.data.cases import discover_cases, auto_build_splits
from uavrec.data.prepare import prepare_arrays, check_case
from uavrec.wind.train import should_preload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--data-root")
    p.add_argument("--out", default="config/server.local.json")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--build-missing-npy", action="store_true")
    p.add_argument("--velocity-name", default="U")
    p.add_argument("--val-angles", nargs="*", type=float, default=[337.5])
    p.add_argument("--test-angles", nargs="*", type=float, default=[0, 90, 180, 270])
    p.add_argument("--zero-shot-scenes", nargs="*", default=[])
    p.add_argument(
        "--zero-shot-fraction",
        type=float,
        default=0.0,
        help="Optional fraction of scenes in (0, 1) to hold out deterministically as test_terrain when --zero-shot-scenes is omitted",
    )
    a = p.parse_args()
    if a.check_only and a.build_missing_npy:
        p.error("check-only cannot be combined with build-missing-npy")
    cfg = load_config(a.config)
    if a.data_root:
        cfg["paths"]["data_root"] = str(Path(a.data_root).resolve())
    root = data_root(cfg)
    cfg["paths"]["data_root"] = str(root)
    preparation = prepare_arrays(root, a.build_missing_npy, a.velocity_name)
    errors, rows = [], []
    discovered = discover_cases(root)
    for c in discovered:
        try:
            rows.append(check_case(c))
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    cfg["splits"] = auto_build_splits(
        root,
        a.val_angles,
        a.test_angles,
        a.zero_shot_scenes,
        cases=discovered,
        zero_shot_fraction=a.zero_shot_fraction,
    )
    max_nodes = max((r["points"] for r in rows), default=0)
    total_bytes = sum(r["array_bytes"] for r in rows)
    fit_cases = [c for c in discovered if c.angle in cfg["splits"]["train"].get(c.scene, [])
                 or c.angle in cfg["splits"]["validation"].get(c.scene, [])]
    will_preload, fit_ram_gib = (
        should_preload(fit_cases, cfg["train"]["preload_cases"], max_gib=float(cfg["train"].get("preload_max_gib", 1.0)))
        if fit_cases and not errors else (False, 0.0)
    )
    report = dict(cases=len(rows), splits={k: sum(map(len, v.values())) for k, v in cfg["splits"].items()},
                  arrays_gib=total_bytes/2**30, max_case_points=max_nodes,
                  preload_policy=cfg["train"]["preload_cases"],
                  preload_max_gib=cfg["train"].get("preload_max_gib", 1.0),
                  will_preload=will_preload, estimated_train_val_ram_gib=fit_ram_gib,
                  preparation=preparation, errors=errors,
                  memory_note="Array bytes exclude KD trees and terrain interpolation. mmap retains one active case tree.",
                  gpu_input_lower_bound_gib=max_nodes*(11+3)*4/2**30,
                  gpu_note="Input/label lower bound only; attention activations, optimizer and CUDA workspace require more. Use profile_model.py on target GPU.")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors or not rows or any(r["status"] != "built" for r in preparation):
        return 1
    if not a.check_only:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
