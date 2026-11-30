"""CSV benchmark aggregation; failed missions remain in feasibility denominators."""
from collections import defaultdict
import csv
import numpy as np


def benchmark_rows(report):
    if "baselines" in report:
        for wind, algorithms in report["baselines"].items():
            for algorithm, row in algorithms.items():
                yield wind, algorithm, row
    elif report.get("setup_failure") and report.get("planners"):
        for wind in report["wind_sources"]:
            for algorithm in report["planners"]:
                yield wind, algorithm, dict(success=False)
    else:
        for wind, row in report.get("methods", {}).items():
            yield wind, "rrt_ipopt", row


def aggregate_benchmarks(reports):
    groups = defaultdict(list)
    for report in reports:
        for wind, algorithm, row in benchmark_rows(report):
            groups[wind, algorithm].append(row)
    summary = []
    def mean(rows, key):
        values = [r.get("cfd", {}).get(key) for r in rows]
        values = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(values)) if values else None
    for (wind, algorithm), rows in sorted(groups.items()):
        feasible = [r for r in rows if r.get("success") and r.get("cfd", {}).get("feasible")]
        regrets = [r["regret_percent"] for r in feasible if r.get("regret_percent") is not None]
        wall = [r.get("wall_s", r.get("optimizer", {}).get("seconds")) for r in rows]
        wall = [v for v in wall if v is not None and np.isfinite(v)]
        summary.append(dict(wind_source=wind, planner=algorithm, missions=len(rows),
                            planned=sum(bool(r.get("success")) for r in rows), feasible=len(feasible),
                            feasibility=len(feasible) / len(rows),
                            length_m=mean(feasible, "distance_m"), energy_J=mean(feasible, "energy_J"),
                            regret_percent=float(np.mean(regrets)) if regrets else None,
                            regret_pairs=len(regrets), regret_reference="rrt_ipopt",
                            wall_s=float(np.mean(wall)) if wall else None))
    return summary


def write_benchmark_csv(path, rows):
    from pathlib import Path
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(rows[0]) if rows else ["wind_source", "planner", "missions", "feasibility", "length_m", "energy_J", "regret_percent", "wall_s"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
