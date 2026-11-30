"""Server data checks and legacy ASCII VTK preprocessing without VTK bindings."""
from pathlib import Path

import numpy as np

from .cases import dataset_groups, surface_file, VTK_DIR_NAMES
from .geometry import read_vtk_points, point_features


def read_point_velocity(path, count, velocity_name="U"):
    """Read POINT_DATA VECTORS or FIELD U; never substitute cell velocities."""
    with Path(path).open(encoding="ascii") as f:
        point_data = False
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] in ("POINT_DATA", "CELL_DATA"):
                point_data = tokens[0] == "POINT_DATA"
                if point_data and int(tokens[1]) != count:
                    raise ValueError("POINT_DATA count differs from POINTS")
            if not point_data:
                continue
            vector = tokens[0] == "VECTORS" and len(tokens) == 3 and tokens[1] == velocity_name
            field = tokens[0] == velocity_name and len(tokens) == 4
            if field and (int(tokens[1]) != 3 or int(tokens[2]) != count):
                raise ValueError("velocity field must have three components at every point")
            if vector or field:
                values, total = [], 0
                while total < 3 * count:
                    row = f.readline()
                    if not row:
                        raise ValueError("truncated point velocity array")
                    arr = np.fromstring(row, sep=" ")
                    if not len(arr):
                        raise ValueError("invalid point velocity data")
                    values.append(arr)
                    total += len(arr)
                if total != 3 * count:
                    raise ValueError("velocity data has extra values")
                return np.concatenate(values).reshape(count, 3).astype(np.float32)
    raise ValueError(f"{path}: no POINT_DATA velocity {velocity_name!r}")


def prepare_arrays(root, build=False, velocity_name="U"):
    """Report every missing x/y pair; optionally build from matching raw volume."""
    reports, seen = [], set()
    for group in dataset_groups(root):
        for name in VTK_DIR_NAMES:
            for raw_dir in sorted((group / name).glob("*/result/*/VTK")):
                scene, angle = raw_dir.parents[2].name, raw_dir.parent.name
                key = (group, scene, float(angle))
                if key in seen:
                    continue
                seen.add(key)
                # Preserve an existing numeric-equivalent angle directory.
                from .cases import angle_directory
                target = angle_directory(group / "np_files" / scene / "result", angle) / "VTK"
                if all((target / f"{n}.npy").is_file() for n in ("x", "y")):
                    continue
                row = dict(scene=scene, angle=float(angle), target=str(target), status="missing_arrays")
                if build:
                    try:
                        volumes = sorted(raw_dir.glob("*.vtk"))
                        preferred = raw_dir / "cutted.vtk"
                        if preferred.is_file():
                            raw = preferred
                        elif len(volumes) == 1:
                            raw = volumes[0]
                        else:
                            raise ValueError("expected cutted.vtk or one unambiguous volume VTK")
                        points = read_vtk_points(raw)
                        surface = read_vtk_points(surface_file(group, scene, angle))
                        y = read_point_velocity(raw, len(points), velocity_name)
                        x = point_features(points, surface).astype(np.float32)
                        if not np.isfinite(x).all() or not np.isfinite(y).all():
                            raise ValueError("nonfinite raw geometry/velocity")
                        target.mkdir(parents=True, exist_ok=True)
                        for n, arr in (("x", x), ("y", y)):
                            out = target / f"{n}.npy"
                            if out.exists():
                                existing = np.load(out, mmap_mode="r")
                                if existing.shape != arr.shape or not np.allclose(existing, arr):
                                    raise ValueError(f"existing {out} differs from raw VTK; refusing mismatched pair")
                        for n, arr in (("x", x), ("y", y)):
                            out = target / f"{n}.npy"
                            if not out.exists():
                                temporary = target / f"{n}.tmp.npy"
                                np.save(temporary, arr)
                                temporary.replace(out)
                        row["status"] = "built"
                    except (ValueError, OSError) as exc:
                        row.update(status="error", error=str(exc))
                reports.append(row)
        for target in sorted((group / "np_files").glob("*/result/*/VTK")):
            if not all((target / f"{n}.npy").is_file() for n in ("x", "y")) and not any(r["target"] == str(target) for r in reports):
                reports.append(dict(target=str(target), status="missing_arrays"))
    return reports


def check_case(case):
    x, y = case.x(mmap_mode="r"), case.y(mmap_mode="r")
    if x.ndim != 2 or x.shape[1] != 7 or not len(x) or y.shape != (len(x), 3):
        raise ValueError(f"{case.id}: expected nonempty x(N,7), y(N,3), got {x.shape}, {y.shape}")
    if x.dtype.kind != "f" or y.dtype.kind != "f":
        raise ValueError(f"{case.id}: x/y must have floating dtypes; got {x.dtype}/{y.dtype}")
    for arr in (x, y):
        for start in range(0, len(arr), 65536):
            if not np.isfinite(arr[start:start+65536]).all():
                raise ValueError(f"{case.id}: nonfinite values")
    surface = read_vtk_points(case.surface_path)
    if not len(surface) or not np.isfinite(surface).all():
        raise ValueError(f"{case.id}: invalid terrain surface")
    return dict(case=case.id, points=len(x), array_bytes=x.nbytes+y.nbytes, surface_points=len(surface))
