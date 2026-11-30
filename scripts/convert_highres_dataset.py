"""Convert high-resolution 7-channel OpenFOAM mountain CFD arrays into uavrec layout.

Streams large (N, 7) x.npy / (N, 7) y.npy files in memory-bounded chunks via mmap,
applies a rigid 90-degree clockwise rotation (+x inflow -> -y inflow), crops to the
core domain (default 6000 x 6000 x 800 m above terrain), optionally preserves 100%
of the original mesh resolution (--preserve-resolution) or performs terrain-following
stratified voxel downsampling, and writes:

    <dst>/np_files/<scene>/result/<angle>/VTK/{x.npy, y.npy}
    <dst>/vtk_files/<scene>/result/<angle>/VTK/bottom/bottom_cutted.vtk
    <dst>/metadata.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import re
import time
from pathlib import Path

import numpy as np

# Terrain-following stratification bands over distance-to-surface (m):
# (d_lo, d_hi, dxy_m, ddist_m)
DEFAULT_AIR_BANDS = (
    (0.0, 60.0, 60.0, 10.0),
    (60.0, 240.0, 60.0, 15.0),
    (240.0, 500.0, 80.0, 25.0),
    (500.0, 800.0, 100.0, 50.0),
)


def _natural_key(text: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def resolve_result_dir(src: Path) -> Path:
    src = Path(src).resolve()
    if (src / "result").is_dir():
        return src / "result"
    if src.name == "result" and src.is_dir():
        return src
    nested = [p for p in sorted(src.glob("*/result")) if p.is_dir()]
    if len(nested) == 1:
        return nested[0]
    raise FileNotFoundError(f"Could not locate a unique 'result/' directory under {src}")


def write_ascii_vtk_points(path: Path, points: np.ndarray) -> None:
    """Write legacy ASCII VTK POLYDATA with a POINTS block readable by uavrec.data.geometry."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts):
        raise ValueError(f"Expected nonempty (M, 3) surface points, got {pts.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.vtk")
    with tmp.open("w", encoding="ascii", newline="\n") as f:
        f.write("# vtk DataFile Version 5.1\n")
        f.write("terrain surface points\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {len(pts)} float\n")
        # Write in blocks for speed and low memory overhead.
        for start in range(0, len(pts), 50000):
            block = pts[start:start + 50000]
            f.write("\n".join(f"{r[0]:.4f} {r[1]:.4f} {r[2]:.4f}" for r in block))
            f.write("\n")
    tmp.replace(path)


def _pack_keys(band_id: int, ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    """Pack non-negative cell indices into a unique int64 key."""
    return (
        (np.int64(band_id) << 56)
        | (ix.astype(np.int64) << 36)
        | (iy.astype(np.int64) << 16)
        | iz.astype(np.int64)
    )


def _rotate_cw90_inplace(x_chunk: np.ndarray, y_chunk: np.ndarray | None = None) -> None:
    """Rigid -90 deg rotation around +z: (+x inflow) -> (-y inflow).

    (x, y, z) -> (y, -x, z), applied to position, surface-to-point unit vector, and velocity.
    """
    x_old = x_chunk[:, 0].copy()
    x_chunk[:, 0] = x_chunk[:, 1]
    x_chunk[:, 1] = -x_old

    nx_old = x_chunk[:, 4].copy()
    x_chunk[:, 4] = x_chunk[:, 5]
    x_chunk[:, 5] = -nx_old

    if y_chunk is not None:
        u_old = y_chunk[:, 0].copy()
        y_chunk[:, 0] = y_chunk[:, 1]
        y_chunk[:, 1] = -u_old


def _domain_mask(x_slice: np.ndarray, xy_half_extent: float, max_dist: float) -> np.ndarray:
    # Symmetric horizontal box [-xy_half_extent, xy_half_extent]^2 is invariant under 90-deg rotation.
    mask = (
        (x_slice[:, 0] >= -xy_half_extent)
        & (x_slice[:, 0] <= xy_half_extent)
        & (x_slice[:, 1] >= -xy_half_extent)
        & (x_slice[:, 1] <= xy_half_extent)
        & (x_slice[:, 3] >= 0.0)
    )
    if max_dist > 0.0:
        mask &= x_slice[:, 3] <= max_dist
    return mask


def _downsample_surface_2d(pts_xyz: np.ndarray, xy_half_extent: float, surface_grid_m: float) -> np.ndarray:
    """Conservative max-z envelope per 2D cell for GroundModel Delaunay speed without altering x/y arrays."""
    if surface_grid_m <= 0.0:
        return pts_xyz.astype(np.float32, copy=False)
    ix = np.floor((pts_xyz[:, 0] + xy_half_extent) / surface_grid_m).astype(np.int64)
    iy = np.floor((pts_xyz[:, 1] + xy_half_extent) / surface_grid_m).astype(np.int64)
    keys = _pack_keys(0, ix, iy, np.zeros_like(ix))
    order = np.lexsort((-pts_xyz[:, 2], keys))
    keys_s = keys[order]
    sel = order[np.r_[True, keys_s[1:] != keys_s[:-1]]]
    return pts_xyz[sel].astype(np.float32, copy=False)


def _convert_angle_preserve_resolution(
    angle_dir: Path,
    dst_root: Path,
    scene: str,
    angle: float,
    angle_str: str,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    xy_half_extent: float,
    max_dist: float,
    surface_grid_m: float,
    rotate_inflow: bool,
    chunk_size: int,
    t0: float,
) -> dict:
    """Two-pass memory-bounded conversion keeping 100% of original CFD nodes in the cropped domain."""
    n_total = len(x_mm)
    total_kept = 0
    surface_xyz_chunks = []

    x_min = y_min = z_min = d_min = float("inf")
    x_max = y_max = z_max = d_max = float("-inf")
    sz_min, sz_max = float("inf"), float("-inf")

    # Pass 1: count retained nodes + gather surface (d == 0) points for bottom_cutted.vtk
    for start in range(0, n_total, chunk_size):
        stop = min(start + chunk_size, n_total)
        x_slice = x_mm[start:stop]
        mask = _domain_mask(x_slice, xy_half_extent, max_dist)
        cnt = int(mask.sum())
        if not cnt:
            continue
        total_kept += cnt
        s_mask = mask & (x_slice[:, 3] == 0.0)
        if s_mask.any():
            sx = np.array(x_slice[s_mask, :7], dtype=np.float32, copy=True)
            if rotate_inflow:
                _rotate_cw90_inplace(sx, None)
            if not np.isfinite(sx).all():
                raise ValueError(f"{angle_dir}: non-finite surface geometry values")
            sz_min = min(sz_min, float(sx[:, 2].min()))
            sz_max = max(sz_max, float(sx[:, 2].max()))
            if surface_grid_m > 0.0:
                surface_xyz_chunks.append(_downsample_surface_2d(sx[:, :3], xy_half_extent, surface_grid_m))
            else:
                surface_xyz_chunks.append(sx[:, :3])

    if total_kept == 0 or not surface_xyz_chunks:
        raise ValueError(f"{angle_dir}: cropping left empty volume or surface points")

    surf_all = np.concatenate(surface_xyz_chunks, axis=0)
    vtk_surface = _downsample_surface_2d(surf_all, xy_half_extent, surface_grid_m)
    surface_count = int(sum(len(c) for c in surface_xyz_chunks)) if surface_grid_m <= 0.0 else None

    # Pass 2: stream retained nodes directly to disk memmaps without allocating full arrays in RAM.
    np_out = dst_root / "np_files" / scene / "result" / angle_str / "VTK"
    np_out.mkdir(parents=True, exist_ok=True)
    tmp_x = np_out / "x.tmp.npy"
    tmp_y = np_out / "y.tmp.npy"
    out_x = np.lib.format.open_memmap(tmp_x, "w+", dtype=np.float32, shape=(total_kept, 7))
    out_y = np.lib.format.open_memmap(tmp_y, "w+", dtype=np.float32, shape=(total_kept, 3))

    cursor = 0
    y_sum = np.zeros(3, dtype=np.float64)
    surf_exact_count = 0
    try:
        for start in range(0, n_total, chunk_size):
            stop = min(start + chunk_size, n_total)
            x_slice = x_mm[start:stop]
            mask = _domain_mask(x_slice, xy_half_extent, max_dist)
            if not mask.any():
                continue
            xb = np.array(x_slice[mask, :7], dtype=np.float32, copy=True)
            yb = np.array(y_mm[start:stop][mask, :3], dtype=np.float32, copy=True)
            if rotate_inflow:
                _rotate_cw90_inplace(xb, yb)
            if not np.isfinite(xb).all() or not np.isfinite(yb).all():
                raise ValueError(f"{angle_dir}: non-finite values produced")
            k = len(xb)
            out_x[cursor:cursor + k] = xb
            out_y[cursor:cursor + k] = yb
            cursor += k
            surf_exact_count += int((xb[:, 3] == 0.0).sum())
            y_sum += yb.astype(np.float64).sum(axis=0)
            x_min = min(x_min, float(xb[:, 0].min()))
            x_max = max(x_max, float(xb[:, 0].max()))
            y_min = min(y_min, float(xb[:, 1].min()))
            y_max = max(y_max, float(xb[:, 1].max()))
            z_min = min(z_min, float(xb[:, 2].min()))
            z_max = max(z_max, float(xb[:, 2].max()))
            d_min = min(d_min, float(xb[:, 3].min()))
            d_max = max(d_max, float(xb[:, 3].max()))
        if cursor != total_kept:
            raise RuntimeError(f"{angle_dir}: wrote {cursor} rows != expected {total_kept}")
        out_x.flush()
        out_y.flush()
    finally:
        del out_x, out_y

    tmp_x.replace(np_out / "x.npy")
    tmp_y.replace(np_out / "y.npy")

    vtk_out = dst_root / "vtk_files" / scene / "result" / angle_str / "VTK" / "bottom" / "bottom_cutted.vtk"
    write_ascii_vtk_points(vtk_out, vtk_surface)

    elapsed = time.perf_counter() - t0
    stats = {
        "scene": scene,
        "angle": angle,
        "preserve_resolution": True,
        "raw_points": int(n_total),
        "points": int(total_kept),
        "surface_points": int(surf_exact_count if surface_count is None else surface_count),
        "vtk_surface_points": int(len(vtk_surface)),
        "air_points": int(total_kept - surf_exact_count),
        "x_range": [x_min, x_max],
        "y_range": [y_min, y_max],
        "z_range": [z_min, z_max],
        "surface_z_range": [sz_min, sz_max],
        "dist_range": [d_min, d_max],
        "mean_u_v_w": [float(v / total_kept) for v in y_sum],
        "seconds": round(elapsed, 2),
    }
    print(
        f"[{scene}@{angle_str}] {n_total:,} -> {total_kept:,} pts (PRESERVED, "
        f"surf={surf_exact_count:,}, vtk={len(vtk_surface):,}, air={total_kept - surf_exact_count:,}) | "
        f"mean_U=({stats['mean_u_v_w'][0]:+.2f}, {stats['mean_u_v_w'][1]:+.2f}, {stats['mean_u_v_w'][2]:+.2f}) m/s | "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return stats


def convert_angle(
    angle_dir: Path,
    dst_root: Path,
    scene: str,
    xy_half_extent: float = 3000.0,
    max_dist: float = 800.0,
    surface_grid_m: float = 35.0,
    rotate_inflow: bool = True,
    chunk_size: int = 2_000_000,
    air_bands=DEFAULT_AIR_BANDS,
    preserve_resolution: bool = False,
) -> dict:
    t0 = time.perf_counter()
    angle = float(angle_dir.name)
    angle_str = f"{angle:.1f}"

    x_mm = np.load(angle_dir / "x.npy", mmap_mode="r", allow_pickle=False)
    y_mm = np.load(angle_dir / "y.npy", mmap_mode="r", allow_pickle=False)
    if x_mm.ndim != 2 or x_mm.shape[1] < 7 or y_mm.ndim != 2 or y_mm.shape[1] < 3 or len(x_mm) != len(y_mm):
        raise ValueError(f"{angle_dir}: unexpected shapes x={x_mm.shape}, y={y_mm.shape}")

    if preserve_resolution:
        return _convert_angle_preserve_resolution(
            angle_dir=angle_dir,
            dst_root=dst_root,
            scene=scene,
            angle=angle,
            angle_str=angle_str,
            x_mm=x_mm,
            y_mm=y_mm,
            xy_half_extent=xy_half_extent,
            max_dist=max_dist,
            surface_grid_m=surface_grid_m,
            rotate_inflow=rotate_inflow,
            chunk_size=chunk_size,
            t0=t0,
        )

    n_total = len(x_mm)
    # Streaming accumulators: key -> (x_row float32[7], y_row float32[3])
    # For surface cells (band 0), keep highest z (conservative terrain envelope).
    # For air cells (band 1..K), keep the point closest to the voxel center.
    surf_keys_list, surf_x_list, surf_y_list = [], [], []
    air_keys_list, air_x_list, air_y_list, air_err_list = [], [], [], []

    for start in range(0, n_total, chunk_size):
        stop = min(start + chunk_size, n_total)
        x_slice = x_mm[start:stop]
        mask = _domain_mask(x_slice, xy_half_extent, max_dist)
        if not mask.any():
            continue
        xb = np.array(x_slice[mask, :7], dtype=np.float32, copy=True)
        yb = np.array(y_mm[start:stop][mask, :3], dtype=np.float32, copy=True)

        if rotate_inflow:
            _rotate_cw90_inplace(xb, yb)

        d = xb[:, 3]

        # 1) Surface points (dist == 0): 2D cell, keep highest z per cell.
        s_mask = d == 0.0
        if s_mask.any():
            sx = xb[s_mask]
            sy = yb[s_mask]
            ix = np.floor((sx[:, 0] + xy_half_extent) / surface_grid_m).astype(np.int64)
            iy = np.floor((sx[:, 1] + xy_half_extent) / surface_grid_m).astype(np.int64)
            keys = _pack_keys(0, ix, iy, np.zeros_like(ix))
            # Sort by (key asc, z desc) so first occurrence per key has max z.
            order = np.lexsort((-sx[:, 2], keys))
            keys_s = keys[order]
            first = np.r_[True, keys_s[1:] != keys_s[:-1]]
            sel = order[first]
            surf_keys_list.append(keys[sel])
            surf_x_list.append(sx[sel])
            surf_y_list.append(sy[sel])

        # 2) Stratified air points (0 < dist <= max_dist): 3D terrain-following voxels.
        for band_idx, (d_lo, d_hi, dxy, ddist) in enumerate(air_bands, start=1):
            hi = min(d_hi, max_dist) if max_dist > 0.0 else d_hi
            if hi <= d_lo:
                continue
            b_mask = (d > d_lo) & (d <= hi)
            if not b_mask.any():
                continue
            ax = xb[b_mask]
            ay = yb[b_mask]
            ad = ax[:, 3]
            fx = (ax[:, 0] + xy_half_extent) / dxy
            fy = (ax[:, 1] + xy_half_extent) / dxy
            fd = (ad - d_lo) / ddist
            ix = np.floor(fx).astype(np.int64)
            iy = np.floor(fy).astype(np.int64)
            iz = np.floor(fd).astype(np.int64)
            # Squared normalized distance to voxel center (pick most centered real node).
            err = (fx - ix - 0.5) ** 2 + (fy - iy - 0.5) ** 2 + (fd - iz - 0.5) ** 2
            keys = _pack_keys(band_idx, ix, iy, iz)
            order = np.lexsort((err, keys))
            keys_s = keys[order]
            first = np.r_[True, keys_s[1:] != keys_s[:-1]]
            sel = order[first]
            air_keys_list.append(keys[sel])
            air_x_list.append(ax[sel])
            air_y_list.append(ay[sel])
            air_err_list.append(err[sel])

    if not surf_keys_list or not air_keys_list:
        raise ValueError(f"{angle_dir}: cropping left empty surface or air points")

    # Global deduplication across chunks (surface: max z; air: min center error).
    s_keys = np.concatenate(surf_keys_list)
    s_x = np.concatenate(surf_x_list, axis=0)
    s_y = np.concatenate(surf_y_list, axis=0)
    s_ord = np.lexsort((-s_x[:, 2], s_keys))
    s_keys_s = s_keys[s_ord]
    s_sel = s_ord[np.r_[True, s_keys_s[1:] != s_keys_s[:-1]]]
    s_x, s_y = s_x[s_sel], s_y[s_sel]

    a_keys = np.concatenate(air_keys_list)
    a_x = np.concatenate(air_x_list, axis=0)
    a_y = np.concatenate(air_y_list, axis=0)
    a_err = np.concatenate(air_err_list)
    a_ord = np.lexsort((a_err, a_keys))
    a_keys_s = a_keys[a_ord]
    a_sel = a_ord[np.r_[True, a_keys_s[1:] != a_keys_s[:-1]]]
    a_x, a_y = a_x[a_sel], a_y[a_sel]

    out_x = np.concatenate([s_x, a_x], axis=0).astype(np.float32, copy=False)
    out_y = np.concatenate([s_y, a_y], axis=0).astype(np.float32, copy=False)

    if not np.isfinite(out_x).all() or not np.isfinite(out_y).all():
        raise ValueError(f"{angle_dir}: non-finite values produced")

    # Save arrays atomically in standard uavrec layout.
    np_out = dst_root / "np_files" / scene / "result" / angle_str / "VTK"
    np_out.mkdir(parents=True, exist_ok=True)
    for name, arr in (("x", out_x), ("y", out_y)):
        tmp = np_out / f"{name}.tmp.npy"
        np.save(tmp, arr)
        tmp.replace(np_out / f"{name}.npy")

    vtk_out = dst_root / "vtk_files" / scene / "result" / angle_str / "VTK" / "bottom" / "bottom_cutted.vtk"
    write_ascii_vtk_points(vtk_out, s_x[:, :3])

    elapsed = time.perf_counter() - t0
    stats = {
        "scene": scene,
        "angle": angle,
        "preserve_resolution": False,
        "raw_points": int(n_total),
        "points": int(len(out_x)),
        "surface_points": int(len(s_x)),
        "vtk_surface_points": int(len(s_x)),
        "air_points": int(len(a_x)),
        "x_range": [float(out_x[:, 0].min()), float(out_x[:, 0].max())],
        "y_range": [float(out_x[:, 1].min()), float(out_x[:, 1].max())],
        "z_range": [float(out_x[:, 2].min()), float(out_x[:, 2].max())],
        "surface_z_range": [float(s_x[:, 2].min()), float(s_x[:, 2].max())],
        "dist_range": [float(out_x[:, 3].min()), float(out_x[:, 3].max())],
        "mean_u_v_w": [float(v) for v in out_y.mean(axis=0)],
        "seconds": round(elapsed, 2),
    }
    print(
        f"[{scene}@{angle_str}] {n_total:,} -> {len(out_x):,} pts "
        f"(surf={len(s_x):,}, air={len(a_x):,}) | "
        f"mean_U=({stats['mean_u_v_w'][0]:+.2f}, {stats['mean_u_v_w'][1]:+.2f}, {stats['mean_u_v_w'][2]:+.2f}) m/s | "
        f"{elapsed:.1f}s",
        flush=True,
    )
    return stats


def _worker(kwargs: dict) -> dict:
    return convert_angle(**kwargs)


def _existing_stats(dst_root: Path, scene: str, angle_dir: Path, preserve_resolution: bool) -> dict | None:
    angle = float(angle_dir.name)
    angle_str = f"{angle:.1f}"
    np_out = dst_root / "np_files" / scene / "result" / angle_str / "VTK"
    vtk_out = dst_root / "vtk_files" / scene / "result" / angle_str / "VTK" / "bottom" / "bottom_cutted.vtk"
    if not ((np_out / "x.npy").is_file() and (np_out / "y.npy").is_file() and vtk_out.is_file()):
        return None
    raw_n = int(np.load(angle_dir / "x.npy", mmap_mode="r", allow_pickle=False).shape[0])
    out_x = np.load(np_out / "x.npy", mmap_mode="r", allow_pickle=False)
    out_y = np.load(np_out / "y.npy", mmap_mode="r", allow_pickle=False)
    # Chunked reductions avoid loading a 30M-row memmap completely at once.
    n_pts = len(out_x)
    s_count = 0
    x_min = y_min = z_min = d_min = sz_min = float("inf")
    x_max = y_max = z_max = d_max = sz_max = float("-inf")
    y_sum = np.zeros(3, dtype=np.float64)
    for start in range(0, n_pts, 1_000_000):
        xb = out_x[start:start + 1_000_000]
        yb = out_y[start:start + 1_000_000]
        sm = xb[:, 3] == 0.0
        s_count += int(sm.sum())
        if sm.any():
            sz_min = min(sz_min, float(xb[sm, 2].min()))
            sz_max = max(sz_max, float(xb[sm, 2].max()))
        x_min = min(x_min, float(xb[:, 0].min()))
        x_max = max(x_max, float(xb[:, 0].max()))
        y_min = min(y_min, float(xb[:, 1].min()))
        y_max = max(y_max, float(xb[:, 1].max()))
        z_min = min(z_min, float(xb[:, 2].min()))
        z_max = max(z_max, float(xb[:, 2].max()))
        d_min = min(d_min, float(xb[:, 3].min()))
        d_max = max(d_max, float(xb[:, 3].max()))
        y_sum += yb.astype(np.float64).sum(axis=0)
    return {
        "scene": scene,
        "angle": angle,
        "preserve_resolution": preserve_resolution,
        "raw_points": raw_n,
        "points": int(n_pts),
        "surface_points": int(s_count),
        "air_points": int(n_pts - s_count),
        "x_range": [x_min, x_max],
        "y_range": [y_min, y_max],
        "z_range": [z_min, z_max],
        "surface_z_range": [sz_min, sz_max],
        "dist_range": [d_min, d_max],
        "mean_u_v_w": [float(v / max(n_pts, 1)) for v in y_sum],
        "seconds": 0.0,
        "skipped_existing": True,
    }


def _collect_angles(result_dir: Path, angles_filter: set[float] | None):
    angle_dirs = []
    for child in sorted(result_dir.iterdir()):
        if not child.is_dir():
            continue
        try:
            ang = float(child.name)
        except ValueError:
            continue
        if angles_filter is not None and ang not in angles_filter:
            continue
        if (child / "x.npy").is_file() and (child / "y.npy").is_file():
            angle_dirs.append((ang, child))
    angle_dirs.sort(key=lambda item: item[0])
    return angle_dirs


def _discover_scene_sources(src_root: Path, scene_prefix: str) -> list[tuple[str, Path]]:
    src_root = Path(src_root).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"--src-root does not exist: {src_root}")
    scenes = []
    for child in sorted(src_root.iterdir(), key=lambda p: _natural_key(p.name)):
        if not child.is_dir():
            continue
        try:
            result_dir = resolve_result_dir(child)
        except FileNotFoundError:
            continue
        if _collect_angles(result_dir, None):
            scene_name = child.name if not scene_prefix or child.name.startswith(scene_prefix) else f"{scene_prefix}{child.name}"
            scenes.append((scene_name, result_dir))
    if not scenes:
        raise FileNotFoundError(f"No terrain subdirectories with result/<angle>/{{x.npy,y.npy}} found under {src_root}")
    return scenes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--src", help="Single terrain source folder containing result/<angle>/{x.npy,y.npy}")
    src_group.add_argument("--src-root", help="Batch directory containing multiple terrain subfolders (each with result/<angle>/{x.npy,y.npy})")
    p.add_argument("--dst", required=True, help="Output uavrec-compatible dataset root directory")
    p.add_argument("--scene", default="mountain-1", help="Target scene name when using --src (default: mountain-1)")
    p.add_argument("--scene-prefix", default="terrain-", help="Scene prefix for subfolder names when using --src-root (default: terrain-)")
    p.add_argument("--xy-half-extent", type=float, default=3000.0, help="Horizontal half-extent in metres (default: 3000 -> 6x6 km)")
    p.add_argument("--max-dist", type=float, default=800.0, help="Max distance to surface in metres; <=0 disables upper clip (default: 800)")
    p.add_argument(
        "--surface-grid-m",
        type=float,
        default=None,
        help="2D grid spacing in metres for bottom_cutted.vtk DEM (default: 30 with --preserve-resolution, 35 otherwise; 0 keeps all surface points)",
    )
    p.add_argument(
        "--preserve-resolution",
        action="store_true",
        help="Keep 100%% of original CFD volume and surface nodes inside the cropped core domain (no downsampling of x.npy/y.npy)",
    )
    p.add_argument("--no-rotate", action="store_true", help="Disable +x -> -y 90-degree clockwise rotation")
    p.add_argument("--chunk-size", type=int, default=2_000_000, help="Rows read per streaming chunk")
    p.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    p.add_argument("--skip-existing", action="store_true", help="Skip angles that already have complete outputs")
    p.add_argument("--angles", nargs="*", type=float, default=None, help="Optional subset of angles to convert")
    a = p.parse_args()

    surface_grid_m = a.surface_grid_m if a.surface_grid_m is not None else (30.0 if a.preserve_resolution else 35.0)
    dst_root = Path(a.dst).resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    angles_filter = set(a.angles) if a.angles is not None else None

    if a.src_root:
        scene_sources = _discover_scene_sources(Path(a.src_root), a.scene_prefix)
    else:
        scene_sources = [(a.scene, resolve_result_dir(Path(a.src)))]

    records, pending = [], []
    total_angles = 0
    for scene_name, result_dir in scene_sources:
        angle_dirs = _collect_angles(result_dir, angles_filter)
        if not angle_dirs:
            continue
        total_angles += len(angle_dirs)
        for _, angle_dir in angle_dirs:
            if a.skip_existing:
                existing = _existing_stats(dst_root, scene_name, angle_dir, a.preserve_resolution)
                if existing is not None:
                    print(f"[{scene_name}@{existing['angle']:.1f}] skipped existing ({existing['points']:,} pts)", flush=True)
                    records.append(existing)
                    continue
            pending.append(
                dict(
                    angle_dir=angle_dir,
                    dst_root=dst_root,
                    scene=scene_name,
                    xy_half_extent=a.xy_half_extent,
                    max_dist=a.max_dist,
                    surface_grid_m=surface_grid_m,
                    rotate_inflow=not a.no_rotate,
                    chunk_size=a.chunk_size,
                    preserve_resolution=a.preserve_resolution,
                )
            )

    if total_angles == 0:
        raise FileNotFoundError("No matching angle directories with x.npy/y.npy found")

    print(
        f"Converting {len(pending)}/{total_angles} cases across {len(scene_sources)} terrain(s) -> {dst_root} "
        f"(preserve_resolution={a.preserve_resolution}, workers={max(1, min(a.workers, len(pending) or 1))})",
        flush=True,
    )
    if pending:
        n_workers = max(1, min(int(a.workers), len(pending)))
        if n_workers == 1:
            records.extend(_worker(job) for job in pending)
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                records.extend(pool.map(_worker, pending))
    records.sort(key=lambda r: (_natural_key(r["scene"]), r["angle"]))

    meta = {
        "source": str(Path(a.src_root).resolve()) if a.src_root else str(scene_sources[0][1]),
        "scenes": [s for s, _ in scene_sources],
        "preserve_resolution": bool(a.preserve_resolution),
        "xy_half_extent_m": a.xy_half_extent,
        "max_dist_m": a.max_dist,
        "vtk_surface_grid_m": surface_grid_m,
        "rotated_cw90_to_neg_y_inflow": not a.no_rotate,
        "air_bands_dlo_dhi_dxy_ddist": None if a.preserve_resolution else [list(b) for b in DEFAULT_AIR_BANDS],
        "velocity_channels": ["u", "v", "w"],
        "dropped_raw_y_channels": ["k", "p", "epsilon", "nut"],
        "cases": records,
    }
    meta_path = dst_root / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done. Metadata written to {meta_path}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
