"""Enumerating and loading mountain CFD cases.

Expected layout (same as 3D-Wind-Field-Prediction-Terrain demo data):

    <data_root>/<group>/np_files/<scene>/result/<angle>/VTK/{x.npy, y.npy}
    <data_root>/<group>/{vtk_files|vkt_files}/<scene>/result/<angle>/VTK/bottom/bottom_cutted.vtk

x.npy: (N, 7) = [x, y, z, distance to surface, unit direction from nearest surface point (3)]
y.npy: (N, 3) = velocity (u, v, w) in m/s; z is up; inflow is roughly along -y.
"""
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
import re

import numpy as np

from ..paths import data_root
from .geometry import GroundModel, read_vtk_points

VTK_DIR_NAMES = ("vtk_files", "vkt_files")


def _natural_key(text):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def _is_zero_shot_path(np_dir, root):
    try:
        parts = np_dir.relative_to(root).parts
    except ValueError:
        parts = np_dir.parts
    return any("zero_shot" in part.lower() for part in parts)


def _angle_dir(angle):
    return f"{float(angle):.1f}"


@dataclass
class Case:
    scene: str
    angle: float
    np_dir: Path
    surface_path: Path
    split: str = ""
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def id(self):
        return f"{self.scene}@{self.angle:.1f}"

    def x(self, mmap_mode=None):
        if mmap_mode:
            return np.load(self.np_dir / "x.npy", mmap_mode=mmap_mode, allow_pickle=False)
        if "x" not in self._cache:
            self._cache["x"] = np.load(self.np_dir / "x.npy", allow_pickle=False)
        return self._cache["x"]

    def y(self, mmap_mode=None):
        """CFD velocity. Used only as training label and for evaluation."""
        if mmap_mode:
            return np.load(self.np_dir / "y.npy", mmap_mode=mmap_mode, allow_pickle=False)
        if "y" not in self._cache:
            self._cache["y"] = np.load(self.np_dir / "y.npy", allow_pickle=False).astype(np.float32)
        return self._cache["y"]

    def points(self, mmap_mode=None):
        if mmap_mode:
            return np.asarray(self.x(mmap_mode=mmap_mode)[:, :3], dtype=np.float64)
        return np.asarray(self.x()[:, :3], dtype=np.float64)

    def z_max(self, chunk_size=65536):
        """Maximum z coordinate via chunked mmap scan without caching x.npy in RAM."""
        if "z_max" not in self._cache:
            if "x" in self._cache:
                self._cache["z_max"] = float(self._cache["x"][:, 2].max())
            else:
                arr = self.x(mmap_mode="r")
                top = -np.inf
                for start in range(0, len(arr), chunk_size):
                    block = arr[start:start + chunk_size, 2]
                    if len(block):
                        top = max(top, float(block.max()))
                self._cache["z_max"] = top
        return self._cache["z_max"]

    def estimated_resident_bytes(self, static_channels=7):
        """Estimated RAM bytes when x[:, :static_channels] and y are held as float32."""
        x = self.x(mmap_mode="r")
        y = self.y(mmap_mode="r")
        return int(x.shape[0]) * (min(int(x.shape[1]), static_channels) + int(y.shape[1])) * 4

    def surface(self):
        if "surface" not in self._cache:
            self._cache["surface"] = read_vtk_points(self.surface_path)
        return self._cache["surface"]

    @cached_property
    def ground(self):
        return GroundModel(self.surface())

    def release(self):
        self._cache.clear()


def dataset_groups(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    return [root] + sorted(p for p in root.iterdir() if p.is_dir())


def angle_directory(parent, angle):
    if parent.is_dir():
        for p in sorted(parent.iterdir()):
            try:
                if p.is_dir() and float(p.name) == float(angle):
                    return p
            except ValueError:
                pass
    return parent / _angle_dir(angle)


def surface_file(group, scene, angle):
    for name in VTK_DIR_NAMES:
        bottom = angle_directory(group / name / scene / "result", angle) / "VTK" / "bottom"
        preferred = bottom / "bottom_cutted.vtk"
        files = sorted(bottom.glob("*.vtk"))
        if preferred.is_file():
            return preferred
        if files:
            return files[0]
    raise FileNotFoundError(f"surface missing for {scene}@{angle} under {group}")


def discover_cases(root, strict=False):
    """Enumerate complete cases, rejecting ambiguous duplicate scene/direction IDs."""
    cases = {}
    for group in dataset_groups(root):
        for result in sorted((group / "np_files").glob("*/result")):
            for a in sorted(result.iterdir()):
                try:
                    angle = float(a.name)
                except ValueError:
                    continue
                if not np.isfinite(angle):
                    continue
                np_dir = a / "VTK"
                missing = [name for name in ("x.npy", "y.npy") if not (np_dir / name).is_file()]
                if missing:
                    if strict:
                        raise FileNotFoundError(f"{np_dir}: missing {', '.join(missing)}; run prepare_server_data.py")
                    continue
                c = Case(result.parent.name, angle, np_dir, surface_file(group, result.parent.name, angle))
                if c.id in cases:
                    raise ValueError(f"ambiguous duplicate case {c.id}: {cases[c.id].np_dir} and {np_dir}")
                cases[c.id] = c
    return sorted(cases.values(), key=lambda c: (_natural_key(c.scene), c.angle))


def find_case(root, scene, angle):
    matches = [c for c in discover_cases(root) if c.scene == scene and c.angle == float(angle)]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"case {scene}@{angle} not found under {root}")


def auto_build_splits(
    root,
    val_angles=(337.5,),
    test_angles=(0., 90., 180., 270.),
    zero_shot_scenes=None,
    cases=None,
    zero_shot_fraction=0.0,
):
    if set(val_angles) & set(test_angles):
        raise ValueError("validation and test angles overlap")
    all_cases = discover_cases(root) if cases is None else list(cases)
    zero_shot_scenes = set(zero_shot_scenes or ())
    if not zero_shot_scenes and zero_shot_fraction > 0.0:
        if not 0.0 < float(zero_shot_fraction) < 1.0:
            raise ValueError("zero_shot_fraction must be in (0, 1)")
        candidates = sorted(
            {c.scene for c in all_cases if not _is_zero_shot_path(c.np_dir, root)},
            key=_natural_key,
        )
        if len(candidates) >= 2:
            k = max(1, min(len(candidates) - 1, int(round(len(candidates) * float(zero_shot_fraction)))))
            zero_shot_scenes.update(candidates[-k:])
    splits = {k: {} for k in ("train", "validation", "test_direction", "test_terrain")}
    for c in sorted(all_cases, key=lambda item: (_natural_key(item.scene), item.angle)):
        zero = c.scene in zero_shot_scenes or _is_zero_shot_path(c.np_dir, root)
        split = ("test_terrain" if zero else "validation" if c.angle in val_angles else
                 "test_direction" if c.angle in test_angles else "train")
        splits[split].setdefault(c.scene, []).append(c.angle)
    return splits


def parse_case_id(text):
    scene, angle = text.split("@")
    return scene, float(angle)


def get_case(cfg, case_id):
    scene, angle = parse_case_id(case_id)
    return find_case(data_root(cfg), scene, angle)


def split_cases(cfg, split):
    root = data_root(cfg)
    available = {(c.scene, c.angle): c for c in discover_cases(root)}
    cases = []
    for scene, angles in cfg["splits"][split].items():
        for a in angles:
            try:
                c = available[(scene, float(a))]
            except KeyError:
                raise FileNotFoundError(f"case {scene}@{a} not found under {root}") from None
            c.split = split
            cases.append(c)
    return cases
