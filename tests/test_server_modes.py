import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from uavrec.data.cases import discover_cases, auto_build_splits, find_case, Case
from uavrec.data.prepare import prepare_arrays, check_case
from uavrec.paths import load_config
from uavrec.wind.sparse import measurement_features
from uavrec.wind.train import TrainCase, build_features, should_preload, train


def write_vtk(path, points, wind=None, field=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = '# vtk DataFile Version 3.0\ntest\nASCII\nDATASET POLYDATA\n'
    text += f'POINTS {len(points)} float\n'
    text += '\n'.join(' '.join(map(str, p)) for p in points) + '\n'
    if wind is not None:
        # Cell U is deliberately different: preprocessing must select POINT_DATA.
        text += 'CELL_DATA 1\nFIELD FieldData 1\nU 3 1 float\n99 99 99\n'
        text += f'POINT_DATA {len(points)}\n'
        text += f'FIELD FieldData 1\nU 3 {len(points)} float\n' if field else 'VECTORS U float\n'
        text += '\n'.join(' '.join(map(str, v)) for v in wind) + '\n'
    path.write_text(text, encoding='ascii')


@pytest.mark.parametrize('group,spelling,field', [('', 'vtk_files', True), ('all_dataset_2', 'vkt_files', False)])
def test_raw_preprocessing_discovery_and_mmap(tmp_path, group, spelling, field):
    base = tmp_path / group
    surface = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [100, 100, 0.]])
    points = surface + [0, 0, 50]
    wind = np.tile([1, -2, 3], (4, 1))
    for angle in ('0', '22.5', '337.5'):
        raw = base / spelling / 'hill' / 'result' / angle / 'VTK'
        write_vtk(raw/'bottom'/'surface.vtk', surface)
        write_vtk(raw/'cutted.vtk', points, wind, field)
    missing = prepare_arrays(tmp_path)
    assert len(missing) == 3 and all(r['status'] == 'missing_arrays' for r in missing)
    assert not (base/'np_files').exists()
    assert all(r['status'] == 'built' for r in prepare_arrays(tmp_path, build=True))
    assert len(discover_cases(tmp_path)) == 3
    c = find_case(tmp_path, 'hill', 0.)
    np.testing.assert_array_equal(c.y(), wind)
    assert check_case(c)['points'] == 4
    splits = auto_build_splits(tmp_path)
    assert splits['train'] == {'hill': [22.5]}
    assert splits['validation'] == {'hill': [337.5]}
    assert splits['test_direction'] == {'hill': [0.]}
    assert auto_build_splits(tmp_path, zero_shot_scenes=['hill'])['test_terrain']['hill'] == [0., 22.5, 337.5]
    tc = TrainCase(c, True, preload=False)
    assert isinstance(tc.x, np.memmap)
    cfg = load_config(overrides={'sparse': {'track_agl_range_m': [10, 20]}})
    assert build_features(tc, np.arange(4), 'sparse_uav', np.random.default_rng(1), cfg).shape == (4, 11)
    tc.release()
    assert not tc._resident and 'ground' not in c.__dict__


def test_measurement_features_distance_units(synthetic):
    _, cfg = synthetic
    features = measurement_features([[0, 0, 0], [100, 0, 0]], [[0, 0, 0], [90, 0, 0]], [[1, 2, 3], [4, 5, 6]], cfg)
    np.testing.assert_allclose(features, [[1, 2, 3, 0], [4, 5, 6, .02]])


def test_sparse_training_mmap_and_prediction(tmp_path):
    torch.set_num_threads(2)
    cfg = load_config('config/smoke.json', {'train': {'preload_cases': False}})
    mode = 'sparse_uav'
    result = train(cfg, mode, tmp_path/mode, 'cpu', log=lambda _: None)
    assert np.isfinite(result['best_val_rmse_m_s'])
    checkpoint = torch.load(tmp_path/mode/'best.pt', weights_only=False)
    assert checkpoint['mode'] == mode and checkpoint['state_dict']['mean_in'].shape == (11,)


def test_internal_imports_do_not_add_external_paths():
    before = list(sys.path)
    from uavrec.models import Model
    from uavrec.geowind2plan import RRTPlanner3DCorridor
    assert Model.__module__ == 'uavrec.models.Patch_solver'
    assert RRTPlanner3DCorridor.__module__ == 'uavrec.geowind2plan.rrt_path_search'
    assert sys.path == before


def test_autocast_dtype_checks_selected_device(monkeypatch):
    from contextlib import contextmanager
    from uavrec.wind.model import autocast_dtype
    seen = []
    @contextmanager
    def device(target):
        seen.append(target)
        yield
    monkeypatch.setattr(torch.cuda, 'device', device)
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: False)
    assert autocast_dtype('cuda:1') == torch.float16
    monkeypatch.setattr(torch.cuda, 'is_bf16_supported', lambda: True)
    assert autocast_dtype('cuda:1') == torch.bfloat16
    assert seen == ['cuda:1', 'cuda:1']


def test_duplicate_cases_are_rejected(tmp_path):
    surface = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]])
    for group in ('all_dataset_1', 'all_dataset_2'):
        base = tmp_path/group
        target = base/'np_files'/'hill'/'result'/'0'/'VTK'
        target.mkdir(parents=True)
        np.save(target/'x.npy', np.ones((3, 7)))
        np.save(target/'y.npy', np.ones((3, 3)))
        write_vtk(base/'vtk_files'/'hill'/'result'/'0.0'/'VTK'/'bottom'/'bottom_cutted.vtk', surface)
    with pytest.raises(ValueError, match='duplicate'):
        discover_cases(tmp_path)


def test_raw_missing_point_velocity_is_rejected(tmp_path):
    from uavrec.data.prepare import read_point_velocity
    path = tmp_path/'cell_only.vtk'
    write_vtk(path, np.ones((3, 3)))
    with path.open('a') as f:
        f.write('CELL_DATA 3\nVECTORS U float\n1 2 3\n1 2 3\n1 2 3\n')
    with pytest.raises(ValueError, match='no POINT_DATA'):
        read_point_velocity(path, 3)


def test_preload_budget_and_zmax_avoid_full_ram_load(tmp_path):
    surface = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [100, 100, 0.]])
    x = np.column_stack([surface + [0, 0, 42.5], np.full(4, 42.5), np.tile([0., 0., 1.], (4, 1))])
    y = np.ones((4, 3), dtype=np.float32)
    np_dir = tmp_path / 'np_files' / 'hill' / 'result' / '0.0' / 'VTK'
    np_dir.mkdir(parents=True)
    np.save(np_dir / 'x.npy', x)
    np.save(np_dir / 'y.npy', y)
    surf_path = tmp_path / 'vtk_files' / 'hill' / 'result' / '0.0' / 'VTK' / 'bottom' / 'bottom_cutted.vtk'
    write_vtk(surf_path, surface)
    c = discover_cases(tmp_path)[0]

    assert c.z_max(chunk_size=2) == pytest.approx(42.5)
    assert 'x' not in c._cache  # did not materialize full x.npy into RAM cache

    preload_ok, est_gib = should_preload([c], policy='auto', max_gib=1.0)
    assert preload_ok is True and est_gib > 0
    # Even with 1 case (<= 32), exceeding byte budget disables auto-preloading.
    preload_over, _ = should_preload([c], policy='auto', max_gib=0.0)
    assert preload_over is False
    assert should_preload([c], policy=True, max_gib=0.0)[0] is True
    assert should_preload([c], policy=False, max_gib=10.0)[0] is False

    tc = TrainCase(c, False, preload=False)
    assert isinstance(tc.x, np.memmap)
    assert tc.z_max == pytest.approx(42.5)
    tc.release()
    assert not tc._mmap and not tc._resident and 'x' not in c._cache


def test_convert_highres_dataset_rotates_slices_and_passes_check(tmp_path):
    import importlib.util
    script_path = Path(__file__).resolve().parents[1] / 'scripts' / 'convert_highres_dataset.py'
    spec = importlib.util.spec_from_file_location('convert_highres_dataset', script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src_angle = tmp_path / 'raw' / '1' / 'result' / '0.0'
    src_angle.mkdir(parents=True)
    # 4 surface points (dist=0) + 4 air points (dist=50) with +x inflow u=12 m/s and 7-col y.npy
    surf = np.array([
        [-100., -100., 500., 0., 0., 0., 0.],
        [ 100., -100., 510., 0., 0., 0., 0.],
        [-100.,  100., 520., 0., 0., 0., 0.],
        [ 100.,  100., 530., 0., 0., 0., 0.],
    ], dtype=np.float64)
    air = np.array([
        [-100., -100., 550., 50., 1., 0., 0.],
        [ 100., -100., 560., 50., 0., 1., 0.],
        [-100.,  100., 570., 50., 0., 0., 1.],
        [ 100.,  100., 580., 50., 0., 0., 1.],
        [4000.,    0., 600., 50., 0., 0., 1.],   # outside xy crop -> dropped
        [   0.,    0., 1500., 950., 0., 0., 1.], # outside dist crop -> dropped
    ], dtype=np.float64)
    raw_x = np.vstack([surf, air])
    raw_y = np.zeros((len(raw_x), 7), dtype=np.float32)
    raw_y[4:, 0] = 12.0  # +x inflow before rotation
    raw_y[4:, 1] = 1.5
    raw_y[4:, 2] = -0.5
    raw_y[:, 3:] = 99.0  # extra RANS turbulence fields to drop
    np.save(src_angle / 'x.npy', raw_x)
    np.save(src_angle / 'y.npy', raw_y)

    dst = tmp_path / 'converted'
    stats = mod.convert_angle(src_angle, dst, scene='mountain-test', xy_half_extent=3000.0,
                              max_dist=800.0, surface_grid_m=35.0, rotate_inflow=True, chunk_size=3)
    assert stats['points'] == 8 and stats['surface_points'] == 4 and stats['air_points'] == 4

    cases = discover_cases(dst, strict=True)
    assert len(cases) == 1 and cases[0].id == 'mountain-test@0.0'
    info = check_case(cases[0])
    assert info['points'] == 8 and info['surface_points'] == 4
    # After CW90 rotation: +x inflow (u=12, v=1.5) -> (u'=1.5, v'=-12)
    air_y = cases[0].y()[cases[0].x()[:, 3] > 0]
    np.testing.assert_allclose(air_y[:, 0], 1.5, atol=1e-5)
    np.testing.assert_allclose(air_y[:, 1], -12.0, atol=1e-5)
    np.testing.assert_allclose(air_y[:, 2], -0.5, atol=1e-5)
