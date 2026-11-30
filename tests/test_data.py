import numpy as np
import pytest
from uavrec.paths import load_config
from uavrec.data.cases import get_case, split_cases
from uavrec.data.geometry import point_features
from uavrec.wind.sparse import measurement_features


def test_no_split_overlap():
    cfg = load_config()
    ids = [c.id for split in cfg["splits"] for c in split_cases(cfg, split)]
    assert len(ids) == len(set(ids)) == 32
    with pytest.raises(ValueError, match="overlap"):
        load_config(overrides={"splits": {"validation": {"chatou-1": [0.0]}}})


def test_real_geometry_matches_original_features():
    case = get_case(load_config(), "chatou-1@0.0")
    idx = np.random.default_rng(1).choice(len(case.x()), 1024, replace=False)
    actual = point_features(case.points()[idx], case.surface())
    np.testing.assert_allclose(actual[:, 3:], case.x()[idx, 3:], atol=1e-3)
    height = case.ground(case.surface()[::100, 0], case.surface()[::100, 1])
    assert np.isfinite(height).all()


def test_sparse_distance_and_values():
    cfg = load_config()
    q = np.array([[0, 0, 0], [3, 4, 0], [100, 0, 0]])
    features = measurement_features(q, [[0, 0, 0], [100, 0, 0]], [[1, 2, 3], [4, 5, 6]], cfg)
    np.testing.assert_allclose(features[:, :3], [[1, 2, 3], [1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(features[:, 3], [0, 5/500, 0])
    with pytest.raises(ValueError):
        measurement_features(q, [], [], cfg)
