import numpy as np
import pytest
import torch

from uavrec.data.wind_support import WindSupport
from uavrec.wind.deeponet import UAVDeepONet
from uavrec.wind.deeponet_data import CaseFeatures, ReconstructedWind
from uavrec.wind.history import causal_history, flight_history
from uavrec.wind.model import load_checkpoint, save_checkpoint


def fixture(synthetic, kind="mlp"):
    case, cfg = synthetic
    cfg["model"].update(n_hidden=8, n_layers=1, n_head=2, slice_num=4)
    cfg["deeponet"].update(trunk_type=kind, width=8, rank=4, trunk_heads=2,
                           trunk_grid_size=[6, 6, 4], trunk_modes=[2, 2, 2], trunk_context_points=31)
    cfg["mission"]["wind_speed_m_s"] = 5.
    torch.set_num_threads(2)
    torch.manual_seed(31)
    models = {mode: UAVDeepONet(cfg, mode).eval() for mode in ("set", "time")}
    torch.nn.init.normal_(models["set"].head[-1].weight, std=.1)
    models["time"].load_state_dict(models["set"].state_dict())
    geometry = case.x()[::19].copy()
    support = WindSupport(geometry[:, :3], case.ground, cfg)
    rng = np.random.default_rng(0)
    cache = dict(hidden=rng.normal(size=(len(geometry), 8)), background=rng.normal(size=(len(geometry), 3)))
    features = CaseFeatures(geometry, cache, support, cfg, "cpu")
    xyz = geometry[np.flatnonzero(geometry[:, 2] > 25)[:4], :3]
    history = flight_history(zip(xyz, [[1., 2., 3.]] * 4, [5., 10., 15., 20.]))
    return cfg, models, features, history


def test_recent_causal_history():
    history = flight_history(([stamp, 0, 0], [0, 0, 0], stamp) for stamp in range(80))
    result = causal_history(history, 66, 60)
    np.testing.assert_array_equal(np.sort(result["uav_time_s"]), np.arange(7, 67))
    assert len(causal_history(history, 0)["uav_time_s"]) == 1
    with pytest.raises(ValueError, match="fixed sensors"):
        causal_history({**history, "sensor_xyz": [[0, 0, 0]]}, 66)


def test_set_time_only_ablation_and_scaling(synthetic):
    _, models, features, history = fixture(synthetic)
    providers = {mode: ReconstructedWind(model, features) for mode, model in models.items()}
    assert [value.shape for value in models["set"].parameters()] == [value.shape for value in models["time"].parameters()]
    assert all(not value.requires_grad for value in models["set"].background.parameters())
    indices = np.arange(64, 96)
    inputs, _ = features.observations(history, 20.)
    np.testing.assert_array_equal(inputs["uvw"], np.tile([2., 4., 6.], (4, 1)))
    np.testing.assert_allclose(np.sort(inputs["age"].numpy().ravel()), [0, 5/300, 10/300, 15/300])
    for provider in providers.values():
        cold = provider.node_prediction(indices, None, 0.)
        np.testing.assert_array_equal(cold, features.cache["background"][indices].astype(np.float32))
        ordered = provider.node_prediction(indices, history, 15.)
        np.testing.assert_array_equal(ordered, provider.node_prediction(indices, {key: val[::-1] for key, val in history.items()}, 15.))
        truncated = causal_history(history, 15.)
        np.testing.assert_array_equal(ordered, provider.node_prediction(indices, truncated, 15.))
        shifted = provider.node_prediction(indices, {**history, "uav_time_s": history["uav_time_s"] + 5}, 25.)
        original = provider.node_prediction(indices, history, 20.)
        np.testing.assert_array_equal(original, shifted)
        reaged = provider.node_prediction(indices, history, 75.)
        if provider.model.mode == "set":
            np.testing.assert_array_equal(original, reaged)
        else:
            assert np.max(np.abs(original - reaged)) > 1e-7


@pytest.mark.parametrize("kind", ["transolver", "fno3d", "afno2d"])
def test_probe_decode_matches_nodes_and_checkpoint(synthetic, kind, tmp_path):
    cfg, models, features, history = fixture(synthetic, kind)
    provider = ReconstructedWind(models["time"], features)
    indices = np.arange(len(features.geometry))
    node_wind = provider.node_prediction(indices, history, 20.)
    np.testing.assert_allclose(node_wind, provider.node_prediction(indices, history, 20., chunk=19), atol=1e-6)
    xyz = np.r_[history["uav_xyz"], [[-100, -100, -100]]]
    actual, valid = provider.query(xyz, history, 20.)
    assert valid.tolist() == [True, True, True, True, False]
    near, weights, _ = features.support.neighbors(xyz)
    np.testing.assert_allclose(actual[:4], np.einsum("nk,nkc->nc", weights[:4], node_wind[near[:4]]) * .5, atol=1e-6)
    path = tmp_path / "operator.pt"
    save_checkpoint(path, models["time"], cfg, dict(background_sha256="synthetic-background"))
    restored, _ = load_checkpoint(path)
    np.testing.assert_array_equal(actual, ReconstructedWind(restored, features).query(xyz, history, 20.)[0])
    torch.save(dict(mode="deeponet", config=cfg, state_dict={}), path)
    with pytest.raises(ValueError, match="incompatible legacy checkpoint"):
        load_checkpoint(path)
