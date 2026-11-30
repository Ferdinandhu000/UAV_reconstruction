import numpy as np
import pytest
import torch
from uavrec.paths import load_config
from uavrec.wind.model import WindModel, predict, save_checkpoint, load_checkpoint, select_device


@pytest.mark.parametrize("mode,channels", [("static", 7), ("sparse_uav", 11)])
def test_original_model_and_three_component_gradients(mode, channels, tmp_path):
    torch.set_num_threads(2)
    cfg = load_config(overrides={"model": {"n_hidden": 32, "n_layers": 1, "n_head": 4, "slice_num": 4}})
    model = WindModel(cfg, mode)
    x = torch.randn(96, channels)
    y = model(x)
    assert y.shape == (96, 3)
    y[:, 2].square().mean().backward()
    assert model.net.blocks_new[-1].mlp2.weight.grad[2].abs().sum() > 0
    model.eval()
    path = tmp_path/"model.pt"
    save_checkpoint(path, model, cfg)
    loaded, state = load_checkpoint(path, cfg=cfg)
    np.testing.assert_allclose(predict(loaded, x.numpy(), "cpu"), predict(model, x.numpy(), "cpu"))
    sharded = predict(loaded, x.numpy(), "cpu", max_points=32, context_points=4)
    assert sharded.shape == (96, 3) and np.isfinite(sharded).all()


@pytest.mark.cuda
def test_default_architecture_cuda():
    if select_device() == "cpu":
        pytest.skip("CUDA unavailable or currently occupied by another process")
    cfg = load_config()
    model = WindModel(cfg, "sparse_uav").cuda()
    assert predict(model, np.random.default_rng(1).normal(size=(128, 11)), "cuda").shape == (128, 3)


def test_sparse_updater_has_no_access_to_labels(tmp_path):
    from uavrec.planning.online import SparseUpdater
    from uavrec.wind.history import flight_history
    cfg = load_config(overrides={"model": {"n_hidden": 32, "n_layers": 1, "n_head": 4, "slice_num": 4}})
    model = WindModel(cfg, "sparse_uav")
    path = tmp_path/"sparse.pt"
    save_checkpoint(path, model, cfg)
    class GeometryOnly:
        def x(self):
            return np.random.default_rng(4).normal(size=(96, 7))
        def y(self):
            raise AssertionError("the updater read unseen CFD labels")
    updater = SparseUpdater(path, cfg, "cpu")
    values = updater.update(GeometryOnly(), flight_history([([0, 0, 0], [0, -10, 0], 5)]), 5)
    assert values.shape == (96, 3) and np.isfinite(values).all()
