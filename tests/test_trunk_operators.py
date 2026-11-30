import pytest
import torch

from uavrec.wind.trunk_operators import build_trunk, SpectralConvGrid, PointSpectralTrunk


@pytest.mark.parametrize("kind", ["mlp", "transolver", "fno2d", "fno3d", "afno2d", "afno3d", "fno", "afno"])
def test_trunks_permutation_gradients_and_shared_context(kind):
    torch.set_num_threads(2)
    torch.manual_seed(11)
    model = build_trunk(15, 8, 3, dict(trunk_type=kind, trunk_grid_size=[6, 6, 4], trunk_modes=[2, 2, 2],
                                      trunk_heads=2, trunk_slices=4, trunk_afno_blocks=2))
    x = torch.randn(27, 15, requires_grad=True)
    result = model(x)
    assert result.shape == (27, 3) and torch.isfinite(result).all()
    perm = torch.randperm(len(x))
    torch.testing.assert_close(model(x[perm]), result[perm], rtol=2e-5, atol=2e-5)
    context = model.prepare_context(x)
    pieces = torch.cat([model(x[:7], context), model(x[7:18], context), model(x[18:], context)])
    torch.testing.assert_close(result, pieces, rtol=2e-5, atol=2e-5)
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    if kind.startswith(("fno", "afno")):
        assert sum(p.grad.abs().sum() for p in model.spectral_layers.parameters() if p.grad is not None) > 0


def test_fno_retains_negative_non_rfft_modes():
    layer = SpectralConvGrid(1, (2, 2))
    with torch.no_grad():
        layer.weights.zero_()
        layer.weights[1, 0, 0, -1, 1, 0] = 1
    t = torch.arange(8) * (2 * torch.pi / 8)
    grid = torch.cos(-t[:, None] + t[None, :])[None]
    output = layer(grid)
    torch.testing.assert_close(output, grid, rtol=1e-5, atol=1e-5)


def test_splat_is_trilinear_and_coordinate_differentiable():
    trunk = PointSpectralTrunk(15, 4, 2, grid_size=(3, 3, 3), modes=(1, 1, 1))
    coords = torch.tensor([[.2, .3, .4], [.3, .4, .2]], requires_grad=True)
    feat = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    grid = trunk._scatter_to_grid(coords, feat)
    grid.square().sum().backward()
    assert coords.grad.abs().sum() > 0 and feat.grad.abs().sum() > 0


def test_invalid_settings_and_legacy_mlp_keys():
    old = torch.nn.Sequential(torch.nn.Linear(15, 8), torch.nn.SiLU(), torch.nn.Linear(8, 3))
    trunk = build_trunk(15, 8, 3, {})
    trunk.load_state_dict(old.state_dict(), strict=True)
    with pytest.raises(ValueError, match="Unknown"):
        build_trunk(15, 8, 3, {"trunk_type": "fft1d"})
    with pytest.raises(ValueError, match="divisible"):
        build_trunk(15, 9, 3, {"trunk_type": "afno"})
