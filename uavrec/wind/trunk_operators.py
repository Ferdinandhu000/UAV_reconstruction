"""Point-set trunks with reusable context, never FFT over point indices.

Coordinates are normalized world (x,y,z), or (x,y,SDF) when explicitly requested.
SDF is a terrain-distance proxy, not exact above-ground altitude. Nonlocal trunks
prepare their context once; query chunking therefore cannot change the operator.
"""
import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..models.Patch_solver import Physics_Attention_Irregular_Mesh

TRUNK_TYPES = ("mlp", "transolver", "fno", "fno2d", "fno3d", "afno", "afno2d", "afno3d")
TRUNK_DEFAULTS = dict(trunk_type="mlp", trunk_layers=2, trunk_heads=4, trunk_slices=16,
                      trunk_grid_size=[16, 16, 8], trunk_modes=[8, 8, 4], trunk_afno_blocks=4,
                      trunk_coord_bound=2.5, trunk_vertical_coord="sdf", trunk_context_points=8192,
                      trunk_sparsity_threshold=0.01)


class MLPTrunk(nn.Sequential):
    """Pointwise readout without a global trunk context."""
    nonlocal_operator = False

    def __init__(self, in_dim, width, out_dim, n_layers=2):
        layers = [nn.Linear(in_dim, width), nn.SiLU()]
        for _ in range(n_layers - 2):
            layers += [nn.Linear(width, width), nn.SiLU()]
        super().__init__(*layers, nn.Linear(width, out_dim))

    def prepare_context(self, spatial):
        return None

    def forward(self, spatial, context=None):
        return super().forward(spatial)


class TransolverTrunkBlock(nn.Module):
    def __init__(self, width, heads, slices):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Physics_Attention_Irregular_Mesh(width, heads=heads,
                                                   dim_head=max(8, width // heads), slice_num=slices)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))

    def assignments(self, x):
        a = self.attn
        mid = a.in_project_x(x).reshape(len(x), a.heads, a.dim_head).permute(1, 0, 2)
        return (a.in_project_slice(mid) / a.temperature.squeeze(0).clamp_min(1e-3)).softmax(-1)

    def prepare_context(self, x):
        a, x = self.attn, self.norm1(x)
        weights = self.assignments(x)
        values = a.in_project_fx(x).reshape(len(x), a.heads, a.dim_head).permute(1, 0, 2)
        tokens = torch.einsum("hng,hnd->hgd", weights, values) / (weights.sum(1)[..., None] + 1e-5)
        attention = ((a.to_q(tokens) @ a.to_k(tokens).transpose(-1, -2)) * a.scale).softmax(-1)
        return attention @ a.to_v(tokens)

    def forward(self, x, slices):
        weights = self.assignments(self.norm1(x))
        h = torch.einsum("hng,hgd->nhd", weights, slices).reshape(len(x), -1)
        x = x + self.attn.to_out(h)
        return x + self.ffn(self.norm2(x))


class TransolverTrunk(nn.Module):
    nonlocal_operator = True

    def __init__(self, in_dim, width, out_dim, n_layers=2, heads=4, slice_num=16):
        super().__init__()
        self.lift = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())
        self.blocks = nn.ModuleList([TransolverTrunkBlock(width, heads, slice_num) for _ in range(n_layers)])
        self.proj = nn.Linear(width, out_dim)

    def prepare_context(self, spatial):
        x, context = self.lift(spatial), []
        for block in self.blocks:
            slices = block.prepare_context(x)
            context.append(slices)
            x = block(x, slices)
        return context

    def forward(self, spatial, context=None):
        if context is None:
            context = self.prepare_context(spatial)
        x = self.lift(spatial)
        for block, slices in zip(self.blocks, context):
            x = block(x, slices)
        return self.proj(x)


class SpectralConvGrid(nn.Module):
    """FNO convolution retaining both frequency signs on every non-rFFT axis."""
    def __init__(self, width, modes):
        super().__init__()
        self.modes = tuple(modes)
        self.ndim = len(modes)
        self.weights = nn.Parameter(torch.randn(2 ** (self.ndim - 1), width, width, *modes, 2)
                                    / math.sqrt(width))

    def forward(self, grid):
        dtype = grid.dtype
        dims = tuple(range(1, grid.ndim))
        ft = torch.fft.rfftn(grid.float(), dim=dims, norm="ortho")
        out = torch.zeros_like(ft)
        counts = [min(m, (n // 2 if i < self.ndim - 1 else n))
                  for i, (m, n) in enumerate(zip(self.modes, ft.shape[1:]))]
        weights = torch.view_as_complex(self.weights.float().contiguous())
        for j, signs in enumerate(itertools.product((False, True), repeat=self.ndim - 1)):
            region = tuple(slice(-m, None) if negative else slice(0, m)
                           for m, negative in zip(counts[:-1], signs)) + (slice(0, counts[-1]),)
            w_region = (j, slice(None), slice(None)) + tuple(slice(0, m) for m in counts)
            out[(slice(None),) + region] = torch.einsum("i...,io...->o...", ft[(slice(None),) + region], weights[w_region])
        return torch.fft.irfftn(out, s=grid.shape[1:], dim=dims, norm="ortho").to(dtype)


class AFNOSpectralMixer(nn.Module):
    def __init__(self, width, num_blocks=4, sparsity_threshold=0.01):
        super().__init__()
        if num_blocks < 1 or width % num_blocks:
            raise ValueError("AFNO width must be divisible by positive trunk_afno_blocks")
        self.width, self.num_blocks, self.block_size = width, num_blocks, width // num_blocks
        self.threshold = float(sparsity_threshold)
        if self.threshold < 0:
            raise ValueError("AFNO sparsity threshold must be nonnegative")
        shape = (2, num_blocks, self.block_size, self.block_size)
        self.w1, self.w2 = nn.Parameter(0.02 * torch.randn(shape)), nn.Parameter(0.02 * torch.randn(shape))
        self.b1 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size))
        self.b2 = nn.Parameter(0.02 * torch.randn(2, num_blocks, self.block_size))

    def forward(self, grid):
        dims = tuple(range(1, grid.ndim))
        ft = torch.fft.rfftn(grid.float(), dim=dims, norm="ortho")
        z = ft.movedim(0, -1).reshape(*ft.shape[1:], self.num_blocks, self.block_size)
        def mix(real, imag, weight, bias):
            wr, wi = weight.float()
            return (torch.einsum("...bi,bio->...bo", real, wr) - torch.einsum("...bi,bio->...bo", imag, wi) + bias[0],
                    torch.einsum("...bi,bio->...bo", imag, wr) + torch.einsum("...bi,bio->...bo", real, wi) + bias[1])
        real, imag = mix(z.real, z.imag, self.w1, self.b1.float())
        real, imag = mix(F.relu(real), F.relu(imag), self.w2, self.b2.float())
        value = F.softshrink(torch.stack([real, imag], -1), lambd=self.threshold)
        out = torch.view_as_complex(value.contiguous()).reshape(*ft.shape[1:], self.width).movedim(-1, 0)
        return torch.fft.irfftn(out, s=grid.shape[1:], dim=dims, norm="ortho").to(grid.dtype)


class PointSpectralTrunk(nn.Module):
    nonlocal_operator = True

    def __init__(self, in_dim, width, out_dim, variant="fno3d", n_layers=2,
                 grid_size=(16, 16, 8), modes=(8, 8, 4), afno_blocks=4,
                 coord_bound=2.5, vertical_coord="sdf", sparsity_threshold=0.01):
        super().__init__()
        self.ndim = 2 if variant.endswith("2d") else 3
        self.grid_size = tuple(int(n) for n in grid_size[:self.ndim])
        modes = tuple(int(m) for m in modes[:self.ndim])
        if len(self.grid_size) != self.ndim or min(self.grid_size) < 2 or len(modes) != self.ndim or min(modes) < 1:
            raise ValueError("spectral grid/modes must provide positive sizes for every spatial axis (grid >=2)")
        if not math.isfinite(coord_bound) or coord_bound <= 0 or vertical_coord not in ("z", "sdf"):
            raise ValueError("trunk_coord_bound must be positive; trunk_vertical_coord must be z or sdf")
        self.coord_bound, self.vertical_coord = float(coord_bound), vertical_coord
        self.lift = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())
        self.spectral_layers = nn.ModuleList([
            AFNOSpectralMixer(width, afno_blocks, sparsity_threshold) if variant.startswith("afno")
            else SpectralConvGrid(width, modes) for _ in range(n_layers)])
        self.bypass_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(n_layers)])
        self.proj = nn.Linear(width, out_dim)

    def coordinates(self, spatial):
        geom = spatial[:, -7:]
        columns = [0, 1] if self.ndim == 2 else [0, 1, 3 if self.vertical_coord == "sdf" else 2]
        # Fixed physical normalization, independent of query set extrema.
        return (geom[:, columns] / self.coord_bound).clamp(-1, 1)

    def _scatter_to_grid(self, coords_01, feat):
        """Differentiable bilinear/trilinear weighted splat in float32 for AMP stability."""
        coords_f = coords_01.float()
        feat_f = feat.float()
        size = feat_f.new_tensor(self.grid_size)
        q = coords_f * (size - 1)
        base = q.floor().long()
        fraction = q - base
        total = feat_f.new_zeros((math.prod(self.grid_size), feat_f.shape[1]))
        mass = feat_f.new_zeros((len(total), 1))
        for corner in itertools.product((0, 1), repeat=self.ndim):
            idx, weight = [], feat_f.new_ones(len(feat_f))
            for d, upper in enumerate(corner):
                idx.append((base[:, d] + upper).clamp(0, self.grid_size[d] - 1))
                weight = weight * (fraction[:, d] if upper else 1 - fraction[:, d])
            flat = idx[0]
            for d in range(1, self.ndim):
                flat = flat * self.grid_size[d] + idx[d]
            total.index_add_(0, flat, feat_f * weight[:, None])
            mass.index_add_(0, flat, weight[:, None])
        return (total / mass.clamp_min(1e-8)).T.reshape(feat_f.shape[1], *self.grid_size).to(feat.dtype)

    def _gather_from_grid(self, coords, grid):
        samples = coords.flip(-1).reshape(1, -1, *([1] * (self.ndim - 1)), self.ndim).to(grid.dtype)
        result = F.grid_sample(grid[None], samples, mode="bilinear", padding_mode="border", align_corners=True)
        return result.reshape(grid.shape[0], -1).T

    def prepare_context(self, spatial):
        coords, x, context = self.coordinates(spatial), self.lift(spatial), []
        for spec, bypass, norm in zip(self.spectral_layers, self.bypass_layers, self.norms):
            grid = spec(self._scatter_to_grid((coords + 1) / 2, x))
            context.append(grid)
            x = norm(x + F.silu(self._gather_from_grid(coords, grid) + bypass(x)))
        return context

    def forward(self, spatial, context=None):
        if context is None:
            context = self.prepare_context(spatial)
        coords, x = self.coordinates(spatial), self.lift(spatial)
        for grid, bypass, norm in zip(context, self.bypass_layers, self.norms):
            x = norm(x + F.silu(self._gather_from_grid(coords, grid) + bypass(x)))
        return self.proj(x)


SpectralGridTrunk = PointSpectralTrunk


def build_trunk(in_dim, width, out_dim, settings):
    kind = settings.get("trunk_type", "mlp").lower()
    layers = int(settings.get("trunk_layers", 2))
    if min(in_dim, width, out_dim) < 1 or layers < 2:
        raise ValueError("trunk dimensions must be positive and trunk_layers >=2")
    if kind == "mlp":
        return MLPTrunk(in_dim, width, out_dim, layers)
    if kind == "transolver":
        heads, slices = int(settings.get("trunk_heads", 4)), int(settings.get("trunk_slices", 16))
        if min(heads, slices) < 1:
            raise ValueError("trunk_heads and trunk_slices must be positive")
        return TransolverTrunk(in_dim, width, out_dim, layers, heads, slices)
    if kind in TRUNK_TYPES:
        variant = {"fno": "fno3d", "afno": "afno3d"}.get(kind, kind)
        return PointSpectralTrunk(in_dim, width, out_dim, variant, layers,
                                  settings.get("trunk_grid_size", (32, 32) if variant.endswith("2d") else (16, 16, 8)),
                                  settings.get("trunk_modes", (12, 12) if variant.endswith("2d") else (8, 8, 4)),
                                  int(settings.get("trunk_afno_blocks", 4)),
                                  float(settings.get("trunk_coord_bound", 2.5)),
                                  settings.get("trunk_vertical_coord", "sdf"),
                                  float(settings.get("trunk_sparsity_threshold", 0.01)))
    raise ValueError(f"Unknown trunk_type {kind!r}; choose from {TRUNK_TYPES}")
