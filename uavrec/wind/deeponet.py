"""DeepONet residual assimilation of UAV-only histories."""
import math

import numpy as np
import torch
from torch import nn

from .model import WindModel
from .trunk_operators import build_trunk


class ObservationBranch(nn.Module):
    """Permutation-invariant attention pooling of one variable-length set."""

    def __init__(self, input_dim, width):
        super().__init__()
        self.tokens = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU())
        self.score = nn.Linear(width, 1)
        self.summary = nn.Linear(width + 1, width)

    def forward(self, tokens, return_tokens=False):
        values = self.tokens(tokens)
        pooled = (self.score(values).softmax(dim=0) * values).sum(dim=0)
        count = pooled.new_tensor([math.log1p(len(tokens))])
        summary = self.summary(torch.cat([pooled, count]))
        return (summary, values) if return_tokens else summary


class UAVLocalAttention(nn.Module):
    """Local context c_U(x) attending from query geometry t(x) to K(x) nearest UAV tokens."""

    def __init__(self, query_dim, width, local_k=8, distance_scale_m=500.0):
        super().__init__()
        if local_k < 1 or distance_scale_m <= 0:
            raise ValueError("local_k and distance_scale_m must be positive")
        self.width = width
        self.scale = width ** -0.5
        self.local_k = int(local_k)
        self.distance_scale_m = float(distance_scale_m)
        self.to_q = nn.Linear(query_dim, width, bias=False)
        self.to_k = nn.Linear(width, width, bias=False)
        self.to_v = nn.Linear(width, width)
        self.pos_bias = nn.Sequential(
            nn.Linear(4, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def prepare_kv(self, xyz, token_values):
        return dict(xyz=xyz, k=self.to_k(token_values), v=self.to_v(token_values))

    def forward(self, query_xyz, query_features, kv):
        uav_xyz, k_all, v_all = kv["xyz"], kv["k"], kv["v"]
        m_u = len(uav_xyz)
        if m_u == 0:
            return query_features.new_zeros((len(query_features), self.width))
        q = self.to_q(query_features)
        dots_all = (q @ k_all.T) * self.scale
        diff = (uav_xyz[None, :, :] - query_xyz[:, None, :]) / self.distance_scale_m
        dist = torch.linalg.norm(diff, dim=-1, keepdim=True)
        if m_u > self.local_k:
            knn_idx = torch.topk(dist.squeeze(-1), k=self.local_k, dim=-1, largest=False).indices
            dots = torch.gather(dots_all, 1, knn_idx)
            diff_k = torch.gather(diff, 1, knn_idx.unsqueeze(-1).expand(-1, -1, 3))
            dist_k = torch.gather(dist, 1, knn_idx.unsqueeze(-1))
            bias = self.pos_bias(torch.cat([diff_k, dist_k], dim=-1)).squeeze(-1)
            attn_k = (dots + bias).softmax(dim=-1)
            attn = dots_all.new_zeros(dots_all.shape).scatter(1, knn_idx, attn_k)
            return attn @ v_all
        bias = self.pos_bias(torch.cat([diff, dist], dim=-1)).squeeze(-1)
        attn = (dots_all + bias).softmax(dim=-1)
        return attn @ v_all


class UAVDeepONet(nn.Module):
    """One geometry trunk and one UAV-history branch correcting a frozen background."""

    def __init__(self, cfg, mode):
        super().__init__()
        if mode not in ("set", "time"):
            raise ValueError("UAVDeepONet mode must be set or time")
        self.mode = mode
        settings = cfg["deeponet"]
        hidden, width = cfg["model"]["n_hidden"], settings["width"]
        self.rank = settings["rank"]
        self.context_points = int(settings["trunk_context_points"])
        if min(width, self.rank) < 1 or self.context_points < 0:
            raise ValueError("invalid DeepONet width, rank or context size")
        self.background = WindModel(cfg, "static").requires_grad_(False).eval()
        self.features = nn.LayerNorm(hidden)
        self.branch = ObservationBranch(hidden + 11, width)
        self.local = UAVLocalAttention(hidden + 7, width, settings["local_k"], settings["distance_scale_m"])
        self.trunk = build_trunk(hidden + 7, width, self.rank, settings)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, self.rank * 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.background.eval()
        return self

    def spatial(self, geometry, hidden):
        xyz = (geometry - self.background.mean_in) / (self.background.std_in + 1e-8)
        return torch.cat((self.features(hidden), xyz), dim=-1)

    def prepare_context(self, geometry, hidden):
        if not self.trunk.nonlocal_operator:
            return None
        if self.context_points and len(geometry) > self.context_points:
            indices = np.linspace(0, len(geometry) - 1, self.context_points, dtype=int)
            geometry, hidden = geometry[indices], hidden[indices]
        return self.trunk.prepare_context(self.spatial(geometry, hidden))

    def encode_history(self, observations):
        if not len(observations["xyz"]):
            return None
        stats = self.background
        xyz = (observations["xyz"] - stats.mean_in[:3]) / (stats.std_in[:3] + 1e-8)
        base = observations["background"]
        age = observations["age"] if self.mode == "time" else torch.zeros_like(observations["age"])
        tokens = torch.cat((self.features(observations["hidden"]), xyz, observations["agl"] / 500,
                            (observations["uvw"] - base) / (stats.std_out + 1e-8),
                            (base - stats.mean_out) / (stats.std_out + 1e-8), age), dim=-1)
        summary, values = self.branch(tokens, return_tokens=True)
        return summary, self.local.prepare_kv(observations["xyz"], values)

    def decode(self, geometry, hidden, background, history_state, context=None):
        if history_state is None:
            return background
        summary, kv = history_state
        spatial = self.spatial(geometry, hidden)
        local = self.local(geometry[:, :3], spatial, kv)
        coefficients = self.head(torch.cat((summary.expand(len(local), -1), local), dim=-1))
        basis = self.trunk(spatial, context)
        delta = torch.einsum("nr,nrc->nc", basis, coefficients.reshape(-1, self.rank, 3))
        return background + delta * (self.background.std_out / math.sqrt(self.rank))

    def forward(self, geometry, hidden, background, observations, context=None):
        return self.decode(geometry, hidden, background, self.encode_history(observations), context)
