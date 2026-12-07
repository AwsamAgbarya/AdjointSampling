import math
import torch
import torch.nn as nn

from Milestone_1.utils import center
from Milestone_1.models import TimeEmbedding


class EGNN_Block(nn.Module):
    def __init__(self, h, t_dim, tanh, coords_range):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(2*h + 1 + t_dim, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()) # Passes pair messages
        self.node = nn.Sequential(nn.Linear(2*h, h), nn.SiLU(), nn.Linear(h, h)) # updates the hidden states of the graph
        self.coord = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1, bias=False)) # maps message to a weight
        self.tanh, self.cr = tanh, coords_range # for LJ55 the coords explode

    def forward(self, h, x, temb):
        # Assuming that the hidden features are BxNxHidden, coordinates BxNxDim and time_embed as Bxt_dim
        B, N, _ = h.shape

        diff = x[:, :, None] - x[:, None] # pair broadcasting
        d2 = (diff**2).sum(-1, keepdim=True)
        hi = h[:, :, None].expand(-1, -1, N, -1)
        hj = h[:, None].expand(-1, N, -1, -1)
        te = temb[:, None, None].expand(-1, N, N, -1)

        m = self.edge(torch.cat([hi, hj, d2, te], -1)) # message passing
        mask = (1 - torch.eye(N, device=x.device))[None, :, :, None]
        m = m * mask

        w = self.coord(m) #coord update
        if self.tanh: w = torch.tanh(w) * self.cr
        dx = (diff / (d2.sqrt() + 1.0) * w * mask).sum(2) / (N - 1)# normalized

        h = h + self.node(torch.cat([h, m.sum(2)], -1))# hidden update
        return h, x + dx


class EGNN(nn.Module):
    def __init__(self, n_particles, dim, schedule, hidden=128, layers=5, t_dim=32, tanh=True, coords_range=10.0, device='cuda'):
        super().__init__()
        self.N, self.D, self.device= n_particles, dim, device

        self.t_emb = TimeEmbedding(t_dim)
        self.embed = nn.Linear(1, hidden) # Identical particles
        self.layers = nn.ModuleList([EGNN_Block(hidden, t_dim, tanh, coords_range) for _ in range(layers)])

    def forward(self, t, x):
        # Assuming data is of shape BxNxD and t in batches
        B = x.shape[0]

        temb = self.t_emb(t)
        h = self.embed(torch.ones(B, self.N, 1, device=self.device))
        x = center(x)

        x0 = x
        for l in self.layers:
            h, x = l(h, x, temb)

        return center(x - x0) # Relative shift ("diffusion step")