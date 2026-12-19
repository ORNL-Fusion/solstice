# =========================================================================================
# (C) (or copyright) 2026. UT-Battelle, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract DE-AC05-00OR22725 with
# UT-Battelle, LLC, which manages Oak Ridge National Laboratory (ORNL) for the U.S.
# Department of Energy (DOE). The U.S. Government is granted for itself and others acting
# on its behalf a nonexclusive, paid-up, irrevocable worldwide license in this material
# to reproduce, prepare derivative works, distribute copies to the public, perform
# publicly and display publicly, and to permit others to do so. The DOE will provide
# public access to these results in accordance with the DOE Public Access Plan
# (http://energy.gov/downloads/doe-public-access-plan).
# =========================================================================================
# Authors: Abdourahmane (Abdou) Diaw - diawa@ornl.gov
"""Amortised inverse: observed per-cell fields (+ observation mask) -> a Gaussian over the
control parameters. The graph side mirrors the state model's encoder and processor
(cell encoder -> cells-to-latent -> message passing on the latent mesh) without FiLM;
the latent nodes are pooled (mean ‖ max) and an MLP head outputs the mean and log std of
every standardized input. The network never sees the parameters, so the inverse is
leakage-free; the observation mask (0 where a cell x field is not observed) lets one
network invert from the full 2D solution or from diagnostic cells only."""

from __future__ import annotations

import torch
from torch import nn

from solstice.models.gnn.layers import BipartiteConv, EdgeConv, InteractionLayer
from solstice.models.registry import register_model


@register_model("gnn_inverse")
class GNNInverse(nn.Module):
    def __init__(self, node_features=6, param_dim=5, out_features=7, hidden=128, n_process_layers=6,
                 edge_dim=3, dropout=0.1, n_cells=None, cell_embed=0, head_hidden=256,
                 processor="edgeconv", aggr="sum", log_std_min=-5.0, log_std_max=2.0):
        """out_features: number of field channels that may be observed (the state model's
        outputs); the input per cell is [node features, fields x mask, mask (+ cell
        embedding)]. Returns (B, 2 param_dim): mean and log std, standardized units."""
        super().__init__()
        self.n_cells, self.param_dim, self.out_features = n_cells, int(param_dim), int(out_features)
        self.cell_embed = int(cell_embed)
        if self.cell_embed:
            if not n_cells:
                raise ValueError("cell_embed needs n_cells")
            self.embed = nn.Parameter(torch.randn(n_cells, self.cell_embed) * 0.1)
        n_in = node_features + 2 * self.out_features + self.cell_embed
        self.cell_encoder = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.cell_to_latent = BipartiteConv(hidden, hidden, hidden, edge_dim)
        self.latent_init = nn.Parameter(torch.zeros(1, hidden))
        self.processor_kind = str(processor)
        if self.processor_kind == "interaction":
            self.edge_embed = nn.Sequential(nn.Linear(edge_dim, hidden), nn.SiLU(),
                                            nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
            self.processor = nn.ModuleList(InteractionLayer(hidden, aggr) for _ in range(n_process_layers))
        elif self.processor_kind == "edgeconv":
            self.processor = nn.ModuleList(EdgeConv(hidden, hidden, edge_dim) for _ in range(n_process_layers))
        else:
            raise ValueError(f"unknown processor {processor!r}")
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, head_hidden), nn.SiLU(),
                                  nn.Linear(head_hidden, head_hidden // 2), nn.SiLU(),
                                  nn.Linear(head_hidden // 2, 2 * self.param_dim))
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)

    def forward(self, x, assign_index, assign_attr, latent_edges, latent_attr, n_latent,
                fields, obs_mask, **_ignored):
        """x: (B*cells, node_features); fields: (B*cells, F) normalized observations (any
        value where unobserved); obs_mask: (B*cells, F) 1 observed / 0 not."""
        B = x.shape[0] // self.n_cells
        parts = [x, fields * obs_mask, obs_mask]
        if self.cell_embed:
            parts.append(self.embed.repeat(B, 1))
        hc = self.cell_encoder(torch.cat(parts, dim=-1))
        hl = self.latent_init.expand(n_latent, -1)
        hl = self.cell_to_latent(hc, hl, assign_index, assign_attr)
        if self.processor_kind == "interaction":
            e = self.edge_embed(latent_attr)
            for layer in self.processor:
                upd, e = layer(hl, latent_edges, e)
                hl = hl + self.dropout(upd)
        else:
            for layer in self.processor:
                hl = hl + self.dropout(layer(hl, latent_edges, latent_attr))
        hl = hl.reshape(B, n_latent // B, -1)
        pooled = torch.cat([hl.mean(1), hl.max(1).values], dim=-1)
        out = self.head(pooled)
        mu, ls = out[:, :self.param_dim], out[:, self.param_dim:]
        return torch.cat([mu, ls.clamp(self.log_std_min, self.log_std_max)], dim=-1)
