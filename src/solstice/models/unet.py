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
# SPDX-License-Identifier: Apache-2.0
"""unet: FiLM-conditioned U-Net (Diaw et al., arXiv:2607.21407) for structured meshes.

The fields live on the (ny, nx) image of a structured store; the only image input is the
mask of valid cells and the control parameters enter through FiLM at every encoder,
bottleneck and decoder level.

Takes the same forward keywords as the GNN and ignores the graph ones; returns one row per
cell, cells in the store order of a structured mesh (cell = ix * ny + iy).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from solstice.models.registry import register_model


class FiLM(nn.Module):
    """Control parameters -> per-channel scale (1 + gamma) and shift; starts at identity."""

    def __init__(self, param_dim: int, channels: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(param_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.channels = channels

    def forward(self, h, params):
        gamma, beta = self.net(params).split(self.channels, dim=1)
        return h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class DoubleConv(nn.Module):
    """Two 3x3 conv + GroupNorm + SiLU, with a 1x1 residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(g, out_ch), nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.GroupNorm(g, out_ch), nn.SiLU())
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.shortcut(x)


@register_model("unet")
class UNet(nn.Module):
    def __init__(self, param_dim, out_features, ny, nx, base=48, depth=3, film_hidden=128,
                 groups=8, dropout=0.0, n_cells=None, **_ignored):
        super().__init__()
        if n_cells is not None and int(n_cells) != ny * nx:
            raise ValueError(f"unet needs a structured mesh: {n_cells} cells is not ny * nx = {ny} * {nx}")
        self.ny, self.nx, self.depth, self.out_features = int(ny), int(nx), int(depth), int(out_features)
        self.pool = nn.MaxPool2d(2)
        chans = [base * 2 ** i for i in range(depth)]
        bot = base * 2 ** depth
        self.encoders = nn.ModuleList(DoubleConv(i, o, groups) for i, o in zip([1] + chans[:-1], chans))
        self.bot = DoubleConv(chans[-1], bot, groups)
        self.up_convs, self.decoders, self.dropouts = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = bot
        for ch in reversed(chans):
            self.up_convs.append(nn.ConvTranspose2d(c, ch, 2, 2))
            self.decoders.append(DoubleConv(2 * ch, ch, groups))
            self.dropouts.append(nn.Dropout2d(dropout) if dropout > 0 else nn.Identity())
            c = ch
        self.out = nn.Conv2d(chans[0], out_features, 1)
        self.film_enc = nn.ModuleList(FiLM(param_dim, ch, film_hidden) for ch in chans)
        self.film_bot = FiLM(param_dim, bot, film_hidden)
        self.film_dec = nn.ModuleList(FiLM(param_dim, ch, film_hidden) for ch in reversed(chans))
        self.register_buffer("mask", torch.ones(1, 1, self.ny, self.nx), persistent=False)

    def image(self, params, mask=None):
        """params (B, param_dim) -> fields (B, out_features, ny, nx)."""
        h = (self.mask if mask is None else mask).expand(params.shape[0], -1, -1, -1).to(params.dtype)
        skips = []
        for i, (enc, film) in enumerate(zip(self.encoders, self.film_enc)):
            h = film(enc(h if i == 0 else self.pool(h)), params)
            skips.append(h)
        h = self.film_bot(self.bot(self.pool(h)), params)
        for up, dec, drop, film, skip in zip(self.up_convs, self.decoders, self.dropouts, self.film_dec,
                                             reversed(skips)):
            h = up(h)
            dh, dw = skip.shape[2] - h.shape[2], skip.shape[3] - h.shape[3]
            if dh > 0 or dw > 0:                        # pooling dropped an odd row / column
                h = F.pad(h, [0, max(dw, 0), 0, max(dh, 0)])
            h = film(drop(dec(torch.cat([h[:, :, :skip.shape[2], :skip.shape[3]], skip], dim=1))), params)
        return self.out(h)

    def forward(self, params, **_ignored):
        """params: (B, param_dim) -> (B * n_cells, out_features), cell = ix * ny + iy."""
        return self.image(params).permute(0, 3, 2, 1).reshape(-1, self.out_features)

    def load_solpex(self, state_dict: dict):
        """Load the forward weights of a SOLPEx checkpoint (``ckpt["model"]``); the profile
        head and latent projection of SOLPEx, if present, are not part of this model."""
        sd = {k: v for k, v in state_dict.items() if not k.startswith(("profile_head.", "z_proj.", "z_unproj."))}
        return self.load_state_dict(sd, strict=True)
