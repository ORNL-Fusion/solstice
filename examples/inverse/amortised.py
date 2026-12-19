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
# SPDX-License-Identifier: Apache-2.0
"""Amortised inverse (gnn_inverse, solstice.training.inverse) as a warm start and a standalone
posterior for the optimisation inverse of optimize.py.

    amo = AmortisedInverse(["runs/diiid_inverse/seed0/best.pt", ...], store_or_mesh_ds, device)
    mu, sd = amo.predict(observed, cells=cells, fields=fields)     # transformed units (log10 for log inputs)
    res = fit_params(pred, observed, cells=cells, fields=fields, init=amo.as_init(mu))

Several checkpoints form a seed ensemble: the mean of the member means is the answer, the
total variance (mean of the variances + variance of the means) the posterior std."""

from __future__ import annotations

import numpy as np


class AmortisedInverse:
    def __init__(self, checkpoints: list[str], ds, device: str = "cpu"):
        import torch
        from solstice.training.evaluate import load_export

        self.torch, self.device = torch, device
        self.members = [load_export(p, ds, device) for p in checkpoints]     # (model, in_norm, out_norm, graph)
        self.in_norm = self.members[0][1]
        self.inputs = list(self.in_norm.names)
        self.log_inputs = list(self.in_norm.log_inputs)
        self.names = list(self.members[0][2].names)

    def predict(self, observed: dict, *, cells=None, fields=None, batch: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """observed: {field: (cell,) or (B, cell) physical}; cells / fields restrict the
        observation mask. Returns (mu, sd) in transformed units, (B, P) each."""
        from solstice.training.inverse import predict_inverse

        fields = list(fields or [f for f in observed if f in self.names])
        obs = {f: np.atleast_2d(np.asarray(observed[f], np.float64)) for f in fields}
        B, n_cells = next(iter(obs.values())).shape
        mask = np.zeros((n_cells, len(self.names)), np.float32)
        sel = np.arange(n_cells) if cells is None else np.asarray(cells, int)
        mask[np.ix_(sel, [self.names.index(f) for f in fields])] = 1.0
        mus, vars_ = [], []
        for model, in_norm, out_norm, graph in self.members:
            Yn = np.zeros((B, n_cells, len(self.names)), np.float32)
            for f in fields:
                j = self.names.index(f)
                for b in range(B):
                    y = obs[f][b]
                    ok = np.isfinite(y)
                    yf = np.where(ok, y, 1.0 if out_norm.fields[f] else 0.0)
                    Yn[b, :, j] = out_norm.forward(yf, j) * ok
            mu, sd = predict_inverse(model, graph, Yn, self.device, batch, mask)
            mus.append(mu * in_norm.std + in_norm.mean)
            vars_.append((sd * in_norm.std) ** 2)
        mus, vars_ = np.stack(mus), np.stack(vars_)
        mu = mus.mean(0)
        sd = np.sqrt(vars_.mean(0) + mus.var(0))
        return mu, sd

    def as_init(self, mu: np.ndarray) -> dict:
        """Transformed-unit means -> raw physical dict accepted by fit_params(init=...)."""
        return {n: (10.0 ** mu[:, j] if n in self.log_inputs else mu[:, j]) for j, n in enumerate(self.inputs)}
