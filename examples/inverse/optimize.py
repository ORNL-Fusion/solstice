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
"""Inverse through a released SOLSTICE state bundle: observed fields -> control parameters.

The state model F maps control parameters p to per-cell fields. Nothing in the
bundle is retrained here: the inverse is an optimisation over p through the
frozen network (the parameters enter only through FiLM MLPs, so F is
differentiable in p), with what the graph model and the ensemble bundle add:

* observations can be restricted to the cells a diagnostic would see (outer /
  inner target rows, the outer-midplane column, the separatrix cell) and to a
  subset of fields, instead of the whole 2D solution;
* every ensemble member is inverted (``members="each"``), so the spread of the
  recovered parameters over members is an error bar, and a Gauss-Newton
  (Laplace) covariance at each optimum gives the per-member one;
* the recovered parameters are reported with the bundle's input-novelty flags,
  so an inverse that lands outside what the model knows says so;
* the misfit can be a Gaussian likelihood with the bundle's calibrated error
  per field and region as the noise model (``cell_weights="calibrated"``) and a
  Huber residual (``loss="huber"``), so cells the model is known to get wrong
  do not dominate the parameters;
* the answer can be the member with the best fit or the fit-weighted member
  mean (``estimator``) instead of the plain member mean, which lands between
  the members when they disagree;
* the fuelling inputs are also reported as the total throughput
  (puff + core) and the core ratio, which is what the fields identify; an
  optional Gaussian prior on the logit of the ratio (``ratio_prior``) uses
  the training-set statistics.

The search runs in the standardized input space of each member, boxed to the
member's training range by a sigmoid reparametrisation (no clamping after the
step), with L-BFGS (default) or Adam.

    from optimize import fit_params, observation_cells, misfit_at
    pred = StatePredictor(bundle_dir, device="cuda")
    cells = observation_cells(pred, "targets+omp")
    res = fit_params(pred, {"te": te_obs, "ne": ne_obs}, cells=cells)
    res.params            # {input: (B,) physical, estimator over members}
    res.params_std        # {input: (B,) member spread, dex for log inputs}
    res.derived           # {"throughput": (B,) log10 atoms/s, "core_ratio": (B,)}
    res.novelty["in_box"], res.novelty["score"]
    misfit_at(pred, obs, X_true, cells=cells)     # (B, K) misfit at known parameters
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

_BOX_MARGIN = 0.05        # same tolerance as solstice.uncertainty.BOX_TOL
_LN10 = float(np.log(10.0))
RATIO_INPUTS = ("core_fueling", "puff_D2")      # core ratio f = core / (core + puff), both log10 inputs


# -- where to observe ------------------------------------------------------------------------
def observation_cells(predictor, where: str | np.ndarray) -> np.ndarray:
    """Cell indices of a named observation set: "all", "outer_target", "inner_target",
    "targets", "omp" (the whole outer-midplane column), "omp_sep" (the separatrix cell of
    it), combinations joined with "+", or an index array passed through."""
    if not isinstance(where, str):
        return np.asarray(where, dtype=int)
    from solstice.training.evaluate import omp_sep_cell

    mesh = predictor.mesh
    out = []
    for tok in where.split("+"):
        tok = tok.strip()
        if tok == "all":
            out.append(np.arange(mesh.sizes["cell"]))
        elif tok in ("outer_target", "inner_target"):
            out.append(predictor.cells[tok])
        elif tok == "targets":
            out += [predictor.cells["outer_target"], predictor.cells["inner_target"]]
        elif tok in ("omp", "omp_sep"):
            omp, _ = omp_sep_cell(mesh)
            if omp is None or not len(omp):
                raise ValueError("mesh has no outer-midplane / separatrix labels")
            if tok == "omp_sep":
                out.append(omp)
            else:
                ix = int(mesh["cell_ix"].values[omp[0]])
                out.append(np.where(mesh["cell_ix"].values == ix)[0])
        else:
            raise ValueError(f"unknown observation set {tok!r}")
    return np.unique(np.concatenate(out))


def calibrated_cell_weights(predictor, fields: list[str]) -> np.ndarray | None:
    """(cell, F) inverse-variance weights from the bundle's calibration: for every field the
    squared ratio of the all-cell RMSE to the RMSE of the cell's region (outer / inner
    target rows vs the rest), so the target rows, where the model is known to be 2-3x
    worse, count 1/4 to 1/9 as much. None when the bundle carries no calibration."""
    cal = getattr(predictor, "calibration", None)
    if not cal or "fields" not in cal:
        return None
    n = predictor.mesh.sizes["cell"]
    w = np.ones((n, len(fields)), np.float32)
    for j, f in enumerate(fields):
        reg = cal["fields"].get(f, {})
        base = reg.get("all", {}).get("rmse")
        if not base:
            continue
        for region in ("outer_target", "inner_target"):
            r = reg.get(region, {}).get("rmse")
            if r and region in predictor.cells:
                w[predictor.cells[region], j] = (base / r) ** 2
    return w


def ratio_prior_stats(predictor) -> tuple[float, float]:
    """Mean and std of ln(10) (core - puff) = logit of the core ratio over the bundle's
    training inputs (novelty.npz); the fallback is the DIII-D L-mode scan's values."""
    xt = getattr(predictor, "_x_train", None)
    names = list(predictor.inputs)
    if xt is None or any(n not in names for n in RATIO_INPUTS):
        return -2.33, 0.92
    m = predictor.members[0].in_norm
    X = xt * m.std + m.mean
    lf = _LN10 * (X[:, names.index(RATIO_INPUTS[0])] - X[:, names.index(RATIO_INPUTS[1])])
    return float(lf.mean()), float(lf.std())


# -- result ----------------------------------------------------------------------------------
@dataclass
class InverseResult:
    inputs: list[str]
    log_inputs: list[str]
    x: np.ndarray                   # (B, K, P) recovered parameters, transformed units (log10 for log inputs)
    x_laplace_std: np.ndarray       # (B, K, P) Gauss-Newton std at each optimum, transformed units
    fit: np.ndarray                 # (B, K) final data misfit (weighted mean squared residual, normalized units)
    fit0: np.ndarray                # (B, K) misfit at the initial point
    n_obs: int                      # observed cells x fields
    novelty: dict                   # novelty_check at the estimator parameters (keys knn_dist, score, in_box)
    seconds: float
    history: list = field(default_factory=list)
    estimator: str = "mean"         # "mean" | "best" | "weighted": how the members are combined

    @property
    def member_weights(self) -> np.ndarray:  # (B, K), sum to 1 per case
        B, K = self.fit.shape
        if self.estimator == "best":
            w = np.zeros((B, K)); w[np.arange(B), np.argmin(self.fit, 1)] = 1.0
        elif self.estimator == "weighted":
            w = 1.0 / np.maximum(self.fit, 1e-12) ** 2
            w = w / w.sum(1, keepdims=True)
        else:
            w = np.full((B, K), 1.0 / K)
        return w

    @property
    def x_mean(self) -> np.ndarray:          # (B, P) estimator over members, transformed units
        return (self.member_weights[..., None] * self.x).sum(1)

    @property
    def x_std(self) -> np.ndarray:           # (B, P) member spread, transformed units
        return self.x.std(1)

    def _phys(self, x):
        out = {}
        for j, n in enumerate(self.inputs):
            out[n] = 10.0 ** x[..., j] if n in self.log_inputs else x[..., j]
        return out

    @property
    def params(self) -> dict:
        """{input: (B,)} physical units, estimator over members (geometric for log inputs)."""
        return self._phys(self.x_mean)

    @property
    def params_members(self) -> dict:
        """{input: (B, K)} physical units per member."""
        return self._phys(self.x)

    @property
    def params_std(self) -> dict:
        """{input: (B,)} member spread: dex for log inputs, physical units otherwise."""
        return {n: self.x_std[:, j] for j, n in enumerate(self.inputs)}

    # fuelling throughput and core ratio: the combinations the fields identify
    @staticmethod
    def derived_of(x: np.ndarray, inputs: list[str]) -> dict:
        """{"throughput": log10(core + puff), "core_ratio": core / (core + puff)} from
        transformed-unit parameters (..., P); empty when the bundle lacks the two inputs."""
        if any(n not in inputs for n in RATIO_INPUTS):
            return {}
        c, p = x[..., inputs.index(RATIO_INPUTS[0])], x[..., inputs.index(RATIO_INPUTS[1])]
        hi = np.maximum(c, p)
        thr = hi + np.log10(10.0 ** (c - hi) + 10.0 ** (p - hi))
        return {"throughput": thr, "core_ratio": 1.0 / (1.0 + 10.0 ** (p - c))}

    @property
    def derived_members(self) -> dict:       # {name: (B, K)}
        return self.derived_of(self.x, self.inputs)

    @property
    def derived(self) -> dict:               # {name: (B,)} estimator over members
        w = self.member_weights
        return {k: (w * v).sum(1) for k, v in self.derived_members.items()}

    @property
    def derived_std(self) -> dict:           # {name: (B,)} member spread
        return {k: v.std(1) for k, v in self.derived_members.items()}


# -- the misfit ------------------------------------------------------------------------------
def _normalized_observation(member, observed: dict, fields: list[str], names: list[str]):
    """(cell, F_sel) normalized targets of one member and the finite mask, from physical
    (cell,) arrays (NaN = unobserved)."""
    cols, masks = [], []
    for f in fields:
        j = names.index(f)
        y = np.asarray(observed[f], dtype=np.float64)
        ok = np.isfinite(y)
        yf = np.where(ok, y, 1.0 if member.out_norm.fields[f] else 0.0)
        cols.append(member.out_norm.forward(yf, j))
        masks.append(ok)
    return np.stack(cols, -1).astype(np.float32), np.stack(masks, -1)


class _Problem:
    """Observed data, weights and graphs of one batch of B cases on every member; misfit(x)
    evaluates the (B, K) weighted residual for standardized parameters x (B, K, P)."""

    def __init__(self, predictor, observed: dict, cells, fields, field_weights, cell_weights,
                 loss: str, huber_delta: float, members: str):
        import torch

        self.torch = torch
        names = list(predictor.names)
        self.fields = list(fields or [f for f in observed if f in names])
        bad = [f for f in self.fields if f not in names]
        if bad:
            raise KeyError(f"fields {bad} not predicted by the bundle {names}")
        obs = {f: np.atleast_2d(np.asarray(observed[f], np.float64)) for f in self.fields}   # (B, cell)
        self.B, n_cells = next(iter(obs.values())).shape
        sel = np.arange(n_cells) if cells is None else np.asarray(cells, dtype=int)
        fw = np.array([float((field_weights or {}).get(f, 1.0)) for f in self.fields], np.float32)
        if isinstance(cell_weights, str):
            cw = calibrated_cell_weights(predictor, self.fields) if cell_weights == "calibrated" else None
        else:
            cw = None if cell_weights is None else np.asarray(cell_weights, np.float32)
        if loss not in ("sq", "huber"):
            raise ValueError("loss must be sq or huber")
        self.loss, self.delta = loss, float(huber_delta)
        self.dev = torch.device(predictor.device)
        self.mems = list(predictor.members)
        self.members = members
        self.K = len(self.mems) if members == "each" else 1
        self.Y, self.W = [], []
        for m in self.mems:
            ys, ws = [], []
            for b in range(self.B):
                yn, ok = _normalized_observation(m, {f: obs[f][b] for f in self.fields}, self.fields, names)
                w = ok.astype(np.float32) * fw[None, :]
                fm = m.out_norm.mask
                if fm is not None:
                    w = w * fm[:, [names.index(f) for f in self.fields]]
                if cw is not None:
                    w = w * cw
                ys.append(yn[sel]); ws.append(w[sel])
            self.Y.append(torch.tensor(np.stack(ys), device=self.dev))
            self.W.append(torch.tensor(np.stack(ws), device=self.dev))
        self.n_obs = int((self.W[0] > 0).sum().item() / max(self.B, 1))
        if self.n_obs == 0:
            raise ValueError("no observed (finite, unmasked) cells in the selection")
        self.sel_t = torch.tensor(sel, device=self.dev)
        self.fidx = torch.tensor([names.index(f) for f in self.fields], device=self.dev)
        self.graphs = [m.batched(self.B, torch) for m in self.mems]

    def predict(self, k: int, xk):
        """(B, |sel|, F) normalized prediction of member k at standardized xk (B, P)."""
        m = self.mems[k]
        pred = m.core(**self.graphs[k], params=xk, params_latent=xk.repeat_interleave(m.n_latent, 0))
        return pred.reshape(self.B, m.n_cells, -1)[:, self.sel_t][:, :, self.fidx].float()

    def residual(self, k: int, xk):
        """(B, |sel| F) sqrt(W)-weighted residual of member k (Gauss-Newton Jacobian rows)."""
        return ((self.predict(k, xk) - self.Y[k]) * self.W[k].sqrt()).reshape(self.B, -1)

    def misfit(self, x):
        """(B, K) weighted mean (squared or Huber) residual, one forward per member."""
        out = []
        for k in range(len(self.mems)):
            xk = x[:, k if self.members == "each" else 0]
            r = self.predict(k, xk) - self.Y[k]
            if self.loss == "huber":
                a = r.abs()
                per = self.torch.where(a <= self.delta, r ** 2, self.delta * (2 * a - self.delta))
            else:
                per = r ** 2
            out.append((per * self.W[k]).sum((1, 2)) / self.W[k].sum((1, 2)).clamp_min(1e-6))
        out = self.torch.stack(out, 1)
        return out if self.members == "each" else out.mean(1, keepdim=True)

    def standardize(self, X: np.ndarray):
        """Transformed-unit parameters (B, P) or (B, K, P) -> standardized per member (B, K, P)."""
        X = np.asarray(X, np.float64)
        if X.ndim == 2:
            X = np.repeat(X[:, None], len(self.mems), 1)
        out = np.stack([(X[:, k] - m.in_norm.mean) / m.in_norm.std for k, m in enumerate(self.mems)], 1)
        return self.torch.tensor(out.astype(np.float32), device=self.dev)


def misfit_at(predictor, observed: dict, X, *, cells=None, fields=None, field_weights=None,
              cell_weights=None, loss: str = "sq", huber_delta: float = 0.5) -> np.ndarray:
    """(B, K) misfit of every member at known parameters X ((B, P) or (B, K, P), transformed
    units, log10 for log inputs), with the same options as fit_params. Comparing it with
    the misfit at the recovered parameters separates forward-model failures (the truth
    fits worse than the answer) from optimiser failures (the truth fits better)."""
    prob = _Problem(predictor, observed, cells, fields, field_weights, cell_weights, loss, huber_delta, "each")
    with prob.torch.no_grad():
        return prob.misfit(prob.standardize(X)).cpu().numpy()


# -- the inverse -----------------------------------------------------------------------------
def _initial(predictor, member, init, B: int, P: int) -> np.ndarray:
    """Standardized (B, P) starting point of one member."""
    if isinstance(init, str) and init == "mean":
        return np.zeros((B, P), np.float32)
    if isinstance(init, dict):          # raw physical inputs, scalars or (B,)
        return np.broadcast_to(predictor._inputs(init, member, warn=False), (B, P)).astype(np.float32)
    x0 = np.asarray(init, np.float32)   # already standardized
    return np.broadcast_to(x0, (B, P)).astype(np.float32)


def fit_params(predictor, observed: dict, *, cells=None, fields: list[str] | None = None,
               field_weights: dict | None = None, cell_weights=None, loss: str = "sq",
               huber_delta: float = 0.5, init="mean", members: str = "each",
               estimator: str = "mean", ratio_prior: float = 0.0,
               optimizer: str = "lbfgs", steps: int = 60, lr: float = 0.05, reg: float = 1e-4,
               n_starts: int = 1, seed: int = 0, box_margin: float = _BOX_MARGIN,
               tol: float = 1e-7, patience: int = 8, laplace: bool = True,
               verbose: bool = False) -> InverseResult:
    """Recover the control parameters behind observed fields.

    observed: {field: (cell,) or (B, cell) physical values}; NaN marks unobserved cells.
    cells: index array (see observation_cells) restricting the misfit; None = every cell.
    fields: subset of the observed field names to use (default: all keys of `observed`).
    field_weights: {field: weight} on the normalized squared residual (default 1).
    cell_weights: None, "calibrated" (calibrated_cell_weights: inverse variance per field
          and region from the bundle's calibration) or a (cell, F) array.
    loss: "sq" (squared residual) or "huber" (quadratic inside huber_delta normalized units,
          linear outside, so a locally wrong model cannot drag every parameter).
    init: "mean" (training mean of every input), a dict of raw physical inputs, or a
          standardized array (B, P) such as an amortised inverse's answer.
    members: "each" (one inverse per ensemble member; the spread is the error bar) or
             "joint" (one parameter vector fitted to all members at once).
    estimator: "mean" (member mean), "best" (the member with the lowest misfit) or
          "weighted" (members weighted by 1 / misfit^2); the member spread stays the error bar.
    ratio_prior: weight of a Gaussian prior on the logit of the core fuelling ratio with
          the training-set mean and std (ratio_prior_stats); 0 = off.
    optimizer: "lbfgs" (strong-Wolfe, `steps` outer iterations of 20 inner) or "adam".
    reg: L2 prior on the standardized parameters (pulls towards the training mean).
    n_starts: additional random starts inside the box (seeded); the best fit per case and
              member is kept, which removes the local minima of a single start.
    box_margin: the search box is the member's training range widened by this fraction.
    laplace: Gauss-Newton covariance of the data misfit at each optimum (P extra backward
             passes per case and member)."""
    import torch
    from solstice.uncertainty import novelty_check

    if estimator not in ("mean", "best", "weighted"):
        raise ValueError("estimator must be mean, best or weighted")
    t0 = time.time()
    prob = _Problem(predictor, observed, cells, fields, field_weights, cell_weights, loss, huber_delta, members)
    B, K, mems, dev = prob.B, prob.K, prob.mems, prob.dev
    P = len(predictor.inputs)
    names_in = list(predictor.inputs)

    # search box per member (standardized units), sigmoid reparametrisation u -> x
    lo = np.stack([(m.in_norm.lo - m.in_norm.mean) / m.in_norm.std for m in mems])[:K].astype(np.float32)
    hi = np.stack([(m.in_norm.hi - m.in_norm.mean) / m.in_norm.std for m in mems])[:K].astype(np.float32)
    lo, hi = lo - box_margin * (hi - lo), hi + box_margin * (hi - lo)
    lo_t, hi_t = torch.tensor(lo, device=dev)[None], torch.tensor(hi, device=dev)[None]   # (1, K, P)

    def to_x(u):
        return lo_t + (hi_t - lo_t) * torch.sigmoid(u)

    def to_u(x):
        s = np.clip((x - lo[None]) / (hi - lo)[None], 1e-4, 1 - 1e-4)
        return np.log(s / (1 - s))

    # prior on the core ratio: logit f = ln10 (core - puff) in transformed units
    use_ratio = ratio_prior > 0 and all(n in names_in for n in RATIO_INPUTS)
    if use_ratio:
        mu_f, sd_f = ratio_prior_stats(predictor)
        ic, ip = names_in.index(RATIO_INPUTS[0]), names_in.index(RATIO_INPUTS[1])
        in_mean = torch.tensor(np.stack([m.in_norm.mean for m in mems])[:K].astype(np.float32), device=dev)[None]
        in_std = torch.tensor(np.stack([m.in_norm.std for m in mems])[:K].astype(np.float32), device=dev)[None]

        def ratio_penalty(x):                                                     # (B, K)
            xt = x * in_std + in_mean
            lf = _LN10 * (xt[..., ic] - xt[..., ip])
            return 0.5 * ratio_prior * ((lf - mu_f) / sd_f) ** 2

    x0 = np.stack([_initial(predictor, mems[k], init, B, P) for k in range(K)], 1)      # (B, K, P)
    rng = np.random.default_rng(seed)
    starts = [x0] + [lo[None] + (hi - lo)[None] * rng.uniform(0.15, 0.85, size=x0.shape).astype(np.float32)
                     for _ in range(max(int(n_starts), 1) - 1)]

    def objective():
        x = to_x(u)
        f = prob.misfit(x) + reg * (x ** 2).mean(-1)
        return f + ratio_penalty(x) if use_ratio else f

    if optimizer not in ("lbfgs", "adam"):
        raise ValueError("optimizer must be lbfgs or adam")
    hist, x_hat, fit, fit0 = [], None, None, None
    for s, xs0 in enumerate(starts):                 # multi-start: keep the best fit per case and member
        u = torch.nn.Parameter(torch.tensor(to_u(xs0), dtype=torch.float32, device=dev))
        with torch.no_grad():
            f0 = prob.misfit(to_x(u))
        if optimizer == "lbfgs":
            opt = torch.optim.LBFGS([u], lr=1.0, max_iter=20, line_search_fn="strong_wolfe",
                                    tolerance_grad=1e-9, tolerance_change=1e-12)
        else:
            opt = torch.optim.Adam([u], lr=lr)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 1e-2)
        h, best, wait = [], float("inf"), 0
        for it in range(steps):
            if optimizer == "lbfgs":
                def closure():
                    opt.zero_grad(set_to_none=True)
                    loss_ = objective().sum()
                    loss_.backward()
                    return loss_
                loss_ = float(opt.step(closure).detach())
            else:
                opt.zero_grad(set_to_none=True)
                loss_ = objective().sum()
                loss_.backward(); opt.step(); sched.step()
                loss_ = float(loss_)
            h.append(loss_)
            if verbose and (it % 10 == 0 or it == steps - 1):
                print(f"  start {s} it {it:3d} loss {loss_ / (B * K):.4e}", flush=True)
            if best - loss_ > tol * max(abs(best), 1e-12):
                best, wait = loss_, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        hist.append(h)
        xs = to_x(u).detach()
        with torch.no_grad():
            fs = prob.misfit(xs)
            if use_ratio:
                fs_obj = fs + ratio_penalty(xs)
        if x_hat is None:
            x_hat, fit, fit0 = xs, fs, f0
            obj = fs_obj if use_ratio else fs
        else:
            cand = fs_obj if use_ratio else fs
            better = cand < obj                                                    # (B, K)
            x_hat = torch.where(better[..., None], xs, x_hat)
            fit = torch.where(better, fs, fit)
            obj = torch.where(better, cand, obj)
    fit, fit0 = fit.cpu().numpy(), fit0.cpu().numpy()

    # Gauss-Newton (Laplace) std at the optimum: cov = s2 (J^T W J)^-1, s2 = residual
    # variance; J by central finite differences in p (2P batched forwards per member)
    lap = np.full((B, K, P), np.nan, np.float32)
    if laplace:
        h = 1e-2
        with torch.no_grad():
            for k in range(K):
                xk = x_hat[:, k]
                r0 = prob.residual(k, xk)
                cols = []
                for j in range(P):
                    e = torch.zeros_like(xk); e[:, j] = h
                    cols.append((prob.residual(k, xk + e) - prob.residual(k, xk - e)) / (2 * h))
                J = torch.stack(cols, -1)                                                  # (B, n, P)
                nz = (prob.W[k] > 0).reshape(B, -1)
                n_nz = nz.sum(1).clamp_min(1).float()                                      # (B,)
                s2 = (r0 ** 2).sum(1) / n_nz
                H = J.transpose(1, 2) @ J + 2.0 * reg * n_nz[:, None, None] * torch.eye(P, device=dev)[None]
                cov = s2[:, None, None] * torch.linalg.inv(H) * n_nz[:, None, None]
                lap[:, k] = cov.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt().cpu().numpy()

    # to transformed units (log10 for log inputs) per member, then novelty at the estimator
    xs = x_hat.cpu().numpy()                                                            # (B, K, P)
    X = np.stack([xs[:, k] * mems[k].in_norm.std + mems[k].in_norm.mean for k in range(K)], 1)
    lap_t = np.stack([lap[:, k] * mems[k].in_norm.std for k in range(K)], 1)
    res = InverseResult(names_in, list(predictor.transform.get("log_inputs", [])),
                        X, lap_t, fit, fit0, prob.n_obs, {}, 0.0, hist, estimator)
    m0 = mems[0].in_norm
    xm = res.x_mean
    xn0 = ((xm - m0.mean) / m0.std).astype(np.float64)
    if predictor._x_train is not None:
        res.novelty = novelty_check(xn0, predictor._x_train, predictor._novelty_ref, m0.mean, m0.std, m0.lo, m0.hi)
    else:
        tol_box = _BOX_MARGIN * (m0.hi - m0.lo)
        res.novelty = {"in_box": np.all((xm >= m0.lo - tol_box) & (xm <= m0.hi + tol_box), axis=1)}
    res.seconds = time.time() - t0
    return res


def predict_fields(predictor, result: InverseResult, batch: int = 16) -> dict:
    """Forward the recovered (estimator) parameters through the bundle: the cycle
    prediction, {field: (B, cell)} physical, via StatePredictor.predict_batch."""
    return predictor.predict_batch(result.params, batch=batch)
