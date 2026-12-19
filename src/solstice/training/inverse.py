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
"""Training and evaluation of the amortised inverse (task: inverse, model gnn_inverse):
normalized fields with an observation mask -> Gaussian over the standardized inputs.

Observation-mask augmentation: every training sample sees either the full 2D solution,
a diagnostic set (target rows + outer-midplane column, a field subset such as te, ne),
or a random cell/field dropout, so one network inverts from whatever is observed. The
loss is the Gaussian negative log-likelihood per input (mean over inputs), the
validation loss the same with every cell observed.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import xarray as xr

from solstice.training.data import MeshGraph, target_cells
from solstice.training.evaluate import omp_sep_cell
from solstice.training.trainer import Trainer


class ObservationSets:
    """Named cell sets of a store for the mask sampler: all, targets, outer_target,
    inner_target, omp (whole column), targets+omp."""

    def __init__(self, ds: xr.Dataset):
        n = ds.sizes["cell"]
        self.sets = {"all": np.arange(n)}
        try:
            self.sets["outer_target"] = target_cells(ds, "outer_target")
            self.sets["inner_target"] = target_cells(ds, "inner_target")
            self.sets["targets"] = np.unique(np.concatenate([self.sets["outer_target"], self.sets["inner_target"]]))
        except Exception:  # noqa: BLE001  store without face sets
            pass
        omp, _ = omp_sep_cell(ds)
        if omp is not None and len(omp) and "cell_ix" in ds:
            ix = int(ds["cell_ix"].values[omp[0]])
            self.sets["omp"] = np.where(ds["cell_ix"].values == ix)[0]
            if "targets" in self.sets:
                self.sets["targets+omp"] = np.unique(np.concatenate([self.sets["targets"], self.sets["omp"]]))
        self.n_cells = n

    def mask(self, which: str, n_fields: int, field_idx=None) -> np.ndarray:
        """(cell, F) float mask of a named set and (optionally) a field index subset."""
        m = np.zeros((self.n_cells, n_fields), np.float32)
        cols = np.arange(n_fields) if field_idx is None else np.asarray(field_idx)
        m[np.ix_(self.sets[which], cols)] = 1.0
        return m


class MaskSampler:
    """Per-sample observation masks for training. spec: {"p_all": 0.4, "p_diag": 0.3,
    "p_random": 0.3, "diag_sets": ["targets+omp", "outer_target", "omp"],
    "diag_fields": [["te", "ne"], ["te", "ne", "ti"], null], "keep_min": 0.05}."""

    def __init__(self, obs: ObservationSets, field_names: list[str], spec: dict | None, seed: int):
        spec = dict(spec or {})
        self.obs, self.names = obs, list(field_names)
        self.p = np.array([spec.get("p_all", 0.4), spec.get("p_diag", 0.3), spec.get("p_random", 0.3)], float)
        self.p /= self.p.sum()
        self.diag_sets = [s for s in spec.get("diag_sets", ["targets+omp", "outer_target", "omp"]) if s in obs.sets]
        self.diag_fields = spec.get("diag_fields", [["te", "ne"], ["te", "ne", "ti"], None])
        self.keep_min = float(spec.get("keep_min", 0.05))
        self.rng = np.random.default_rng(seed + 12345)

    def _fields(self, names) -> np.ndarray | None:
        if names is None:
            return None
        idx = [self.names.index(n) for n in names if n in self.names]
        return np.asarray(idx) if idx else None

    def sample(self, B: int) -> np.ndarray:
        F = len(self.names)
        out = np.ones((B, self.obs.n_cells, F), np.float32)
        kinds = self.rng.choice(3, size=B, p=self.p)
        for b in range(B):
            if kinds[b] == 1 and self.diag_sets:
                s = self.diag_sets[self.rng.integers(len(self.diag_sets))]
                f = self.diag_fields[self.rng.integers(len(self.diag_fields))]
                out[b] = self.obs.mask(s, F, self._fields(f))
            elif kinds[b] == 2:
                keep = self.rng.uniform(self.keep_min, 1.0)
                cells = self.rng.random(self.obs.n_cells) < keep
                fkeep = self.rng.random(F) < 0.7
                if not fkeep.any():
                    fkeep[self.rng.integers(F)] = True
                out[b] = (cells[:, None] & fkeep[None, :]).astype(np.float32)
        return out


class InverseTrainer(Trainer):
    """Trainer with the roles swapped: Y (fields) are the inputs, X (standardized control
    parameters) the targets. cfg["mask"] configures the MaskSampler."""

    def __init__(self, *args, obs: ObservationSets, **kw):
        super().__init__(*args, **kw)
        self.obs = obs
        self.sampler = MaskSampler(obs, self.field_names, self.cfg.get("mask"), self.seed)
        self.sup = (self.field_mask > 0).float()                        # (cells, F) supervised channels
        self.mu_weight = float(self.cfg.get("mu_weight", 0.0))          # extra Huber on the mean (0 = NLL only)

    def _forward(self, X, Y, idx: np.ndarray, train: bool):
        B = len(idx)
        g = self.graph.batch(B, self.device)
        ii = torch.as_tensor(idx, device=self.device)
        kw = {k: v for k, v in g.items() if k != "cell_weight"}
        yb = Y[ii]                                                       # (B, cells, F)
        if train:
            m = torch.tensor(self.sampler.sample(B), device=self.device)
        else:
            m = torch.ones_like(yb)
        m = m * self.sup[None]
        kw["fields"] = torch.nan_to_num(yb).reshape(B * self.n_cells, -1)
        kw["obs_mask"] = m.reshape(B * self.n_cells, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp):
            out = (self.net if train else self.model)(**kw).float()
        P = out.shape[1] // 2
        mu, ls = out[:, :P], out[:, P:]
        xt = X[ii]
        nll = 0.5 * ((mu - xt) / torch.exp(ls)) ** 2 + ls
        loss = nll.mean()
        if self.mu_weight > 0:
            loss = loss + self.mu_weight * torch.nn.functional.huber_loss(mu, xt, delta=1.0)
        return loss


@torch.no_grad()
def predict_inverse(model, graph: MeshGraph, Yn: np.ndarray, device, batch: int = 16,
                    mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(mu, std) standardized, (case, P) each, from normalized fields Yn (case, cell, F) and
    an optional (cell, F) observation mask (default: everything observed)."""
    model.eval()
    device = torch.device(device)
    mus, sds = [], []
    n_cells, F = Yn.shape[1], Yn.shape[2]
    m1 = np.ones((n_cells, F), np.float32) if mask is None else np.asarray(mask, np.float32)
    for i in range(0, len(Yn), batch):
        B = min(batch, len(Yn) - i)
        g = graph.batch(B, device)
        kw = {k: v for k, v in g.items() if k != "cell_weight"}
        yb = torch.tensor(np.nan_to_num(Yn[i:i + B]), device=device).reshape(B * n_cells, F)
        kw["fields"] = yb
        kw["obs_mask"] = torch.tensor(np.tile(m1, (B, 1)), device=device)
        out = model(**kw).float().cpu().numpy()
        P = out.shape[1] // 2
        mus.append(out[:, :P]); sds.append(np.exp(out[:, P:]))
    return np.concatenate(mus), np.concatenate(sds)


def evaluate_inverse(Xn_true: np.ndarray, mu: np.ndarray, sd: np.ndarray, in_norm) -> dict:
    """Per input: Pearson r, MAE and median relative error in transformed units (log10 for
    log inputs), and the coverage of the +-1 std interval; NLL overall."""
    from scipy.stats import pearsonr
    out = {"n": int(len(mu)), "nll": float(np.mean(0.5 * ((mu - Xn_true) / sd) ** 2 + np.log(sd)))}
    for j, n in enumerate(in_norm.names):
        t = Xn_true[:, j] * in_norm.std[j] + in_norm.mean[j]
        r = mu[:, j] * in_norm.std[j] + in_norm.mean[j]
        s = sd[:, j] * in_norm.std[j]
        log = n in in_norm.log_inputs
        rel = np.abs(10.0 ** r - 10.0 ** t) / np.abs(10.0 ** t) if log else np.abs(r - t) / np.maximum(np.abs(t), 1e-12)
        out[n] = {"pearson": float(pearsonr(t, r)[0]) if len(t) > 2 else float("nan"),
                  "mae": float(np.mean(np.abs(r - t))), "rel_median": float(np.median(rel)),
                  "std_median": float(np.median(s)), "coverage_1std": float(np.mean(np.abs(r - t) <= s)),
                  "unit": "dex" if log else "phys"}
    return out


def format_inverse(res: dict) -> str:
    lines = [f"  n {res['n']}  nll {res['nll']:.3f}"]
    for n, s in res.items():
        if isinstance(s, dict):
            lines.append(f"  {n:13s} r {s['pearson']:.3f}  MAE {s['mae']:.3g} {s['unit']}  rel.med {100 * s['rel_median']:.1f}%"
                         f"  std {s['std_median']:.3g}  cov1 {100 * s['coverage_1std']:.0f}%")
    return "\n".join(lines)


def eval_sets(obs: ObservationSets, names: list[str], spec: list | None) -> dict[str, np.ndarray | None]:
    """{label: (cell, F) mask or None} evaluation observation sets from the config, e.g.
    [{"set": "all"}, {"set": "targets+omp", "fields": ["te", "ne"]}]."""
    out = {"all": None}
    for e in spec or []:
        s = e["set"]
        if s not in obs.sets:
            continue
        f = e.get("fields")
        idx = None if f is None else np.asarray([names.index(n) for n in f if n in names])
        label = s + ("" if f is None else ":" + ",".join(f))
        out[label] = obs.mask(s, len(names), idx)
    return out


def run_inverse(cfg: dict, eval_only: bool = False, device_arg: str | None = None) -> dict:
    """Train / evaluate an amortised inverse from a YAML config (task: inverse). Same data
    section as the state task; model.class gnn_inverse; train.mask for the sampler;
    eval.sets for the observation sets of the final metrics."""
    from pathlib import Path

    from solstice.models import build_model
    from solstice.training.cli import _fields_spec, _git_hash, _setup_distributed
    from solstice.training.data import InputNorm, OutputNorm, engineer_inputs, select_cases, train_val_split

    device, rank, world = _setup_distributed(device_arg)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed + rank)
    out_dir = Path(cfg["out_dir"])
    dcfg, mcfg, gcfg, tcfg = cfg["data"], cfg["model"], cfg.get("graph", {}), cfg.get("train", {})
    fields = _fields_spec(dcfg["fields"])
    t0 = time.time()
    ds = xr.open_dataset(dcfg["train_store"])
    idx = select_cases(ds, dcfg.get("qc", "qc_pass"), dcfg.get("exclude_regimes"), dcfg.get("max_te"))
    if dcfg.get("limit"):
        idx = idx[: int(dcfg["limit"])]
    itr, ival = train_val_split(idx, float(dcfg.get("val_fraction", 0.1)), int(dcfg.get("split_seed", seed)))
    raw = engineer_inputs(ds, verbose=rank == 0)
    in_norm = InputNorm(names=list(dcfg.get("inputs") or sorted(raw)),
                        log_inputs=list(dcfg.get("log_inputs", []))).fit(raw, itr)
    out_norm = OutputNorm(fields, None, transform_kind=str(dcfg.get("output_transform", "standard")),
                          n_quantiles=int(dcfg.get("n_quantiles", 100))).fit(ds, itr)
    Xn, Y = in_norm.transform(raw), out_norm.transform(ds)
    graph = MeshGraph(ds, n_latent=int(gcfg.get("n_latent", 256)), k_nn=int(gcfg.get("k_nn", 6)), seed=seed,
                      node_features=str(gcfg.get("node_features", "default")))
    obs = ObservationSets(ds)
    if rank == 0:
        print(f"inverse: store {dcfg['train_store']}: {len(idx)} selected, {len(itr)} train / {len(ival)} val; "
              f"fields {out_norm.names} -> inputs {in_norm.names}; observation sets {sorted(obs.sets)}; "
              f"device {device} ({time.time() - t0:.0f} s)", flush=True)
    model_cfg = {"node_features": graph.node_features.shape[1], "param_dim": len(in_norm.names),
                 "out_features": len(out_norm.names), "n_cells": graph.n_cells, **mcfg.get("config", {})}
    model = build_model(mcfg.get("class", "gnn_inverse"), model_cfg)
    export_meta = {"model_class": mcfg.get("class", "gnn_inverse"), "task": "inverse", "config": model_cfg,
                   **in_norm.to_dict(), **out_norm.to_dict(), "n_latent": graph.n_latent,
                   "k_nn": int(gcfg.get("k_nn", 6)), "node_features": graph.node_feature_kind, **graph.graph_extra,
                   "train_store": str(dcfg["train_store"]), "code_git": _git_hash(), "train_config": cfg}
    if rank == 0:
        print(f"{mcfg.get('class', 'gnn_inverse')}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    result = {}
    if eval_only:
        ck = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"]); model.to(device)
    else:
        trainer = InverseTrainer(model, graph, Xn[itr], Y[itr], Xn[ival], Y[ival], tcfg, out_dir, device,
                                 export_meta, rank=rank, world_size=world, seed=seed,
                                 field_mask=out_norm.mask, field_names=out_norm.names, obs=obs)
        result["train"] = trainer.train()
        model = trainer.model
    if rank != 0 or not (out_dir / "best.pt").exists():
        return result
    if "train" in result and result["train"]["epochs_done"] < trainer.epochs:
        return result
    batch = int(tcfg.get("batch", 32))
    sets = eval_sets(obs, out_norm.names, cfg.get("eval", {}).get("sets"))
    metrics = {"val": {}, "test": {}}
    for label, m in sets.items():
        mu, sd = predict_inverse(model, graph, Y[ival], device, batch, m)
        metrics["val"][label] = evaluate_inverse(Xn[ival], mu, sd, in_norm)
    print(f"\n== validation ({len(ival)} cases of the training store)")
    for label, r in metrics["val"].items():
        print(f" [{label}]\n{format_inverse(r)}")
    if dcfg.get("test_store"):
        dt = xr.open_dataset(dcfg["test_store"])
        it = select_cases(dt, dcfg.get("qc", "qc_pass"), dcfg.get("exclude_regimes"), dcfg.get("max_te"))
        Xt, Yt = in_norm.transform(engineer_inputs(dt)), out_norm.transform(dt)
        for label, m in sets.items():
            mu, sd = predict_inverse(model, graph, Yt[it], device, batch, m)
            metrics["test"][label] = evaluate_inverse(Xt[it], mu, sd, in_norm)
            metrics["test"][label]["mu"] = mu.tolist(); metrics["test"][label]["std"] = sd.tolist()
            metrics["test"][label]["cases"] = [str(c) for c in dt["case"].values[it]]
        print(f"\n== test store {dcfg['test_store']} ({len(it)} cases)")
        for label, r in metrics["test"].items():
            print(f" [{label}]\n{format_inverse(r)}")
    metrics.update(result)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    return metrics
