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
"""Cycle-consistent training of a state model F (params -> fields) with an amortised
inverse G (fields -> params), task: cycle (the mechanism of Diaw et al., arXiv:2607.21407):

    L = L_field(F(p), y)  +  lam_inv L_inv(G(y), p)  +  lam_cyc L_cyc(G(F(p)), p)

The cycle term's gradient flows into F, which is what makes wrong parameters stop
fitting the fields and the inverse identifiable; `cycle.g_grad` (default True) also lets
it train G. Validation loss for best.pt is the field loss alone, so the released forward
model is selected exactly as before. best.pt holds F in the state-model checkpoint
format (model_class gnn); best_inverse.pt
holds G in the inverse format (solstice.training.inverse).
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import xarray as xr
from torch import nn

from solstice.training.data import MeshGraph
from solstice.training.inverse import (MaskSampler, ObservationSets, eval_sets, evaluate_inverse,
                                       format_inverse, predict_inverse)
from solstice.training.trainer import Trainer


class CycleModel(nn.Module):
    """Container of F and G so DDP, checkpoints and the optimiser see one module.
    forward(kind, **kw) dispatches: "f" -> F(**kw), "g" -> G(**kw)."""

    def __init__(self, forward_model: nn.Module, inverse_model: nn.Module):
        super().__init__()
        self.forward_model, self.inverse_model = forward_model, inverse_model

    def forward(self, kind: str, **kw):
        return (self.forward_model if kind == "f" else self.inverse_model)(**kw)

    def load_state_dict(self, sd, strict: bool = True):
        if any(k.startswith("forward_model.") for k in sd):
            return super().load_state_dict(sd, strict)
        return self.forward_model.load_state_dict(sd, strict)      # a forward-only (best.pt) dict


def _load_weights(path: str) -> dict:
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["state_dict"] if "state_dict" in ck else ck["model"]


class CycleTrainer(Trainer):
    def __init__(self, *args, obs: ObservationSets, inverse_meta: dict, **kw):
        super().__init__(*args, **kw)
        c = dict(self.cfg.get("cycle") or {})
        self.lam_inv, self.lam_cyc = float(c.get("lam_inv", 1.0)), float(c.get("lam_cyc", 0.1))
        self.g_grad = bool(c.get("g_grad", True))
        self.cycle_mask = str(c.get("cycle_mask", "sampled"))          # sampled | all
        self.cyc_loss = str(c.get("cycle_loss", "huber"))               # huber | nll
        self.obs = obs
        self.sampler = MaskSampler(obs, self.field_names, self.cfg.get("mask"), self.seed)
        self.sup = (self.field_mask > 0).float()
        self.inverse_meta = inverse_meta
        for key, sub in (("init_forward_from", self.model.forward_model), ("init_inverse_from", self.model.inverse_model)):
            if self.cfg.get(key):
                sub.load_state_dict(_load_weights(self.cfg[key]))
                if self.rank == 0:
                    print(f"{key}: {self.cfg[key]}", flush=True)

    # G on (B, cells, F) normalized fields with a (B, cells, F) mask -> (B, 2P)
    def _g(self, g: dict, yb, mask, train: bool):
        kw = {k: v for k, v in g.items() if k != "cell_weight"}
        B = yb.shape[0]
        kw["fields"] = torch.nan_to_num(yb).reshape(B * self.n_cells, -1)
        kw["obs_mask"] = mask.reshape(B * self.n_cells, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp):
            return (self.net if train else self.model)("g", **kw).float()

    @staticmethod
    def _param_loss(out, xt, kind: str):
        P = out.shape[1] // 2
        mu, ls = out[:, :P], out[:, P:]
        if kind == "nll":
            return (0.5 * ((mu - xt) / torch.exp(ls)) ** 2 + ls).mean()
        return torch.nn.functional.huber_loss(mu, xt, delta=1.0)

    def _forward(self, X, Y, idx: np.ndarray, train: bool):
        B = len(idx)
        g = self.graph.batch(B, self.device)
        ii = torch.as_tensor(idx, device=self.device)
        kw = {k: v for k, v in g.items() if k != "cell_weight"}
        xt = X[ii]
        kw["params"] = xt
        kw["params_latent"] = xt.repeat_interleave(self.graph.n_latent, dim=0)
        yb = Y[ii].reshape(B * self.n_cells, -1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp):
            pred = (self.net if train else self.model)("f", **kw)
        w = g["cell_weight"][:, None] * self.field_mask.repeat(B, 1)
        err = pred.float() - yb
        if self.loss_kind == "mae":
            per = err.abs()
        elif self.loss_kind == "huber":
            per = torch.nn.functional.huber_loss(pred.float(), yb, reduction="none", delta=self.huber_delta)
        else:
            per = err ** 2
        l_field = (per * w).mean()
        if not train:
            return l_field                                   # best.pt selection: field loss only
        loss, self._parts = l_field, {"field": float(l_field)}
        m = torch.tensor(self.sampler.sample(B), device=self.device) * self.sup[None]
        if self.lam_inv > 0:
            l_inv = self._param_loss(self._g(g, Y[ii], m, True), xt, "nll")
            loss = loss + self.lam_inv * l_inv
            self._parts["inv"] = float(l_inv)
        if self.lam_cyc > 0:
            mc = m if self.cycle_mask == "sampled" else self.sup[None].expand(B, -1, -1)
            yp = pred.float().reshape(B, self.n_cells, -1)
            if not self.g_grad:
                for p in self.model.inverse_model.parameters():
                    p.requires_grad_(False)
            l_cyc = self._param_loss(self._g(g, yp, mc, True), xt, self.cyc_loss)
            if not self.g_grad:
                for p in self.model.inverse_model.parameters():
                    p.requires_grad_(True)
            loss = loss + self.lam_cyc * l_cyc
            self._parts["cyc"] = float(l_cyc)
        return loss

    # checkpoints: best.pt = F in the state format; best_inverse.pt = G in the inverse format
    def _export_dict(self, val_loss: float) -> dict:
        if self.rank == 0:
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in self.model.inverse_model.state_dict().items()},
                        **self.inverse_meta, "epoch": self.epoch, "val_loss": val_loss, "epochs": self.epochs,
                        "seed": self.seed}, self.out_dir / "best_inverse.pt")
        return {"state_dict": {k: v.detach().cpu() for k, v in self.model.forward_model.state_dict().items()},
                **self.export_meta, "epoch": self.epoch, "val_loss": val_loss,
                "epochs": self.epochs, "seed": self.seed}


@torch.no_grad()
def cyclical_r2(model: CycleModel, graph: MeshGraph, Xn: np.ndarray, device, batch: int = 16,
                mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """G(F(x)) for standardized inputs Xn (n, P): the recovered means (n, P) and per input
    R2 = 1 - sum (x_rec - x)^2 / sum (x - mean)^2."""
    from solstice.training.evaluate import predict
    model.eval()
    Yp = predict(model.forward_model, graph, Xn, device, batch)                      # (n, cell, F)
    mu, _ = predict_inverse(model.inverse_model, graph, Yp, device, batch, mask)
    r2 = 1 - ((mu - Xn) ** 2).sum(0) / np.maximum(((Xn - Xn.mean(0)) ** 2).sum(0), 1e-12)
    return mu, r2


def run_cycle(cfg: dict, eval_only: bool = False, device_arg: str | None = None) -> dict:
    """Train / evaluate F + G jointly from a YAML config (task: cycle): the data, model,
    graph and train sections of the state task, an `inverse` section with G's class and
    config, `train.cycle` weights, `train.mask` for the sampler, `eval.sets`."""
    from pathlib import Path

    from solstice.models import build_model
    from solstice.training.cli import _fields_spec, _git_hash, _setup_distributed, head_groups
    from solstice.training.data import InputNorm, OutputNorm, engineer_inputs, select_cases, train_val_split
    from solstice.training.evaluate import evaluate, format_metrics, predict

    device, rank, world = _setup_distributed(device_arg)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed + rank)
    out_dir = Path(cfg["out_dir"])
    dcfg, mcfg, icfg, gcfg, tcfg = cfg["data"], cfg["model"], cfg.get("inverse", {}), cfg.get("graph", {}), cfg.get("train", {})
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
    out_norm = OutputNorm(fields, dcfg.get("aux_targets"), transform_kind=str(dcfg.get("output_transform", "standard")),
                          n_quantiles=int(dcfg.get("n_quantiles", 100))).fit(ds, itr)
    Xn, Y = in_norm.transform(raw), out_norm.transform(ds)
    graph = MeshGraph(ds, n_latent=int(gcfg.get("n_latent", 256)), k_nn=int(gcfg.get("k_nn", 6)), seed=seed,
                      target_weight=float(tcfg.get("target_weight", 1.0)),
                      node_features=str(gcfg.get("node_features", "default")),
                      k_enc=int(gcfg.get("k_enc", 1)), k_dec=gcfg.get("k_dec"), multimesh=list(gcfg.get("multimesh") or []))
    obs = ObservationSets(ds)
    base = {"node_features": graph.node_features.shape[1], "param_dim": len(in_norm.names),
            "out_features": len(out_norm.names), "n_cells": graph.n_cells}
    f_cfg = {**base, **mcfg.get("config", {})}
    if mcfg.get("heads"):
        f_cfg["head_index"] = head_groups(out_norm.names, mcfg["heads"])
    g_cfg = {**base, **icfg.get("config", {})}
    F = build_model(mcfg.get("class", "gnn"), f_cfg)
    G = build_model(icfg.get("class", "gnn_inverse"), g_cfg)
    model = CycleModel(F, G)
    common = {**in_norm.to_dict(), **out_norm.to_dict(), "n_latent": graph.n_latent, "k_nn": int(gcfg.get("k_nn", 6)),
              "node_features": graph.node_feature_kind, **graph.graph_extra, "train_store": str(dcfg["train_store"]),
              "code_git": _git_hash(), "train_config": cfg}
    export_meta = {"model_class": mcfg.get("class", "gnn"), "config": f_cfg, "cycle": dict(tcfg.get("cycle") or {}), **common}
    inverse_meta = {"model_class": icfg.get("class", "gnn_inverse"), "task": "inverse", "config": g_cfg, **common}
    if rank == 0:
        print(f"cycle: store {dcfg['train_store']}: {len(idx)} selected, {len(itr)} train / {len(ival)} val; "
              f"inputs {in_norm.names}; outputs {out_norm.names}; F {sum(p.numel() for p in F.parameters()):,} "
              f"G {sum(p.numel() for p in G.parameters()):,} parameters; cycle {tcfg.get('cycle')}; device {device} "
              f"({time.time() - t0:.0f} s)", flush=True)
    result = {}
    if eval_only:
        model.load_state_dict(_load_weights(str(out_dir / "best.pt")))
        model.inverse_model.load_state_dict(_load_weights(str(out_dir / "best_inverse.pt")))
        model.to(device)
    else:
        trainer = CycleTrainer(model, graph, Xn[itr], Y[itr], Xn[ival], Y[ival], tcfg, out_dir, device,
                               export_meta, rank=rank, world_size=world, seed=seed,
                               field_mask=out_norm.mask, field_names=out_norm.names, obs=obs, inverse_meta=inverse_meta)
        result["train"] = trainer.train()
        model = trainer.model
        if rank == 0:        # G at the last epoch (F is reloaded from best.pt by Trainer.train)
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.inverse_model.state_dict().items()},
                        **inverse_meta, "epoch": trainer.epoch, "epochs": trainer.epochs, "seed": seed},
                       out_dir / "last_inverse.pt")
    if rank != 0 or not (out_dir / "best.pt").exists():
        return result
    if "train" in result and result["train"]["epochs_done"] < trainer.epochs:
        return result
    batch = int(tcfg.get("batch", 32))
    sets = eval_sets(obs, out_norm.names, cfg.get("eval", {}).get("sets"))
    metrics = {"val": evaluate(ds, ival, out_norm, predict(model.forward_model, graph, Xn[ival], device, batch), Y[ival]),
               "best_epoch": int(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False).get("epoch", -1))}
    print(f"\n== forward, validation ({len(ival)} cases), best epoch {metrics['best_epoch']}\n{format_metrics(metrics['val'])}")
    dt = xr.open_dataset(dcfg["test_store"]) if dcfg.get("test_store") else None
    if dt is not None:
        it = select_cases(dt, dcfg.get("qc", "qc_pass"), dcfg.get("exclude_regimes"), dcfg.get("max_te"))
        Xt, Yt = in_norm.transform(engineer_inputs(dt)), out_norm.transform(dt)
        metrics["test"] = evaluate(dt, it, out_norm, predict(model.forward_model, graph, Xt[it], device, batch), Yt[it])
        print(f"\n== forward, test ({len(it)} cases)\n{format_metrics(metrics['test'])}")
    # G at F's best epoch (best_inverse.pt) and at the last epoch (last_inverse.pt)
    for tag, fn in (("inverse", "best_inverse.pt"), ("inverse_last", "last_inverse.pt")):
        if not (out_dir / fn).exists():
            continue
        model.inverse_model.load_state_dict(_load_weights(str(out_dir / fn)))
        metrics[tag] = {"val": {}, "test": {}, "cyclical_r2": {}}
        for label, m in sets.items():
            mu, sd = predict_inverse(model.inverse_model, graph, Y[ival], device, batch, m)
            metrics[tag]["val"][label] = evaluate_inverse(Xn[ival], mu, sd, in_norm)
        if dt is None:
            continue
        for label, m in sets.items():
            mu, sd = predict_inverse(model.inverse_model, graph, Yt[it], device, batch, m)
            metrics[tag]["test"][label] = evaluate_inverse(Xt[it], mu, sd, in_norm)
            metrics[tag]["test"][label].update(mu=mu.tolist(), std=sd.tolist(), cases=[str(c) for c in dt["case"].values[it]])
            print(f" [{tag} G ({fn}), test, {label}]\n{format_inverse(metrics[tag]['test'][label])}")
            _, r2 = cyclical_r2(model, graph, Xt[it], device, batch, m)
            metrics[tag]["cyclical_r2"][label] = dict(zip(in_norm.names, map(float, r2)))
            print(f" [{tag}: cyclical R2 G(F(x)), test, {label}] " + "  ".join(f"{n} {v:.3f}" for n, v in metrics[tag]["cyclical_r2"][label].items())
                  + f"  mean {float(np.mean(r2)):.3f}")
    metrics.update(result)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    return metrics
