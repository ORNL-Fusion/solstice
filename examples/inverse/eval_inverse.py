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
"""Parameter recovery on held-out SOLPS cases through a released state bundle.

For every selected case of a stacked store the true fields (restricted to an
observation set) are inverted with examples/inverse/optimize.py and the recovered
control parameters are compared with the store's inputs. Writes

  <out>/cases.csv          per case: true / recovered / member spread / Laplace std per input,
                           throughput and core ratio, misfit at the true parameters and the
                           forward-failure flag (truth fits worse than the answer)
                           (transformed units: log10 for log inputs), misfits, flags, seconds
  <out>/summary.json       per input: Pearson r, Spearman rho, MAE, median relative error, on
                           all cases, on the cases without forward failure and on the use-flagged;
                           cycle error of the fields re-predicted from the recovered inputs
  <out>/recovery.png/.pdf  true vs recovered per input with the member spread as error bar

    python examples/inverse/eval_inverse.py BUNDLE STORE --cases 30 --observe targets+omp \
        --fields te,ne --out examples/inverse/outputs/targets_omp
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimize import InverseResult, fit_params, misfit_at, observation_cells   # noqa: E402

OKABE_ITO = {"blue": "#0072B2", "green": "#009E73", "orange": "#E69F00", "vermillion": "#D55E00",
             "purple": "#CC79A7", "sky": "#56B4E9", "black": "#000000"}
LABEL = {"ptot": r"$P_{\mathrm{tot}}$ (W)", "chi": r"$\chi$ (m$^2$/s)", "dna": r"$D_\perp$ (m$^2$/s)",
         "core_fueling": r"$\log_{10}\,\Gamma_{\mathrm{core}}$", "puff_D2": r"$\log_{10}\,\Gamma_{\mathrm{D_2}}$ (atoms/s)",
         "puff_D": r"$\log_{10}\,\Gamma_{\mathrm{D}}$", "puff_N": r"$\log_{10}\,\Gamma_{\mathrm{N}}$",
         "rmajor": r"$R_0$ (m)", "btor": r"$B_{\mathrm{tor}}$ (T)"}


def plot_style(font_scale=1.0):
    """Figure style of the examples."""
    import matplotlib as mpl
    f = font_scale
    mpl.rcParams.update({"font.family": "serif", "font.size": 10 * f, "axes.labelsize": 10 * f,
                         "legend.fontsize": 9 * f, "xtick.labelsize": 10 * f, "ytick.labelsize": 10 * f,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                         "axes.linewidth": 0.8 * f, "lines.linewidth": 1.3 * f, "savefig.dpi": 300,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def true_inputs(ds, predictor, idx) -> np.ndarray:
    """(n, P) store inputs in the bundle's transformed units (log10 for log inputs)."""
    from solstice.training.data import engineer_inputs
    raw = {k: v[idx] for k, v in engineer_inputs(ds).items()}
    m = predictor.members[0].in_norm
    return m._matrix(raw)


def cycle_error(predictor, params: dict, ds, idx, cells, fields) -> tuple[dict, dict]:
    """Fields re-predicted from the recovered parameters vs the store truth on the
    observed cells: median relative error per field (dex RMSE for log fields), and the
    bundle's per-case uncertainty flags at the recovered parameters (use, confidence)."""
    r = predictor.predict_batch(params, batch=8)
    flags = {"use": r["use"], "confidence": r["confidence"]} if "use" in r else {}
    out = {}
    for f in fields:
        p, t = r["mean"][f][:, cells], ds[f].values[idx][:, cells]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(p - t) / np.abs(t)
        d = {"rel_median": float(np.nanmedian(rel[np.isfinite(rel)]))}
        if predictor.fields[f]:
            pos = (p > 0) & (t > 0)                       # e.g. prad is exactly 0 in some cells
            d["rmse_dex"] = float(np.sqrt(np.mean((np.log10(p[pos]) - np.log10(t[pos])) ** 2)))
        out[f] = d
    return out, flags



DERIVED = ["throughput", "core_ratio"]
LABEL.update({"throughput": r"$\log_{10}\,\Gamma_{\mathrm{tot}}$ (atoms/s)", "core_ratio": r"$\Gamma_{\mathrm{core}}/\Gamma_{\mathrm{tot}}$"})


def recovery_metrics(t: np.ndarray, r: np.ndarray, spread: np.ndarray | None, lap: np.ndarray | None,
                     log: bool) -> dict:
    """Pearson / Spearman / MAE / median relative error of recovered r vs true t (1-D), with
    the member-spread coverage and the median Laplace std when given."""
    from scipy.stats import pearsonr, spearmanr
    if len(t) < 3:
        return {"n": int(len(t))}
    rel = np.abs(10.0 ** r - 10.0 ** t) / np.abs(10.0 ** t) if log else np.abs(r - t) / np.maximum(np.abs(t), 1e-12)
    d = {"n": int(len(t)), "pearson": float(pearsonr(t, r)[0]), "spearman": float(spearmanr(t, r)[0]),
         "r2": float(1 - np.sum((r - t) ** 2) / max(np.sum((t - t.mean()) ** 2), 1e-12)),
         "mae": float(np.mean(np.abs(r - t))), "rel_median": float(np.median(rel)),
         "unit": "dex" if log else "phys", "range": [float(t.min()), float(t.max())]}
    if spread is not None:
        d["member_spread_median"] = float(np.median(spread))
        d["coverage_1std_spread"] = float(np.mean(np.abs(r - t) <= np.maximum(spread, 1e-12)))
    if lap is not None:
        d["laplace_std_median"] = float(np.nanmedian(lap))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle"); ap.add_argument("store")
    ap.add_argument("--cases", type=int, default=30, help="number of store cases (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--observe", default="all", help="observation set, see optimize.observation_cells")
    ap.add_argument("--fields", default="", help="comma list of observed fields (default: all bundle outputs)")
    ap.add_argument("--members", default="each", choices=["each", "joint"])
    ap.add_argument("--estimator", default="mean", choices=["mean", "best", "weighted"],
                    help="how the members' answers are combined (optimize.fit_params)")
    ap.add_argument("--loss", default="sq", choices=["sq", "huber"])
    ap.add_argument("--huber-delta", type=float, default=0.5, help="normalized units")
    ap.add_argument("--cell-weights", default="none", choices=["none", "calibrated"],
                    help="calibrated: inverse-variance weights per field and region from the bundle")
    ap.add_argument("--ratio-prior", type=float, default=0.0, help="weight of the core-ratio prior (0 = off)")
    ap.add_argument("--optimizer", default="lbfgs", choices=["lbfgs", "adam"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--reg", type=float, default=1e-4)
    ap.add_argument("--starts", type=int, default=1, help="random restarts per case (best fit kept)")
    ap.add_argument("--batch", type=int, default=8, help="cases inverted simultaneously")
    ap.add_argument("--fail-ratio", type=float, default=2.0,
                    help="forward failure when misfit(truth) > fail-ratio x misfit(recovered)")
    ap.add_argument("--amortised", nargs="*", default=None, metavar="BEST_PT",
                    help="gnn_inverse checkpoints: warm-start every case from the amortised inverse's mean")
    ap.add_argument("--no-laplace", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="examples/inverse/outputs/run")
    args = ap.parse_args(argv)

    import torch
    import xarray as xr
    from solstice.hub.bundle import StatePredictor
    from solstice.training.data import select_cases

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pred = StatePredictor(args.bundle, device=device)
    ds = xr.open_dataset(args.store)
    idx = select_cases(ds)
    if args.cases and args.cases < len(idx):
        idx = np.sort(np.random.default_rng(args.seed).choice(idx, args.cases, replace=False))
    fields = [f for f in args.fields.split(",") if f] or list(pred.names)
    cells = observation_cells(pred, args.observe)
    X_true = true_inputs(ds, pred, idx)
    cw = None if args.cell_weights == "none" else args.cell_weights
    amo = None
    if args.amortised:
        from amortised import AmortisedInverse
        amo = AmortisedInverse(args.amortised, ds, device)
        print(f"warm start from the amortised inverse ({len(args.amortised)} seeds)", flush=True)
    print(f"{pred.manifest['name']} ({len(pred.members)} members) on {args.store}: {len(idx)} cases; "
          f"observe {args.observe} = {len(cells)} cells x {fields}; estimator {args.estimator}, loss {args.loss}, "
          f"cell weights {args.cell_weights}, ratio prior {args.ratio_prior}; device {device}", flush=True)

    rows, X_rec, X_std, X_lap, fits, fit0s, fit_trues, novs = [], [], [], [], [], [], [], []
    D_rec, D_std = {d: [] for d in DERIVED}, {d: [] for d in DERIVED}
    t0 = time.time()
    for i in range(0, len(idx), args.batch):
        ii = idx[i:i + args.batch]
        obs = {f: ds[f].values[ii] for f in fields}
        init = "mean"
        if amo is not None:
            mu_a, _ = amo.predict(obs, cells=cells, fields=fields)
            init = amo.as_init(mu_a)
        res = fit_params(pred, obs, cells=cells, fields=fields, members=args.members, estimator=args.estimator, init=init,
                         cell_weights=cw, loss=args.loss, huber_delta=args.huber_delta,
                         ratio_prior=args.ratio_prior, optimizer=args.optimizer, steps=args.steps,
                         reg=args.reg, n_starts=args.starts, seed=args.seed, laplace=not args.no_laplace)
        ft = misfit_at(pred, obs, X_true[i:i + len(ii)], cells=cells, fields=fields, cell_weights=cw,
                       loss=args.loss, huber_delta=args.huber_delta)                     # (B, K)
        X_rec.append(res.x_mean); X_std.append(res.x_std); X_lap.append(res.x_laplace_std.mean(1))
        fits.append(res.fit.mean(1)); fit0s.append(res.fit0.mean(1)); fit_trues.append(ft.mean(1))
        novs.append(res.novelty)
        der, der_s = res.derived, res.derived_std
        for d in DERIVED:
            D_rec[d].append(der.get(d, np.full(len(ii), np.nan))); D_std[d].append(der_s.get(d, np.full(len(ii), np.nan)))
        for b, g in enumerate(ii):
            row = {"case": int(g), "case_id": str(ds["case"].values[g]), "fit0": float(res.fit0[b].mean()),
                   "fit": float(res.fit[b].mean()), "fit_true": float(ft[b].mean()),
                   "forward_fail": bool(ft[b].mean() > args.fail_ratio * res.fit[b].mean()),
                   "in_box": bool(res.novelty["in_box"][b]),
                   "novelty_score": float(res.novelty.get("score", [np.nan] * len(ii))[b]),
                   "seconds_per_case": res.seconds / len(ii)}
            for j, n in enumerate(pred.inputs):
                row[f"{n}_true"] = float(X_true[i + b, j]); row[f"{n}_rec"] = float(res.x_mean[b, j])
                row[f"{n}_std"] = float(res.x_std[b, j]); row[f"{n}_laplace"] = float(res.x_laplace_std[b, :, j].mean())
            rows.append(row)
        done = i + len(ii)
        print(f"  {done}/{len(idx)} cases, {time.time() - t0:.0f} s, misfit {np.mean(fits[-1]):.3e} "
              f"(start {np.mean(fit0s[-1]):.3e}, truth {np.mean(fit_trues[-1]):.3e})", flush=True)
    X_rec, X_std, X_lap = np.concatenate(X_rec), np.concatenate(X_std), np.concatenate(X_lap)
    fit_all, fit_true_all = np.concatenate(fits), np.concatenate(fit_trues)
    fail = fit_true_all > args.fail_ratio * fit_all
    log_in = set(pred.transform.get("log_inputs", []))
    inputs = list(pred.inputs)
    params = {n: (10 ** X_rec[:, j] if n in log_in else X_rec[:, j]) for j, n in enumerate(inputs)}
    cycle, flags = cycle_error(pred, params, ds, idx, cells, fields)
    use = np.asarray(flags["use"], bool) if flags else np.ones(len(idx), bool)
    # derived: true from the true inputs, recovered from the estimator
    D_true = InverseResult.derived_of(X_true, inputs)
    D_rec = {d: np.concatenate(v) for d, v in D_rec.items()}; D_std = {d: np.concatenate(v) for d, v in D_std.items()}
    for b, row in enumerate(rows):              # the bundle's is-ok flag at the recovered parameters
        row["use"] = bool(flags["use"][b]) if flags else ""
        row["confidence"] = float(flags["confidence"][b]) if flags else ""
        for d in DERIVED:
            if d in D_true:
                row[f"{d}_true"] = float(D_true[d][b]); row[f"{d}_rec"] = float(D_rec[d][b]); row[f"{d}_std"] = float(D_std[d][b])

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def block(mask: np.ndarray) -> dict:
        o = {}
        for j, n in enumerate(inputs):
            o[n] = recovery_metrics(X_true[mask, j], X_rec[mask, j], X_std[mask, j], X_lap[mask, j], n in log_in)
        for d in DERIVED:
            if d in D_true:
                o[d] = recovery_metrics(D_true[d][mask], D_rec[d][mask], D_std[d][mask], None, d == "throughput")
        return o

    summ = {"bundle": pred.manifest["name"], "store": args.store, "n_cases": int(len(idx)),
            "observe": args.observe, "n_cells": int(len(cells)), "fields": fields, "members": args.members,
            "estimator": args.estimator, "loss": args.loss, "huber_delta": args.huber_delta, "amortised": args.amortised,
            "cell_weights": args.cell_weights, "ratio_prior": args.ratio_prior,
            "optimizer": args.optimizer, "steps": args.steps, "reg": args.reg, "starts": args.starts,
            "misfit_start": float(np.mean(np.concatenate(fit0s))), "misfit_final": float(fit_all.mean()),
            "misfit_truth": float(fit_true_all.mean()), "fail_ratio": args.fail_ratio,
            "n_forward_fail": int(fail.sum()), "forward_fail_cases": [rows[b]["case_id"] for b in np.where(fail)[0]],
            "in_box_fraction": float(np.mean(np.concatenate([n["in_box"] for n in novs]))),
            "use_fraction": float(use.mean()) if flags else None,
            "seconds_per_case": float((time.time() - t0) / len(idx)),
            "inputs": block(np.ones(len(idx), bool)),                  # every case
            "inputs_ok": block(~fail),                                  # without forward-model failures
            "inputs_use_only": block(use),                              # the bundle's is-ok flag
            "inputs_ok_use": block(~fail & use),
            "cycle": cycle}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    # figure: true vs recovered per input and derived quantity; open markers = forward failures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_style()
    panels = inputs + [d for d in DERIVED if d in D_true]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.7), constrained_layout=True)
    for ax, n, letter in zip(np.atleast_1d(axes), panels, "abcdefghij"):
        if n in inputs:
            j = inputs.index(n); t, r, e = X_true[:, j], X_rec[:, j], X_std[:, j]
        else:
            t, r, e = D_true[n], D_rec[n], D_std[n]
        ok = ~fail
        ax.errorbar(t[ok], r[ok], yerr=e[ok], fmt="o", ms=3, color=OKABE_ITO["blue"], ecolor=OKABE_ITO["sky"],
                    elinewidth=0.8, capsize=0)
        if fail.any():
            ax.errorbar(t[fail], r[fail], yerr=e[fail], fmt="o", ms=3, mfc="none", color=OKABE_ITO["vermillion"],
                        ecolor=OKABE_ITO["orange"], elinewidth=0.8, capsize=0)
        lo, hi = min(t.min(), r.min()), max(t.max(), r.max())
        ax.plot([lo, hi], [lo, hi], color=OKABE_ITO["black"], lw=0.8, ls="--")
        s, so = summ["inputs"][n], summ["inputs_ok"][n]
        ax.text(0.04, 0.96, f"({letter}) r = {s['pearson']:.3f}\n      ok: {so.get('pearson', float('nan')):.3f}",
                transform=ax.transAxes, va="top", ha="left")
        ax.set_xlabel("true " + LABEL.get(n, n)); ax.set_ylabel("recovered")
        ax.minorticks_on()
    fig.suptitle(f"{pred.manifest['name']}: inverse from {args.observe} ({len(cells)} cells), fields {','.join(fields)}; "
                 f"open = forward-model failure ({int(fail.sum())})", fontsize=9)
    fig.savefig(out / "recovery.png"); fig.savefig(out / "recovery.pdf")
    print(f"wrote {out}/cases.csv, summary.json, recovery.png/.pdf")
    print(json.dumps({k: v for k, v in summ.items() if k in ("misfit_start", "misfit_final", "misfit_truth",
                                                               "n_forward_fail", "in_box_fraction", "use_fraction",
                                                               "seconds_per_case")}))
    print(f"  {'':13s} {'all':>7s} {'ok':>7s} {'use':>7s} {'ok&use':>7s}   rel.med(all/ok)  spread  laplace  cov1")
    for n in panels:
        s = summ["inputs"][n]
        cols = [summ[k][n].get("pearson", float("nan")) for k in ("inputs", "inputs_ok", "inputs_use_only", "inputs_ok_use")]
        print(f"  {n:13s} " + " ".join(f"{c:7.3f}" for c in cols)
              + f"   {100 * s['rel_median']:5.1f}% / {100 * summ['inputs_ok'][n].get('rel_median', float('nan')):5.1f}%"
              + f"  {s.get('member_spread_median', float('nan')):.3g}  {s.get('laplace_std_median', float('nan')):.3g}"
              + f"  {100 * s.get('coverage_1std_spread', float('nan')):.0f}%")
    for f, c in summ["cycle"].items():
        print(f"  cycle {f:8s} rel.med {100 * c['rel_median']:.1f}%" + (f"  {c['rmse_dex']:.3f} dex" if "rmse_dex" in c else ""))
    return summ


if __name__ == "__main__":
    main()
