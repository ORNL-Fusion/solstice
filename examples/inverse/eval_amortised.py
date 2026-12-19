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
"""Parameter recovery of the amortised inverse (seed ensemble of gnn_inverse checkpoints)
on the held-out cases, in the format of eval_inverse.py (cases.csv, summary.json, recovery
figure).

    python examples/inverse/eval_amortised.py STORE runs/diiid_inverse/seed*/best.pt \
        --bundle BUNDLE --observe targets+omp --fields te,ne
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
from amortised import AmortisedInverse                       # noqa: E402
from eval_inverse import DERIVED, LABEL, OKABE_ITO, plot_style, recovery_metrics   # noqa: E402
from optimize import InverseResult                           # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("store"); ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--observe", default="all")
    ap.add_argument("--fields", default="")
    ap.add_argument("--bundle", required=True,
                    help="state bundle directory, for the observation-cell sets and the use flag at the recovered parameters")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="examples/inverse/outputs/amortised")
    args = ap.parse_args(argv)

    import torch
    import xarray as xr
    from solstice.hub.bundle import StatePredictor
    from solstice.training.data import engineer_inputs, select_cases
    from optimize import observation_cells

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = xr.open_dataset(args.store)
    idx = select_cases(ds)
    pred = StatePredictor(args.bundle, device=device)
    cells = observation_cells(pred, args.observe)
    amo = AmortisedInverse(args.checkpoints, ds, device)
    fields = [f for f in args.fields.split(",") if f] or list(amo.names)
    t0 = time.time()
    obs = {f: ds[f].values[idx] for f in fields}
    mu, sd = amo.predict(obs, cells=cells, fields=fields, batch=args.batch)
    secs = time.time() - t0
    raw = {k: v[idx] for k, v in engineer_inputs(ds).items()}
    X_true = amo.in_norm._matrix(raw)
    inputs = amo.inputs
    print(f"amortised inverse, {len(args.checkpoints)} seeds, {len(idx)} cases, observe {args.observe} "
          f"({len(cells)} cells) x {fields}: {secs:.1f} s total ({1e3 * secs / len(idx):.1f} ms/case)")
    params = amo.as_init(mu)
    r = pred.predict_batch(params, batch=8)
    use = np.asarray(r["use"], bool) if "use" in r else np.ones(len(idx), bool)
    D_true, D_rec = InverseResult.derived_of(X_true, inputs), InverseResult.derived_of(mu, inputs)
    rows = []
    for b, g in enumerate(idx):
        row = {"case": int(g), "case_id": str(ds["case"].values[g]), "fit": np.nan, "fit_true": np.nan,
               "forward_fail": False, "seconds_per_case": secs / len(idx)}
        for j, n in enumerate(inputs):
            row[f"{n}_true"] = float(X_true[b, j]); row[f"{n}_rec"] = float(mu[b, j]); row[f"{n}_std"] = float(sd[b, j])
        for d in DERIVED:
            if d in D_true:
                row[f"{d}_true"] = float(D_true[d][b]); row[f"{d}_rec"] = float(D_rec[d][b])
        row["use"] = bool(use[b]); row["confidence"] = float(r["confidence"][b]) if "confidence" in r else ""
        rows.append(row)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def block(mask):
        o = {n: recovery_metrics(X_true[mask, j], mu[mask, j], sd[mask, j], None, n in amo.log_inputs) for j, n in enumerate(inputs)}
        for d in DERIVED:
            if d in D_true:
                o[d] = recovery_metrics(D_true[d][mask], D_rec[d][mask], None, None, d == "throughput")
        return o

    summ = {"method": "amortised", "checkpoints": args.checkpoints, "store": args.store, "n_cases": int(len(idx)),
            "observe": args.observe, "n_cells": int(len(cells)), "fields": fields, "estimator": "ensemble-mean",
            "loss": "nll", "cell_weights": "none", "ratio_prior": 0.0, "n_forward_fail": 0,
            "use_fraction": float(use.mean()), "seconds_per_case": secs / len(idx),
            "inputs": block(np.ones(len(idx), bool)), "inputs_ok": block(np.ones(len(idx), bool)),
            "inputs_use_only": block(use), "inputs_ok_use": block(use)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_style()
    panels = inputs + [d for d in DERIVED if d in D_true]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.7), constrained_layout=True)
    for ax, n, letter in zip(np.atleast_1d(axes), panels, "abcdefghij"):
        if n in inputs:
            j = inputs.index(n); t, rr, e = X_true[:, j], mu[:, j], sd[:, j]
        else:
            t, rr, e = D_true[n], D_rec[n], None
        ax.errorbar(t, rr, yerr=e, fmt="o", ms=3, color=OKABE_ITO["green"], ecolor=OKABE_ITO["sky"], elinewidth=0.8, capsize=0)
        lo, hi = min(t.min(), rr.min()), max(t.max(), rr.max())
        ax.plot([lo, hi], [lo, hi], color=OKABE_ITO["black"], lw=0.8, ls="--")
        ax.text(0.04, 0.96, f"({letter}) r = {summ['inputs'][n]['pearson']:.3f}", transform=ax.transAxes, va="top", ha="left")
        ax.set_xlabel("true " + LABEL.get(n, n)); ax.set_ylabel("recovered"); ax.minorticks_on()
    fig.suptitle(f"amortised inverse ({len(args.checkpoints)} seeds) from {args.observe} ({len(cells)} cells), fields {','.join(fields)}", fontsize=9)
    fig.savefig(out / "recovery.png"); fig.savefig(out / "recovery.pdf")
    print(f"wrote {out}")
    for n in panels:
        s, su = summ["inputs"][n], summ["inputs_use_only"][n]
        print(f"  {n:13s} r {s['pearson']:.3f} rho {s['spearman']:.3f} rel.med {100 * s['rel_median']:.1f}%"
              + (f"  cov1 {100 * s['coverage_1std_spread']:.0f}%" if "coverage_1std_spread" in s else "")
              + f"  | use-only r {su['pearson']:.3f}")


if __name__ == "__main__":
    main()
