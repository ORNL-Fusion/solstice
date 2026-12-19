"""Forward metrics of a solstice state model on a test store.

Per field over all cells of the held-out cases, in physical units: MAE, NRMSE = 100 RMSE /
(max - min of the truth), Pearson r, Spearman rho, R2, and the mean per-case Pearson r.

    python examples/unet/metrics.py runs/diiid_unet/seed0/best.pt $SOLSTICE_DATA/solstice_store_diiid_appfpp_v1_test.nc
"""
import argparse
import json

import numpy as np
import xarray as xr
from scipy.stats import pearsonr, spearmanr

from solstice.training.data import engineer_inputs, select_cases
from solstice.training.evaluate import load_export, predict

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("checkpoint")
ap.add_argument("store")
ap.add_argument("--device", default="cuda")
ap.add_argument("--out", default=None, help="write the table as json")
a = ap.parse_args()

ds = xr.open_dataset(a.store)
model, in_norm, out_norm, graph = load_export(a.checkpoint, ds, a.device)
idx = select_cases(ds)
Yn = predict(model, graph, in_norm.transform(engineer_inputs(ds))[idx], a.device)
rows = {}
print(f"{a.checkpoint}: {len(idx)} cases, {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
print(f"{'field':8s} {'MAE':>10s} {'NRMSE %':>8s} {'r':>6s} {'rho':>6s} {'R2':>6s} {'r/case':>7s}")
for j, name in enumerate(out_norm.names):
    if name not in ds:
        continue
    p = out_norm.inverse(Yn[:, :, j], j).astype(np.float64)
    t = ds[name].values[idx].astype(np.float64)
    rmse = float(np.sqrt(((p - t) ** 2).mean()))
    rows[name] = dict(mae=float(np.abs(p - t).mean()), rmse=rmse, nrmse_pct=100 * rmse / float(t.max() - t.min()),
                      pearson=float(pearsonr(p.ravel(), t.ravel())[0]),
                      spearman=float(spearmanr(p.ravel(), t.ravel()).correlation),
                      r2=1 - float(((t - p) ** 2).sum()) / float(((t - t.mean()) ** 2).sum()),
                      persample_pearson=float(np.mean([np.corrcoef(pi, ti)[0, 1] for pi, ti in zip(p, t)])))
    r = rows[name]
    print(f"{name:8s} {r['mae']:10.4g} {r['nrmse_pct']:8.2f} {r['pearson']:6.3f} {r['spearman']:6.3f} "
          f"{r['r2']:6.3f} {r['persample_pearson']:7.3f}")
if a.out:
    json.dump(dict(checkpoint=a.checkpoint, store=a.store, n_cases=int(len(idx)), fields=rows), open(a.out, "w"), indent=1)
