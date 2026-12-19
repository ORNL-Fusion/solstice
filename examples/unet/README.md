# Conditional U-Net state model (`unet`)

A FiLM-conditioned U-Net (`solstice.models.unet`, arXiv:2607.21407) for stores on a
structured mesh: the control parameters enter through FiLM at every level and the fields
are predicted on the (ny, nx) image of the mesh. It trains and evaluates like the GNN;
select it in a state-model config with

```yaml
model:
  class: unet
  config: {base: 48, depth: 3, film_hidden: 128}    # 4.8 M parameters
```

```
solstice-train --config CONFIG --set out_dir=runs/diiid_unet/seed0
python examples/unet/metrics.py runs/diiid_unet/seed0/best.pt TEST_STORE
```

## Results: DIII-D L-mode, 115 held-out test cases

All cells, physical units: MAE, NRMSE (% of the range), Pearson r. unet: one seed, 400
epochs (7 min on an A100); GNN: seed 0 of the 2000-epoch recipe. "4 fields": te, ti, ne, ua with log / standardized targets and Huber
loss; "7 fields": the fields, quantile transform and MAE loss of `pepc-diiid-state-v2`.

| field | unet, 4 fields | unet, 7 fields | GNN, 7 fields |
|---|---|---|---|
| Te [eV]   | 11.64, 1.48, 0.991   | 14.45, 1.56, 0.990   | 13.52, 1.58, 0.990 |
| Ti [eV]   | 15.39, 1.64, 0.991   | 17.45, 1.73, 0.989   | 17.00, 1.79, 0.988 |
| ne [m^-3] | 2.53e18, 0.56, 0.988 | 2.40e18, 0.54, 0.989 | 2.30e18, 0.54, 0.989 |
| ua [m/s]  | 951, 2.50, 0.977     | 932, 2.37, 0.980     | 884, 2.37, 0.980 |

Normalized R2 on the test store, mean of the seven fields: unet 0.773 (one seed), GNN 0.743
(mean of five seeds).
