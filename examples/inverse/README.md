# Inverse through a released state bundle

Observed plasma fields -> the control parameters that produce them, with nothing
retrained: the parameters are optimised through the frozen `pepc-diiid-state-v2`
ensemble (the forward GNN is differentiable in its parameters).

```
optimize.py          fit_params(predictor, observed, cells=..., fields=...) -> InverseResult
                     observation_cells(predictor, "all" | "targets" | "omp" | "omp_sep" | "a+b")
eval_inverse.py      parameter recovery on the held-out cases of a stacked store
inverse_demo.ipynb   one case end to end (inverse, cycle field, OMP / target profiles)
amortised.py         amortised inverse network (`gnn_inverse`) as a warm start or on its own
eval_amortised.py    parameter recovery of the amortised inverse
```

## Method

* Search variable: the standardized inputs, boxed to the training range (+5 %) by a
  sigmoid reparametrisation.
* Objective: mean weighted squared residual between the normalized prediction and the
  normalized observation on the observed cells and fields, plus a small ridge on the
  parameters.
* L-BFGS (or Adam) with random restarts; every ensemble member is inverted
  (`members="each"`): the member mean is the answer, the member spread the error bar.
* Gauss-Newton (Laplace) covariance at each optimum, and the bundle's novelty and
  `use` flags at the recovered parameters.

## Results: `pepc-diiid-state-v2`, 115 held-out DIII-D test cases

Pearson r of recovered vs true input (log10 for core_fueling and puff_D2); 3 starts,
5 members, 17 s per case on one A100.

| observation set | cells | fields | chi | core_fueling | dna | ptot | puff_D2 |
|---|---|---|---|---|---|---|---|
| all cells | 3456 | all 7 | 0.915 | 0.658 | 0.871 | 0.928 | 0.922 |
| target rows + OMP column | 108 | Te, ne | 0.931 | 0.653 | 0.861 | 0.911 | 0.911 |
| all cells, `use` cases only (80 %) | | | 0.958 | 0.670 | 0.923 | 0.960 | 0.970 |
| targets + OMP, `use` cases only (83 %) | | | 0.938 | 0.690 | 0.888 | 0.954 | 0.965 |

`use` = the bundle's is-ok flag at the recovered parameters. Median relative error of
the recovered inputs (all cells / targets + OMP): chi 3.5 / 5.9 %, dna 4.2 / 5.5 %,
ptot 1.6 / 2.4 %, puff_D2 5.6 / 6.6 %, core_fueling 33 / 32 %. Fields re-predicted from
the recovered inputs vs SOLPS (median relative error on the observed cells): Te 1.5 /
3.2 %, ne 1.6 / 2.8 %. Repeated runs differ by up to 0.02 in r. The table was not re-run
after the `--estimator`, `--loss`, `--cell-weights` and `--ratio-prior` options were added.

![recovery, all cells](figures/recovery_all_cells.png)
![recovery, targets + OMP](figures/recovery_targets_omp.png)

* 108 cells of Te and ne (what Langmuir probes and Thomson scattering see) recover the
  inputs as well as the full 2D solution.
* Core fueling is weakly identifiable from the edge fields (r ~ 0.65): it trades
  against the puff in the edge density.
* The mis-recovered cases are those where the forward model itself is wrong, and the
  bundle's `use` flag marks most of them.
* The member spread covers the true value about half the time; the Gauss-Newton std is
  ~3x larger on the failed cases, so it ranks the unreliable inverses.

```
python examples/inverse/eval_inverse.py BUNDLE STORE --cases 0 --starts 3 --observe all
python examples/inverse/eval_inverse.py BUNDLE STORE --cases 0 --starts 3 --observe targets+omp --fields te,ne
```

## Amortised inverse and cycle-consistent training

* `gnn_inverse` (`solstice.models.gnn.inverse`, `task: inverse`): a fields -> parameters
  network on the latent mesh, trained with observation-mask augmentation so one network
  inverts from all cells or from diagnostic cells only.
* `task: cycle` (`solstice.training.cycle`): joint training of the forward model F and
  the inverse G with the loss `L_field + lam_inv L_inv + lam_cyc L_cyc(G(F(p)), p)`.

Five seeds, 2000 epochs, mean over seeds on the 115 test cases:

| lam_cyc | forward R2 (normalized, mean of 7 fields) | cyclical R2 G(F(p)) | G on SOLPS fields, Pearson r |
|---|---|---|---|
| 0   | 0.743 | 0.839 | 0.902 |
| 0.1 | 0.741 | 0.870 | 0.901 |
| 0.5 | 0.747 | 0.936 | 0.898 |

The cycle term raises the self-consistency of the pair at unchanged forward accuracy.
