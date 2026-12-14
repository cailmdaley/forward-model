# `wsys` — Multi-band imaging-systematics weights

## What it does

Estimates, diagnoses, and mock-audits per-pixel imaging-systematics weights $w_{\rm sys}$ on HEALPix survey-property maps. It provides:

- `standardize_features`: zero-mean, unit-variance standardization with NaN imputation and outlier clipping.
- `assign_spatial_folds`: coarse HEALPix-patch spatial blocking (e.g. `NSIDE=8`, 7.3° patches) to prevent large-scale clustering leakage between training and validation folds.
- `fit_ridge_wsys`: linear ridge regression baseline.
- `fit_poly_ridge_wsys`: spatially cross-validated degree-2 polynomial + pairwise-interaction ridge regression selected by out-of-fold Poisson deviance.
- `fit_mlp_sysnet_wsys`: spatially cross-validated pure-JAX Poisson-deviance MLP (`sysnet`-style) with L2 weight decay, early stopping, and out-of-fold ensemble predictions.
- `diagnose_property_importance`: ranks which survey-property maps drive pixel-density variance (single-feature $R^2$, standardized slope, drop-one $\Delta R^2$).
- `audit_wsys_over_subtraction`: lognormal HEALPix mock-injection audit measuring pseudo-$C_\ell$ over-subtraction on pure-LSS null mocks and recovery on nonlinear-systematics mocks.

## How to call it

```python
from narcissus import wsys

X, mu, sd = wsys.standardize_features(sp_matrix)
folds = wsys.assign_spatial_folds(pix_ring, nside_in=1024, nside_patch=8, n_folds=5)

diag = wsys.diagnose_property_importance(counts, X, feature_names)
res_lin = wsys.fit_ridge_wsys(counts, X, l2=50.0, completeness=f_comp)
res_poly = wsys.fit_poly_ridge_wsys(counts, X, folds, completeness=f_comp)
res_mlp = wsys.fit_mlp_sysnet_wsys(counts, X, folds, hidden_dims=(32, 16), l2=5e-3, completeness=f_comp)
```

## What it was checked against

- Unit tests (`tests/test_wsys.py`, 3/3 passing in Slurm `30270983`): synthetic Poisson counts with linear, quadratic, and pairwise-interaction survey-property modulations confirm `fit_poly_ridge_wsys` and `fit_mlp_sysnet_wsys` outperform linear ridge in out-of-fold $R^2$ and Poisson deviance, and `diagnose_property_importance` ranks the true driving map first.
- UNIONS `frostz` DeepOpt NSIDE=1024 multi-band `u/g/r/i/z/z2` lognormal mock-injection over-subtraction audit (`audit_wsys_over_subtraction`, 6 pure-LSS null mocks + 6 injected nonlinear-systematics mocks on the 4,923.7 deg² `clean_3b` mask with `NSIDE=8` spatial folds, Slurm `30273738`):
  - Pure-LSS null mocks ($\ell \in [20, 1000]$): `mb_mlp_cv` has **zero over-subtraction** ($\max |\Delta C_\ell / C_\ell| = 1.48\%$, `[+1.48%, +0.50%, +0.21%, +0.17%, +0.10%]`), cleaner than linear `mb_ridge` (`-1.89%`) and `mb_poly2_cv` (`+2.48%`).
  - Injected nonlinear multi-band systematics mocks: `mb_mlp_cv` cuts raw `+14.53%` large-scale contamination to `+3.75%` (`ℓ ∈ [20, 60]`) and `+3.71% → +1.17%` (`ℓ ∈ [120, 250]`).
- Real UNIONS `frostz` DeepOpt clustering (Slurm `30275863` / `30275864`): reduces $w(\theta)$-only $\chi^2/\nu_{\rm eff}$ monotonically from `4.05` (`r`-band ridge) → `2.95` (multi-band ridge) → `2.82` (poly2 spatial-CV) → `2.36` (MLP spatial-CV on 4,924 deg²) → `2.09` (MLP spatial-CV on the uniform 3,907 deg² 5-band footprint).

## Limits

- Operates on pixelated HEALPix maps (`NSIDE=1024`, ~3.4′ resolution); sub-pixel masking and fibre-collision / blending effects below the pixel scale are not captured.
- Out-of-fold spatial CV prevents overfitting to pixel-level clustering, but very aggressive regularisation removal (`l2 -> 0`) or too-small patch sizes (`nside_patch >= 64`) can still absorb large-scale modes; always verify with `audit_wsys_over_subtraction`.
