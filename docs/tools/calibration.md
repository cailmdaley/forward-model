# `calibration`: SOM calibration, 3sDir and weak-lensing modes

`narcissus.redshift.calibration` provides array-level JAX tools for calibrating photometric redshift distributions with self-organising maps (SOMs), the method used by KiDS, DES and Euclid.
It covers single-SOM direct calibration (KiDS, UNIONS) and the two-SOM deep-to-wide transfer of DES SOMPZ and Euclid, with DES's noise-aware asinh flux metric and a soft assignment through which derivatives with respect to zero-points and selection pass.
`sample_3sdir_nz` draws three-step Dirichlet (3sDir) realisations of $n(z)$ that separate sample variance from shot noise, and `fit_nz_modes` compresses such an ensemble into the few modes that matter for a cosmic-shear likelihood.

## Usage

```python
from narcissus.redshift import calibration as rz

som = rz.train_som(features, (32, 32), metric="euclidean", epochs=60, key=key)
probs = rz.assign_som(som, wide_features, soft=True, temperature=0.5)       # differentiable

two = rz.twosom_calibrate(
    wide_cells, wide_bins, pair_deep_cells, pair_wide_cells, deep_cells, deep_z,
    n_deep=4096, n_wide=1024, n_bins=4,
    wide_weights=wide_w, pair_weights=balrog_w, deep_weights=overlap_w,
    deep_wide_bins=cal_wide_bins, z_edges=z_edges,
)
nz_draws = rz.sample_3sdir_nz(counts_cz, sup, lam_z, two.p_c_given_b, key, n_draws=2000, z_edges=z_edges)
modes = rz.fit_nz_modes(z_mid, nz_draws, metric, threshold=0.01)
```

`direct_calibrate` is the single-SOM path; `metric="asinh"` with `errors=` selects the DES noise-aware metric; `cosmic_shear_metric` builds the Fisher metric that `fit_nz_modes` uses.
The [API reference](../api/redshift.md) lists the rest.

## Validation

| What | Reference | Agreement |
|---|---|---|
| SOM training, grouping and 4-bin $n(z)$ | `sp_validation` (UNIONS) | 100% best-matching-unit and group match; $n(z)$ within 2.22e-15 |
| Asinh metric distance and best-matching unit | DES `sompz_y6` `NoiseSOM` | 1.28e-14 max relative; 100% match |
| Two-SOM transfer matrix and $n(z)$ | DES `sompz_y6` | 1.73e-17 and 7.77e-16 max abs |
| Zero-point derivatives $\partial\langle z\rangle / \partial\delta_{\rm ZP}$ | central finite differences | 1.54e-9 (soft Euclidean), 5.40e-10 (soft asinh) max relative |
| 4-bin mock recovery, weighted and bin-conditioned two-SOM | mock truth | $\Delta\langle z\rangle = (+1.8, -3.5, +4.0, -1.0)\times 10^{-3}$ |
| Patch sample variance on a 16-shell lognormal lightcone | `sample_variance_lambda` | median empirical / theory ratio 0.9903 |

Numbers from `scripts/validate_redshift.py`.

![Validation of two-SOM recovery, 3sDir variance separation, WL-mode compression and zero-point derivatives](../figures/redshift_validation.png)

*Two-SOM calibration tracks the mock truth while dropping the transfer and overlap weights biases every bin high (top left); 3sDir scatter follows its closed form (top right); mode compression matches `sp_validation` (bottom left); autodiff zero-point derivatives match finite differences (bottom right).*

## Limits

- Functions take plain arrays: they do not read survey catalogues or apply survey quality flags.
- Hard assignment has zero gradient; use the soft forms when differentiating.
- Brightness-dependent weights vary within an asinh-metric deep cell: pass `deep_weights` and `deep_wide_bins` to `twosom_calibrate`, or bin means can bias by $0.01$–$0.03$.
- 3sDir treats distinct redshift bins as uncorrelated beyond normalisation, as in Sánchez et al. (2020).
- `cosmic_shear_cls`, used for the mode metric, is a Limber calculation accurate to $< 1\%$ against CAMB for $\ell \ge 30$ with the `cloelib` power spectrum.
- The exact asinh metric is slow on CPU: about 105 core-h for $10^8$ galaxies.
