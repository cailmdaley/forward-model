# `calibration`: SOM calibration, 3sDir, and weak-lensing modes

`narcissus.redshift.calibration` calibrates photometric redshift distributions with self-organizing maps (SOMs), the method that KiDS, DES, and Euclid use; its functions work on plain JAX arrays.
It implements single-SOM direct calibration (KiDS, UNIONS) and the two-SOM deep-to-wide transfer of DES SOMPZ and Euclid.
It includes DES's noise-aware asinh flux metric, and a soft assignment that you can differentiate with respect to zero-points and selection.
`sample_3sdir_nz` draws three-step Dirichlet (3sDir) realizations of $n(z)$ that separate sample variance from shot noise.
`fit_nz_modes` compresses such an ensemble into the few modes that matter for a cosmic-shear likelihood.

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

For single-SOM calibration, use `direct_calibrate`.
To select the DES noise-aware metric, pass `metric="asinh"` with `errors=`.
`cosmic_shear_metric` builds the Fisher metric that `fit_nz_modes` uses.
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

We computed the numbers with `validation/validate_redshift.py`.

![Validation of two-SOM recovery, 3sDir variance separation, WL-mode compression and zero-point derivatives](../figures/redshift_validation.png)

*Two-SOM calibration tracks the mock truth, and dropping the transfer and overlap weights biases every bin high (top left); 3sDir scatter follows its closed form (top right); mode compression matches `sp_validation` (bottom left); autodiff zero-point derivatives match finite differences (bottom right).*

## Limitations

- The functions take plain arrays: they don't read survey catalogs or apply survey quality flags.
- Hard assignment has zero gradient; when you differentiate, use the soft forms.
- Brightness-dependent weights vary within an asinh-metric deep cell. Pass `deep_weights` and `deep_wide_bins` to `twosom_calibrate`; without them, bin means can be biased by $0.01$–$0.03$.
- `sample_3sdir_nz` treats distinct redshift bins as uncorrelated beyond normalization, as in Sánchez et al. (2020).
- `cosmic_shear_cls`, which the mode metric uses, is a Limber calculation; with the `cloelib` power spectrum it agrees with CAMB to $< 1\%$ for $\ell \ge 30$.
- The exact asinh metric is slow on CPU: about 105 core-h for $10^8$ galaxies.
