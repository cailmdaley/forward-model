# `population_mirror`: end-to-end `narcissus.population` to UNIONS 3×2pt & 3D full-shape

## What it does

`population_mirror` bridges the UNIONS DR6-tuned multi-band population model (`narcissus.population`) to clustered 3×2pt lightcones (`narcissus.galaxies`, `narcissus.wsys`, `narcissus.spectra`) and 3D full-shape forecasts (`narcissus.fullshape`):

- **`differentiable_photoz`**: exact JAX-differentiable Bayesian template-fitting photo-$z$ on `SedTables`, returning smooth `(z_phot, sigma_z, odds, p_z)`.
- **`differentiable_magnification_alpha`**: exact forward-mode JAX autodiff (`jax.jacfwd`) of tomographic magnification response $\alpha_{\rm mag}(z) = \frac{1}{2} d\ln N/d\kappa$ through `population.observe()` and `frostz`-like multi-band selection, separating flux magnification, quality-cut SNR response, and size-magnification / GAaP aperture coupling.
- **`spatial_noise_from_unions_sp`**: maps real UNIONS NSIDE=1024 multi-band survey-property maps (`depth_{u,g,r,i,z}`, `seeing_T`, `ebv_dust`) into per-object `NoiseModel` and Galactic extinction arrays.
- **`summarize_population_splits_and_stars` & `linear_fisher_bias`**: strictly mock-based propagation of size-split blue/red intrinsic alignments and unrejected Pickles-star contamination into UNIONS 3×2pt and joint 3×2pt + 3D `narcissus.fullshape` $P_\ell(k)$ Fisher forecasts.

## Use it

```python
import jax
from narcissus import population as pop, population_mirror as pm

tables = pop.sed_tables(pm.UNIONS_BANDS)
z_grid, templates = pm.build_sed_mixture_grid(tables)
params = pop.default_params()
field = pop.sample_population(params, tables, area=1.0, key=jax.random.key(0),
                              mag_limit=23.2, band="panstarrs-i")
gal = field.object_type == 0
resp = pm.differentiable_magnification_alpha(
    field.flux[gal], field.hlr[gal], jax.random.key(1),
    pm.unions_default_noise(), z_grid, templates, pm.FrostzSelectionParams(),
)
```

## Checked against

- Unit and gradient checks (`tests/test_population_mirror.py`): JAX autodiff gradients of `differentiable_photoz` and `differentiable_magnification_alpha` match central finite differences to $< 10^{-3}$ relative; spatial noise scaling and linear Fisher recovery match analytic expectations.
- End-to-end validation (`scripts/validate_unions_population_to_3x2pt.py`, `results/unions_population_to_3x2pt_mirror.json`): strictly mock-based validation of differentiable $\alpha_{\rm mag}(z)$, real UNIONS multi-band depth-coupled `w_sys` closure on clustered lightcones, and size-split IA / Pickles-star forecasts.

## Limits

- Uses a 9-mixture Blanton & Roweis template basis for differentiable photo-$z$ rather than the full `frostz` neural/MDN ensemble; trends in $\sigma_z$ depth-coupling and $\alpha_{\rm mag}$ are physically faithful, while exact production calibration requires running the target photo-$z$ code.
- Strictly mock-based: never reads or plots real galaxy shear catalogues.
