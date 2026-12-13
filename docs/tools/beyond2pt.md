# `beyond2pt`

## What it does

Pure-JAX, end-to-end differentiable beyond-2pt weak-lensing summary statistics on masked HEALPix maps (via `narcissus.sht`) and 2D flat-sky patches:

- **Multi-scale aperture-mass ($M_{\rm ap}$) / smoothed $\kappa$ peak counts**: compensated Difference-of-Gaussians (`aperture_mass_beam`) or Gaussian filtering, 8-neighbor soft local-maximum weights (`soft_peak_weights`), and difference-of-sigmoids soft histogramming (`soft_peak_counts`).
- **1-pt convergence PDF & central moments**: mean, variance, skewness, excess kurtosis (`one_point_moments`), and soft-binned PDF (`one_point_pdf`) on the exact survey mask.
- **Wavelet / Scattering Transform ($S_1, S_2$)**: spherical dyadic DoG scattering transform (`spherical_scattering_transform`) on masked HEALPix footprints and 2D oriented Morlet scattering transform (`flat_sky_scattering_transform`) on flat-sky patches.
- **Spherical Kaiser–Squires**: differentiable E-mode convergence reconstruction (`shear_to_kappa_e`) and binned pseudo-$C_\ell$ (`pseudo_cl_binned`).
- **Tomographic `nbody` composition & cross-bin beyond-2pt**: `nbody_tomographic_convergence` composes `narcissus.nbody` (2LPT/PM) lightcone shells with `narcissus.lensing.born_source_weights`, NLA intrinsic alignments, baryonic feedback suppression, and a physically correlated foreground overdensity proxy `delta_fg`; `tomographic_beyond2pt_summary` computes all auto+cross $C_\ell^{ij}$, per-bin peaks/PDF/moments/wavelets, plus cross-bin 3rd-order moments and cross-bin wavelet modulus correlations.
- **Differentiable Balrog crowding/blending forward model**: `BalrogCrowdingParams(c_m, c_n)` and `apply_balrog_crowding` apply $C^\infty$-smooth density-coupled multiplicative shear bias and effective source-density/shape-noise modulation (exact identity at `c_m = c_n = 0`), enabling joint forward-modeling and marginalization inside differentiable likelihoods.

## How to call it

```python
import jax
import jax.numpy as jnp
from narcissus import beyond2pt

int_pix, nbrs = beyond2pt.healpix_interior_neighbors(nside, footprint_pixels)
summary = beyond2pt.beyond2pt_summary(
    kappa_map,
    nside=nside,
    lmax=lmax,
    interior_pixels=int_pix,
    neighbor_indices=nbrs,
    mask=mask,
    theta_scales_arcmin=(2.0, 4.0, 8.0, 16.0),
)
# Exact autodiff through 2pt + peaks + 1-pt PDF + moments + scattering transform:
grad_kappa = jax.grad(lambda k: jnp.sum(beyond2pt.beyond2pt_summary(k, ...).as_vector()))(kappa_map)
```

## What it was checked against

- `tests/test_beyond2pt.py`:
  - `soft_histogram` and `soft_peak_counts` converge to exact `np.histogram` and `hard_peak_counts` as `temperature, bandwidth -> 1e-3`.
  - Float64 `jax.grad` agrees with central finite differences to `< 1e-5` across `soft_histogram`, `soft_peak_counts`, `one_point_moments`, `one_point_pdf`, `spherical_scattering_transform`, `flat_sky_scattering_transform`, and full `beyond2pt_summary`.
  - `shear_to_kappa_e` round-trips band-limited `kappa -> shear -> kappa_e` to `< 1e-4`.
  - Matched-variance lognormal fields show positive skewness and distinct non-Gaussian signatures relative to Gaussian fields.
- `scripts/validate_unions_beyond2pt_audit.py`: strictly blinded UNIONS v2.0.0 (`nside=1024`, `5,386 deg²`) mock Fisher + systematics stress test comparing 2pt vs peaks vs 1-pt PDF vs wavelets.

## Limits

- Soft peak counts and soft histograms trade a small smoothing bias (controlled by `temperature` and `bandwidth`) for smooth gradients; for unbiased likelihoods, apply the exact same differentiable operator to both mocks and forward-model predictions.
- `healpix_interior_neighbors` discards mask-edge pixels with fewer than 8 in-footprint neighbors to avoid boundary artefacts in peak counts.
