# `psf`: PSF models and physical PSF simulation

## What it does

`narcissus.psf` separates the true physical PSF that enters a telescope (`psf_true`) from the fitted PSF model a survey measures from stars (`psf_model`), both conforming to the [`PsfField`](contracts.md) protocol and returning unit-sum [`PsfStamp`](contracts.md) postage stamps centered at `StampOrigin.TRUE_CENTER`.

It has four parts.

- **Focal-plane geometry and hierarchical moment correction** (`psf.focal_plane`): learns per-CCD affine maps from chip pixels to sky-tangent focal-plane coordinates `(u, v)` [arcmin] (`FocalPlaneLayout`, `fit_focal_plane_layout`) and applies the `fp6` hierarchical moment-space correction (`learn_fp6_prior`, `fit_fp6_exposure`, `predict_fp6_moments`). Every size correction acts as a dilation on `(T, e1*T, e2*T)`, leaving the base model ellipticity unchanged so size residuals do not leak PSF ellipticity into $\rho_1$. `MomentPsfField` renders any moment predictor as an elliptical-Gaussian `PsfStamp`.
- **Atmospheric coherence GP interpolation** (`psf.atmosphere_gp`): `gp8`, an S/N-weighted Gaussian process over focal-plane `(u, v)` combining a von Kármán / Kolmogorov Matérn $\nu = 5/6$ spatial kernel (`matern_5_6`), per-CCD constant and linear gradient terms, low-rank focal-plane optical eigenmodes, optional multi-exposure temporal decay, and a magnitude-dependent size curve (`fit_gp8_hyperparams`, `predict_gp8`).
- **Fitted PSF wrappers** (`psf.wrappers`): `PiffPsfField` and `fit_piff_ccd` for Piff `PixelGrid` + `BasisPolynomial` models, alongside re-exported `PsfExField` and `PsfExModel` from [`surveys`](surveys.md).
- **Physical `psf_true` simulation** (`psf.physical`): `PhysicalPsfField` simulates ground-based exposures with frozen-flow von Kármán atmospheric phase screens (free-atmosphere MASS profile, ground layer from DIMM minus MASS, optional dome layer, Bufton wind speeds projected onto the sky plane), GalSim `SecondKick`, field-dependent Noll Zernike optics, chromatic SED sampling with differential chromatic refraction (`DCR`) toward local zenith, detector charge diffusion, and optional anisotropic zenith-aligned elongation (`anisotropic_zenith_stretch`).

- **Model error on real stars** (`psf.star_residuals`): GalSim HSM moments of real stars against the PSF model at the same position, CCD by CCD (`measure_ccd`: δe₁, δe₂, δT/T in the pixel frame), and `ResidualPsfExField`, a `psf_true` that is a `PsfExField` whose stamps are sheared by (δe₁, δe₂) and dilated by δT/T from per-CCD grids of the measured residual, so a refit of PSFEx on simulated stars has a real model error to make. The grids come in two parts: `static_residual_grids`, the Gaussian-kernel mean at the grid nodes of the residuals of many exposures' stars (the error that repeats from exposure to exposure), and `gp8_residual_grids`, one exposure's remainder smoothed with the `gp8` kernel (hyperparameters fitted on a star subsample, correlation length floored at `min_length`, about the star spacing, so star noise cannot pass for a field; posterior mean at the nodes). Checked: both recover known fields from synthetic noisy stars (`tests/test_psf.py`). On the 124 g2-253-246 exposures against run-1 PSFEx, the static map holds a coherent size error (δT/T 0.87% rms, stars ~2% larger than the model in the central CCDs) and ellipticity at the noise level (~5e-4); the per-exposure fields are negligible. Real stars measured against the resulting `ResidualPsfExField` lose the size pattern (δT/T cell-map rms 1.02% → 0.56%, the noise floor; mean −0.19% → 0) on six of those exposures, in-sample.

## Use it

```python
from narcissus.psf import (
    AtmosphereConfig,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    fit_fp6_exposure,
    predict_fp6_moments,
)

cfg = PhysicalPsfConfig(
    ra0_deg=150.0,
    dec0_deg=30.0,
    site=SiteConfig(),
    atmosphere=AtmosphereConfig(airmass=1.15, dimm_seeing_arcsec=0.65, mass_seeing_arcsec=0.32),
    optics=OpticsConfig(night_state=(0.05, 0.1, -0.05)),
    n_photons=200_000,
    seed=42,
)
psf_true = PhysicalPsfField(cfg)
stamp = psf_true.eval(150.05, 30.02, exp_id=2074309, ccd_id=12, band="cfis_megacam_r", color=1.1)
```

For moment-space `fp6` corrections or `gp8` interpolation, pass star and model moments `[T, e1*T, e2*T]` (or focal-plane `(u, v)` and S/N) directly to `fit_fp6_exposure` / `predict_fp6_moments` or `fit_gp8_hyperparams` / `predict_gp8`.

## Checked against

Unit tests in `tests/test_psf.py` verify the invariants and synthetic recoveries:

| What | Reference | Agreement |
|---|---|---|
| `FocalPlaneLayout.rotate_ellipticity` | forward + inverse round trip | within $10^{-12}$ |
| `fp6_design_matrix` size dilation | ellipticity `M_{1,2} / T` before vs after pure size shift | unchanged to $10^{-12}$ |
| `learn_fp6_prior` + `fit_fp6_exposure` | synthetic 6-exposure +3% size-dilation dataset | residual RMS reduced by $>4\times$ |
| `gp8_kernel` + `fit_gp8_hyperparams` + `predict_gp8` | smooth focal-plane field + magnitude size curve | symmetry to $10^{-12}$, PSD, recovers field and bright-star size offset |
| `cn2_from_seeing` / `r0_from_cn2` | analytic Kolmogorov relation | exact inverse to $10^{-12}$ |
| `sed_beta_from_gi` + `powerlaw_lam_eff` | chromatic sign convention | redder $g - i$ gives larger $\beta$ and longer $\lambda_{\mathrm{eff}}$ |
| `PhysicalPsfField.eval` | GalSim phase-screen photon shooting | satisfies `PsfField` protocol, unit-sum stamp |

`measure_ccd` on exposure 2362093 (40 CCDs, 2,351 isolated point-like UNIONS stars, run-1 PSFEx models) against ShapePipe's own reserve-star HSM residuals for the same exposure (275 matched stars, ShapePipe's PSFEx refit): δe₁ correlation 0.976. `apply_moment_residual` on a real PSFEx stamp asked for (δe₁, δe₂, δT/T) = (0.01, −0.005, 0.03) returns (0.0095, −0.0049, 0.028) in HSM moments, and exactly zero for a null correction.

## Limits

- Not differentiable: the physical renderer uses GalSim photon shooting, `fp6` uses NumPy linear algebra, and `gp8` uses SciPy Cholesky / L-BFGS-B.
- `PhysicalPsfField` requires `galsim` (and `fit_piff_ccd` requires `piff` and `galsim`); the pure physics helpers, `fp6`, and `gp8` run with NumPy and SciPy alone.
- `PhysicalPsfField` uses a power-law SED in a top-hat bandpass by default; measured filter throughput curves and stellar/galaxy template libraries can be swapped in via custom photon operators.
