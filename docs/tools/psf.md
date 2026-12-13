# `psf`: PSF models and physical PSF simulation

## What it does

`narcissus.psf` separates the true physical PSF that enters a telescope (`psf_true`) from the fitted PSF model a survey measures from stars (`psf_model`), both conforming to the [`PsfField`](contracts.md) protocol and returning unit-sum [`PsfStamp`](contracts.md) postage stamps centered at `StampOrigin.TRUE_CENTER`.

It has six parts.

- **Focal-plane geometry and hierarchical moment correction** (`psf.focal_plane`): learns per-CCD affine maps from chip pixels to sky-tangent focal-plane coordinates `(u, v)` [arcmin] (`FocalPlaneLayout`, `fit_focal_plane_layout`) and applies the `fp6` hierarchical moment-space correction (`learn_fp6_prior`, `fit_fp6_exposure`, `predict_fp6_moments`). Every size correction acts as a dilation on `(T, e1*T, e2*T)`, leaving the base model ellipticity unchanged so size residuals do not leak PSF ellipticity into $\rho_1$. `MomentPsfField` renders any moment predictor as an elliptical-Gaussian `PsfStamp`.
- **Static focal-plane residual templates** (`psf.static_template`): fits per-CCD smooth 2D polynomial + Empirical-Bayes-shrunk fine-grid static PSFEx residual templates (`fit_static_psf_template`, `predict_static_psf_template`) with exact zero-leakage Leave-One-Night-Out (`lono_static_psf_predictions`), strictly causal past-only (`causal_static_psf_predictions`), and split-half noise-free coherent variance (`split_half_coherent_variance`) evaluators.
- **Bright-star optical ghost-ring & diffraction-spike stacker** (`psf.bright_star_halo`): strictly star-centred 2D tangent-plane and azimuthal harmonic (`m = 0, 2, 4`, separating `0°/90°` spider-vane diffraction spikes via `cos(4 phi)` from circular ghost rings) stacker (`stack_bright_star_azimuthal`) with spatial jackknife uncertainties.
- **Atmospheric coherence GP interpolation** (`psf.atmosphere_gp`): `gp8`, an S/N-weighted Gaussian process over focal-plane `(u, v)` combining a von Kármán / Kolmogorov Matérn $\nu = 5/6$ spatial kernel (`matern_5_6`), per-CCD constant and linear gradient terms, low-rank focal-plane optical eigenmodes, optional multi-exposure temporal decay, and a magnitude-dependent size curve (`fit_gp8_hyperparams`, `predict_gp8`).
- **Fitted PSF wrappers** (`psf.wrappers`): `PiffPsfField` and `fit_piff_ccd` for Piff `PixelGrid` + `BasisPolynomial` models, alongside re-exported `PsfExField` and `PsfExModel` from [`surveys`](surveys.md).
- **Physical `psf_true` simulation** (`psf.physical`): `PhysicalPsfField` simulates ground-based exposures with frozen-flow von Kármán atmospheric phase screens (free-atmosphere MASS profile, ground layer from DIMM minus MASS, optional dome layer, Bufton wind speeds projected onto the sky plane), GalSim `SecondKick`, field-dependent Noll Zernike optics, chromatic SED sampling with differential chromatic refraction (`DCR`) toward local zenith, detector charge diffusion, and optional anisotropic zenith-aligned elongation (`anisotropic_zenith_stretch`).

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
| `lono_static_psf_predictions` & `causal_static_psf_predictions` | synthetic 2-CCD + UNIONS v2.0.0 16,872 MegaCam exposures (`11.19M` stars, `433` nights) | hits noise floor on synthetic data with zero night-spike leakage; on real MegaCam data removes `93–100%` of static `dT/T` coherent variance (`CohRMS = 0.00840 -> ~0`) and collapses sky-coadded Rowe $|\rho_5|$ by `97.8%` (`45x`) and $|\rho_3|$ by `77.0%` on `1'–60'` |
| `stack_bright_star_azimuthal` | synthetic ghost ring + `cos(4 phi)` spikes & UNIONS v2.0.0 (`84.7M` WL galaxies × `845k` Gaia DR3 `G < 14` stars) | recovers injected ring (`+0.05`) and `cos(4 phi)` spikes (`+0.30`); on real UNIONS detects `-73.5σ` (`G 8–10`) and `-23.0σ` (`G < 8`) N–S/E–W diffraction-spike depletion with strictly null `sin(4 phi)` and random-point controls |

## Limits

- Not differentiable: the physical renderer uses GalSim photon shooting, `fp6` uses NumPy linear algebra, and `gp8` uses SciPy Cholesky / L-BFGS-B.
- `PhysicalPsfField` requires `galsim` (and `fit_piff_ccd` requires `piff` and `galsim`); the pure physics helpers, `fp6`, and `gp8` run with NumPy and SciPy alone.
- `PhysicalPsfField` uses a power-law SED in a top-hat bandpass by default; measured filter throughput curves and stellar/galaxy template libraries can be swapped in via custom photon operators.
