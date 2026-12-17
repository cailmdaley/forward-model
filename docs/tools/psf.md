# `psf`: PSF models and physical PSF simulation

## What it does

`narcissus.images.psf` separates the true physical PSF that enters a telescope (`psf_true`) from the fitted PSF model a survey measures from stars (`psf_model`), both conforming to the [`PsfField`](contracts.md) protocol and returning unit-sum [`PsfStamp`](contracts.md) postage stamps centered at `StampOrigin.TRUE_CENTER`.

It has six parts.

- **Focal-plane geometry and hierarchical moment correction** (`psf.focal_plane`): learns per-CCD affine maps from chip pixels to sky-tangent focal-plane coordinates `(u, v)` [arcmin] (`FocalPlaneLayout`, `fit_focal_plane_layout`) and applies the `fp6` hierarchical moment-space correction (`learn_fp6_prior`, `fit_fp6_exposure`, `predict_fp6_moments`). Every size correction acts as a dilation on `(T, e1*T, e2*T)`, leaving the base model ellipticity unchanged so size residuals do not leak PSF ellipticity into $\rho_1$. `MomentPsfField` renders any moment predictor as an elliptical-Gaussian `PsfStamp`.
- **Atmospheric coherence GP interpolation** (`psf.atmosphere_gp`): `gp8`, an S/N-weighted Gaussian process over focal-plane `(u, v)` combining a von Kármán / Kolmogorov Matérn $\nu = 5/6$ spatial kernel (`matern_5_6`), per-CCD constant and linear gradient terms, low-rank focal-plane optical eigenmodes, optional multi-exposure temporal decay, and a magnitude-dependent size curve (`fit_gp8_hyperparams`, `predict_gp8`).
- **Fitted PSF wrappers** (`psf.wrappers`): `PiffPsfField` and `fit_piff_ccd` for Piff `PixelGrid` + `BasisPolynomial` models, alongside re-exported `PsfExField` and `PsfExModel` from [`surveys`](surveys.md).
- **Physical `psf_true` simulation** (`psf.physical`): `PhysicalPsfField` simulates ground-based exposures with frozen-flow von Kármán atmospheric phase screens (free-atmosphere MASS profile, ground layer from DIMM minus MASS, optional dome layer, Bufton wind speeds projected onto the sky plane), GalSim `SecondKick`, field-dependent Noll Zernike optics, chromatic SED sampling with differential chromatic refraction (`DCR`) toward local zenith, detector charge diffusion, optional anisotropic zenith-aligned elongation (`anisotropic_zenith_stretch`), and one shear per exposure (`exposure_ellipticity`) for guiding and tracking errors. `render_physical_psf_grid` pre-renders an exposure's `PhysicalPsfField` onto pixel-frame `(ny_grid, nx_grid)` stamp grids per CCD (transforming from `(+west, +north)` through each CCD's local WCS) for fast streaming in `images.inject` via `GriddedPsfField`.
- **PSF averaged over an object's spectrum** (`psf.chromatic`): a Moffat or Gaussian whose FWHM scales as $(\lambda/\lambda_{\mathrm{ref}})^{-0.2}$ and whose centroid shifts toward the zenith by differential chromatic refraction (DCR). `sed_photon_weights` reduces any spectrum and bandpass (by name from [`population`](population.md), or custom arrays) to a few wavelengths and photon weights; `sed_weighted_psf` sums the profiles into one GalSim object, averaged over several parallactic angles if given; `chromatic_psf_moments` returns the same PSF's unweighted size, centroid shift and ellipticity in closed form. GalSim's own `ChromaticAtmosphere` does the same integral but needs the spectrum and bandpass at draw time; this returns an ordinary profile that any renderer here accepts.
- **Model error on real stars** (`psf.star_residuals`): GalSim HSM moments of real stars against the PSF model at the same position, CCD by CCD (`measure_ccd`: δe₁, δe₂, δT/T in the pixel frame), and `ResidualPsfExField`, a `psf_true` that is a `PsfExField` whose stamps are sheared by (δe₁, δe₂) and dilated by δT/T from per-CCD grids of the measured residual, so a refit of PSFEx on simulated stars has a real model error to make. The grids come in two parts: `static_residual_grids`, the Gaussian-kernel mean at the grid nodes of the residuals of many exposures' stars (the error that repeats from exposure to exposure), and `gp8_residual_grids`, one exposure's remainder smoothed with the `gp8` kernel (hyperparameters fitted on a star subsample, correlation length floored at `min_length`, about the star spacing, so star noise cannot pass for a field; posterior mean at the nodes). Checked: both recover known fields from synthetic noisy stars (`tests/test_psf.py`). On the 124 g2-253-246 exposures against run-1 PSFEx, the static map holds a coherent size error (δT/T 0.87% rms, stars ~2% larger than the model in the central CCDs) and ellipticity at the noise level (~5e-4); the per-exposure fields are negligible. Real stars measured against the resulting `ResidualPsfExField` lose the size pattern (δT/T cell-map rms 1.02% → 0.56%, the noise floor; mean −0.19% → 0) on six of those exposures, in-sample.

## Use it

```python
from narcissus.images.psf import (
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

For the PSF of an object with a given spectrum:

```python
import numpy as np
from narcissus.images.psf import chromatic_psf_moments, sed_photon_weights, sed_weighted_psf

wave_nm = np.linspace(300.0, 1000.0, 701)
lam_nm, weights = sed_photon_weights(wave_nm, wave_nm**-1.0, "cfht_megacam-r", redshift=0.5)
seeing = dict(fwhm_ref_arcsec=0.70, lam_ref_nm=640.0, zenith_deg=35.0)
psf = sed_weighted_psf(lam_nm, weights, **seeing)          # galsim.GSObject
moments = chromatic_psf_moments(lam_nm, weights, **seeing)  # .total_t_rel, .dcr_mean_arcsec, ...
```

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
| `GriddedPsfField` + `render_physical_psf_grid` | exact corner/midpoint bilinear weights + CCD WCS round-trip | unit-sum to $10^{-5}$, corner/midpoint match to $10^{-12}$ |
| `psf.chromatic` | `galsim.ChromaticAtmosphere`, 8 Pickles stars and 5 galaxy templates at $z = 0, 0.5, 1$, 40° from the zenith | size within $5.3\times10^{-5}$ (MegaCam $r$) and $2.8\times10^{-4}$ (LSST $g$), ellipticity within $2.2\times10^{-5}$ and $1.2\times10^{-4}$, centroid within 0.02 mas |
| `PhysicalPsfField` size, with and without a dome layer | GalSim's analytic von Kármán PSF for the same turbulence, 300 s exposures | $T$ 0.9% to 1.1% small from no dome seeing to 0.6″ of it, at the default 0.5 m screen pixels |
| Screen pixel and `kcrit` against size and ellipticity scatter | the same analytic PSF; 60 s exposures on 256 m screens, 8 to 16 seeds | with a fixed `kcrit` the size depends only on the screen's Nyquist frequency over the second-kick split $k_{\rm crit}/r_0$, and reaches the analytic PSF to 2% once that ratio is 2.5; `kcrit=None` holds it there for any pixel (1.8% small at 0.25 m to 0.2% large at 1 m); ellipticity scatter matches 0.1 m screens at 0.25 and 0.35 m, is 20% ± 15% low at 0.5 m and 43% low at 1 m |
| `exposure_ellipticity` | input shear, HSM | slope 0.948; the pixel, which is not sheared, accounts for about 5% of $T$ |

Reproduce with `slurm/run.sh python scripts/validate_psf_chromatic.py` (numbers in `results/psf_chromatic_validation.json`) `scripts/validate_psf_physical.py` (`results/psf_physical_validation.json`, 44 min and 4.6 GB on 16 cores) and `scripts/validate_psf_screen_resolution.py` (`results/psf_screen_resolution.json`, 3 min on 16 cores).

![PSF size against effective wavelength for stars and galaxies, and convergence with the number of wavelengths](../figures/psf_chromatic_validation.png)

*Left: PSF size in MegaCam $r$, 40° from the zenith, relative to the median star. Galaxies whose spectra have breaks or lines in the band fall off the stellar relation, by up to 0.3% in size at the same effective wavelength, so a colour correction trained on stars leaves that residual. Right: error against GalSim for an emission-line galaxy in LSST $g$. Averaging the spectrum inside each wavelength bin converges as $n_\lambda^{-2}$; sampling it at points does not resolve the lines.*

![Size of the PSF with a dome layer, recovered exposure ellipticity, and DCR ellipticity against airmass](../figures/psf_physical.png)

*Left: PSF size against dome seeing. Middle: ellipticity recovered from `exposure_ellipticity`. Right: ellipticity that DCR alone adds in $r$ for a source with $g - i = 0.8$ in 0.65″ DIMM seeing, $-0.012$ at airmass 1.25 and $-0.034$ at 1.8. Errors are over six phase-screen seeds.*

![PSF size against screen resolution, and size and ellipticity scatter with kcrit=None](../figures/psf_screen_resolution.png)

*Left: PSF size over the analytic von Kármán size against the ratio of the screen's Nyquist frequency to the second-kick split, for fixed `kcrit`; the screens lose the turbulence just below the split unless it sits well under their Nyquist frequency. GalSim's default `kcrit=0.2` with 0.5 m pixels sits at 0.5 to 0.7 and gives a PSF 14% to 26% too small. Right: with `kcrit=None` (split at Nyquist / 2.5) the size is right at every pixel; the ellipticity scatter, relative to 0.1 m screens with `kcrit=0.2`, falls once the split moves above the 3.6 m pupil, because the second kick is the same everywhere.*

`measure_ccd` on exposure 2362093 (40 CCDs, 2,351 isolated point-like UNIONS stars, run-1 PSFEx models) against ShapePipe's own reserve-star HSM residuals for the same exposure (275 matched stars, ShapePipe's PSFEx refit): δe₁ correlation 0.976. `apply_moment_residual` on a real PSFEx stamp asked for (δe₁, δe₂, δT/T) = (0.01, −0.005, 0.03) returns (0.0095, −0.0049, 0.028) in HSM moments, and exactly zero for a null correction.

Real-UNIONS star validation (`scripts/validate_psf_real_unions.py`, output in `results/psf_real_unions_validation.json`):

| What | Real UNIONS reference | Agreement |
|---|---|---|
| `FocalPlaneLayout` + `fp6` (`S+c+scale`) on 200 exposures (177,130 stars; 100-exp prior -> 40,869 held-out reserve stars, 1,261 fine cells) | ShapePipe v2 PSFEx (`stars_flat.npz`) | Cuts mean $\delta T/T$ bias 13× ($-0.712\% \to -0.055\%$), focal-plane cell-to-cell size RMS $0.671\% \to 0.563\%$, overall $\delta T/T$ RMS $2.825\% \to 2.690\%$, with zero ellipticity leakage ($\delta e_{1,2}$ RMS $0.00980/0.00971$ vs $0.00975/0.00968$); affine layout median astrometric residual $4.71\arcsec$ across the $1^\circ$ focal plane |
| `gp8` on 20 real exposures (10,299 held-out stars, 50/50 split) | ShapePipe v2 PSFEx (`stars_flat.npz`) | Direct `gp8` reaches $\delta e_{1,2}$ RMS $0.00963/0.00949$ (vs PSFEx $0.00944/0.00929$) and cuts mean $\delta T/T$ bias $-0.711\% \to -0.312\%$; `gp8` on PSFEx residuals cuts $\delta T/T$ RMS $2.759\% \to 2.675\%$ and mean bias to $-0.269\%$ ($l_{\mathrm{spatial}} \approx 50$–$60\arcmin$) |
| `fit_piff_ccd` + `PiffPsfField` on real MegaCam exposure `2086786` (8 CCDs, 350 `R1_TRAIN` -> 90 held-out `R1_RESERVE` stars) | ShapePipe `PsfExModel` on the same 90 `R1_RESERVE` stars (`measure_ccd`) | Star-by-star model parity $r(g_1) = 0.9972$, $r(T) = 0.9946$, median $\Delta T/T = -0.45\%$; `PiffPsfField` slightly improves held-out residuals over PSFEx ($\langle\delta T/T\rangle$ $-1.20\%$ vs $-1.65\%$, RMS $3.52\%$ vs $3.71\%$, $\delta e_1$ RMS $0.01100$ vs $0.01117$) |
| `PhysicalPsfField` driven by real CADC headers + Maunakea DIMM/MASS seeing (5 exposures `2075089`–`2075093`, `airmass` 1.32–1.33, `DIMM` 0.64–0.66″) | Real MegaCam stars in `stars_flat.npz` (273–363 stars/exp) | Atmosphere-only `PhysicalPsfField` (`night_state=0`, no dome seeing) yields median $T = 0.135$–$0.145\ \mathrm{arcsec}^2$ (matching the Tokovinin von Kármán $L_0 = 25\ \mathrm{m}$ expectation) vs real $0.258$–$0.341\ \mathrm{arcsec}^2$ (ratio $0.48$, quantifying the dome/optics/guiding quadrature floor) and $|e| \approx 0.006$–$0.011$ vs real $0.024$–$0.096$ |

## Limits

- Not differentiable: the physical renderer uses GalSim photon shooting, `fp6` uses NumPy linear algebra, and `gp8` uses SciPy Cholesky / L-BFGS-B.
- `PhysicalPsfField` requires `galsim` (and `fit_piff_ccd` requires `piff` and `galsim`); the pure physics helpers, `fp6`, and `gp8` run with NumPy and SciPy alone.
- `PhysicalPsfField` uses a power-law SED in a top-hat bandpass by default; measured filter throughput curves and stellar/galaxy template libraries can be swapped in via custom photon operators.
- `psf.chromatic` is not differentiable. Its closed-form moments are unweighted: adaptive (HSM) moments respond less to a Moffat's wings.
- `PhysicalPsfField` takes dome seeing (`j_dome`) and `exposure_ellipticity` as inputs and has no model that predicts them from telemetry. DCR is already in the render, so an ellipticity fitted to real stars must be what remains after it.
- `screen_scale_m` trades memory against PSF variation: turbulence above the second-kick split $r_0 / (5\,\Delta x)$ (2.5 m at the default 0.5 m pixel and 0.65″ seeing) is the same at every position and in every exposure, so the PSF ellipticity scatter is about 20% low at 0.5 m. Use 0.35 m or finer (twice the memory) when PSF anisotropy and its correlation across the field matter. Passing `kcrit` explicitly brings back the size deficit of a coarse screen; see the figure above.
- The atmosphere-only comparison with real UNIONS stars in the table above was made with 0.5 m screens and `kcrit=0.2`, which make $T$ about 14% too small; with the default it would read about 0.55 instead of 0.48.
