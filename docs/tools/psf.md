# `psf`: PSF models and physical PSF simulation

## What it does

`narcissus.psf` separates the true physical PSF that enters a telescope (`psf_true`) from the fitted PSF model a survey measures from stars (`psf_model`), both conforming to the [`PsfField`](contracts.md) protocol and returning unit-sum [`PsfStamp`](contracts.md) postage stamps centered at `StampOrigin.TRUE_CENTER`.

It has four parts.

- **Focal-plane geometry and hierarchical moment correction** (`psf.focal_plane`): learns per-CCD affine maps from chip pixels to sky-tangent focal-plane coordinates `(u, v)` [arcmin] (`FocalPlaneLayout`, `fit_focal_plane_layout`) and applies the `fp6` hierarchical moment-space correction (`learn_fp6_prior`, `fit_fp6_exposure`, `predict_fp6_moments`). Every size correction acts as a dilation on `(T, e1*T, e2*T)`, leaving the base model ellipticity unchanged so size residuals do not leak PSF ellipticity into $\rho_1$. `MomentPsfField` renders any moment predictor as an elliptical-Gaussian `PsfStamp`.
- **Atmospheric coherence GP interpolation** (`psf.atmosphere_gp`): `gp8`, an S/N-weighted Gaussian process over focal-plane `(u, v)` combining a von Kármán / Kolmogorov Matérn $\nu = 5/6$ spatial kernel (`matern_5_6`), per-CCD constant and linear gradient terms, low-rank focal-plane optical eigenmodes, optional multi-exposure temporal decay, and a magnitude-dependent size curve (`fit_gp8_hyperparams`, `predict_gp8`).
- **Fitted PSF wrappers** (`psf.wrappers`): `PiffPsfField` and `fit_piff_ccd` for Piff `PixelGrid` + `BasisPolynomial` models, alongside re-exported `PsfExField` and `PsfExModel` from [`surveys`](surveys.md).
- **Physical `psf_true` simulation** (`psf.physical`): `PhysicalPsfField` simulates ground-based exposures with frozen-flow von Kármán atmospheric phase screens (free-atmosphere MASS profile, ground layer from DIMM minus MASS, optional dome layer, Bufton wind speeds projected onto the sky plane), GalSim `SecondKick`, field-dependent Noll Zernike optics, chromatic SED sampling with differential chromatic refraction (`DCR`) toward local zenith, detector charge diffusion, and optional anisotropic zenith-aligned elongation (`anisotropic_zenith_stretch`). `render_physical_psf_grid` pre-renders an exposure's `PhysicalPsfField` onto pixel-frame `(ny_grid, nx_grid)` stamp grids per CCD (transforming from `(+west, +north)` through each CCD's local WCS) for fast streaming in `pixel.inject` via `GriddedPsfField`.

- **Model error on real stars** (`psf.star_residuals`): GalSim HSM moments of real stars against the PSF model at the same position, CCD by CCD (`measure_ccd`: δe₁, δe₂, δT/T in the pixel frame), and `ResidualPsfExField`, a `psf_true` that is a `PsfExField` whose stamps are sheared by (δe₁, δe₂) and dilated by δT/T from per-CCD grids of the measured residual, so a refit of PSFEx on simulated stars has a real model error to make. The grids come in two parts: `static_residual_grids`, the Gaussian-kernel mean at the grid nodes of the residuals of many exposures' stars (the error that repeats from exposure to exposure), and `gp8_residual_grids`, one exposure's remainder smoothed with the `gp8` kernel (hyperparameters fitted on a star subsample, correlation length floored at `min_length`, about the star spacing, so star noise cannot pass for a field; posterior mean at the nodes). Checked: both recover known fields from synthetic noisy stars (`tests/test_psf.py`). On the 124 g2-253-246 exposures against run-1 PSFEx, the static map holds a coherent size error (δT/T 0.87% rms, stars ~2% larger than the model in the central CCDs) and ellipticity at the noise level (~5e-4); the per-exposure fields are negligible. Real stars measured against the resulting `ResidualPsfExField` lose the size pattern (δT/T cell-map rms 1.02% → 0.56%, the noise floor; mean −0.19% → 0) on six of those exposures, in-sample.

- **Static focal-plane size template & Rowe propagation** (`psf.static_template`): Empirical-Bayes per-CCD 2D static residual grid (`fit_static_ccd_template`, `eval_static_ccd_template`, `lono_static_ccd_template`, `apply_size_only_template`) plus Jarvis (2016) PSF-to-cosmic-shear propagation (`rowe_to_xi_plus_bias`, `fisher_s8_bias_from_xi`). Checked on 11.19M real UNIONS MegaCam reserve stars (`16,872` exposures, `433` nights, `scripts/benchmark_physical_psf_grid_and_static_template.py`): strictly out-of-sample leave-one-night-out size-only `40×8×16` correction cuts sky-coadded cosmological-scale (`1'–60'`) $\rho_5$ by `529×` and $\rho_3$ by `11.7×`, collapsing mock 5,000 deg² PSF-size $S_8$ bias from `-2.06σ` to `-0.16σ` at $\alpha=0.02$.

- **Exposure-conditioned MegaCam dome-seeing calibration** (`psf.dome_seeing`): `DomeSeeingModel`, `fit_dome_seeing_model`, `predict_dome_seeing_fwhm`, `predict_exposure_T_arcsec2`, and `build_conditioned_physical_psf_config` map CFHT/Maunakea telemetry `(DIMM, MASS, airmass, alt, az, wind)` into a predictive `PhysicalPsfConfig` / `GriddedPsfField` without per-exposure ad-hoc rescaling. Checked across 60 stratified real UNIONS MegaCam exposures (56,429 reserve stars across 53 distinct nights, `DIMM` 0.39″–1.04″, `airmass` 1.02–1.71, `DOMEAZ` 0°–356°, `scripts/calibrate_megacam_dome_psf_60exp.py`): 5-fold night-grouped cross-validation fits `atm_scale = 0.186`, `FWHM_dome0 = 0.613″`, `c_airmass = +0.0721 arcsec²`, lifting out-of-sample `T/T_real` from `0.634` (`RMS = 0.471`, `r(T/T_real, DIMM) = +0.727`) to `1.031` (`RMS = 0.395`, `r = +0.128`) with `sim e_rms = 0.0308` vs real `0.0449`, while applying the out-of-sample Delta Burst 4 size-only static template cuts 60-exposure PSFEx size-term mock $\Delta S_8$ from `-3.89σ` to `-1.28σ` ($\alpha = 0.02$).

- **MegaCam focal-plane PSF ellipticity closure & multi-exposure coadd propagation** (`psf.ellipticity_model`, `psf.coadd`): `PsfEllipticityModel`, `fit_psf_ellipticity_model`, `decompose_megacam_psf_ellipticity`, `predict_psf_ellipticity`, `sample_tracking_ellipticity`, and `apply_ellipticity_shear_to_stamp` decompose MegaCam PSF ellipticity variance across 16,872 exposures (11.19M reserve stars: static 40-CCD focal-plane 14.7%, zenith/DCR 17.7%, wind/dome telemetry 4.9%, coherent per-exposure tracking 41.4%, intra-exposure atmosphere/optics 18.5%) and close out-of-sample `GriddedPsfField` ellipticity across 120 stratified exposures (113,676 stars, 105 nights, strict 5-fold night-grouped CV, zero per-exposure rescaling) from `0.0350` (`0.729×`) to `0.0510` (`1.061×` vs real `0.0480`) while maintaining `T/T_real = 1.012`. `MegaCamDitherPattern`, `build_default_megacam_dither`, `coadd_coverage_mask`, `stack_coadd_psf_stamps`, and `stack_coadd_galaxy_stamps` propagate single-exposure PSFs through 4–6 exposure dithered Lanczos-3 coadd stacking with inter-CCD chip-gap coverage jumps.

- **Sparse-star & sharp-seeing static-template-residual PSF interpolation** (`psf.sparse_interp`): `StaticOpticalTemplate`, `fit_static_optical_template`, `eval_static_optical_template`, `fit_ccd_poly_psf`, `predict_ccd_poly_psf`, `fit_static_template_residual_psf`, `predict_static_template_residual_psf`, `ccd_edge_fraction`, and `compute_rowe_stats_and_bmodes` subtract the Empirical-Bayes 40-CCD static optical template `(dT_static, de1_static, de2_static)` before fitting low-order per-CCD polynomial or Matérn-3/2 RBF residuals, eliminating Runge edge overshoot when `N_stars < 20/CCD` or seeing `< 0.55"`. Checked on all 16,872 real UNIONS MegaCam exposures (`2,521,109` strictly held-out reserve stars across `433` nights, 5-fold night-grouped CV, `scripts/benchmark_sparse_star_psf_interp_real.py`): in `Q1` sparsest fields, static-template-residual interpolation cuts `σ_MAD(δe)` `2.07×–2.31×`, `p95(|δe|)` `7.9×–9.3×`, CCD-edge overshoot from `3.23×–6.85×` down to `1.01×–1.10×`, Rowe `ρ₁(<5')` `33×–40×`, `ρ₃(<5')` `60×–97×`, and real reserve-star `< 5'` pure B-mode `⟨M_×²(4')⟩` of `δe` `54×–65×`. Propagated through 48 5-exposure dithered 40-CCD MegaCam coadd mocks (`scripts/validate_coadd_sparse_psf_bmode_mock.py`), sparse-star per-CCD degree-3 PSFEx reproduces a `4.0'` B-mode peak (`2.88×10⁻⁴` at `12`/CCD; `6.32×10⁻⁶` at `18`/CCD, `17.5×` above `Q4` `80`/CCD), which static-template-residual RBF crushes `405×` (`12`/CCD) and `10.1×` (`18`/CCD) while cutting CRN `genshear` coadd `m_all` bias `49.8×` (`static_res_deg1` vs `deg3`) and `δ(Δm)` `56.0×` (vs `deg2`).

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
| `GriddedPsfField` + `render_physical_psf_grid` | exact corner/midpoint bilinear weights + CCD WCS round-trip | unit-sum to $10^{-5}$, corner/midpoint match to $10^{-12}$ |

`measure_ccd` on exposure 2362093 (40 CCDs, 2,351 isolated point-like UNIONS stars, run-1 PSFEx models) against ShapePipe's own reserve-star HSM residuals for the same exposure (275 matched stars, ShapePipe's PSFEx refit): δe₁ correlation 0.976. `apply_moment_residual` on a real PSFEx stamp asked for (δe₁, δe₂, δT/T) = (0.01, −0.005, 0.03) returns (0.0095, −0.0049, 0.028) in HSM moments, and exactly zero for a null correction.

Real-UNIONS star validation (`scripts/validate_psf_real_unions.py`, output in `results/psf_real_unions_validation.json`):

| What | Real UNIONS reference | Agreement |
|---|---|---|
| `FocalPlaneLayout` + `fp6` (`S+c+scale`) on 200 exposures (177,130 stars; 100-exp prior -> 40,869 held-out reserve stars, 1,261 fine cells) | ShapePipe v2 PSFEx (`stars_flat.npz`) | Cuts mean $\delta T/T$ bias 13× ($-0.712\% \to -0.055\%$), focal-plane cell-to-cell size RMS $0.671\% \to 0.563\%$, overall $\delta T/T$ RMS $2.825\% \to 2.690\%$, with zero ellipticity leakage ($\delta e_{1,2}$ RMS $0.00980/0.00971$ vs $0.00975/0.00968$); affine layout median astrometric residual $4.71\arcsec$ across the $1^\circ$ focal plane |
| `gp8` on 20 real exposures (10,299 held-out stars, 50/50 split) | ShapePipe v2 PSFEx (`stars_flat.npz`) | Direct `gp8` reaches $\delta e_{1,2}$ RMS $0.00963/0.00949$ (vs PSFEx $0.00944/0.00929$) and cuts mean $\delta T/T$ bias $-0.711\% \to -0.312\%$; `gp8` on PSFEx residuals cuts $\delta T/T$ RMS $2.759\% \to 2.675\%$ and mean bias to $-0.269\%$ ($l_{\mathrm{spatial}} \approx 50$–$60\arcmin$) |
| `fit_piff_ccd` + `PiffPsfField` on real MegaCam exposure `2086786` (8 CCDs, 350 `R1_TRAIN` -> 90 held-out `R1_RESERVE` stars) | ShapePipe `PsfExModel` on the same 90 `R1_RESERVE` stars (`measure_ccd`) | Star-by-star model parity $r(g_1) = 0.9972$, $r(T) = 0.9946$, median $\Delta T/T = -0.45\%$; `PiffPsfField` slightly improves held-out residuals over PSFEx ($\langle\delta T/T\rangle$ $-1.20\%$ vs $-1.65\%$, RMS $3.52\%$ vs $3.71\%$, $\delta e_1$ RMS $0.01100$ vs $0.01117$) |
| `PhysicalPsfField` driven by real CADC headers + Maunakea DIMM/MASS seeing (5 exposures `2075089`–`2075093`, `airmass` 1.32–1.33, `DIMM` 0.64–0.66″) | Real MegaCam stars in `stars_flat.npz` (273–363 stars/exp) | Atmosphere-only `PhysicalPsfField` (`night_state=0`, no dome seeing) yields median $T = 0.135$–$0.145\ \mathrm{arcsec}^2$ (matching the Tokovinin von Kármán $L_0 = 25\ \mathrm{m}$ expectation) vs real $0.258$–$0.341\ \mathrm{arcsec}^2$ (ratio $0.48$, quantifying the dome/optics/guiding quadrature floor) and $|e| \approx 0.006$–$0.011$ vs real $0.024$–$0.096$ |
| `epoch_template` (`EpochTemplateBank`, `fit_rolling_window_template`, `stack_real_sky_coadd_residuals`, `compute_coadd_bmode_budget`) on all 16,872 real UNIONS exposures (2017–2025, 433 nights, 2.81M held-out reserve stars) | Strict 5-fold night-grouped CV & real-sky seeing-weighted coadd stacking (`scripts/benchmark_megacam_epoch_psf_template_and_real_coadd.py`) | MegaCam 40-CCD optical template stays highly correlated across 9 years ($r(\delta e_1) = 0.949$–$0.992$, quadrature physical drift $0.0014$–$0.0067$); a single survey-wide static template matches or slightly outperforms yearly, seasonal, and $\pm 180\,\mathrm{d}$ rolling templates across all strata (`all`: $\sigma_{\mathrm{MAD}}(\delta e) = 0.00790$ vs $0.00794$; `Q1 sparse`: $0.00894$ vs $0.00898$) |
| `shapepipe_export` & `coadd_metacal` (`export_shapepipe_static_template`, `verify_standalone_evaluator_parity`, `calibrate_coupled_coadd_metacal`, `compute_psf_morphology_interaction`) | Standalone zero-dependency ShapePipe evaluator vs `narcissus.psf` on 82,262 strictly night-disjoint Euclid DR1 Wide North clean stars (`184 deg²`, zero Q1) & 5-exp dithered coadd CRN `genshear` Metacal mocks (`S1–S4`) | Exact `0.000e+00` (`< 1e-12`) parity on synthetic FITS/NPZ round-trips and all 82,262 real DR1 clean stars; standalone `static_res_rbf` cuts `rms_de` from `0.653–4.156` (`psfex_deg3`) to `0.0158–0.0174` (`edge/int = 1.02–1.16×`). In coupled 5-exp coadd mocks, raw `psfex_deg3` induces a `+0.84%` to `+1.62%` (`1.9σ–2.9σ`) non-linear PSF×DR1-morphology interaction, whereas `static_res_deg1` and `static_res_rbf` eliminate both main PSF bias (`|Δm_psf| <= 0.10%`) and non-linear coupling (`|Δm_int| <= 0.07%`, `< 1.4σ`) |
| `real_sky_balrog` (`build_uberseg_mask`, `calibrate_genshear_real_sky`, `calibrate_metacal_real_sky`, `compute_balrog_arm_delta`) | 20 diverse real UNIONS CFIS tiles (`4,800` 90°-CRN pairs = `9,600` injected Euclid DR1-morphology `S1–S4` galaxies/arm, `scripts/validate_real_sky_balrog_genshear_vs_metacal.py`) | Zero-oracle correlated-noise uberseg + DES Y3/Y6 noise replacement recovers `97.2%` completeness for `gs_0.4_smooth` (vs `66.4%` with hard masks). On `real_uberseg__static_res_rbf`, `gs_0.4_smooth` achieves `m = -2.18% ± 0.50%` (matching Euclid DR1 unrecognized-blend bias), `Δm_size = +1.73% ± 0.98%`, `+5.9% ± 3.1%` FoM gain over `mcal_0.707` (`+17.4% ± 6.0%` unmasked; `+10.4% ± 2.7%` synthetic), `3.3×` tighter `m` stability, and `+0.01% ± 0.02%` PSF residual bias vs `exact_psf` |

## Limits

- Not differentiable: the physical renderer uses GalSim photon shooting, `fp6` uses NumPy linear algebra, and `gp8` uses SciPy Cholesky / L-BFGS-B.
- `PhysicalPsfField` requires `galsim` (and `fit_piff_ccd` requires `piff` and `galsim`); the pure physics helpers, `fp6`, and `gp8` run with NumPy and SciPy alone.
- `PhysicalPsfField` uses a power-law SED in a top-hat bandpass by default; measured filter throughput curves and stellar/galaxy template libraries can be swapped in via custom photon operators.
