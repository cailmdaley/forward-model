# `psf`: PSF models, physical PSF oracle, and closure benchmark

`narcissus.images.psf` separates the true point-spread function (PSF) of an exposure (`psf_true`) from the model fitted to stars (`psf_model`).
Both implement [`PsfField`](contracts.md) and return unit-sum stamps.
`PhysicalPsfField` simulates ground-based exposures in GalSim from frozen-flow von Kármán phase screens, Zernike optics, per-CCD height offsets and tilts, 0.5% chip non-flatness along the 4612-pixel axis, two-timescale temporal instrument-state drift, per-exposure anisotropic Gaussian jitter drawn from explicit latents, $\lambda^{-0.73}$ chromaticity with a focal-plane colour wedge, and charge diffusion.
`physical.simulate_star_moments` evaluates every component and their sum in unweighted second-moment space $(T, M_1, M_2)$, adding S/N-scaled noise, optional Gaia binaries, and brighter-fatter broadening to `measured`.
`psf.closure` splits held-out model errors into jitter, focal-plane optics, spatially correlated atmosphere (along and across the wind and across chip edges), and white frames, plus `treecorr` $\rho_1$–$\rho_5$ statistics, single-exposure and cross-exposure pooled Wiener bounds, shrinkage bias, shear-bias propagation, and 2D error power spectra.
`psf.benchmark` evaluates any `fit_predict(train_stars, test_positions)` callable over `n_keys` independent keys across a progressive 6-level common-random-number (CRN) ladder plus a disjoint-seed `heldout` suite, returning means, standard errors, and paired differences against an optional `baseline` model on the exact same conditions and stars.
For `psf_model`, `psf` wraps Piff and PSFEx and provides `fp6`, `gp8`, and a per-CCD polynomial baseline (`fit_predict_poly_ccd`).

<<<<<<< HEAD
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
=======
## Usage
>>>>>>> origin/main

```python
import jax
from narcissus.images import psf

report = psf.benchmark(
    psf.fit_predict_fp6_gp8,
    jax.random.key(0),
    level="drift",
    baseline=psf.fit_predict_poly_ccd,
    n_keys=10,
)
print(report["headline"]["additive_shear_rms"], report["paired_diff"]["additive_shear_rms"])
```

Pass `level="all"` to run all six CRN levels plus `heldout` on shared condition draws, or call `psf.paired_difference(report_a, report_b)` on saved runs from the same base key.
See the [API reference](../api/images.md) and the [PSF closure study](../studies/psf-closure.md).

## Validation

We ran the 7-level CRN ladder over $N = 10$ independent keys (`OMP_NUM_THREADS=2 python validation/run_psf_benchmark_ladder.py --n-keys 10 --workers 2`, 5 exposures, 6 CCDs, 200 s real UNIONS exposure time, 93.5 core-minutes total):

| Level (200 s, $N=10$) | `poly_ccd` $\sigma_{\delta\gamma}$ | `fp6+gp8` $\sigma_{\delta\gamma}$ | Paired diff (`fp6-poly`) | `poly` / `fp6` $e$ RMS | $W_{1\mathrm{exp}}$ / $W_{\mathrm{pool}}$ | `fp6` / $W_{\mathrm{pool}}$ | $N_{10\%}$ |
|---|---|---|---|---|---|---|---|
| `optics` | 0.00185 ± 0.00006 | 0.00126 ± 0.00003 | -0.00059 ± 0.00005 | 0.00328 / 0.00223 | 0.00116 / 0.00083 | 2.75× | 7 |
| `atmosphere` | 0.00188 ± 0.00006 | 0.00143 ± 0.00005 | -0.00045 ± 0.00007 | 0.00337 / 0.00273 | 0.00131 / 0.00112 | 2.44× | 25 |
| `jitter` | 0.00197 ± 0.00006 | 0.00158 ± 0.00006 | -0.00038 ± 0.00008 | 0.00337 / 0.00268 | 0.00141 / 0.00111 | 2.42× | 42 |
| `chip_edges` | 0.00196 ± 0.00006 | 0.00159 ± 0.00006 | -0.00037 ± 0.00008 | 0.00338 / 0.00271 | 0.00158 / 0.00130 | 2.08× | 41 |
| `drift` | 0.00196 ± 0.00006 | 0.00163 ± 0.00006 | -0.00033 ± 0.00008 | 0.00338 / 0.00273 | 0.00160 / 0.00136 | 2.01× | 62 |
| `sparse_binaries` | 0.00465 ± 0.00040 | 0.00236 ± 0.00013 | -0.00229 ± 0.00036 | 0.00785 / 0.00390 | 0.00206 / 0.00160 | 2.44× | 25 |
| `heldout` | 0.00466 ± 0.00044 | 0.00251 ± 0.00011 | -0.00215 ± 0.00041 | 0.00751 / 0.00394 | 0.00244 / 0.00231 | 1.71× | 37 |

`fp6+gp8` beats `poly_ccd` at $4.0\sigma$–$12.8\sigma$ on every level, yet sits $1.7\times$–$2.8\times$ above the cross-exposure pooled Wiener floor $W_{\mathrm{pool}}$, leaving 41%–63% RMS headroom for finer optical pooling, temporal drift modelling, binary rejection, and chromatic modelling.
Reaching $< 10\%$ paired SE of the reference gap on every level (including `drift`) requires `DEFAULT_N_KEYS = 64` (~598 core-minutes across all 7 levels; ~19 minutes on 32 cluster cores).
Extending exposure time from 20 s to 200 s (`validation/validate_psf_exptime.py`, 1024 m screens) reduces atmospheric ellipticity RMS as $t_{\mathrm{exp}}^{-0.57}$ ($0.00273 \to 0.00073$) and moves the noise-crossing scale from $6.1'$ to $> 14'$ ($\sim 21'$–$25'$).
The [PSF closure study](../studies/psf-closure.md) holds the full component calibrations, CRN step deltas, per-level headroom breakdown, and cluster commands.
Tests live in `tests/test_psf.py`, `tests/test_psf_chromatic.py`, `tests/test_coadd_psf.py`, and `tests/test_psf_closure.py`.

![Ellipticity and fractional size error power against angular scale for 20 s exposures, overlaid with the 200 s atmosphere spectrum and star-noise floor](../figures/psf_closure_power.png)

*Held-out error power $P(\theta)$ on 20 s exposures (`validation/validate_psf_closure.py`, crossing $\theta_* = 6.3'$ in ellipticity and $4.8'$ in size) with the 200 s atmosphere spectrum (`validation/validate_psf_exptime.py`) overlaid to show its $12\times$ reduction.*

### Extended UNIONS MegaCam PSF validation (`images.psf`)

| What | Real UNIONS reference | Agreement |
|---|---|---|
| `epoch_template` (`EpochTemplateBank`, `fit_rolling_window_template`, `stack_real_sky_coadd_residuals`, `compute_coadd_bmode_budget`) on all 16,872 real UNIONS exposures (2017–2025, 433 nights, 2.81M held-out reserve stars) | Strict 5-fold night-grouped CV & real-sky seeing-weighted coadd stacking (`scripts/benchmark_megacam_epoch_psf_template_and_real_coadd.py`) | MegaCam 40-CCD optical template stays highly correlated across 9 years ($r(\delta e_1) = 0.949$–$0.992$, quadrature physical drift $0.0014$–$0.0067$); a single survey-wide static template matches or slightly outperforms yearly, seasonal, and $\pm 180\,\mathrm{d}$ rolling templates across all strata (`all`: $\sigma_{\mathrm{MAD}}(\delta e) = 0.00790$ vs $0.00794$; `Q1 sparse`: $0.00894$ vs $0.00898$) |
| `shapepipe_export` & `coadd_metacal` (`export_shapepipe_static_template`, `verify_standalone_evaluator_parity`, `calibrate_coupled_coadd_metacal`, `compute_psf_morphology_interaction`) | Standalone zero-dependency ShapePipe evaluator vs `narcissus.images.psf` on 82,262 strictly night-disjoint Euclid DR1 Wide North clean stars (`184 deg²`, zero Q1) & 5-exp dithered coadd CRN `genshear` Metacal mocks (`S1–S4`) | Exact `0.000e+00` (`< 1e-12`) parity on synthetic FITS/NPZ round-trips and all 82,262 real DR1 clean stars; standalone `static_res_rbf` cuts `rms_de` from `0.653–4.156` (`psfex_deg3`) to `0.0158–0.0174` (`edge/int = 1.02–1.16×`). In coupled 5-exp coadd mocks, raw `psfex_deg3` induces a `+0.84%` to `+1.62%` (`1.9σ–2.9σ`) non-linear PSF×DR1-morphology interaction, whereas `static_res_deg1` and `static_res_rbf` eliminate both main PSF bias (`|Δm_psf| <= 0.10%`) and non-linear coupling (`|Δm_int| <= 0.07%`, `< 1.4σ`) |
| `real_sky_balrog` (`build_uberseg_mask`, `calibrate_genshear_real_sky`, `calibrate_metacal_real_sky`, `compute_balrog_arm_delta`) | 20 diverse real UNIONS CFIS tiles (`4,800` 90°-CRN pairs = `9,600` injected Euclid DR1-morphology `S1–S4` galaxies/arm, `scripts/validate_real_sky_balrog_genshear_vs_metacal.py`) | Zero-oracle correlated-noise uberseg + DES Y3/Y6 noise replacement recovers `97.2%` completeness for `gs_0.4_smooth` (vs `66.4%` with hard masks). On `real_uberseg__static_res_rbf`, `gs_0.4_smooth` achieves `m = -2.18% ± 0.50%` (matching Euclid DR1 unrecognized-blend bias), `Δm_size = +1.73% ± 0.98%`, `+5.9% ± 3.1%` FoM gain over `mcal_0.707` (`+17.4% ± 6.0%` unmasked; `+10.4% ± 2.7%` synthetic), `3.3×` tighter `m` stability, and `+0.01% ± 0.02%` PSF residual bias vs `exact_psf` |

## Limitations

- Not differentiable: `PhysicalPsfField` shoots photons in GalSim; `fp6`, `gp8`, and `closure` use NumPy, SciPy, and `treecorr`.
- Local runs use 512–1024 m periodic screens over 6–8 CCDs; full 40-CCD, 100-exposure, 200 s runs with 4096 m screens or $N = 64$ ladders need a cluster (~10–15 CPU core-hours).
- `simulate_star_moments` uses unweighted second moments rather than adaptive (HSM) moments so components add linearly.
