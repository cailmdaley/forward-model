# PSF oracle realism, exposure-time scaling, and benchmark ladder

This study documents the physical PSF oracle in [`narcissus.images.psf`](../tools/psf.md), its calibration against real MegaCam star measurements (including the UNIONS sky floor statistic on 5.4M reserve stars), how atmospheric turbulence scales from 20 s to 200 s exposures, and the 7-level common-random-number (CRN) benchmark comparing unregularized per-CCD polynomial interpolation (`fit_predict_poly_ccd`), a tuned-PSFEx-like single-exposure joint focal-plane + per-CCD baseline (`fit_predict_psfex_tuned`), `fp6` + `gp8` (`fit_predict_fp6_gp8`), and both single-exposure and pooled cross-exposure oracle Wiener predictors.

## Exposure-time scaling: 20 s to 200 s

Real UNIONS $r$-band exposures integrate for roughly 200 s, whereas short exposures (20 s) preserve strong spatial atmospheric structure across a single focal plane.
To measure how atmospheric amplitude and the crossing scale $\theta_*$ against the star-noise floor move with exposure time, we ran paired phase-screen simulations across 4 exposures and 8 MegaCam CCDs ($4 \times 2$, $783.6\,\mathrm{arcmin}^2$, 55 stars/CCD, $10^5$ photons/stamp, 1024 m screens at 0.5 m pixels, `kcrit = 0.2`, $L_0 = 50$ m, DIMM $0.75''$, MASS $0.45''$, airmass $1.20$):

```bash
OMP_NUM_THREADS=2 python validation/validate_psf_exptime.py
```

| Exposure time | Correlated $\sigma_{e,\mathrm{atm}}$ | Correlated $\sigma_{T,\mathrm{atm}}/T$ | $P_e(14')$ [$\mathrm{arcmin}^2$] | $P_T(14')$ [$\mathrm{arcmin}^2$] | Crossing $\theta_{*,e}$ | Crossing $\theta_{*,T}$ |
|---|---|---|---|---|---|---|
| 20 s | 0.00273 | 0.00527 | $1.43 \times 10^{-3}$ | $1.66 \times 10^{-3}$ | $6.07'$ | $5.46'$ |
| 60 s | 0.00150 | 0.00311 | $4.36 \times 10^{-4}$ | $1.04 \times 10^{-3}$ | $11.06'$ | $8.44'$ |
| 200 s | 0.00073 | 0.00151 | $1.16 \times 10^{-4}$ | $1.59 \times 10^{-4}$ | $> 14'$ | $> 14'$ |

Against the MegaCam training-star noise floor ($P_{\mathrm{noise}} = 2.01 \times 10^{-4}\,\mathrm{arcmin}^2$ for 40 training stars/CCD at log-uniform $\mathrm{S/N} \in [50, 300]$):

- Correlated atmospheric ellipticity RMS falls as $t_{\mathrm{exp}}^{-0.57}$ (near the $t_{\mathrm{exp}}^{-1/2}$ frozen-flow averaging expectation), dropping $3.7\times$ from 20 s to 200 s.
- Large-scale ellipticity power $P_e(14')$ drops $12.3\times$ between 20 s and 200 s.
- The ellipticity crossing scale moves outward from $6.1'$ at 20 s to $11.1'$ at 60 s ($\propto t_{\mathrm{exp}}^{0.55}$), and at 200 s sits beyond the $14'$ half-width of the 8-CCD sub-array, extrapolating to $\theta_* \approx 21'$–$25'$.
That scaling reconciles the $6.3'$ crossing in our 20 s benchmark (`validation/validate_psf_closure.py`) with ShapePipe's 30' atmospheric term on real 200 s UNIONS exposures and explains why 1'–5' scales on 200 s exposures are dominated by star noise rather than frozen-flow turbulence.

To run the full 40-CCD, 100-exposure, 200 s scaling study with un-wrapped 4096 m screens at 0.35 m pixels on a Slurm cluster (~10–15 CPU core-hours, ~4–8 GB RAM per worker):

```bash
sbatch --cpus-per-task=32 --mem=128G --time=02:00:00 validation/slurm/run.sh \
    python validation/validate_psf_exptime.py --full-cluster
```

## Calibration of MegaCam physical components

Every pathology below is an optional component in `PhysicalPsfField` and `simulate_star_moments`, driven by explicit latents from `draw_psf_latents` and verified in `tests/test_psf_closure.py`:

| Component | Target measured on MegaCam stars | Oracle implementation | Verified result |
|---|---|---|---|
| Guiding jitter | Per-exposure $e$ RMS $0.0151 \to 0.0264$ | `JitterKernel`, `DEFAULT_JITTER_SIGMA_ANISO_ARCSEC = 0.0857"`, `sigma_iso = 0.030"` | Adds $0.0216$ per-component RMS at $T_0 = 0.310\,\mathrm{arcsec}^2$, giving $0.02635$ combined |
| Instrument-state drift | Per-CCD correlation 0.71–0.80 (< 4 min), ~0.4 (1–2 h), ~0.2 (next night); post-`fp6` 2–4 min correlation 0.20 / 0.17 / 0.09 (deg 0/1/2) | Two-timescale OU `DriftConfig` (`w_fast=0.47, tau=0.85 h`, `w_slow=0.33, tau=48 h`, `w_fresh=0.20`, `sigma_ccd_defocus_waves=0.017`, `sigma_ccd_tilt_waves=0.028`) | Ensemble autocorrelation 0.77 at 3 min, 0.40 at 1.5 h, 0.20 at 24 h; post-`fp6` 2–4 min correlation 0.27 / 0.18 / 0.08 |
| Chip non-flatness | 0.5% deep along 4612-px axis, additive in $\mathrm{arcsec}^2$ | `chip_flatness_delta_t` 2-harmonic cosine ripple (`0.0015 arcsec^2`), Gaussian convolution | Exact $0.0015\,\mathrm{arcsec}^2$ peak-to-trough depth, invariant across seeing |
| Seeing scaling and fresh field | Fixed pattern $\propto T^{-0.72}$ to $T^{-0.86}$; post-`fp6` fresh per-CCD field $49.7\times10^{-6}$ (27/16/6 across deg 0/1/2), $6.8\times$ fit noise ($7.35\times10^{-6}$) | `OpticsConfig.astig_mult_shear = 0.008` + isotropic 2D Matérn-3/2 `FreshSpatialConfig(e_rms=0.0046, corr_arcmin=3.2, n_modes=48)` active from `atmosphere` onward; UNIONS star counts (55–120 dense, 24–48 sparse) and S/N (35–380) | 36-CCD `drift` leaves $53.2 \pm 3.0 \times 10^{-6}$ (28.4 / 18.6 / 6.2) against $7.17 \pm 0.65 \times 10^{-6}$ fit noise ($7.42\times$, $W/\mathrm{fit} = 0.77$) |
| Chromatic PSF | $T \propto \lambda^{-0.73}$ with focal-plane colour-slope wedge | `ChromaticConfig(size_alpha=-0.73, focal_plane_slope=(0.25, -0.15))` | Stamp-measured slope $-0.73$ at center, $-0.48$ at $+u$ edge (within 0.05) |
| Gaia binaries & brighter-fatter | Unresolved companions (~25% of same-chip error); flux-dependent broadening | `binary_moments_from_latents` ($q/(1+q)^2 \mathbf{d}\mathbf{d}^T$) and `brighter_fatter_moments` | Contaminates `measured` only; `total` stays clean |

`PhysicalPsfField.eval_moments_low_variance` shoots photons through GalSim's `PhaseScreenList` + `OpticalScreen` without stochastic `SecondKick` or jitter kicks and convolves in Fourier space with an 8-fold-symmetrised `SecondKick` and exact continuous Gaussian transfer function.
That eliminates the per-star Monte Carlo photon-shooting floor that otherwise masks 200 s atmospheric residuals, reducing per-star Monte Carlo noise $13\times$ (to $0.00029$ in $e$) while matching 2M-photon GalSim stamps to $< 3 \times 10^{-4}$ in ellipticity.
On the exact same `atmosphere` key (`fold_in(key(20260), 0)`), switching from the first pass's full stochastic `SecondKick` photon shooting (`low_variance_sk=False`, 80,000 photons) to `eval_moments_low_variance` (`low_variance_sk=True`, 40,000 photons) confirms why the first pass reported higher numbers ($W_{1\mathrm{exp}} = 0.00307$ and `fp6+gp8` at $1.29\times$ the floor vs $0.00131$ and $2.08\times$ here):

- Full 80k photon shooting injected $\sqrt{0.00346^2 - 0.00121^2} = 0.00324$ white Monte Carlo ellipticity noise into the truth moments `total` themselves (nearly $5\times$ larger than the 200 s atmosphere).
- That white truth noise inflated $W_{1\mathrm{exp}}$ from $0.00121$ to $0.00346$ and $W_{\mathrm{pool}}$ from $0.00108$ to $0.00343$, added in quadrature to `fp6+gp8` ($0.00254 \to 0.00425$, squeezing `fp6 / W_1exp` from $2.10\times$ down to $1.23\times$), and drove even the exact oracle Wiener predictor's shrinkage slope to $-0.92$ (attenuation bias from noisy `e_true`).

Component additivity on the 20 s, 8-CCD benchmark (`OMP_NUM_THREADS=2 python validation/validate_psf_closure.py`, 3,120 stars, $10^5$ photons/stamp) holds to 0.33% RMS in $T$ (mean $-0.13\%$) and $0.00125 / 0.00144$ RMS in $M_{1,2}/T$.

## Calibration to the UNIONS sky floor statistic (36 CCDs, 200 s)

To verify that `psf.benchmark` reproduces the real-sky PSF floor rather than under-predicting unmodeled per-CCD structure, we project each CCD-exposure's noise-free reduced-shear ellipticity field onto orthonormal Legendre polynomials of degrees 0–2, remove the exact static camera map (`optics`, `ccd_terms`, `chip_flatness`, `diffusion`), subtract a leave-one-CCD-out degree-6 focal-plane polynomial fitted to the exposure's other 35 CCDs, and compare what remains with the S/N-weighted per-CCD degree-2 fit noise.
Both sides use reduced shear $g$: UNIONS reserve stars measure HSM `HSM_G1/G2`, and Narcissus defines $M_1 = (Q_{xx} - Q_{yy}) / 2$ and $M_2 = Q_{xy}$, so $M_k / T = g_k / (1 + |g|^2)$ matches reduced shear $g$ (not distortion $2g$) to relative $O(|g|^2)$:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/validate_psf_sky_floor.py --level drift --n-keys 8 --workers 8 --with-models
```

| Dataset (36 CCDs, 200 s) | Field left [$10^{-6}$] (deg 0 / 1 / 2) | Fit noise [$10^{-6}$] | Left / fit | Wiener / fit | 2–4 min corr (deg 0 / 1 / 2) |
|---|---:|---:|---:|---:|---:|
| UNIONS sky (5.4M reserve stars) | 27.4 / 16.0 / 6.4 (**49.7**) | **7.35** | **6.8** | **0.82** | **0.20 / 0.17 / 0.09** |
| Calibrated Narcissus (`drift`, $N=8$) | 28.4 / 18.6 / 6.2 (**53.2 ± 3.0**) | **7.17 ± 0.65** | **7.42** | **0.77** | **0.27±0.05 / 0.18±0.02 / 0.08±0.03** |

On those same 36-CCD `drift` cases ($W_{1\mathrm{exp}} = 0.00211$, $W_{\mathrm{pool}} = 0.00209$, so cross-exposure pooling lowers variance by only $2.7\%$):

| Model (36 CCDs, `drift`, $N=8$) | $e$ RMS | $e / W_{1\mathrm{exp}}$ | $(e / W_{1\mathrm{exp}})^2$ | $(e / W_{\mathrm{pool}})^2$ | Shrinkage slope |
|---|---:|---:|---:|---:|---:|
| `poly_ccd` (unregularized) | 0.00254 ± 0.00009 | 1.199 ± 0.013 | 1.439 ± 0.031 | 1.478 ± 0.035 | -0.0097 ± 0.0018 |
| `psfex_tuned` (rc.2-like) | **0.00221 ± 0.00005** | **1.047 ± 0.006** | **1.096 ± 0.013** | **1.126 ± 0.012** | -0.0202 ± 0.0030 |
| `fp6+gp8` | 0.00282 ± 0.00010 | 1.333 ± 0.026 | 1.780 ± 0.070 | 1.831 ± 0.078 | -0.0196 ± 0.0025 |
| `wiener_1exp` (oracle) | 0.00221 ± 0.00005 | 1.046 ± 0.006 | 1.094 ± 0.012 | 1.123 ± 0.012 | -0.0194 ± 0.0027 |
| `wiener_pooled` (oracle) | 0.00218 ± 0.00005 | 1.030 ± 0.007 | 1.060 ± 0.014 | 1.089 ± 0.012 | -0.0192 ± 0.0029 |

![Sky-floor calibration and calibrated 36-CCD headroom](../figures/psf_sky_calibration.png)

## Calibrated CRN benchmark ladder with error bars and Wiener floors (200 s)

Every key in `psf.benchmark` draws one set of UNIONS-covering observing conditions (seeing, airmass, wind speed and direction, outer scale, optical baseline, exposure cadence) and one full star pool (55–120 dense and 24–48 sparse training stars/CCD, log-uniform $\mathrm{S/N} \in [35, 380]$), then reuses those exact draws across all six progressive levels in `BENCHMARK_LEVELS` (`sparse_binaries` takes a strict prefix of the dense training stars and adds 6% binaries to `measured`).
`heldout` hashes the same base key into a disjoint seed family and adds the $\lambda^{-0.73}$ chromatic wedge (with bluer held-out galaxies), brighter-fatter broadening, and sub-unity seeing scaling.

`wiener_bound` reports two information-theoretic floors in linear moment space converted to ellipticity units:

- **Single-exposure per-CCD bound ($W_{1\mathrm{exp}}$):** optimal Bayesian degree-2 polynomial posterior on each `(exposure, ccd)` independently.
- **Pooled cross-exposure bound ($W_{\mathrm{pool}}$):** exact joint Schur-complement Wiener posterior pooling static camera-fixed optics across all exposures, drifting camera modes with the exact temporal correlation matrix $R_{\mathrm{drift}}(|t_e - t_{e'}|)$ (`0.77` at 3 min, `0.40` at 1.5 h, `0.20` at 24 h), and exposure-wide constant jitter/seeing across all CCDs in each exposure.

We ran $N = 16$ independent keys on 8 cores of a Fir Slurm node (11.6 wall-minutes, 89.3 CPU core-minutes total):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu \
    python validation/run_psf_benchmark_ladder.py --n-keys 16 --workers 8
```

### Calibrated 7-level ladder: ellipticity RMS, variance over Wiener floors, and oracle verification

| Level (200 s, $N=16$) | `poly_ccd` $e$ RMS | `psfex_tuned` $e$ RMS | `fp6+gp8` $e$ RMS | $W_{1\mathrm{exp}}$ | $W_{\mathrm{pool}}$ | `tuned`² / $W_1$² | `tuned`² / $W_p$² | `wiener_1exp` | `wiener_pool` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `optics` | 0.00186 ± 0.00006 | 0.00088 ± 0.00003 | 0.00177 ± 0.00006 | 0.00090 ± 0.00004 | 0.00063 ± 0.00002 | 1.058 ± 0.121 | 2.074 ± 0.175 | 0.00095 | 0.00059 |
| `atmosphere` | 0.00249 ± 0.00005 | 0.00214 ± 0.00003 | 0.00252 ± 0.00006 | 0.00202 ± 0.00003 | 0.00202 ± 0.00003 | 1.115 ± 0.013 | 1.120 ± 0.014 | 0.00211 | 0.00211 |
| `jitter` | 0.00249 ± 0.00005 | 0.00214 ± 0.00003 | 0.00251 ± 0.00006 | 0.00203 ± 0.00003 | 0.00202 ± 0.00003 | 1.106 ± 0.013 | 1.118 ± 0.013 | 0.00212 | 0.00210 |
| `chip_edges` | 0.00249 ± 0.00005 | 0.00217 ± 0.00003 | 0.00253 ± 0.00006 | 0.00204 ± 0.00003 | 0.00203 ± 0.00003 | 1.132 ± 0.010 | 1.145 ± 0.011 | 0.00213 | 0.00211 |
| `drift` | 0.00249 ± 0.00006 | 0.00217 ± 0.00003 | 0.00253 ± 0.00006 | 0.00204 ± 0.00003 | 0.00203 ± 0.00003 | 1.132 ± 0.012 | 1.145 ± 0.012 | 0.00214 | 0.00212 |
| `sparse_binaries` | 0.00453 ± 0.00014 | 0.00294 ± 0.00007 | 0.00383 ± 0.00007 | 0.00259 ± 0.00004 | 0.00254 ± 0.00004 | 1.288 ± 0.041 | 1.333 ± 0.043 | 0.00295 | 0.00288 |
| `heldout` | 0.00465 ± 0.00017 | 0.00309 ± 0.00008 | 0.00377 ± 0.00007 | 0.00260 ± 0.00004 | 0.00255 ± 0.00004 | 1.416 ± 0.053 | 1.467 ± 0.057 | 0.00310 | 0.00302 |

![Calibrated 7-level CRN benchmark ladder](../figures/psf_calibrated_ladder.png)

What the calibrated ladder shows:

- **No large interpolation headroom remains once the fresh per-CCD field matches the sky.** Across every realistic clean-star level (`atmosphere`, `jitter`, `chip_edges`, `drift`), `psfex_tuned` sits within **10–15% of both $W_{1\mathrm{exp}}^2$ and $W_{\mathrm{pool}}^2$ in variance** (and within **3–5%** of the realized pooled oracle `wiener_pooled`). Cross-exposure pooling lowers the Wiener floor by only **1.1–2.7% in variance**, matching the 1–2% measured on 5.4M UNIONS reserve stars.
- **`fp6+gp8` loses to `psfex_tuned` and `poly_ccd` on realistic exposures.** Once the 6′ × 14′ per-CCD field sits at sky amplitude, coarse $2 \times 4$ static cells plus a 180-star GP under-fit real per-CCD structure (`0.00253` vs `0.00217` on 6-CCD `drift`, and `0.00282` vs `0.00221` on 36-CCD `drift`), reproducing the real-sky ranking.
- **Remaining gap on `sparse_binaries` and `heldout` is star contamination and chromaticity, not interpolation.** `psfex_tuned` ties `wiener_1exp` (`0.992×` and `0.996×` in variance) and sits within `4–5%` of `wiener_pooled` on both levels. The 29–42% variance excess above the binary-free $W_{1\mathrm{exp}}^2$ bound comes from the 6% unresolved Gaia binaries and brighter-fatter broadening (`wiener_1exp` itself jumps from `0.00264` clean to `0.00295` on `sparse_binaries` and `0.00268` to `0.00310` on `heldout`), while chromaticity plus brighter-fatter drives $\Delta m = -5.34 \times 10^{-3}$ on `heldout`.

### Cluster command

At `5.6 core-min/key` across all 7 levels on Fir, $N = 64$ costs `~358 core-min` (~6.0 CPU core-hours, or `~12 min` wall time on 32 cores):

```bash
sbatch --cpus-per-task=32 --mem=64G --time=01:00:00 validation/slurm/run.sh \
    python validation/run_psf_benchmark_ladder.py --n-keys 64 --workers 32
```

## Real-data and chromatic checks

- **Chromatic PSF** (`validation/validate_psf_chromatic.py`): matches `galsim.ChromaticAtmosphere` to $5.3 \times 10^{-5}$ in size and $2.2 \times 10^{-5}$ in ellipticity in MegaCam $r$.
- **Real UNIONS stars** (`validation/validate_psf_real_unions.py`, 200 exposures, 40,869 reserve stars): `fp6` cuts mean $\delta T / T$ bias $13\times$ ($-0.712\% \to -0.055\%$) against ShapePipe PSFEx; Piff reaches $r(g_1) = 0.9972$ and $r(T) = 0.9946$.
- **Wind anisotropy on 20 s exposures** (`validation/validate_psf_closure.py`): isotropic `gp8` leaves a $1.41$ along- vs across-wind residual anisotropy ratio and cuts $\rho_1(0.64')$ from $2.18 \times 10^{-5}$ to $9.9 \times 10^{-6}$.
