# PSF oracle realism, exposure-time scaling, and benchmark ladder

This study documents the physical PSF oracle in [`narcissus.images.psf`](../tools/psf.md), its calibration against real MegaCam star measurements, how atmospheric turbulence scales from 20 s to 200 s exposures, and the 7-level benchmark comparing per-CCD polynomial interpolation (`fit_predict_poly_ccd`, a PSFEx-like baseline) against `fp6` + `gp8` (`fit_predict_fp6_gp8`).

## Exposure-time scaling: 20 s to 200 s

Real UNIONS $r$-band exposures integrate for roughly 200 s, whereas short exposures (20 s) preserve strong spatial atmospheric structure across a single focal plane.
To measure how atmospheric amplitude and the crossing scale $\theta_*$ against the star-noise floor move with exposure time, we ran paired phase-screen simulations across 4 exposures and 8 MegaCam CCDs ($4 \times 2$, $783.6\,\mathrm{arcmin}^2$, 55 stars/CCD, $10^5$ photons/stamp, 1024 m screens at 0.5 m pixels, `kcrit = 0.2`, $L_0 = 50$ m, DIMM $0.75''$, MASS $0.45''$, airmass $1.20$):

```bash
OMP_NUM_THREADS=2 python scripts/validate_psf_exptime.py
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
That scaling reconciles the $6.3'$ crossing in our 20 s benchmark (`scripts/validate_psf_closure.py`) with ShapePipe's 30' atmospheric term on real 200 s UNIONS exposures and explains why 1'–5' scales on 200 s exposures are dominated by star noise rather than frozen-flow turbulence.

To run the full 40-CCD, 100-exposure, 200 s scaling study with un-wrapped 4096 m screens at 0.35 m pixels on a Slurm cluster (~10–15 CPU core-hours, ~4–8 GB RAM per worker):

```bash
sbatch --cpus-per-task=32 --mem=128G --time=02:00:00 slurm/run.sh \
    python scripts/validate_psf_exptime.py --full-cluster
```

## Calibration of MegaCam physical components

Every pathology below is an optional component in `PhysicalPsfField` and `simulate_star_moments`, driven by explicit latents from `draw_psf_latents` and verified in `tests/test_psf_closure.py`:

| Component | Target measured on MegaCam stars | Oracle implementation | Verified result |
|---|---|---|---|
| Guiding jitter | Per-exposure $e$ RMS $0.0151 \to 0.0264$ | `JitterKernel`, `DEFAULT_JITTER_SIGMA_ANISO_ARCSEC = 0.0857"`, `sigma_iso = 0.030"` | Adds $0.0216$ per-component RMS at $T_0 = 0.310\,\mathrm{arcsec}^2$, giving $0.02635$ combined |
| Instrument-state drift | Per-CCD correlation 0.71–0.80 (< 4 min), ~0.4 (1–2 h), ~0.2 (next night) | Two-timescale OU `DriftConfig` (`w_fast=0.47, tau=0.85 h`, `w_slow=0.33, tau=48 h`, `w_fresh=0.20`) | Ensemble autocorrelation 0.77 at 3 min, 0.40 at 1.5 h, 0.20 at 24 h |
| Chip non-flatness | 0.5% deep along 4612-px axis, additive in $\mathrm{arcsec}^2$ | `chip_flatness_delta_t` 2-harmonic cosine ripple (`0.0015 arcsec^2`), Gaussian convolution | Exact $0.0015\,\mathrm{arcsec}^2$ peak-to-trough depth, invariant across seeing |
| Seeing scaling and fresh field | Fixed pattern $\propto T^{-0.72}$ to $T^{-0.86}$; fresh per-exposure part seeing-independent | `OpticsConfig.astig_mult_shear = 0.008` + `FreshSpatialConfig` | Fixed-pattern slope $d\ln|e|/d\ln T = -0.801$; fresh field RMS independent of seeing |
| Chromatic PSF | $T \propto \lambda^{-0.73}$ with focal-plane colour-slope wedge | `ChromaticConfig(size_alpha=-0.73, focal_plane_slope=(0.25, -0.15))` | Stamp-measured slope $-0.73$ at center, $-0.48$ at $+u$ edge (within 0.05) |
| Gaia binaries & brighter-fatter | Unresolved companions (~25% of same-chip error); flux-dependent broadening | `binary_moments_from_latents` ($q/(1+q)^2 \mathbf{d}\mathbf{d}^T$) and `brighter_fatter_moments` | Contaminates `measured` only; `total` stays clean |

Component additivity on the 20 s, 8-CCD benchmark (`OMP_NUM_THREADS=2 python scripts/validate_psf_closure.py`, 3,120 stars, $10^5$ photons/stamp) holds to 0.33% RMS in $T$ (mean $-0.13\%$) and $0.00125 / 0.00144$ RMS in $M_{1,2}/T$.

## Benchmark ladder at 200 s exposure time

We scored `fit_predict_poly_ccd` (degree-2 per-CCD polynomial) and `fit_predict_fp6_gp8` (`fp6` static map + `gp8` cross-CCD GP) across all six progressive levels of `psf.benchmark` plus the disjoint-seed `heldout` pathology suite (which adds the chromatic wedge with bluer test galaxies, brighter-fatter broadening, sub-unity seeing scaling, and seeing-independent fresh spatial variation):

```bash
OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py
```

| Level (200 s) | Model | $\sigma_{\delta\gamma}$ | $\Delta m$ | $e$ RMS | Wiener $e$ | Ratio to Wiener | Shrinkage slope | Chip-edge jump $e$ |
|---|---|---|---|---|---|---|---|---|
| `optics` | `poly_ccd` | 0.00153 | +0.00005 | 0.00262 | 0.00107 | 2.46 | -0.099 | 0.00166 |
| `optics` | `fp6+gp8` | 0.00112 | +0.00006 | 0.00197 | 0.00107 | 1.85 | -0.018 | 0.00028 |
| `atmosphere` | `poly_ccd` | 0.00201 | -0.00016 | 0.00448 | 0.00307 | 1.46 | -0.768 | 0.00192 |
| `atmosphere` | `fp6+gp8` | 0.00144 | -0.00025 | 0.00397 | 0.00307 | 1.29 | -0.803 | 0.00055 |
| `jitter` | `poly_ccd` | 0.00200 | -0.00037 | 0.00461 | 0.00307 | 1.50 | -0.044 | 0.00343 |
| `jitter` | `fp6+gp8` | 0.00148 | -0.00054 | 0.00365 | 0.00307 | 1.19 | -0.062 | 0.00028 |
| `chip_edges` | `poly_ccd` | 0.00168 | -0.00005 | 0.00463 | 0.00315 | 1.47 | -0.003 | 0.00236 |
| `chip_edges` | `fp6+gp8` | 0.00104 | -0.00007 | 0.00387 | 0.00315 | 1.23 | -0.003 | 0.00000 |
| `drift` | `poly_ccd` | 0.00217 | -0.00045 | 0.00472 | 0.00317 | 1.49 | -0.023 | 0.00270 |
| `drift` | `fp6+gp8` | 0.00151 | -0.00004 | 0.00377 | 0.00317 | 1.19 | -0.027 | 0.00059 |
| `sparse_binaries` | `poly_ccd` | 0.00607 | -0.00186 | 0.01037 | 0.00357 | 2.90 | -0.062 | 0.00524 |
| `sparse_binaries` | `fp6+gp8` | 0.00255 | -0.00052 | 0.00499 | 0.00357 | 1.40 | -0.035 | 0.00000 |
| `heldout` | `poly_ccd` | 0.00599 | -0.00090 | 0.01010 | 0.00355 | 2.85 | +0.016 | 0.01033 |
| `heldout` | `fp6+gp8` | 0.00224 | +0.00068 | 0.00463 | 0.00355 | 1.31 | -0.023 | 0.00053 |

Key findings from the ladder:

- **Sparse sky and binaries dominate model separation.** Through `drift`, `fp6+gp8` sits at `1.19–1.29x` of the single-exposure Wiener bound in RMS while `poly_ccd` sits at `1.46–1.50x`. Once star density drops to sparse UNIONS levels (14–24 training stars/CCD) with 6% unresolved Gaia binaries, `poly_ccd` degrades to `2.90x` the Wiener bound ($\sigma_{\delta\gamma} = 0.00607$, $\Delta m = -1.86 \times 10^{-3}$, chip-edge jump $0.00524$), whereas `fp6+gp8` stays at `1.40x` ($\sigma_{\delta\gamma} = 0.00255$, $\Delta m = -0.52 \times 10^{-3}$, chip-edge jump $0.00000$).
- **Shrinkage bias separates noise attenuation from prior rounding.** On `atmosphere` (200 s, no jitter), true PSF ellipticity is below the star-noise floor so both models attenuate toward zero (`-0.77` to `-0.80`). Once realistic exposure jitter enters (`jitter` through `heldout`), shrinkage drops to `-0.3%` to `-6.2%`; on `heldout`, `fp6+gp8` rounds elongated PSFs by `-2.3%` while unregularized `poly_ccd` trades zero rounding for `2.2x` higher RMS error.
- **Chromaticity flips multiplicative bias on `heldout`.** Unresolved binaries bias `sparse_binaries` toward negative $\Delta m$ (training stars appear larger than true single stars). Adding the $\lambda^{-0.73}$ chromatic law with bluer held-out galaxies pushes `fp6+gp8` to $\Delta m = +0.68 \times 10^{-3}$, capturing the chromatic size offset that a star-only PSF model cannot learn.
- **Wind anisotropy on 20 s exposures.** On the 20 s benchmark (`scripts/validate_psf_closure.py`), isotropic `gp8` leaves a $1.41$ along- vs across-wind residual anisotropy ratio and cuts $\rho_1(0.64')$ from $2.18 \times 10^{-5}$ to $9.9 \times 10^{-6}$.

## Real-data and chromatic checks

- **Chromatic PSF** (`scripts/validate_psf_chromatic.py`): matches `galsim.ChromaticAtmosphere` to $5.3 \times 10^{-5}$ in size and $2.2 \times 10^{-5}$ in ellipticity in MegaCam $r$.
- **Real UNIONS stars** (`scripts/validate_psf_real_unions.py`, 200 exposures, 40,869 reserve stars): `fp6` cuts mean $\delta T / T$ bias $13\times$ ($-0.712\% \to -0.055\%$) against ShapePipe PSFEx; Piff reaches $r(g_1) = 0.9972$ and $r(T) = 0.9946$.
