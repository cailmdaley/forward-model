# PSF oracle realism, exposure-time scaling, and benchmark ladder

This study documents the physical PSF oracle in [`narcissus.images.psf`](../tools/psf.md), its calibration against real MegaCam star measurements, how atmospheric turbulence scales from 20 s to 200 s exposures, and the 7-level common-random-number (CRN) benchmark comparing per-CCD polynomial interpolation (`fit_predict_poly_ccd`, a PSFEx-like baseline) against `fp6` + `gp8` (`fit_predict_fp6_gp8`) with standard errors, paired differences, and both single-exposure and pooled cross-exposure Wiener bounds.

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

`PhysicalPsfField.eval_moments_low_variance` shoots photons through GalSim's `PhaseScreenList` + `OpticalScreen` without stochastic `SecondKick` or jitter kicks and convolves in Fourier space with an 8-fold-symmetrised `SecondKick` and exact continuous Gaussian transfer function.
That eliminates the per-star Monte Carlo photon-shooting floor that otherwise masks 200 s atmospheric residuals, reducing per-star Monte Carlo noise $13\times$ (to $0.00029$ in $e$) while matching 2M-photon GalSim stamps to $< 3 \times 10^{-4}$ in ellipticity.
On the exact same `atmosphere` key (`fold_in(key(20260), 0)`), switching from the first pass's full stochastic `SecondKick` photon shooting (`low_variance_sk=False`, 80,000 photons) to `eval_moments_low_variance` (`low_variance_sk=True`, 40,000 photons) confirms why the first pass reported higher numbers ($W_{1\mathrm{exp}} = 0.00307$ and `fp6+gp8` at $1.29\times$ the floor vs $0.00131$ and $2.08\times$ here):

- Full 80k photon shooting injected $\sqrt{0.00346^2 - 0.00121^2} = 0.00324$ white Monte Carlo ellipticity noise into the truth moments `total` themselves (nearly $5\times$ larger than the 200 s atmosphere).
- That white truth noise inflated $W_{1\mathrm{exp}}$ from $0.00121$ to $0.00346$ and $W_{\mathrm{pool}}$ from $0.00108$ to $0.00343$, added in quadrature to `fp6+gp8` ($0.00254 \to 0.00425$, squeezing `fp6 / W_1exp` from $2.10\times$ down to $1.23\times$), and drove even the exact oracle Wiener predictor's shrinkage slope to $-0.92$ (attenuation bias from noisy `e_true`).

Component additivity on the 20 s, 8-CCD benchmark (`OMP_NUM_THREADS=2 python scripts/validate_psf_closure.py`, 3,120 stars, $10^5$ photons/stamp) holds to 0.33% RMS in $T$ (mean $-0.13\%$) and $0.00125 / 0.00144$ RMS in $M_{1,2}/T$.

## CRN benchmark ladder with error bars and pooled Wiener floor (200 s)

Every key in `psf.benchmark` draws one set of UNIONS-covering observing conditions (seeing, airmass, wind speed and direction, outer scale, optical baseline, exposure cadence) and one full star pool, then reuses those exact draws across all six progressive levels in `BENCHMARK_LEVELS` (`sparse_binaries` takes a strict prefix of the dense training stars and adds 6% binaries to `measured`).
`heldout` hashes the same base key into a disjoint seed family and adds the $\lambda^{-0.73}$ chromatic wedge (with bluer held-out galaxies), brighter-fatter broadening, sub-unity seeing scaling, and seeing-independent fresh spatial variation.

`wiener_bound` reports two information-theoretic floors in linear moment space converted to ellipticity units:

- **Single-exposure per-CCD bound ($W_{1\mathrm{exp}}$):** optimal Bayesian degree-2 polynomial posterior on each `(exposure, ccd)` independently.
- **Pooled cross-exposure bound ($W_{\mathrm{pool}}$):** exact joint Schur-complement Wiener posterior pooling static camera-fixed optics across all exposures, drifting camera modes with the exact temporal correlation matrix $R_{\mathrm{drift}}(|t_e - t_{e'}|)$ (`0.77` at 3 min, `0.40` at 1.5 h, `0.20` at 24 h), and exposure-wide constant jitter/seeing across all CCDs in each exposure.

We ran $N = 10$ independent keys on this host (load average 14–18 on 8 cores, 56.4 wall-minutes, 93.5 CPU core-minutes total):

```bash
OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py --n-keys 10 --workers 2
```

### Headline shear bias, paired differences, and $N$ sizing

| Level (200 s, $N=10$) | `poly_ccd` $\sigma_{\delta\gamma}$ | `fp6+gp8` $\sigma_{\delta\gamma}$ | Paired diff (`fp6 - poly`) | $z$ | SE / gap | $N_{10\%}$ | `poly` $\Delta m$ [$10^{-3}$] | `fp6` $\Delta m$ [$10^{-3}$] | Cost [core-min/key] |
|---|---|---|---|---|---|---|---|---|---|
| `optics` | 0.00185 ± 0.00006 | 0.00126 ± 0.00003 | -0.00059 ± 0.00005 | -12.8 | 7.8% | 7 | +0.12 ± 0.12 | +0.08 ± 0.08 | 0.69 |
| `atmosphere` | 0.00188 ± 0.00006 | 0.00143 ± 0.00005 | -0.00045 ± 0.00007 | -6.4 | 15.7% | 25 | +0.14 ± 0.14 | +0.11 ± 0.09 | 1.11 |
| `jitter` | 0.00197 ± 0.00006 | 0.00158 ± 0.00006 | -0.00038 ± 0.00008 | -4.9 | 20.5% | 42 | +0.13 ± 0.13 | +0.10 ± 0.08 | 0.79 |
| `chip_edges` | 0.00196 ± 0.00006 | 0.00159 ± 0.00006 | -0.00037 ± 0.00008 | -5.0 | 20.2% | 41 | +0.16 ± 0.14 | +0.05 ± 0.10 | 0.91 |
| `drift` | 0.00196 ± 0.00006 | 0.00163 ± 0.00006 | -0.00033 ± 0.00008 | -4.0 | 24.8% | 62 | +0.17 ± 0.15 | +0.08 ± 0.12 | 1.23 |
| `sparse_binaries` | 0.00465 ± 0.00040 | 0.00236 ± 0.00013 | -0.00229 ± 0.00036 | -6.4 | 15.7% | 25 | -0.45 ± 0.32 | -0.88 ± 0.27 | 0.25 |
| `heldout` | 0.00466 ± 0.00044 | 0.00251 ± 0.00011 | -0.00215 ± 0.00041 | -5.2 | 19.2% | 37 | -2.15 ± 0.37 | -1.32 ± 0.23 | 4.38 |

### Ellipticity RMS against single-exposure and pooled Wiener floors, shrinkage, and chip edges

| Level (200 s, $N=10$) | `poly_ccd` $e$ RMS | `fp6+gp8` $e$ RMS | $W_{1\mathrm{exp}}$ | $W_{\mathrm{pool}}$ | `poly` / $W_1$, $W_p$ | `fp6` / $W_1$, $W_p$ | `poly` / `fp6` shrink | `poly` / `fp6` edge jump |
|---|---|---|---|---|---|---|---|---|
| `optics` | 0.00328 ± 0.00010 | 0.00223 ± 0.00005 | 0.00116 ± 0.00008 | 0.00083 ± 0.00004 | 2.95×, 4.03× | 2.02×, 2.75× | -0.018 / -0.125 | 0.00276 / 0.00021 |
| `atmosphere` | 0.00337 ± 0.00009 | 0.00273 ± 0.00009 | 0.00131 ± 0.00003 | 0.00112 ± 0.00002 | 2.57×, 3.02× | 2.08×, 2.44× | -0.094 / -0.183 | 0.00280 / 0.00051 |
| `jitter` | 0.00337 ± 0.00009 | 0.00268 ± 0.00008 | 0.00141 ± 0.00003 | 0.00111 ± 0.00003 | 2.39×, 3.06× | 1.90×, 2.42× | -0.009 / -0.013 | 0.00280 / 0.00045 |
| `chip_edges` | 0.00338 ± 0.00009 | 0.00271 ± 0.00007 | 0.00158 ± 0.00003 | 0.00130 ± 0.00003 | 2.14×, 2.60× | 1.72×, 2.08× | -0.008 / -0.013 | 0.00279 / 0.00054 |
| `drift` | 0.00338 ± 0.00009 | 0.00273 ± 0.00008 | 0.00160 ± 0.00003 | 0.00136 ± 0.00002 | 2.11×, 2.49× | 1.71×, 2.01× | -0.008 / -0.014 | 0.00278 / 0.00058 |
| `sparse_binaries` | 0.00785 ± 0.00064 | 0.00390 ± 0.00017 | 0.00206 ± 0.00004 | 0.00160 ± 0.00004 | 3.79×, 4.91× | 1.89×, 2.44× | -0.028 / -0.021 | 0.00671 / 0.00080 |
| `heldout` | 0.00751 ± 0.00055 | 0.00394 ± 0.00012 | 0.00244 ± 0.00007 | 0.00231 ± 0.00007 | 3.06×, 3.24× | 1.62×, 1.71× | -0.012 / -0.030 | 0.00611 / 0.00080 |

### Verification of the Wiener floors with oracle Wiener predictors

To verify that the single-exposure ($W_{1\mathrm{exp}}$) and cross-exposure pooled ($W_{\mathrm{pool}}$) floors represent realizable accuracy — and therefore genuine headroom for a new PSF model — we added `fit_predict_wiener_oracle` (`OracleWienerFitter(pooled=False)` and `OracleWienerFitter(pooled=True)`), the exact linear-Gaussian posterior mean using the true component covariances and star noise variances from `wiener_bound`, and scored both through `psf.benchmark` on the exact same $N = 10$ CRN keys (`OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py --n-keys 10 --workers 2`):

| Level (200 s, $N=10$) | `poly_ccd` $e$ RMS | `fp6+gp8` $e$ RMS | $W_{1\mathrm{exp}}$ | `wiener_1exp` $e$ RMS (`w1/W1`) | $W_{\mathrm{pool}}$ | `wiener_pool` $e$ RMS (`wp/Wp`) | $\sigma_{\delta\gamma}$ (`poly` / `fp6` / `w1` / `wp`) |
|---|---|---|---|---|---|---|---|
| `optics` | 0.00328 ± 0.00010 | 0.00223 ± 0.00005 | 0.00116 ± 0.00008 | 0.00124 ± 0.00010 (`1.069×`) | 0.00083 ± 0.00004 | 0.00081 ± 0.00005 (`0.977×`) | 0.00185 / 0.00126 / 0.00112 / 0.00069 |
| `atmosphere` | 0.00337 ± 0.00009 | 0.00273 ± 0.00009 | 0.00131 ± 0.00003 | 0.00129 ± 0.00004 (`0.982×`) | 0.00112 ± 0.00002 | 0.00108 ± 0.00003 (`0.965×`) | 0.00188 / 0.00143 / 0.00103 / 0.00079 |
| `jitter` | 0.00337 ± 0.00009 | 0.00268 ± 0.00008 | 0.00141 ± 0.00003 | 0.00140 ± 0.00004 (`0.988×`) | 0.00111 ± 0.00003 | 0.00108 ± 0.00003 (`0.971×`) | 0.00197 / 0.00158 / 0.00120 / 0.00090 |
| `chip_edges` | 0.00338 ± 0.00009 | 0.00271 ± 0.00007 | 0.00158 ± 0.00003 | 0.00154 ± 0.00004 (`0.978×`) | 0.00130 ± 0.00003 | 0.00125 ± 0.00004 (`0.960×`) | 0.00196 / 0.00159 / 0.00124 / 0.00099 |
| `drift` | 0.00338 ± 0.00009 | 0.00273 ± 0.00008 | 0.00160 ± 0.00003 | 0.00156 ± 0.00004 (`0.975×`) | 0.00136 ± 0.00002 | 0.00130 ± 0.00003 (`0.959×`) | 0.00196 / 0.00163 / 0.00126 / 0.00103 |
| `sparse_binaries` | 0.00785 ± 0.00064 | 0.00390 ± 0.00017 | 0.00206 ± 0.00004 | 0.00223 ± 0.00008 (`1.080×`) | 0.00160 ± 0.00004 | 0.00165 ± 0.00005 (`1.036×`) | 0.00465 / 0.00236 / 0.00186 / 0.00130 |
| `heldout` | 0.00751 ± 0.00055 | 0.00394 ± 0.00012 | 0.00244 ± 0.00007 | 0.00257 ± 0.00010 (`1.054×`) | 0.00231 ± 0.00007 | 0.00244 ± 0.00009 (`1.056×`) | 0.00466 / 0.00251 / 0.00218 / 0.00210 |

What this verification confirms:

- **Exact match where the linear-Gaussian assumptions hold (`atmosphere`, `jitter`, `chip_edges`, `drift`):** `wiener_1exp` equals $W_{1\mathrm{exp}}$ within $1.0$–$1.5\,\mathrm{SE}$ (`0.975×`–`0.988×`; e.g. `0.00129 ± 0.00004` vs `0.00131 ± 0.00003` on `atmosphere`), and `wiener_pooled` reaches $W_{\mathrm{pool}}$ (`0.959×`–`0.977×`). The small $2$–$4\%$ conservative margin of $W_{\mathrm{pool}}$ comes from diagonal prior shrinkage over 6 CCDs in `_second_moment_prior`.
- **`optics` (`wiener_1exp` $+6.9\%$ above $W_{1\mathrm{exp}}$, `wiener_pooled` $0.977\times W_{\mathrm{pool}}$):** without atmospheric seeing, $T \approx 0.08\,\mathrm{arcsec}^2$ and the deterministic radial optical astigmatism across outer vs inner CCDs is non-Gaussian, causing extra single-exposure prior shrinkage bias plus second-order $e\,\delta T/T$ linearization error; pooling 5 exposures increases Fisher information $5\times$ and brings `wiener_pooled` straight onto $W_{\mathrm{pool}}$ (`0.00081` vs `0.00083`, $z = -0.78$).
- **`sparse_binaries` (`1.080×` / `1.036×`) and `heldout` (`1.054×` / `1.056×`):** both linear Gaussian predictors exceed the bound because 6% unresolved Gaia binaries and brighter-fatter add non-Gaussian contamination to `measured` that the bound omits from `noise_sigma`. Re-running both predictors with `use_clean_measured=True` (`total + noise` only) brings them back onto the floor (`0.969×` / `0.942×` on `sparse_binaries`, `0.970×` / `0.971×` on `heldout`) and separates the two opposing size biases on `heldout`: binaries plus brighter-fatter drive $\Delta m = -2.32 \times 10^{-3}$ while the $\lambda^{-0.73}$ bluer-galaxy chromatic shift alone produces $\Delta m = +2.67 \times 10^{-3}$.
- **Realizable headroom:** `wiener_pooled` directly achieves $0.00108$ in $e$ RMS ($\sigma_{\delta\gamma} = 0.00079$) on `atmosphere` and $0.00165$ ($\sigma_{\delta\gamma} = 0.00130$) on `sparse_binaries`, proving that `fp6+gp8`'s $2.0$–$2.7\times$ gap above $W_{\mathrm{pool}}$ is genuine reducible error.

### Headroom for a new PSF model at each level

- **`optics`:** `fp6+gp8` sits $2.75\times$ above the pooled Wiener floor (`0.00223` vs `0.00083`, 63% RMS headroom) because its coarse $2 \times 4$ static cells under-resolve smooth intra-chip optical gradients.
- **`atmosphere`:** `fp6+gp8` sits $2.44\times$ above the pooled floor (`0.00273` vs `0.00112`, 59% headroom), adding `+0.00017 ± 0.00004` ($+3.8\sigma$ CRN step) in $\sigma_{\delta\gamma}$ from 200 s turbulence that isotropic `gp8` and coarse static cells leave uncaptured.
- **`jitter`:** `fp6+gp8` sits $2.42\times$ above the pooled floor (`0.00268` vs `0.00111`, 59% headroom) while $W_{\mathrm{pool}}$ stays flat (`0.00112 -> 0.00111`) because cross-CCD pooling nails exposure-wide jitter cleanly.
- **`chip_edges`:** `fp6+gp8` sits $2.08\times$ above the pooled floor (`0.00271` vs `0.00130`, 52% headroom), with zero CRN degradation (`+0.00001 ± 0.00002` in $\sigma_{\delta\gamma}$) because static `fp6` absorbs per-CCD height, tilt, and 4612-px flatness jumps.
- **`drift`:** `fp6+gp8` sits $2.01\times$ above the drift-aware pooled floor (`0.00273` vs `0.00136`, 50% headroom) and degrades by `+0.00004 ± 0.00002` ($+2.2\sigma$ CRN step) while per-exposure `poly_ccd` is unchanged (`-0.00000 ± 0.00001`), showing direct headroom for temporal correlation pooling across exposures.
- **`sparse_binaries`:** `fp6+gp8` sits $2.44\times$ above the pooled floor (`0.00390` vs `0.00160`, 59% headroom) after jumping `+0.00073 ± 0.00014` ($+5.3\sigma$) in $\sigma_{\delta\gamma}$, making binary outlier rejection plus smooth optical pooling the single largest gain on sparse sky.
- **`heldout`:** `fp6+gp8` sits $1.71\times$ above the pooled floor (`0.00394` vs `0.00231`, 41% ellipticity headroom), and reducing its multiplicative bias ($\Delta m = -1.32 \times 10^{-3} \pm 0.23 \times 10^{-3}$) and $-3.0\%$ shrinkage requires a colour- and flux-aware model.

### Choosing $N$, cost in core-minutes, and cluster command

To keep the paired-difference standard error below 10% of the `fp6+gp8` vs `poly_ccd` $\sigma_{\delta\gamma}$ gap across every level requires $N = 64$ (`DEFAULT_N_KEYS = 64`: $N_{10\%} = 7$ on `optics`, $25$ on `atmosphere` and `sparse_binaries`, $37$–$42$ on `heldout`, `chip_edges`, and `jitter`, and $62$ on `drift`, where temporal drift narrows the static-`fp6` gap to `0.00033`).
At `9.35 core-min/key` across all 7 levels (`0.69` `optics`, `1.11` `atmosphere`, `0.79` `jitter`, `0.91` `chip_edges`, `1.23` `drift`, `0.25` `sparse_binaries`, `4.38` `heldout`), $N = 64$ costs `~598 core-min` (~10.0 CPU core-hours, or `~19 min` wall time on 32 cores):

```bash
sbatch --cpus-per-task=32 --mem=64G --time=01:00:00 slurm/run.sh \
    python scripts/run_psf_benchmark_ladder.py --n-keys 64 --workers 32
```

## Real-data and chromatic checks

- **Chromatic PSF** (`scripts/validate_psf_chromatic.py`): matches `galsim.ChromaticAtmosphere` to $5.3 \times 10^{-5}$ in size and $2.2 \times 10^{-5}$ in ellipticity in MegaCam $r$.
- **Real UNIONS stars** (`scripts/validate_psf_real_unions.py`, 200 exposures, 40,869 reserve stars): `fp6` cuts mean $\delta T / T$ bias $13\times$ ($-0.712\% \to -0.055\%$) against ShapePipe PSFEx; Piff reaches $r(g_1) = 0.9972$ and $r(T) = 0.9946$.
- **Wind anisotropy on 20 s exposures** (`scripts/validate_psf_closure.py`): isotropic `gp8` leaves a $1.41$ along- vs across-wind residual anisotropy ratio and cuts $\rho_1(0.64')$ from $2.18 \times 10^{-5}$ to $9.9 \times 10^{-6}$.
