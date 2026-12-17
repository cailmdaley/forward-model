# `psf`: PSF models, physical PSF oracle, and closure benchmark

`narcissus.images.psf` separates the true point-spread function (PSF) of an exposure (`psf_true`) from the model fitted to stars (`psf_model`).
Both implement [`PsfField`](contracts.md) and return unit-sum stamps.
`PhysicalPsfField` simulates ground-based exposures in GalSim from frozen-flow von Kármán phase screens, Zernike optics, per-CCD height offsets and tilts, 0.5% chip non-flatness along the 4612-pixel axis, two-timescale temporal instrument-state drift, per-exposure anisotropic Gaussian jitter drawn from explicit latents, $\lambda^{-0.73}$ chromaticity with a focal-plane colour wedge, and charge diffusion.
`physical.simulate_star_moments` evaluates every component and their sum in unweighted second-moment space $(T, M_1, M_2)$, adding S/N-scaled noise, optional Gaia binaries, and brighter-fatter broadening to `measured`.
`psf.closure` splits held-out model errors into jitter, focal-plane optics, spatially correlated atmosphere (along and across the wind and across chip edges), and white frames, plus `treecorr` $\rho_1$–$\rho_5$ statistics, per-CCD Wiener bounds, shrinkage bias, shear-bias propagation, and 2D error power spectra.
`psf.benchmark` wraps the oracle and closure into a progressive 6-level ladder plus a disjoint-seed `heldout` pathology suite driven by one `fit_predict(train_stars, test_positions)` callable.
For `psf_model`, `psf` wraps Piff and PSFEx and provides `fp6`, `gp8`, and a per-CCD polynomial baseline (`fit_predict_poly_ccd`).

## Usage

```python
import jax
from narcissus.images import psf

report = psf.benchmark(psf.fit_predict_fp6_gp8, jax.random.key(0), level="drift")
print(report["headline"])
```

Call `psf.simulate_star_moments` and `psf.closure` directly for custom experiments, `render_physical_psf_grid` for [`images`](images.md) injection, or `chromatic_psf_moments` for spectrum-weighted moments.
See the [API reference](../api/images.md) and the [PSF closure study](../studies/psf-closure.md).

## Validation

We ran the 7-level benchmark ladder (`OMP_NUM_THREADS=2 python scripts/run_psf_benchmark_ladder.py`, 5 exposures, 6 CCDs, 200 s real UNIONS exposure time, UNIONS-randomised seeing, wind, optics, and star density):

| Level (200 s) | `poly_ccd` $\sigma_{\delta\gamma}$ | `fp6+gp8` $\sigma_{\delta\gamma}$ | `poly_ccd` $\Delta m$ | `fp6+gp8` $\Delta m$ | `poly_ccd` $e$ RMS | `fp6+gp8` $e$ RMS | Wiener $e$ | `poly_ccd` edge | `fp6+gp8` edge |
|---|---|---|---|---|---|---|---|---|---|
| `optics` | 0.00153 | 0.00112 | +0.00005 | +0.00006 | 0.00262 | 0.00197 | 0.00107 | 0.00166 | 0.00028 |
| `atmosphere` | 0.00201 | 0.00144 | -0.00016 | -0.00025 | 0.00448 | 0.00397 | 0.00307 | 0.00192 | 0.00055 |
| `jitter` | 0.00200 | 0.00148 | -0.00037 | -0.00054 | 0.00461 | 0.00365 | 0.00307 | 0.00343 | 0.00028 |
| `chip_edges` | 0.00168 | 0.00104 | -0.00005 | -0.00007 | 0.00463 | 0.00387 | 0.00315 | 0.00236 | 0.00000 |
| `drift` | 0.00217 | 0.00151 | -0.00045 | -0.00004 | 0.00472 | 0.00377 | 0.00317 | 0.00270 | 0.00059 |
| `sparse_binaries` | 0.00607 | 0.00255 | -0.00186 | -0.00052 | 0.01037 | 0.00499 | 0.00357 | 0.00524 | 0.00000 |
| `heldout` | 0.00599 | 0.00224 | -0.00090 | +0.00068 | 0.01010 | 0.00463 | 0.00355 | 0.01033 | 0.00053 |

Component additivity holds to 0.33% RMS in $T$ and $0.00125 / 0.00144$ in $M_{1,2}/T$ (`scripts/validate_psf_closure.py`, 20 s exposures).
Extending exposure time from 20 s to 60 s to 200 s (`scripts/validate_psf_exptime.py`, 1024 m screens) reduces atmospheric ellipticity RMS as $t_{\mathrm{exp}}^{-0.57}$ ($0.00273 \to 0.00150 \to 0.00073$) and moves the noise-crossing scale from $6.1'$ (20 s) to $11.1'$ (60 s) to $> 14'$ (200 s, extrapolating to $\sim 21'$–$25'$).
The [PSF closure study](../studies/psf-closure.md) reports full MegaCam component calibrations, shrinkage biases, real UNIONS checks, and cluster commands.
Tests live in `tests/test_psf.py`, `tests/test_psf_chromatic.py`, and `tests/test_psf_closure.py`.

![Ellipticity and fractional size error power against angular scale for 20 s exposures, overlaid with the 200 s atmosphere spectrum and star-noise floor](../figures/psf_closure_power.png)

*Held-out error power $P(\theta)$ on 20 s exposures (`scripts/validate_psf_closure.py`, crossing $\theta_* = 6.3'$ in ellipticity and $4.8'$ in size) with the 200 s atmosphere spectrum (`scripts/validate_psf_exptime.py`) overlaid to show its $12\times$ reduction.*

## Limitations

- Not differentiable: `PhysicalPsfField` shoots photons in GalSim; `fp6`, `gp8`, and `closure` use NumPy, SciPy, and `treecorr`.
- Local runs use 512–1024 m periodic screens over 6–8 CCDs; full 40-CCD, 100-exposure, 200 s runs with 4096 m screens need a cluster (~10–15 CPU core-hours).
- `simulate_star_moments` uses unweighted second moments rather than adaptive (HSM) moments so components add linearly.
