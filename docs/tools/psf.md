# `psf`: PSF models, physical PSF oracle, and closure diagnostics

`narcissus.images.psf` separates the true point-spread function (PSF) of an exposure (`psf_true`) from the PSF model fitted to stars (`psf_model`).
Both implement [`PsfField`](contracts.md) and return unit-sum stamps.
`PhysicalPsfField` simulates ground-based exposures in GalSim from frozen-flow von Kármán phase screens, Zernike optics, per-CCD height offsets and tilts, per-exposure anisotropic Gaussian guiding jitter drawn from explicit latents, differential chromatic refraction (DCR), and charge diffusion.
`physical.simulate_star_moments` evaluates each component separately and together in unweighted second-moment space $(T, M_1, M_2)$, where convolution adds linearly, and adds S/N-scaled measurement noise.
`ResidualPsfExField` perturbs a real PSFEx model by its measured star residuals.
For `psf_model`, `psf` wraps Piff and PSFEx and provides focal-plane `fp6`, atmospheric `gp8`, and a per-CCD polynomial baseline (`fit_predict_poly_ccd`).
`psf.closure` scores any model against a component trace, splitting error into jitter (per-exposure constant), optics (focal-plane-fixed cells), atmosphere (per-exposure correlated, along and across the wind and across chip edges), and white frames, plus `treecorr` $\rho_1$–$\rho_5$ statistics and 2D error power spectra.
`psf.chromatic` averages a PSF over an object's spectrum as a GalSim profile.

## Usage

```python
import jax
from narcissus.images import psf

layout, centers_as = psf.megacam_layout(nx_ccd=4, ny_ccd=2)
latents = psf.draw_psf_latents(jax.random.key(0), n_exp=6, n_stars=3120, n_ccd=layout.n_ccd)
heights, tilts = psf.ccd_pathologies_from_latents(latents["ccd"], centers_as)
optics = psf.OpticsConfig(ccd_height=heights, ccd_tilt=tilts, ccd_centers_arcsec=centers_as)

trace = psf.simulate_star_moments(
    exp_idx, ccd, u_arcmin, v_arcmin, snr,
    optics=optics, atmosphere=psf.AtmosphereConfig(), latents=latents,
)
pred = psf.fit_predict_fp6_gp8(train_trace, test_trace, ccd_centers_arcmin=layout.ccd_centers_arcmin)
report = psf.closure(test_trace, pred)
```

Use `render_physical_psf_grid` to pre-render exposure grids for [`images`](images.md) injection, or call `chromatic_psf_moments` for spectrum-weighted moments.
See the [API reference](../api/images.md) for all options.

## Validation

- **Additivity and jitter** (`OMP_NUM_THREADS=2 python scripts/validate_psf_closure.py`, 6 exposures, 8 MegaCam CCDs, 3,120 stars, $10^5$ photons/stamp): component sums match full `PhysicalPsfField` to 0.33% RMS in $T$ (mean $-0.13\%$) and $0.00125 / 0.00144$ RMS in $M_{1,2}/T$. At MegaCam baseline $T_0 = 0.310\,\mathrm{arcsec}^2$, `DEFAULT_JITTER_SIGMA_ANISO_ARCSEC = 0.0857` arcsec (`sigma_iso = 0.030` arcsec) adds $0.0216$ ellipticity RMS, bringing the $0.0151$ baseline to $0.0264$.
- **Closure benchmark** (same script, 40 training and 25 held-out stars per CCD, $\mathrm{S/N} \in [50, 300]$, 20 s exposures, $L_0 = 50$ m, `kcrit = 0.2`, 0.35 m screen pixels): `fp6` + `gp8` cuts ellipticity error from $0.00450$ to $0.00354$ (size $0.91\% \to 0.82\%$), atmospheric error from $0.00290$ to $0.00158$, chip-edge jump from $0.00282$ to $0.00044$, and $\rho_1(0.64')$ from $2.18\times 10^{-5}$ to $9.9\times 10^{-6}$. Because `gp8` uses an isotropic kernel, its residual retains along- vs across-wind anisotropy of $1.41$.
- **Chromatic PSF** (`scripts/validate_psf_chromatic.py`): matches `galsim.ChromaticAtmosphere` to $5.3\times 10^{-5}$ in size and $2.2\times 10^{-5}$ in ellipticity (MegaCam $r$).
- **Real UNIONS stars** (`scripts/validate_psf_real_unions.py`, 200 exposures, 40,869 reserve stars): `fp6` cuts mean $\delta T / T$ bias $13\times$ ($-0.712\% \to -0.055\%$) against ShapePipe PSFEx; Piff reaches $r(g_1) = 0.9972$, $r(T) = 0.9946$.

Tests: `tests/test_psf.py`, `tests/test_psf_chromatic.py`, and `tests/test_psf_closure.py`.

![Ellipticity and fractional size error power against angular scale for per-CCD polynomial interpolation and fp6 plus gp8, with the true atmosphere spectrum and star-noise floor](../figures/psf_closure_power.png)

*Held-out error power $P(\theta)$ from `scripts/validate_psf_closure.py`. The atmosphere crosses the training-star noise floor at $\theta_* = 6.3'$ in ellipticity and $4.8'$ in size; `fp6` + `gp8` suppresses large-scale atmospheric power and avoids small-scale polynomial overfitting.*

## Limitations

- Not differentiable: `PhysicalPsfField` shoots photons in GalSim; `fp6`, `gp8`, and `closure` use NumPy, SciPy, and `treecorr`.
- Photon shooting limits local runs to a few exposures; a 40-CCD, 100-exposure UNIONS-scale run ($\sim 2.4\times 10^5$ stars) requires a cluster ($\sim 10$–$15$ CPU core-hours at $10^5$ photons/stamp).
- With 6 exposures, `fp6`'s 64-cell static map retains $0.00129$ optics ellipticity RMS; stacking 50–100 exposures drives that floor down.
- Use screen pixels $\le 0.35$ m when anisotropy matters; at $0.5$ m ellipticity scatter is about 20% low.
- `simulate_star_moments` uses unweighted moments rather than adaptive (HSM) moments so components add linearly.
