# `psf`: PSF models and physical PSF simulation

`narcissus.images.psf` keeps two point-spread functions (PSFs) apart: the true PSF of an exposure (`psf_true`) and the PSF model that a survey fits to its stars (`psf_model`).
Both implement the [`PsfField`](contracts.md) protocol and return unit-sum postage stamps.
For `psf_true`, `PhysicalPsfField` uses GalSim to simulate a ground-based exposure from frozen-flow von Kármán phase screens, optics, differential chromatic refraction (DCR), and charge diffusion.
`ResidualPsfExField` instead perturbs a real PSFEx model by the residual error of PSFEx on real stars, so that a refit makes a realistic model error.
For `psf_model`, `psf` wraps Piff and PSFEx and adds two corrections fitted in focal-plane moment space: `fp6`, a hierarchical per-exposure size correction, and `gp8`, a Gaussian-process interpolation of atmospheric residuals.
`psf.chromatic` returns the PSF averaged over an object's spectrum as an ordinary GalSim profile.

## Usage

```python
from narcissus.images.psf import (AtmosphereConfig, OpticsConfig, PhysicalPsfConfig,
                                  PhysicalPsfField, SiteConfig)

cfg = PhysicalPsfConfig(
    ra0_deg=150.0, dec0_deg=30.0, site=SiteConfig(),
    atmosphere=AtmosphereConfig(airmass=1.15, dimm_seeing_arcsec=0.65, mass_seeing_arcsec=0.32),
    optics=OpticsConfig(night_state=(0.05, 0.1, -0.05)),
    n_photons=200_000, seed=42,
)
psf_true = PhysicalPsfField(cfg)
stamp = psf_true.eval(150.05, 30.02, exp_id=2074309, ccd_id=12, band="cfis_megacam_r", color=1.1)
```

`render_physical_psf_grid` pre-renders an exposure onto per-CCD stamp grids, so that [`images`](images.md) injection runs fast.
`fit_fp6_exposure` and `predict_gp8` take star and model moments $(T, e_1 T, e_2 T)$ directly; `sed_weighted_psf` and `chromatic_psf_moments` take a spectrum and a bandpass.
The [API reference](../api/images.md) lists the options.

## Validation

- **Chromatic PSF** against `galsim.ChromaticAtmosphere` for 8 Pickles stars and 5 galaxy templates at $z = 0, 0.5, 1$, 40° from the zenith: size within $5.3\times10^{-5}$ (MegaCam $r$) and $2.8\times10^{-4}$ (LSST $g$), ellipticity within $2.2\times10^{-5}$ and $1.2\times10^{-4}$, centroid within 0.02 mas.
- **`PhysicalPsfField` size** against GalSim's analytic von Kármán PSF for the same turbulence, 300 s exposures: $T$ is 0.9% to 1.1% too small, from no dome seeing to 0.6″ of it, at the default 0.5 m screen pixels.
- **`fp6` on real UNIONS stars**, 200 exposures with 40,869 held-out reserve stars, against ShapePipe v2 PSFEx: `fp6` cuts the mean $\delta T/T$ bias 13× ($-0.712\% \to -0.055\%$) with no ellipticity leakage ($\delta e_{1,2}$ RMS $0.00980/0.00971$ against $0.00975/0.00968$).
- **Piff** on real MegaCam exposure `2086786`, 90 held-out stars, against ShapePipe's PSFEx: star-by-star parity $r(g_1) = 0.9972$, $r(T) = 0.9946$.
- **`ResidualPsfExField`** on six exposures, in-sample: real stars measured against it lose the PSFEx size pattern (δT/T cell-map rms 1.02% → 0.56%, the noise floor).

The unit tests are in `tests/test_psf.py`; we computed the numbers with `scripts/validate_psf_chromatic.py`, `scripts/validate_psf_physical.py`, and `scripts/validate_psf_real_unions.py`.

![PSF size against effective wavelength for stars and galaxies, and convergence with the number of wavelengths](../figures/psf_chromatic_validation.png)

*Galaxies with spectral breaks or lines deviate from the stellar size–wavelength relation by up to 0.3% (left), and the error against GalSim falls as $n_\lambda^{-2}$ with the spectrum averaged within each wavelength bin (right).*

## Limitations

- Not differentiable: `PhysicalPsfField` uses GalSim photon shooting, and `fp6` and `gp8` use NumPy and SciPy.
- You supply dome seeing and per-exposure ellipticity from guiding as inputs; `psf` doesn't predict them from telemetry. With real Maunakea seeing and atmosphere only, `PhysicalPsfField` gives a PSF about half the size of real UNIONS stars (ratio 0.48, with 0.5 m screens and `kcrit=0.2`).
- When PSF anisotropy matters, use screen pixels of 0.35 m or finer (twice the memory): at the default 0.5 m, the PSF ellipticity scatter is about 20% low.
- By default, `PhysicalPsfField` uses a power-law spectral energy distribution (SED) in a top-hat bandpass.
- `psf.chromatic` computes unweighted moments; adaptive (HSM) moments respond less to the wings of a Moffat profile.
