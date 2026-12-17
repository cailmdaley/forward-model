# `psf`: PSF models and physical PSF simulation

`narcissus.images.psf` keeps apart the true PSF that enters the telescope (`psf_true`) and the PSF model a survey fits to its stars (`psf_model`); both follow the [`PsfField`](contracts.md) protocol and return unit-sum postage stamps.
For `psf_true`, `PhysicalPsfField` simulates a ground-based exposure from frozen-flow von Kármán phase screens, optics, differential chromatic refraction (DCR) and charge diffusion with GalSim, and `ResidualPsfExField` perturbs a real PSFEx model by the error measured on real stars, so that a refit has a realistic model error to make.
For `psf_model`, it wraps Piff and PSFEx and adds two corrections fitted in focal-plane moment space: `fp6`, a hierarchical per-exposure size correction, and `gp8`, a Gaussian-process interpolation of atmospheric residuals.
`psf.chromatic` gives the PSF averaged over an object's spectrum as an ordinary GalSim profile.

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

`render_physical_psf_grid` pre-renders an exposure onto per-CCD stamp grids for fast use in [`images`](images.md) injection.
`fit_fp6_exposure` and `predict_gp8` take star and model moments $(T, e_1 T, e_2 T)$ directly; `sed_weighted_psf` and `chromatic_psf_moments` take a spectrum and a bandpass.
The [API reference](../api/images.md) lists the options.

## Validation

- **Chromatic PSF** against `galsim.ChromaticAtmosphere` for 8 Pickles stars and 5 galaxy templates at $z = 0, 0.5, 1$, 40° from the zenith: size within $5.3\times10^{-5}$ (MegaCam $r$) and $2.8\times10^{-4}$ (LSST $g$), ellipticity within $2.2\times10^{-5}$ and $1.2\times10^{-4}$, centroid within 0.02 mas.
- **`PhysicalPsfField` size** against GalSim's analytic von Kármán PSF for the same turbulence, 300 s exposures: $T$ 0.9% to 1.1% small from no dome seeing to 0.6″ of it, at the default 0.5 m screen pixels.
- **`fp6` on real UNIONS stars**, 200 exposures with 40,869 held-out reserve stars, against ShapePipe v2 PSFEx: mean $\delta T/T$ bias cut 13× ($-0.712\% \to -0.055\%$) with no ellipticity leakage ($\delta e_{1,2}$ RMS $0.00980/0.00971$ vs $0.00975/0.00968$).
- **Piff** on real MegaCam exposure `2086786`, 90 held-out stars, against ShapePipe's PSFEx: star-by-star parity $r(g_1) = 0.9972$, $r(T) = 0.9946$.
- **`ResidualPsfExField`**: real stars measured against it lose the size pattern of PSFEx (δT/T cell-map rms 1.02% → 0.56%, the noise floor) on six exposures, in-sample.

Unit tests are in `tests/test_psf.py`; numbers from `scripts/validate_psf_chromatic.py`, `scripts/validate_psf_physical.py` and `scripts/validate_psf_real_unions.py`.

![PSF size against effective wavelength for stars and galaxies, and convergence with the number of wavelengths](../figures/psf_chromatic_validation.png)

*Galaxies with spectral breaks or lines fall off the stellar size–wavelength relation by up to 0.3% (left), and the error against GalSim falls as $n_\lambda^{-2}$ when the spectrum is averaged within each wavelength bin (right).*

## Limits

- Not differentiable: the physical renderer uses GalSim photon shooting, and `fp6` and `gp8` use NumPy and SciPy.
- Dome seeing and per-exposure ellipticity from guiding are inputs, not predicted from telemetry. An atmosphere-only `PhysicalPsfField` driven by real Maunakea seeing gives a PSF about half the size of real UNIONS stars (ratio 0.48, with 0.5 m screens and `kcrit=0.2`).
- At the default 0.5 m screen pixels the PSF ellipticity scatter is about 20% low; use 0.35 m or finer (twice the memory) when PSF anisotropy matters.
- `PhysicalPsfField` uses a power-law SED in a top-hat bandpass by default.
- `psf.chromatic` moments are unweighted; adaptive (HSM) moments respond less to a Moffat's wings.
