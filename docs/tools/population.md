# `population`: multi-band galaxy, star, and quasar populations

`narcissus.galaxies.population` assigns the properties a survey measures to objects on a lightcone: multi-band fluxes in any filter curves, half-light radii, Sérsic indices, intrinsic ellipticities, photometric noise and spectroscopic selection probabilities.
Galaxies come in blue and red populations, each with a redshift-evolving Schechter luminosity function and spectral energy distributions (SEDs) mixed from the five Blanton & Roweis (2007) templates; stars follow the Pickles (1998) main sequence, and quasars a double power-law luminosity function with a composite spectrum.
The population model is differentiable in JAX, so its parameters can be tuned to real photometry by gradient descent.

## Usage

```python
import jax
from narcissus.galaxies import population as pop

bands = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
tables = pop.sed_tables(bands)
params = pop.default_params()  # UNIONS DR6-tuned defaults

# Clustered: n(z) for clustering.sample_galaxies, then attach properties
nz = pop.galaxy_nz(params.galaxies, tables, mag_limit=24.5, band="cfht_megacam-r")
props = pop.sample_galaxy_properties(
    params.galaxies, tables, z, pop_idx, jax.random.key(1),
    mag_limit=24.5, band="cfht_megacam-r",
)

# Unclustered galaxies, stars and quasars over 1 deg^2, then photometric noise
field = pop.sample_population(params, tables, area=1.0, key=jax.random.key(0),
                              mag_limit=24.5, band="cfht_megacam-r")
obs = pop.observe(field.flux, field.hlr, jax.random.key(2), noise, detection_band=2)
```

`sed_tables` accepts any of the 41 shipped filter curves (CFHT MegaCam, HSC, Pan-STARRS, DECam, SDSS, LSST, Euclid, Bessell) or custom `(wavelength, response)` pairs.
`galaxy_nz` feeds [`clustering.sample_galaxies`](clustering.md) for clustered positions; `observe` adds Gaussian-aperture flux recovery, sky and Poisson noise, and PSF-convolved radius measurement.
`galaxy_log_density` and `star_log_density` give exact log densities for gradient-based tuning with `fit`, and `sersic_morphology` converts external Sérsic-fit catalogues into the package's size and ellipticity conventions.
Magnitudes are AB and fluxes in nanomaggies.

## Validation

Numbers from `scripts/validate_population.py`.

- **Gradients:** JAX gradients of `galaxy_nz`, `sample_galaxy_properties`, `galaxy_log_density`, `star_log_density`, `observe` and `spectroscopic_selection` match central finite differences to $10^{-4}$–$10^{-5}$ relative.
- **Tuning to UNIONS DR6:** six rounds of importance-weighted gradient descent (160 s on one A100 MIG slice) against 8.11M extended galaxies, 1.51M point sources and 129k spectroscopic redshifts over 190.1 deg² ($18 < r < 24.5$).
  Total variation distance (half the summed absolute difference of normalised histograms) falls from 0.102 to 0.0081 for $r$-band counts, from 0.452 to 0.063 for size-magnitude, and from 0.217 to 0.079 for $(r, g-r)$.
- **Zero-refit DES deep fields:** the UNIONS-tuned parameters, evaluated in DECam $griz$ against 536,774 detections over 5.88 deg², reduce total variation on every colour plane ($(g-r, r-i)$ from 0.344 to 0.204), with counts at 0.863× observed.
- **Against other codes:** pushed through the same UNIONS noise model, tuned `narcissus` has the lowest total variation on all four colour planes, e.g. $(g-r, r-i)$ 0.156 against 0.244 for `galsbi` and 0.177 for `skypy`.
- **Speed:** on an A100 GPU, `sample_population` generates 10 deg² ($r < 24.5$, 521k galaxies) in 1.84 s, 6× faster than `skypy` on 4 CPUs; `observe` runs at 3.09M obj/s on 4 CPUs, 3× faster than `photerr`.

![UNIONS DR6 forward-model tuning across counts, colours, sizes, and spectroscopic selection](../figures/population_tuning.png)
*After tuning (orange), the model follows UNIONS DR6 data (black) in counts, colours, sizes and the spectroscopic subsample far more closely than the starting parameters (teal).*

## Limits

- SEDs are five empirical templates, with no explicit emission lines, dust curves or star-formation histories; the reddest $g - r$ peak of $z \approx 0.5$ luminous red galaxies is $\sim 0.2$ mag short.
- $\phi^*(z)$ is extrapolated at high redshift: integrating to $z = 6$ oversamples faint blue galaxies $6.8\times$, which makes 10 deg² on 4 CPUs slower than `skypy` (49.6 s vs 31.8 s); set `z_max` to the range of interest.
- `sample_population` is unclustered; use `galaxy_nz` with [`clustering`](clustering.md) for clustered catalogues.
- No Galactic extinction or blending; apply them downstream.
- Distances are fixed per `SedTables` and not differentiated; rebuild it to change $(\Omega_m, h)$.
- `sersic_morphology` cannot infer a catalogue's position-angle convention or clip Sérsic indices beyond the supported range; the caller decides both.
