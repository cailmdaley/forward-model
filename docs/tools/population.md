# `population`: multi-band galaxy, star, and quasar populations

## What it does

`population` assigns the physical and photometric properties a survey measures to objects on a lightcone: multi-band fluxes in arbitrary filter curves, circularised half-light radii, Sérsic indices, intrinsic ellipticities, photometric noise, and spectroscopic selection probabilities.
It models three populations in a single JAX module:

- **Galaxies** in two populations — blue (index 0) and red (index 1) — each with a Schechter luminosity function in rest-frame Bessell $B$-band absolute magnitude whose characteristic magnitude $M^*(z)$ and normalisation $\phi^*(z)$ evolve with redshift; spectral energy distributions (SEDs) mixing the five Blanton & Roweis (2007) templates with redshift-evolving Dirichlet light fractions and Madau (1995) intergalactic absorption; lognormal physical half-light radii scaling with luminosity and $(1 + z)$; lognormal Sérsic indices; and Beta-distributed intrinsic shear ellipticities.
- **Stars** along the Pickles (1998) solar-metallicity main sequence (A0 V to M6 V) in two components, each with power-law $V$-band counts and a Gaussian latent spectral type.
- **Quasars** with the Palanque-Delabrouille et al. (2016) pure-luminosity-evolution double power-law luminosity function and the Selsing et al. (2016) composite spectrum.

`sed_tables` tabulates template band fluxes on a uniform redshift grid for any sequence of shipped or custom `(wavelength, response)` filter curves (`bandpass_names` lists the 41 shipped curves covering CFHT MegaCam, HSC, Pan-STARRS, DECam, SDSS, LSST, Euclid, and Bessell).
`galaxy_nz` returns the redshift distribution $dN/dz$ for each galaxy population complete to a magnitude limit; pass it to [`clustering.sample_galaxies`](clustering.md) for clustered sky positions and call `sample_galaxy_properties` to attach fluxes, sizes, and shapes, or call `sample_population` to draw an unclustered area containing galaxies, stars, and quasars together.
`observe` applies size-dependent Gaussian-aperture (GAaP-like) flux recovery, sky and Poisson noise, and PSF-convolved radius measurement.
`spectroscopic_selection` evaluates the probability that an object is targeted by overlapping magnitude- and colour-selected spectroscopic programmes and receives a secure redshift.
`galaxy_log_density` and `star_log_density` evaluate the exact latent-variable log densities, enabling gradient-based tuning of all parameters with `fit` via importance-weighted histograms.
`sersic_morphology` converts external semi-major Sérsic-fit catalogues ($r_{\rm maj}$, axis ratio $q = b/a$, Sérsic index $n$, optional position angle and pixel aperture radii) into `population` conventions ($r_{50,\rm circ} = r_{\rm maj}\sqrt{q}$, reduced-shear ellipticity $|e| = (1-q)/(1+q)$, and spin-2 components in `IAU` or `HEALPix`).
`truth_catalog` packs any sampled population and sky positions into a [`TruthCatalog`](../design.md).

**Differentiability.** `galaxy_nz`, `sample_galaxy_properties` (pathwise and implicit gradients), `observe` (pathwise), `spectroscopic_selection`, `galaxy_log_density`, and `star_log_density` are differentiable in JAX. `sed_tables` (one-time NumPy bandpass integration) and `sample_population` (discrete Poisson counts) are not differentiable; tune population parameters through `galaxy_log_density` and `star_log_density`.

## Use it

```python
import jax
import numpy as np
from narcissus.galaxies import population as pop

# 1. Tabulate template band fluxes for your survey filters
bands = ("cfht_megacam-u", "hsc2017-g", "cfht_megacam-r", "panstarrs-i", "hsc2017-z")
tables = pop.sed_tables(bands)
params = pop.default_params()  # UNIONS DR6-tuned defaults

# 2. Sample an unclustered 1 deg^2 field complete to r < 24.5
field = pop.sample_population(
    params, tables, area=1.0, key=jax.random.key(0),
    mag_limit=24.5, band="cfht_megacam-r",
)

# 3. Or attach properties to clustered redshifts from narcissus.galaxies.clustering
nz = pop.galaxy_nz(params.galaxies, tables, mag_limit=24.5, band="cfht_megacam-r")
# After drawing (ra, dec, z) per population with galaxies.sample_galaxies:
props = pop.sample_galaxy_properties(
    params.galaxies, tables, z, pop_idx, jax.random.key(1),
    mag_limit=24.5, band="cfht_megacam-r",
)

# 4. Apply photometric noise and measured radius
noise = pop.NoiseModel(
    sky_noise=np.array([0.044, 0.016, 0.023, 0.054, 0.058]),
    aperture=np.array([2.1, 11.4, 1e3, 1e3, 1.9]),
    poisson_scale=np.zeros(5),
    depth_scatter=np.full(5, 0.2),
    psf_hlr=0.34, psf_scatter=0.046,
    radius_scale=1.0, radius_noise=0.0,
)
obs = pop.observe(field.flux, field.hlr, jax.random.key(2), noise, detection_band=2)

# 5. Export to TruthCatalog
cat = pop.truth_catalog(field, ra, dec, bands=("u", "g", "r", "i", "z"))

# 6. Convert an external semi-major Sersic-fit catalogue to population conventions
morph = pop.sersic_morphology(r_maj_arcsec, axis_ratio, sersic_n, pa_deg=pa_deg)
# morph.hlr = r_maj * sqrt(q), morph.e_abs = (1 - q) / (1 + q), morph.e1, morph.e2, morph.valid
```

**Conventions.** All magnitudes are AB; fluxes are in nanomaggies ($m = 22.5 - 2.5\log_{10} f$); half-light radii are circularised in arcsec; ellipticities are shear-type ($|e| = (1 - q)/(1 + q)$) in the HEALPix spin-2 convention; `sed_tables` uses a flat $\Lambda$CDM cosmology ($\Omega_m = 0.3$, $h = 0.7$ by default).

## Checked against

**Unit and gradient checks (`tests/test_population.py`, 14 tests passing).**
Luminosity and angular-diameter distances match `scipy.integrate.quad` to $< 10^{-4}$ mag and $10^{-5}$ relative; rest-frame $B$-band template flux extrapolates to unity at $z \to 0$ within $2 \times 10^{-3}$; Pickles stellar $g - r$ reddens monotonically along the main sequence; Lyman-break IGM absorption dims $u/r < 0.05$ by $z = 3.5$; sampled counts and absolute magnitudes match `galaxy_nz` and the analytic Schechter distribution within Poisson noise; importance reweighting via `galaxy_log_density` reproduces direct sampling at shifted $M^*$ within $5\sigma$; and JAX gradients of `galaxy_nz`, `sample_galaxy_properties`, `galaxy_log_density`, `star_log_density`, `observe`, and `spectroscopic_selection` match central finite differences to $10^{-4}$–$10^{-5}$ relative.

**Forward-model tuning against UNIONS DR6 photometry and spectroscopic subsample (`results/population_validation.json`).**
As a technical forward-modelling target (reproducing multi-band photometry, sizes, colours, and spectroscopic selection), the population, star, detection, and four-programme spectroscopic-selection parameters were tuned by 6 rounds of importance-weighted Adam gradient descent (200 steps/round, 160 s total on one NVIDIA A100 MIG slice) against 8.11M extended galaxies, 1.51M point sources, and 129k matched spectroscopic redshifts over 190.1 deg² of UNIONS DR6 (`cfht_megacam-u`, `hsc2017-g`, `cfht_megacam-r`, `panstarrs-i`, `hsc2017-z`, $18 < r < 24.5$).
Poisson deviance across all 12 joint histograms fell from 44,780 to 4,889 (galaxy ESS 181k / 551k draws):

| Distribution (UNIONS DR6, $18 < r < 24.5$) | Total variation (initial) | Total variation (tuned) | Observed / Tuned total |
|---|---:|---:|---:|
| Extended $r$-band counts (`ext_r`) | 0.102 | **0.0081** | 8.11M / 8.12M (+0.1%) |
| Extended colour-magnitude $(r, g-r)$ | 0.217 | **0.079** | 8.06M / 7.97M |
| Extended colour-colour $(g-r, u-g)$ | 0.296 | **0.190** | 8.00M / 7.87M |
| Extended colour-colour $(g-r, r-i)$ | 0.312 | **0.159** | 7.82M / 7.84M |
| Extended colour-colour $(r-i, i-z)$ | 0.293 | **0.242** | 7.57M / 7.71M |
| Extended size-magnitude $(r, \log_{10} R)$ | 0.452 | **0.063** | 8.11M / 8.11M (+0.03%) |
| Point sources $(r, g-r)$ | 0.298 | **0.108** | 1.51M / 1.44M |
| Spectroscopic subsample $(z, r)$ | 0.438 | **0.154** | 129.0k / 130.7k (+1.3%) |
| Spectroscopic subsample $(z, g-r)$ | 0.387 | **0.262** | 128.0k / 125.0k |

![UNIONS DR6 forward-model tuning across counts, colours, sizes, and spectroscopic selection](../figures/population_tuning.png)

*UNIONS DR6 data (black dots/contours), GalSBI-based starting parameters (teal), and gradient-tuned `narcissus.galaxies.population` (orange) across extended number counts, colour-magnitude, size-magnitude, $(g-r, u-g)$ colour-colour contours, and the colour-redshift and magnitude-redshift relations of the matched spectroscopic subsample.*

**Zero-refit cross-survey check on DES Y3/Y6 deep fields (`results/population_validation.json`).**
Evaluating the UNIONS-tuned parameters without refitting in DECam `griz` (`decam2014-{g,r,i,z}`) against 536,774 $\mathrm{S/N} > 5$ detections in 5.88 deg² of DES deep fields ($19 < i < 24.5$) reduces total variation distance relative to the GalSBI-based starting parameters on every colour plane: $(i, g-r)$ drops from 0.222 to **0.122**, $(g-r, r-i)$ from 0.344 to **0.204**, and $(r-i, i-z)$ from 0.311 to **0.180**, with total $19 < i < 24.5$ counts at 0.863× observed (78.8k vs 91.3k deg$^{-2}$).

**Landscape benchmark ([population landscape](../validation/landscape/population.md)).**
On an A100 GPU, `sample_population` generates 10 deg² ($r < 24.5$, 521k galaxies) in **1.84 s** (282k gal/s, 58× faster than `diffsky+dsps` on GPU and 6× faster than `skypy` on 4 CPUs); `observe` runs at **3.09M obj/s on 4 CPUs** (3× faster than `photerr`) and **579M obj/s on GPU**. Tuned `narcissus` achieves the lowest total variation distance to UNIONS DR6 of all six codes benchmarked.

Reproduce with `python scripts/validate_population.py --part all` and `python scripts/bench_population.py --area 1 --out <dir>`.

**Sérsic-fit catalogue conversion against C++ GalSim 2D profiles (`results/sersic_morphology_validation.json`).**
Rendering sheared `galsim.Sersic` profiles from the converted `(hlr, e1, e2, sersic_n)` over $q \in [0.20, 1.00]$ and $n \in \{0.5, 1.0, 2.0, 4.0\}$ at $0.02''/\mathrm{px}$ recovers the 50% enclosed flux inside the original semi-major ellipse $(r_{\rm maj}, q\,r_{\rm maj})$ to within $0.0012$ ($0.23\%$), recovers $(r_{\rm maj}, q, g)$ from the 50% isophote to $(0.20\%, 0.0018, 0.0036)$ across all $n$, and matches GalSim HSM `FindAdaptiveMom` to $0.0015$ in $q$ and $1.3\times 10^{-4}$ in $(g_1, g_2)$ across all four combinations of `pa_convention` (`ccw_from_x`, `east_of_north`) and `spin2` (`IAU`, `HEALPix`).
The same rendered profiles show that a circular-aperture half-light radius exceeds $r_{\rm maj}\sqrt{q}$ by $4.4\%$–$5.5\%$ at $q = 0.5$ and up to $34.2\%$ at $q = 0.2$, demonstrating why elliptical Sérsic conversion is required for elongated galaxies.
Reproduce with `python scripts/validate_sersic_morphology.py` (4 CPUs / 16 GB via `slurm/run.sh`).

![GalSim 2D verification of Sersic-fit morphology conversion and circular-aperture size bias](../figures/sersic_morphology_validation.png)

*Left: relative deviation from 0.500 of the 2D flux enclosed inside the original semi-major ellipse $(r_{\rm maj}, q\,r_{\rm maj})$ on GalSim profiles rendered from `sersic_morphology` outputs. Right: ratio of circular-aperture 50%-flux radius to $r_{\rm maj}\sqrt{q}$ across axis ratio $q$ and Sérsic index $n$.*

## Limits

- **Five-template empirical SED basis.** Galaxies are linear combinations of the five Blanton & Roweis (2007) `kcorrect` templates without explicit nebular emission-line strengths, dust attenuation curves, or physical star-formation histories. This leaves a residual $\sim 0.2$ mag deficit in the reddest $g - r$ peak of $z \approx 0.5$ luminous red galaxies and limits fidelity when extrapolating far into the rest-frame ultraviolet or near-infrared.
- **High-redshift $\phi^*(z)$ extrapolation.** `z_const` freezes $M^*(z)$ at high redshift but not $\phi^*(z)$. With the UNIONS-tuned blue $\phi^*$ slope (`phi_star_exp = +0.50`, constrained by $z \lesssim 1.5$ data), integrating to $z = 6$ oversamples faint high-$z$ blue galaxies by $6.8\times$ before an $r < 24.5$ cut, which makes 10 deg² CPU generation slower than `skypy` (49.6 s vs 31.8 s on 4 CPUs). Set `z_max` to the redshift range of interest or refit with a high-$z$ deep-field constraint when simulating $z > 2$ samples.
- **Unclustered sampling in `sample_population`.** `sample_population` draws Poisson counts with no sky positions or spatial clustering; for clustered 3×2pt catalogues, draw positions and redshifts from `galaxy_nz` via [`clustering.sample_galaxies`](clustering.md) and attach properties with `sample_galaxy_properties`.
- **No Galactic extinction or blending.** `sed_tables` produces unextincted fluxes (`Reddening.INTRINSIC`) and `observe` models isolated-object noise without source blending; apply Milky Way dust and image-level blending downstream.
- **Fixed cosmology per `SedTables`.** Cosmological distances and $dV/dz$ are precomputed in `sed_tables` and are not differentiated through; rebuild `SedTables` when changing $(\Omega_m, h)$.
- **Position angles need their convention.** `sersic_morphology` cannot tell whether a catalogue's angle runs from the image x axis or from North through East; check it against the catalogue's documentation or a few bright galaxies before using `e1` and `e2`.
- **Sérsic index range in downstream renderers.** `sersic_morphology` validates `sersic_n` against `sersic_range` without silently clipping; GalSim `Sersic` profiles support $n \in [0.3, 6.2]$ and `population` samples $n \in [0.3, 6.0]$, so callers converting external catalogues with $n$ up to 8 must decide explicitly how to filter or clip high-$n$ objects before image rendering.
