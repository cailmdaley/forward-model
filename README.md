<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

`narcissus` is a differentiable JAX toolbox for forward-modelling galaxy surveys, from cosmological parameters and matter shells on the lightcone to lensed galaxies, observing systematics, synthetic-source injection, and measured catalogues.
Every module is a plain function with explicit inputs (including random keys or latents) and outputs, validated against an established code, an analytic limit, or real survey data.
Built for UNIONS 3×2pt and Euclid × CMB lensing analyses, it composes freely for covariance mocks, constrained realisations, transfer-function emulation, image-level injection, and 3D full-shape clustering.

**[Documentation](https://cailmdaley.github.io/narcissus/)** | **[Design](https://cailmdaley.github.io/narcissus/design/)** | **[Benchmarks against the field](https://cailmdaley.github.io/narcissus/validation/landscape/)** | **[GLASS parity](https://cailmdaley.github.io/narcissus/validation/glass/)**

## Validation and performance

- **GLASS parity and gradients:** float64 map-for-map agreement ($10^{-14}$ to $10^{-11}$ relative RMS across shells, Born convergence, and shear) plus exact reverse-mode gradients through 1.3 million latent modes ([GLASS validation](https://cailmdaley.github.io/narcissus/validation/glass/)).
- **Lightcone speed and memory:** 6.6× to 8.0× faster than GLASS from random seed to full-sky HEALPix shear maps at `nside` 1024 to 4096 on 32 CPU cores, and 11.6× to 14.3× faster in `float32` harmonic mode using 26% to 46% of GLASS's peak memory when streamed ([speed](https://cailmdaley.github.io/narcissus/validation/speed/)).
- **Non-Limber angular spectra:** $\Delta\chi^2 = 0.54$ on the LSST DESC N5K benchmark (under the target of 1) in 43 ms on one CPU core and 4.3 ms on an NVIDIA A100 slice ([angular spectra](https://cailmdaley.github.io/narcissus/validation/landscape/spectra/)).
- **3×2pt closure to cosmology:** 64 UNIONS-scale mock catalogues, measured with NaMaster and fitted with the differentiable `spectra` theory vector by NUTS, return all seven cosmological and nuisance parameters within $0.13\sigma$; the $S_8$ error is understated by 1.38× by the Gaussian covariance ([closure](https://cailmdaley.github.io/narcissus/validation/closure/)).
- **Ten-stage field benchmark:** head-to-head accuracy, speed, and memory comparisons against GLASS, FLASK, CCL, NaMaster, Dorian, `pmwd`, `jax-fli`, `decasu`, GalSBI (`edelweiss`), SkyPy, and `diffsky` ([against the field](https://cailmdaley.github.io/narcissus/validation/landscape/)).

## Tools

The package has one subpackage per stage of the forward model, and each tool composes without a rigid pipeline wrapper.
Full API usage, limits, and validation plots live on the [documentation site](https://cailmdaley.github.io/narcissus/).

### Contracts (`narcissus.contracts`)

The data formats the stages exchange.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`contracts`](docs/tools/contracts.md) | Shared data formats (`SkyFields`, `TruthCatalog`, `SurveyConditions`, `MeasuredCatalog`, `MatchedTable`) | n/a | round-trip tests |

### Cosmology (`narcissus.cosmology`)

From cosmological parameters to power spectra.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`theory`](docs/tools/theory.md) | Angular power spectra of matter shells, exact at low $\ell$ where Limber fails | yes | CAMB |
| [`spectra`](docs/tools/spectra.md) | Tomographic 3×2pt and 6×2pt non-Limber spectra with TATT alignments and one-loop bias | yes | N5K challenge benchmark, CCL, CAMB |

### Fields (`narcissus.fields`)

Matter shells on the lightcone, and the lensing, alignment and CMB-lensing fields they source.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`sht`](docs/tools/sht.md) | Spherical harmonic transforms via `ducc0` (and optional GPU SHTns), wrapped as JAX primitives with exact adjoints | yes | healpy, SHTns, `s2fft` |
| [`lognormal`](docs/tools/lognormal.md) | Correlated lognormal matter shells on HEALPix or Gauss-Legendre grids | yes | GLASS, FLASK |
| [`extend`](docs/tools/extend.md) | Conditional high-redshift lognormal extension of simulated matter shells to last scattering | yes | `glass.ext.extend`, `condition_hr`, CAMB Born theory |
| [`nbody`](docs/tools/nbody.md) | Matter shells from 2LPT or particle-mesh lightcones in a tiled periodic box | yes | Takahashi et al. (2017) lightcones, `pmwd`, DISCO-DJ, `jax-fli` |
| [`condition`](docs/tools/condition.md) | Matter realisations constrained to agree with observed maps | yes | analytic Gaussian posterior |
| [`lensing`](docs/tools/lensing.md) | Born convergence and shear for source bins and the CMB, including streamed shells | yes | GLASS, CAMB |
| [`raytrace`](docs/tools/raytrace.md) | Full-sky multi-plane ray tracing through matter shells and lensed galaxy positions | yes | Takahashi et al. (2017) GRayTrix maps, Dorian |
| [`alignments`](docs/tools/alignments.md) | NLA and TATT intrinsic alignments on matter shells and catalogues | yes | CCL + FAST-PT, GLASS, BornRaytrace, UFalcon |
| [`baryons`](docs/tools/baryons.md) | Baryonic feedback suppression (`BCemu2025`, $A_{\rm mod}$, HMcode-2020) on spectra and shells | yes | `BCemu`, CAMB, CCL, 15 hydro simulations |
| [`cmb`](docs/tools/cmb.md) | CMB-lensing tail, linear observation model, differentiable lensed CMB maps (`T, Q, U`), and full-sky quadratic lensing estimator (`tt`, `pol`, `gmv`) with analytic response and $N_0$ | yes | CAMB, GLASS, `lenspyx`, `plancklens`, `pixell` |

### Galaxies (`narcissus.galaxies`)

Positions, properties and shapes of the objects on the lightcone.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`clustering`](docs/tools/clustering.md) | Clustered galaxy positions and redshifts from matter shells (sub-pixel, bias, HOD, RSD, lensing) | expected counts | GLASS, FLASK, CoLoRe, input theory |
| [`population`](docs/tools/population.md) | Multi-band galaxy, star, and quasar population model with photometric noise and spectroscopic selection | properties, noise, log-densities | UNIONS DR6 (8.1M galaxies), DES deep fields, GalSBI, SkyPy, `diffsky` |
| [`sources`](docs/tools/sources.md) | Reduced shear, magnification bias, source clustering and density-dependent shear bias on source shear maps | yes | direct evaluation, paired mocks, TreeCorr |
| [`catalog`](docs/tools/catalog.md) | Shear and convergence evaluated off-grid at galaxy positions, without a pixel window | yes | healpy, unit tests |

### Survey (`narcissus.survey`)

Observing conditions, the selection they cause, and the catalogue-level observation model.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`skymaps`](docs/tools/skymaps.md) | Survey-property maps (depth, seeing, exposure) from CCD polygons, dust and star foregrounds, footprints, and randoms | property maps wrt per-CCD values | `decasu`, HealSparse, `dustmaps`, Legacy Surveys DR9 |
| [`selection`](docs/tools/selection.md) | Photometric clustering systematics: templates, physical selection, spin-2 expected spectra, and randoms | template selection and expected spectra | NaMaster, CARDiAC, `photerr`, `sys_mapping`, `regressis`, DR9 mocks |
| [`transfer`](docs/tools/transfer.md) | Pure-JAX emulator of detection, measured photometry, shapes, and shear response trained on injections | detection, shapes, expected apply | DES Y6 Balrog (143.9M injections), `edelweiss`, `photerr` |
| [`surveys`](docs/tools/surveys.md) | UNIONS tile geometry, exposure conditions, CADC/Maunakea site metadata, and PSFEx models | no | ShapePipe PSFEx interpolation, unit tests |

### Images (`narcissus.images`)

From a truth catalogue to survey pixels.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`sampling`](docs/tools/sampling.md) | Paired truth catalogues for synthetic-source injection into survey tiles | no | astropy, GalSim |
| [`psf`](docs/tools/psf.md) | Focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and physical phase-screen PSF models | no | real UNIONS stars, synthetic recoveries, GalSim |
| [`images`](docs/tools/images.md) | Galaxy and star image rendering, single-exposure injection, and SWarp coaddition | with the JAX renderer | GalSim, real UNIONS exposures |

### Measure (`narcissus.measure`)

From pixels to a measured catalogue matched to the truth, and the calibration it gives.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`measure`](docs/tools/measure.md) | SExtractor, ShapePipe, metadetect, Tractor, and genshear adapters, matched back to truth | no | real UNIONS tiles, unit tests |
| [`neighbours`](docs/tools/neighbours.md) | Neighbour masks from a segmentation map, and a census of undeblended companions | no | exhaustive search, astropy, SEP detections |
| [`response`](docs/tools/response.md) | Shear response split into its shear and selection parts | no | closed-form selections, GalSim image simulations |
| [`blending`](docs/tools/blending.md) | Joint calibration of multiplicative shear bias $m$ and effective $n(z)$ from redshift-sliced injections | no | synthetic matched tables |

### Redshift (`narcissus.redshift`)

Redshift distributions from photometry and from clustering.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`calibration`](docs/tools/calibration.md) | Self-organising maps (SOMs), single- and two-SOM calibration, 3sDir, and weak-lensing modes | soft SOM, transfer, modes | DES Y6 data, `sompz_y6`, CAMB, analytic 3sDir |
| [`redshift_clustering`](docs/tools/redshift_clustering.md) | Clustering-redshift pair counts, jackknife covariance, and DES Y6-style $n(z)$ likelihood | likelihood | `yet_another_wizz`, UNIONS DR6, 12-sky mocks |
| [`frostz`](docs/tools/frostz.md) | Differentiable template-fitting SED/photo-$z$ forward model with geometric volume prior, tomographic $n(z)$, and weights from the full $p(z)$ with their shot-noise matrix | yes | standalone PyTorch `frostz` on 50k UNIONS+DESI galaxies, healpy on mock catalogues, finite differences |

### Full shape (`narcissus.fullshape`)

Three-dimensional clustering in redshift space.

| Tool | Role | Differentiable | Checked against |
|---|---|---|---|
| [`fullshape`](docs/fullshape.md) | 1-loop EFTofLSS (`eft`), 3D survey window and photo-$z$ smearing (`window`), Yamamoto/Landy-Szalay estimators and analytic covariance (`estimators`, `covariance`), 3D RSD mocks (`mocks`), and 3D×2D lensing (`joint`) | theory, window, covariance, continuous mocks | `FOLPS-nu`, `pypower`, `Corrfunc`, DESI DR1 LRG |

## Quickstart

From a cosmology to shear at galaxy positions at `nside = 128` ([`examples/quickstart.py`](examples/quickstart.py), 35.5 s on 4 CPU cores).
Here `key` and `key2` are JAX random keys, and `ra` and `dec` are galaxy positions in degrees.

```python
import jax, jax.numpy as jnp
from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import catalog
jax.config.update("jax_enable_x64", True)

cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, 2.0, num=12))
cls = theory.shell_cls(cosmo, shells, lmax=255)                  # shell spectra, (S, S, lmax + 1)

latents = jax.random.normal(key, (len(shells), 2 * sht.nalm(255) - 256))
deltas = lognormal.lognormal_shells(cls, latents, 128, lmax=255, ncorr=3)   # matter shells

z_eff = jnp.array([s.zeff for s in shells])
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
nz = jnp.exp(-0.5 * ((z_eff - 0.8) / 0.3) ** 2)                 # one source bin
kappa = lensing.born_lensing(deltas, z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff),
                             cosmo.omega_m, nz_weights=nz, return_shells=False).kappa_sources

kappa_alm = lensing.kappa_to_alm(kappa, lmax=255)
shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=255)
gals = catalog.paint_sources(ra, dec, jnp.zeros(len(ra)), kappa_alm=kappa_alm,
                             shear_alm=shear_alm, key=key2)    # gals.g1_true, gals.g2_true, gals.kappa_true
```

This prints a convergence RMS of 0.00381 and, at 5,000 random positions, shear RMS of 0.00270 and 0.00264 in the two components: $1/\sqrt{2}$ of the convergence RMS, as expected for a pure E-mode field.

## Installation

`narcissus` requires Python 3.11 or later.

```bash
pip install -e .                 # core: lightcone, lensing, conditioning, painting, contracts
pip install -e ".[theory]"       # power spectra via cloelib and cosmopower-jax
pip install -e ".[pixel]"        # rendering, injection, and coaddition with GalSim
pip install -e ".[jax-galsim]"   # optional differentiable JAX renderer
pip install -e ".[measure,psf]"  # measurement adapters and PSF modelling (Piff, treegp)
pip install -e ".[emulators]"    # Equinox / FlowJAX dependencies for emulator tools
pip install -e ".[dev]"          # reference codes (GLASS, CAMB, healpy) and pytest
```

For offline HPC clusters and Slurm test launchers, see [development](docs/development.md).

## Documentation and licence

- Full rendered documentation, tool references, and validation plots live at [cailmdaley.github.io/narcissus](https://cailmdaley.github.io/narcissus/).
- Architectural overview and data contracts are in [design](docs/design.md).
- Head-to-head validation and scaling benchmarks are in [against the field](docs/validation/landscape.md), [GLASS parity](docs/validation/glass.md), and [speed](docs/validation/speed.md).

Licence: [GPL-3.0-or-later](LICENSE).
