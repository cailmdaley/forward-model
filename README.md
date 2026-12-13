<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

`narcissus` is a toolbox for forward-modelling a galaxy survey: from a cosmology to matter on the lightcone, to lensed galaxies, to the catalogue a real survey would have measured. It is written in JAX, so most of the chain is differentiable, and each tool is checked against an established code before anyone relies on it.

It is built for two analyses, UNIONS 3×2pt and Euclid × CMB lensing, and is being adopted by `sp_validation` and `dr1_cmbx`.

## The tools

Each tool is a plain function with explicit inputs (including its random numbers) and outputs. They compose, but nothing forces a pipeline on you.

| Tool | What it does | Differentiable | Checked against |
|---|---|---|---|
| [`theory`](docs/tools/theory.md) | Angular power spectra of matter shells, exact at low $\ell$ where Limber fails | yes | CAMB |
| [`spectra`](docs/tools/spectra.md) | Tomographic 3×2pt and 6×2pt angular spectra, non-Limber, with TATT alignments and one-loop bias | yes | N5K challenge benchmark, CCL, CAMB |
| [`lognormal`](docs/tools/lognormal.md) | Correlated lognormal matter shells with those spectra | yes | GLASS |
| [`nbody`](docs/tools/nbody.md) | Matter shells from 2LPT or particle-mesh lightcones in a tiled periodic box | yes | Takahashi et al. (2017) N-body lightcones, `pmwd`, `jax-fli` |
| [`lensing`](docs/tools/lensing.md) | Born convergence and shear for source bins and the CMB | yes | GLASS, CAMB |
| [`raytrace`](docs/tools/raytrace.md) | Full-sky multi-plane ray tracing through matter shells, and lensed galaxy positions | yes | Takahashi et al. (2017) GRayTrix maps, Dorian |
| [`cmb`](docs/tools/cmb.md) | The CMB-lensing map as an experiment reconstructs it | yes | CAMB, GLASS |
| [`condition`](docs/tools/condition.md) | Realisations constrained to agree with observed maps | yes | analytic Gaussian posterior, earlier implementations |
| [`galaxies`](docs/tools/galaxies.md) | Clustered galaxy positions and redshifts from matter shells, with optional magnification | no | GLASS, input theory |
| [`selection`](docs/tools/selection.md) | Photometric clustering systematics: template contamination, physically derived selection, expected spectra including spin-2, and randoms | template selection and expected spectra | NaMaster, CARDiAC, `photerr`, `sys_mapping`, `regressis`, DR9 mocks |
| [`catalog`](docs/tools/catalog.md) | Shear evaluated at real galaxy positions, no pixel window | yes | healpy, `sp_validation` |
| [`redshift`](docs/tools/redshift.md) | SOMs, single- and two-SOM calibration, 3sDir, and weak-lensing modes | soft SOM, transfer, modes | `sp_validation`, `sompz_y6`, CAMB, analytic 3sDir |
| [`redshift_clustering`](docs/tools/redshift_clustering.md) | Clustering-redshift pair counts, jackknife covariance and DES Y6-style $n(z)$ likelihood | likelihood only | `yet_another_wizz`, 12-sky mocks |
| [`sampling`](docs/tools/sampling.md) | Paired truth catalogues to inject into a UNIONS tile | no | astropy, GalSim |
| [`psf`](docs/tools/psf.md) | Focal-plane `fp6`, atmospheric `gp8`, Piff/PSFEx wrappers, and physical `psf_true` phase-screen simulations | no | synthetic recoveries, GalSim |
| [`pixel`](docs/tools/pixel.md) | Galaxy and star images, injected into real exposures and coadded | with the JAX renderer | GalSim, real UNIONS exposures |
| [`measure`](docs/tools/measure.md) | SExtractor, ShapePipe, metadetect, Tractor, and genshear adapters, matched back to the truth | no | repeat runs on a real UNIONS tile, unit tests |
| [`blending`](docs/tools/blending.md) | Joint calibration of shear bias $m$ and effective $n(z)$ from redshift-sliced injections | no | `sp_validation`, synthetic matched tables |
| [`surveys`](docs/tools/surveys.md) | UNIONS tile geometry, exposure conditions, CADC/Maunakea site metadata, and PSFEx models | no | ShapePipe's PSFEx interpolation, unit tests |
| [`skymaps`](docs/tools/skymaps.md) | Survey-property maps (depth, seeing, exposure) from CCD polygons, dust and star foregrounds, footprints, randoms and a synthetic survey | property maps, w.r.t. per-CCD quantities | `decasu`, HealSparse, `dustmaps`, UNIONS archive metadata |
| [`sht`](docs/tools/sht.md) | The spherical harmonic transforms underneath, with exact adjoints | yes | healpy |
| [`contracts`](docs/tools/contracts.md) | The table formats tools exchange: truth, survey conditions, measurements | n/a | round-trip tests |

The transfer-function emulator, which maps truth to measured catalogues without pixels, is designed but not built; [the design](docs/design.md) says where it fits.

## Quickstart

From a cosmology to shear at galaxy positions, at `nside = 128` ([`examples/quickstart.py`](examples/quickstart.py), 35.5 s on 4 CPU cores). `key` and `key2` are JAX random keys; `ra` and `dec` are galaxy positions in degrees.

```python
import jax, jax.numpy as jnp
from narcissus import catalog, lensing, lognormal, sht, theory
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

It prints a convergence rms of 0.00381 and, at 5,000 random positions, shear rms of 0.00270 and 0.00264 in the two components: $1/\sqrt{2}$ of the convergence rms, as it should be for a pure E-mode field.

## Install

```bash
pip install -e .                 # lightcone, lensing, conditioning, painting, contracts
pip install -e ".[theory]"       # power spectra from cloelib
pip install -e ".[pixel]"        # rendering, injection and coaddition with GalSim
pip install -e ".[measure]"      # the SExtractor and ShapePipe adapters
pip install -e ".[dev]"          # the reference codes (GLASS, CAMB, healpy) and pytest
```

On clusters with offline compute nodes, and for running tests and scripts through Slurm, see [development](docs/development.md).

## Where to read next

- [`docs/`](docs/index.md) is the map: the design, one page per tool, and the validation.
- [`docs/validation/`](docs/validation/glass.md) holds the head-to-head against GLASS, the speed and scaling measurements (from a random seed to a full-sky shear map 6.6 to 8.0 times faster than GLASS at `nside` 1024 to 4096), the benchmarks against the field's other codes, and the massive-neutrino correction to lensing mocks.
- [`AGENTS.md`](AGENTS.md) says how we work in this repository.

Licence: GPL-3.0-or-later.
