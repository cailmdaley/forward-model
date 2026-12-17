<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

`narcissus` is a differentiable forward model of the sky, conditioned on the image.
It is a JAX toolbox that takes cosmological parameters to matter shells on the lightcone, lensed galaxies, observing systematics, injected survey images and measured catalogues, with gradients through every stage that admits them.
Each tool is a plain function with explicit inputs and outputs, checked against an established code, an analytic limit or survey data.

**[Documentation](https://cailmdaley.github.io/narcissus/)** | **[Benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/)** | **[Design](https://cailmdaley.github.io/narcissus/design/)**

## Performance

On the core task of drawing a lognormal lightcone and lensing it, `narcissus` reproduces [GLASS](https://github.com/glass-dev/glass) maps to floating-point precision and runs 6.6 to 8.0 times faster, from a random seed to a full-sky shear map at `nside` 1024 to 4096 on 32 CPU cores.
Streaming the shells in single precision, it runs 11 to 14 times faster in 26% to 46% of GLASS's peak memory.
The [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/) page gives the conditions under which these numbers hold, and the other codes each component is checked against.

## Components

| Subpackage | What it covers |
|---|---|
| [`cosmology`](https://cailmdaley.github.io/narcissus/tools/spectra/) | Shell power spectra and the tomographic 3×2pt and 6×2pt theory vector, without the Limber approximation |
| [`fields`](https://cailmdaley.github.io/narcissus/tools/lognormal/) | Lognormal and particle-mesh matter shells, Born lensing and ray tracing, intrinsic alignments, baryons, CMB lensing, constrained realisations |
| [`galaxies`](https://cailmdaley.github.io/narcissus/tools/clustering/) | Clustered galaxy positions, a multi-band population model, source-sample shear effects, halo-based intrinsic alignments |
| [`survey`](https://cailmdaley.github.io/narcissus/tools/skymaps/) | Survey-property maps, clustering systematics, and an emulator of detection and measurement trained on injections |
| [`images`](https://cailmdaley.github.io/narcissus/tools/images/) | PSF models, image rendering, injection into real exposures, coaddition |
| [`measure`](https://cailmdaley.github.io/narcissus/tools/measure/) | Shape-measurement adapters matched back to the truth, shear response, blending calibration |
| [`redshift`](https://cailmdaley.github.io/narcissus/tools/calibration/) | Redshift calibration with self-organising maps, clustering redshifts, template photo-$z$ |
| [`fullshape`](https://cailmdaley.github.io/narcissus/fullshape/) | Three-dimensional redshift-space clustering: EFT theory, survey window, estimators, mocks |

Every component has one page in the [documentation](https://cailmdaley.github.io/narcissus/) saying what it does, how to call it, what it was checked against, and its limits.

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

For offline HPC clusters and Slurm test launchers, see [development](https://cailmdaley.github.io/narcissus/development/).

## Acknowledgements

`narcissus` would not be possible without the scientists and developers whose packages it builds on, is benchmarked against, and takes inspiration from; the full list is on the [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/#acknowledgements) page.

Licence: [GPL-3.0-or-later](LICENSE).
