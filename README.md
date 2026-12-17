<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

`narcissus` is a toolbox for forward-modeling any piece of a cosmology analysis, from matter fields and galaxy catalogs to raw images and summary statistics.
We wrote it in JAX, so you can take gradients through every differentiable stage.
Each tool is a plain function with explicit inputs and outputs.
We check each tool against an established code, an analytic limit, or survey data.

**[Documentation](https://cailmdaley.github.io/narcissus/)** | **[Benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/)** | **[Design](https://cailmdaley.github.io/narcissus/design/)**

<p align="center"><img src="docs/assets/design.svg" alt="The core design: parameters, field, catalog, and image above a waterline, their observed versions below it, and the operators that join them" width="100%"></p>

We describe every analysis with the same few objects: parameters θ, a field f, a catalog c, a true image or sky map i, and a data vector d.
An operator maps one object to the next, and you can condition an operator on other objects, such as a PSF, a beam, or a mask.
A survey records an observed version of each true object, which we mark with a hat.
To get one, you either observe and measure an image or call a faster emulator that skips the image.

## Performance

`narcissus` draws a lognormal lightcone and lenses it 6.6 to 8.0 times faster than [GLASS](https://github.com/glass-dev/glass), from a random seed to a full-sky shear map at `nside` 1024 to 4096 on 32 CPU cores, and its maps match GLASS's to floating-point precision.
If you stream the shells in single precision, `narcissus` runs 11 to 14 times faster than GLASS in 26% to 46% of its peak memory.
For the conditions behind these numbers, and the codes we check each component against, see [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/).

## Components

`narcissus` has eight forward-modeling components:

- [`cosmology`](https://cailmdaley.github.io/narcissus/tools/spectra/): shell power spectra, and the tomographic 3×2pt and 6×2pt theory vector without the Limber approximation.
- [`fields`](https://cailmdaley.github.io/narcissus/tools/lognormal/): lognormal and particle-mesh matter shells, Born lensing and ray tracing, intrinsic alignments, baryons, CMB lensing, and constrained realizations.
- [`galaxies`](https://cailmdaley.github.io/narcissus/tools/clustering/): clustered galaxy positions, a multi-band population model, source-sample shear effects, and halo-based intrinsic alignments.
- [`survey`](https://cailmdaley.github.io/narcissus/tools/skymaps/): survey-property maps, clustering systematics, and an emulator of detection and measurement trained on injections.
- [`images`](https://cailmdaley.github.io/narcissus/tools/images/): PSF models, image rendering, injection into real exposures, and coaddition.
- [`measure`](https://cailmdaley.github.io/narcissus/tools/measure/): shape-measurement adapters matched back to the truth, shear response, and blending calibration.
- [`redshift`](https://cailmdaley.github.io/narcissus/tools/calibration/): redshift calibration with self-organizing maps, clustering redshifts, and template photo-$z$.
- [`fullshape`](https://cailmdaley.github.io/narcissus/fullshape/): three-dimensional redshift-space clustering, with EFT theory, survey window, estimators, and mocks.

The components exchange data through shared typed interfaces, which the [`contracts`](https://cailmdaley.github.io/narcissus/tools/contracts/) module defines.
Each tool has one page in the [documentation](https://cailmdaley.github.io/narcissus/): what it does, how to call it, how we validated it, and its limitations.

## Quickstart

This example computes shear at galaxy positions from a cosmology, at `nside = 128`.
It takes 35.5 s on 4 CPU cores ([`examples/quickstart.py`](examples/quickstart.py)).
`key` and `key2` are JAX random keys, and `ra` and `dec` are galaxy positions in degrees.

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

You need Python 3.11 or later.

```bash
pip install -e .                 # core: lightcone, lensing, conditioning, painting, contracts
pip install -e ".[theory]"       # power spectra via cloelib and cosmopower-jax
pip install -e ".[pixel]"        # rendering, injection, and coaddition with GalSim
pip install -e ".[jax-galsim]"   # optional differentiable JAX renderer
pip install -e ".[measure,psf]"  # measurement adapters and PSF modeling (Piff, treegp)
pip install -e ".[emulators]"    # Equinox / FlowJAX dependencies for emulator tools
pip install -e ".[dev]"          # reference codes (GLASS, CAMB, healpy) and pytest
```

To install on an offline HPC cluster or run the tests through Slurm, see [development](https://cailmdaley.github.io/narcissus/development/).

## Acknowledgments

We couldn't have written `narcissus` without the scientists and developers whose packages we build on, benchmark against, and take inspiration from.
We list them on the [benchmarks and references](https://cailmdaley.github.io/narcissus/benchmarks/#acknowledgments) page.

License: [GPL-3.0-or-later](LICENSE).
