<p align="center"><img src="docs/assets/header.svg" alt="narcissus: a flower leaning over water, its reflection made of noisy pixels" width="100%"></p>

`narcissus` is a toolbox for forward-modelling a galaxy survey: from a cosmology to matter on the lightcone, to lensed galaxies, to the catalogue a real survey would have measured. It is written in JAX, so most of the chain is differentiable, and each tool is checked against an established code before anyone relies on it.

It is built for two analyses, UNIONS 3×2pt and Euclid × CMB lensing, and is used by `sp_validation` and `dr1_cmbx`.

## The tools

Each tool is a plain function with explicit inputs (including its random numbers) and outputs. They compose, but nothing forces a pipeline on you.

| Tool | What it does | Differentiable | Checked against |
|---|---|---|---|
| [`theory`](docs/tools/theory.md) | Angular power spectra of matter shells, without the Limber approximation | yes | CAMB |
| [`lognormal`](docs/tools/lognormal.md) | Correlated lognormal matter shells with those spectra | yes | GLASS |
| [`lensing`](docs/tools/lensing.md) | Born convergence and shear for source bins and the CMB | yes | GLASS, CAMB |
| [`cmb`](docs/tools/cmb.md) | The CMB-lensing map as an experiment reconstructs it | yes | CAMB |
| [`condition`](docs/tools/condition.md) | Realisations constrained to agree with observed maps | yes | analytic Gaussian posterior |
| [`catalog`](docs/tools/catalog.md) | Shear evaluated at real galaxy positions, no pixel window | yes | healpy, `sp_validation` |
| [`pixel`](docs/tools/pixel.md) | Galaxy and star images under a PSF | with the JAX backend | GalSim |
| [`sht`](docs/tools/sht.md) | The spherical harmonic transforms underneath, with exact adjoints | yes | healpy |
| [`contracts`](docs/tools/contracts.md) | The table formats tools exchange: truth, survey conditions, measurements | n/a | round-trip tests |

Source injection into real exposures, the measurement adapters and the transfer-function emulator are being built; [the design](docs/design.md) says where they fit.

## Install

```bash
pip install -e .                 # lightcone, lensing, conditioning, painting, contracts
pip install -e ".[theory]"       # power spectra from cloelib
pip install -e ".[pixel]"        # image rendering with GalSim
pip install -e ".[dev]"          # the reference codes (GLASS, CAMB, healpy) and pytest
```

## Where to read next

- [`docs/`](docs/index.md) is the map: the design, one page per tool, and the validation.
- [`docs/validation/`](docs/validation/glass.md) holds the head-to-head against GLASS, the speed and scaling measurements, and the massive-neutrino correction to lensing mocks.
- [`AGENTS.md`](AGENTS.md) says how we work in this repository.

Licence: GPL-3.0-or-later.
