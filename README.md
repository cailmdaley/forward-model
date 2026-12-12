# `fwdmodel`

Differentiable spherical lightcone and survey forward-modeling toolbox in JAX, backed by `ducc0` spherical harmonic transforms via `jaxbind`.

Today `fwdmodel` computes differentiable shell angular power spectra (non-Limber FFTLog + Limber with `cloelib@cmbx` or built-in Eisenstein–Hu/Halofit $P(k,z)$), generates correlated lognormal matter shells on exact Gauss–Legendre (`GL`) or HEALPix grids in `float64` or `float32`, runs multi-plane Born lensing (including a CMB lensing plane and checkpointed streaming mode for high-$N_{\rm side}$ gradients), conditions realizations via Hoffman–Ribak or masked MAP/RTO, evaluates spin-0/2 fields off-grid onto galaxy coordinates without a pixel window, validates Arrow/Parquet data contracts, and renders isolated galaxy/PSF stamps through dual C++ GalSim / JAX-GalSim backends.
On 32 CPU cores, the 5-shell lightcone engine runs `5.7–10.2×` faster than GLASS (including RNG) while providing exact end-to-end JVP/VJP gradients; see [VALIDATION.md](VALIDATION.md).

## Install

### Digital Research Alliance of Canada clusters (Narval, Nibi, Fir, Rorqual)

Load Python and the cluster Arrow module (provides `pyarrow` for `fwdmodel.contracts`), then install into a virtual environment:

```bash
module load python/3.12.4 arrow
python -m venv .venv
source .venv/bin/activate
pip install --no-index --upgrade pip
pip install -e .
```

Optional extras: `pip install -e ".[theory]"` (differentiable `cloelib@cmbx` $P(k, z)$; on offline compute nodes install `cosmopower-jax` and `interpax` first, then `cloelib@cmbx` with `--no-deps --no-build-isolation` — see [docs/theory.md](docs/theory.md)), `pip install -e ".[pixel]"` (C++ GalSim stamp renderer), `pip install -e ".[jax-galsim]"` (experimental JAX-GalSim backend), `pip install -e ".[dev]"` (CAMB, GLASS, healpy, pytest).
If you use pixel-weighted HEALPix `map2alm` (`weights="pixel"` default), set `HEALPY_DATAPATH` to a directory containing `full_weights/healpix_full_weights_nside_NNNN.fits` (otherwise `kappa_to_shear` falls back automatically to uniform weights with `niter=3`).

### Elsewhere (Linux / macOS)

```bash
pip install -e .                  # core: ducc0>=0.42.0, jax, jaxbind, numpy, pyarrow, scipy
pip install -e ".[theory,pixel]"  # optional theory emulator and GalSim renderer
```

`fwdmodel.pixel` requires GalSim and is not imported at package top level (`import fwdmodel` and `import fwdmodel.contracts` work without GalSim).

## Quick example

Build a 5-shell lognormal lightcone on the exact Gauss–Legendre grid, compute Born convergence, and paint reduced shear off-grid onto galaxy positions:

```python
import jax
import jax.numpy as jnp
from fwdmodel import catalog, lensing, lognormal, sht, theory

jax.config.update("jax_enable_x64", True)

lmax, n_shells = 256, 5
cosmo = theory.Cosmology()
shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, 1.5, num=n_shells + 1))
cls = theory.shell_cls(cosmo, shells, lmax=lmax)

n_real = 2 * sht.nalm(lmax) - lmax - 1
z_latents = jax.random.normal(jax.random.key(0), (n_shells, n_real))
deltas = lognormal.lognormal_shells(cls, z_latents, lmax=lmax, ncorr=3, grid="GL")

z_eff = jnp.array([s.zeff for s in shells])
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi, h_over_h0 = lensing.flat_lcdm_background(z_eff, cosmo.omega_m)
kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, cosmo.omega_m)
kappa_alm = lensing.kappa_to_alm(kappas[-1], lmax=lmax)

ra, dec = jnp.linspace(10.0, 20.0, 1000), jnp.linspace(-5.0, 5.0, 1000)
painted = catalog.paint_sources(
    ra, dec, jnp.full(1000, 0.25), kappa_alm=kappa_alm, key=jax.random.key(1), spin2="IAU"
)
```

For high-resolution reverse-mode gradients (`nside = 4096`, `20+` shells), replace `lognormal_shells` + `born_convergence` with `lognormal.correlate_latents` + `lensing.stream_born_lensing` (checkpointed `jax.lax.scan`, holding one shell map in memory at a time).

## Modules

- `fwdmodel.sht` — Zero-copy complex-`alm` `ducc0` SHTs via `jaxbind` for full-sky HEALPix, ring subsets, exact 1-pass Gauss–Legendre grids, and off-grid points (`float64`/`float32`, exact JVP/VJP). See [VALIDATION.md](VALIDATION.md), [docs/speed.md](docs/speed.md), [docs/scaling.md](docs/scaling.md).
- `fwdmodel.theory` — Differentiable non-Limber FFTLog + Limber shell $C_\ell^{ij}$ projector supporting `cloelib@cmbx` CosmoPower-JAX + HMcode-2020 feedback and built-in Eisenstein–Hu/Halofit $P(k, z)$. See [docs/theory.md](docs/theory.md).
- `fwdmodel.lognormal` — Differentiable Gauss-Newton Gaussian-spectrum solver (implicit PCG derivative), `ensure_positive_definite`, linear-memory banded/Cholesky latent correlation, and lognormal shell synthesis. See [VALIDATION.md](VALIDATION.md), [docs/scaling.md](docs/scaling.md).
- `fwdmodel.lensing` — Multi-plane Born convergence, checkpointed streaming Born (`stream_born_lensing`), CMB source plane, pixel-weighted/GL $\kappa \to \gamma$, and total-matter CAMB helper (`camb_matter_shell_cls`). See [VALIDATION.md](VALIDATION.md), [docs/cmbkappa.md](docs/cmbkappa.md), [docs/neutrino-cb-check.md](docs/neutrino-cb-check.md).
- `fwdmodel.cmb` — Differentiable CMB lensing observation model (power-matched high-$z$ tail, harmonic response $R_\ell$, filter $F_\ell$, separate signal/noise masks, reconstruction noise). See [docs/cmbkappa.md](docs/cmbkappa.md).
- `fwdmodel.condition` — Exact per-$\ell$ Hoffman–Ribak harmonic conditioning (`condition_hr`) and masked map-space MAP/RTO solvers (`solve_map_latents`, `masked_convergence_neg_log_posterior`). See [docs/condition.md](docs/condition.md).
- `fwdmodel.catalog` — Off-grid zero-pixel-window shear painting (`paint_sources`) with Seitz–Schneider/linear composition, typed `Spin2Convention`, and differentiable additive systematics (`inject_systematics`). See [docs/paint.md](docs/paint.md).
- `fwdmodel.contracts` — Arrow/Parquet data contracts (`TruthCatalog`, `MeasuredCatalog`, `MatchedTable`, `SurveyConditions`, `ExposureTable`, `SkyFields`, `TransferFunction` protocol) with zero GalSim dependency. See [docs/contracts.md](docs/contracts.md).
- `fwdmodel.pixel` — Optional (`import fwdmodel.pixel`) single-stamp galaxy/PSF renderer supporting C++ GalSim (`backend="galsim"`, default) and experimental JAX-GalSim (`backend="jax"`). See [docs/render-backends.md](docs/render-backends.md).

## Planned (not built yet)

- **Full pixel layer** (`pixel.coadd`, `psf.physics`, `psf.models`) — only isolated single-stamp rendering (`fwdmodel.pixel.render`) exists today; multi-exposure WCS rendering, physical phase-screen / Piff / PSFEx models, and SWarp / pizza-cutter coadding are not built.
- **Single-exposure source injection** (`pixel.inject`) — Balrog-style single-CCD injection into real or synthetic backgrounds with noise cancellation and mask propagation is not built.
- **Measurement adapters and truth matching** (`measure.{sextractor,shapepipe,metadetect,tractor,anacal}`, `measure.match`) — not built.
- **Transfer function emulator** (`transfer.fit`, `catalog.apply_transfer`, `catalog.sample_galaxies`) — only the `TransferFunction` protocol and baseline schema exist in `fwdmodel.contracts`; the calibrated detection classifier, conditional normalizing flow, and shear-response fitter are not built.

## Licence

GPL-3.0-or-later (`ducc0` is GPL-2.0-or-later). See [LICENSE](LICENSE).
