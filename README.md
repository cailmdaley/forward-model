# `fwdmodel` — Differentiable Cosmological & Survey Forward-Modeling Toolbox

*(Package name is a working placeholder.)*

A modular, JAX-native forward-modeling toolbox unifying weak-lensing and large-scale-structure lightcone mocks, data-conditioned realizations, CMB-lensing observation models, survey-systematics hooks, and pixel-level image simulation / source injection across **UNIONS 3×2pt** and **Euclid × CMB lensing 6×2pt**.

- **Toolbox, not a pipeline:** plain functions with explicit inputs (including random keys or Gaussian latents) and explicit outputs, connected by two Arrow/Parquet-first data contracts (`TruthCatalog` and `SurveyConditions`) plus continuous upstream `SkyFields`.
- **Differentiability declared per tool:** exact linear `ducc0` spherical harmonic adjoints (`jaxbind`), implicit Gaussian-spectrum derivatives, differentiable non-Limber thin-shell $C_\ell^{ij}$ on `cloelib@cmbx` $P(k, z)$, checkpointed streaming Born lensing, off-grid source painting, and Hoffman–Ribak / RTO conditioning. Pixel rendering defaults to C++ GalSim with an optional `JAX-GalSim` backend for differentiable analytic stamps.
- **Scope note:** pixel-level source injection and measurement adapters for UNIONS are scoped to **3×2pt and catalogue understanding**, not production cosmic-shear $n(z)$ calibration.
- **Licence:** GPL-3.0-or-later (`ducc0` is GPL-2.0-or-later).

---

## Measured Performance & Validation Summary

All benchmarks ran on Narval AMD EPYC 7532 compute nodes (`ducc0 >= 0.42.0`, `jax 0.11.1`, `jaxbind 1.3.1`, `glass 2026.5`, `healpy 1.19.0`):

- **GLASS parity (`VALIDATION.md`):** reproduces `GLASS` lognormal shells and Born convergence map-for-map to `~1e-13` (`float64`) and ensemble $C_\ell$ / skewness within cosmic variance.
- **Lightcone speed (`docs/speed.md`, `docs/scaling.md`):** on 5-shell correlated lightcones (`ncorr = 3`, `lmax = 2 * nside`, including RNG draw):
  - At `nside = 1024–4096` (32 threads): **4.4–6.6× faster** than GLASS for `GL -> HEALPix` shear maps (`f64`/`f32`), and **4.8–8.3× faster** when stopping at `shear_alm` for off-grid painting (`0.36 s` at `1024`, `1.26 s` at `2048`, `6.11 s` at `4096` in `f32`).
  - At `nside = 8192` (`lmax = 8192` / `16384`, 64 threads): **4.4× / 2.5× faster** than GLASS end to end.
  - Checkpointed streaming Born lensing (`stream_born_lensing`) cuts reverse-mode `value_and_grad` memory at `nside = 4096, 20 shells` by **12.7×** (`963 GiB -> 76 GiB`).
- **Off-grid painting (`docs/paint.md`):** `catalog.paint_sources` evaluates exact off-grid `(ra, dec)` shear with zero HEALPix pixel window (`~1e-15` match to `sp_validation` PR `#543`, `44 s` for $1.4\times 10^8$ galaxies at `lmax = 8192`).
- **Differentiable non-Limber shell spectra (`docs/theory.md`):** `theory.make_cloelib_pk` + `theory.shell_cls_from_pk` matches CAMB `mead2020_feedback` 3D $P(k,z)$ to **0.18%** uncalibrated, runs 43 shells to `lmax = 1500` in **1.36 s** (`1.65 s` for `value_and_grad`), and differentiates all 8 cosmological/baryonic parameters plus linear bias under `jax.jit` (matching CAMB finite differences to `0.08–1.26%` NRMSE).
- **Total-matter lensing convention (`docs/neutrino-cb-check.md`):** `glass.ext.camb.matter_cls` returns pure CDM (`delta_cdm`) shell spectra, inflating Born lensing power by `+1.11%` ($z=0.2$) to `+1.66%` ($z=5.0$) for $\sum m_\nu = 0.06\,\mathrm{eV}$ when weighted by total $\Omega_{m0}$. Both `theory.shell_cls` (`matter_type="total"`) and `lensing.camb_matter_shell_cls(..., target="delta_tot")` fix this to `0.02%`.
- **CMB lensing & conditioning (`docs/cmbkappa.md`, `docs/condition.md`):** power-matched `cmb.tail_power_spectrum` closes full CAMB `PxP` / `PxW` to `< 0.2%`, supports separate signal and noise masks ($M, M_n$) for SPT-3G and ACT DR6, and `condition.condition_hr` unifies `dcsbi`, `dr1_cmbx`, and `sp_validation` with exact masked `G-RTO->LN` via `solve_map_latents`.
- **Dual-backend pixel rendering (`docs/render-backends.md`):** `pixel.render` defaults to C++ GalSim (`backend="galsim"`) for full profile/PSF/chromatic coverage (`16.5k stamps/s` on 16 CPU cores) and exposes `backend="jax"` (`JAX-GalSim`) for differentiable analytic stamps (`2.1e-10` agreement on supported profiles; `1.4k gal/s` end-to-end autodiff shear response on an A100 MIG slice).

---

## Module Inventory

| Module | Purpose | Differentiable | Validation / Docs |
|---|---|---|---|
| `fwdmodel.sht` | `ducc0` SHTs (`GL` exact 1-pass, HEALPix pixel-weighted, ring subsets, off-grid points) via `jaxbind` | Yes (`alm`, `map`) | `VALIDATION.md`, `docs/speed.md`, `docs/scaling.md` |
| `fwdmodel.theory` | Exact-Mellin FFTLog + Extended Limber thin-shell $C_\ell^{ij}$ on `cloelib@cmbx` or built-in $P(k,z)$ | Yes (cosmo + bias) | `docs/theory.md` |
| `fwdmodel.lognormal` | Implicit-diff Gaussian $C_\ell$ solver, correlated latents, lognormal shells (`GL` & HEALPix) | Yes (`cls`, `latents`, `shifts`) | `VALIDATION.md`, `docs/speed.md` |
| `fwdmodel.lensing` | Born multi-plane lensing, checkpointed `stream_born_lensing`, $\kappa \to \gamma$, `camb_matter_shell_cls` | Yes (`delta`, `nz`, `cosmo`) | `VALIDATION.md`, `docs/neutrino-cb-check.md` |
| `fwdmodel.cmb` | Power-matched high-$z$ $\kappa_{\rm CMB}$ tail and non-separable $R_\ell / F_\ell / M / M_n / N_\ell$ observation model | Yes (`kappa_cmb`, latents) | `docs/cmbkappa.md` |
| `fwdmodel.condition` | Hoffman–Ribak harmonic conditioning (`condition_hr`, `min_norm_cross_cov`) and masked MAP/RTO (`solve_map_latents`) | Yes | `docs/condition.md` |
| `fwdmodel.catalog` | Off-grid shear painting (`paint_sources`, bin-grouped, `IAU`/`HEALPix`, Seitz–Schneider/linear) | Yes (`kappa_alm`, `shear_alm`) | `docs/paint.md` |
| `fwdmodel.contracts` | Arrow/Parquet `TruthCatalog`, `MeasuredCatalog`, `MatchedTable`, `ExposureTable`, `SurveyConditions`, `SkyFields`, `TransferFunction` | `.to_jax(columns)` projection | `docs/contracts.md` |
| `fwdmodel.pixel` | Dual-backend single-stamp renderer (`galsim` default, `jax_galsim` optional) | `galsim`: No; `jax`: Yes | `docs/render-backends.md` |

---

## Installation

Core lightcone, SHT, conditioning, CMB, off-grid painting, and Arrow/Parquet contracts:

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e ".[theory]"      # cloelib@cmbx + cosmopower-jax + interpax
pip install -e ".[pixel]"       # C++ GalSim, astropy, fitsio, healsparse, h5py
pip install -e ".[jax-galsim]"  # optional differentiable JAX-GalSim backend
pip install -e ".[dev]"         # CAMB, GLASS, healpy, pytest, matplotlib
```

On Alliance clusters (Narval/Nibi) with offline compute nodes, pre-install packages on the login node (installing `cloelib@cmbx` with `--no-deps --no-build-isolation` after `cosmopower-jax` and `interpax`; see `docs/theory.md` §3.5) and run tests via Slurm:

```bash
sbatch slurm/run_tests.sh
```
