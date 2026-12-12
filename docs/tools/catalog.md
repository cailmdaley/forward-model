# Off-Grid Spherical Harmonic Evaluation and Shear Painting

`narcissus.sht.synthesis_points` evaluates spin-0 and spin-2 spherical harmonic coefficients (`alm`) at arbitrary ICRS `(ra, dec)` coordinates in degrees using `ducc0.sht.synthesis_general` (v0.41.0), with exact JAX JVP and VJP derivatives backed by `ducc0.sht.adjoint_synthesis_general` through `jaxbind`.
`narcissus.catalog.paint_sources` paints convergence and shear onto real galaxy positions, intrinsic ellipticity moduli `|e|`, weights, and optional tomographic bin indices (`tomo_bin`) without introducing a HEALPix pixel window anywhere.

## Overview and API

`sht.synthesis_points(alm, ra, dec, lmax=None, *, spin=0, epsilon=None, nthreads=1)` accepts complex HEALPix `m`-major triangular `alm` arrays (`(nalm,)` or `(1, nalm)` for spin-0; `(2, nalm)` `[E, B]` for spin-2) and returns field values in HEALPix convention (`(N,)` / `(1, N)` for spin-0; `(2, N)` `[gamma1, gamma2]` for spin-2).
`sht.adjoint_synthesis_points(values, ra, dec, lmax, *, spin=0, epsilon=None, nthreads=1)` exposes the exact discrete transpose satisfying $\langle S a, v \rangle_{\mathrm{pts}} = \langle a, S^\top v \rangle_{\mathrm{alm}}$.
The accuracy parameter `epsilon` defaults to `1e-10` for `float64`/`complex128` inputs and `1e-5` for `float32`/`complex64` inputs (matching `ducc0`'s single-precision lower bound of `1e-6`).
Both primitives compose with `jax.jit`, `jax.grad`, `jax.jvp`, `jax.vjp`, and `jax.vmap` over `alm` while treating `(ra, dec)` as fixed non-differentiable coordinates.

`catalog.paint_sources(ra, dec, e_mod, weight=None, *, kappa_alm=None, shear_alm=None, tomo_bin=None, key=None, rotation_angle=None, reduced_shear=True, composition="seitz_schneider", spin2="IAU", lmax=None, epsilon=None, nthreads=1, block_size=None)` is a pure function with no hidden random state.
It returns a registered JAX pytree `PaintedCatalog` carrying `(ra, dec, e1, e2, weight, e1_noise, e2_noise, g1_true, g2_true, kappa_true, tomo_bin)` plus static convention metadata `(spin2, composition, reduced_shear)`.
Key behaviors:

- **Typed spin-2 convention:** `spin2` accepts only `"IAU"` ($e_2 = -\gamma_{2,\mathrm{HEALPix}}$, matching UNIONS ShapePipe, DES metadetect, TreeCorr, and GalSim) or `"HEALPix"` ($e_2 = +\gamma_{2,\mathrm{HEALPix}}$, matching `ducc0`, `healpy`, GLASS, and Euclid `dr1_cmbx`); integers and booleans raise `ValueError`.
- **Explicit rotation:** each intrinsic ellipticity modulus `|e|` receives a uniform spin-2 orientation in $[0, 2\pi)$ drawn from an explicit JAX PRNG `key`, or from caller-supplied `rotation_angle` arrays in radians.
- **Shear and composition switches:** `reduced_shear=True` computes $g = \gamma / (1 - \kappa)$ while `reduced_shear=False` uses $g = \gamma$ (allowing `kappa_alm=None` when only `shear_alm` is supplied); `composition="seitz_schneider"` evaluates $(\epsilon_{\mathrm{int}} + g)/(1 + g^*\epsilon_{\mathrm{int}})$ and `composition="linear"` evaluates $\epsilon_{\mathrm{int}} + g$.
- **Multi-bin and chunked evaluation:** when `tomo_bin` selects among multiple source bins, rows are grouped by bin so each bin runs `synthesis_points` only on its own galaxies; setting `block_size` streams bin-grouped blocks into pre-allocated NumPy arrays for memory-bounded runs.

## Validation

All unit tests (`pytest -v tests/`, 55 passed including 24 in `tests/test_paint.py`) and validation scripts (`benchmarks/validate_paint.py`, `benchmarks/bench_paint_scale.py`) ran on Narval CPU compute nodes (`ducc0 0.41.0`, `jax 0.11.1`, `healpy 1.19.0`, `glass 2026.5`, `camb 2.0.5`).

### 1. HEALPix Pixel Centres vs `healpy` and `GLASS`

Evaluated at all `196,608` HEALPix RING pixel centres of `nside=128` (`lmax=256`) against `hp.alm2map`, `hp.alm2map_spin`, and `glass.galaxy_shear`:

| Comparison | Dtype / `epsilon` | Max abs error | Relative RMS error |
|---|---|---:|---:|
| Spin-0 `synthesis_points` vs `hp.alm2map` | `float64` / `1e-10` | `8.45e-12` | `9.31e-12` |
| Spin-0 `synthesis_points` vs `hp.alm2map` | `float64` / `1e-12` | `4.99e-14` | `3.62e-14` |
| Spin-0 `synthesis_points` vs `hp.alm2map` | `float32` / `1e-5` | `1.81e-07` | `2.78e-07` |
| Spin-2 `synthesis_points` vs `hp.alm2map_spin` | `float64` / `1e-10` | `8.82e-12` | `9.34e-12` |
| Spin-2 `synthesis_points` vs `hp.alm2map_spin` | `float64` / `1e-12` | `7.18e-14` | `3.61e-14` |
| Spin-2 `synthesis_points` vs `hp.alm2map_spin` | `float32` / `1e-5` | `2.08e-07` | `2.76e-07` |
| `paint_sources` vs `glass.galaxy_shear` (`reduced_shear=True`, Seitz-Schneider) | `float64` / `1e-12` | `2.07e-15` | `2.21e-16` (abs RMS) |
| `paint_sources` vs `glass.galaxy_shear` (`reduced_shear=False`, linear) | `float64` / `1e-12` | `2.01e-15` | `2.17e-16` (abs RMS) |

### 2. Value-for-Value Agreement Against `sp_validation/mocks/painted.py` (PR `#543`)

Compared on `100,000` random sky positions at `lmax=512` (`epsilon=1e-10`) against verbatim `shear_alm`, `evaluate_alm`, and `paint_shear` from `CosmoStat/sp_validation` branch `painted-tomo` (PR `#543`), feeding identical rotation angles across all four combinations of `spin2 in ("IAU", "HEALPix")` (`pol_factor in (-1, +1)`) and `reduced_shear in (False, True)` (`shear in ("gamma", "reduced")`):

| Column | Max abs error across all 4 modes | RMS error |
|---|---:|---:|
| `kappa_true` | `8.50e-17` | `6.25e-18` |
| `g1_true` | `3.55e-15` | `2.79e-17` |
| `g2_true` | `1.29e-15` | `9.50e-18` |
| `e1_noise`, `e2_noise` | `0.0` | `0.0` |
| `e1` | `3.69e-15` | `3.65e-17` |
| `e2` | `1.44e-15` | `2.54e-17` |

### 3. Adjoint Dot-Product Identity and Autodiff Gradient Check

The discrete adjoint identity $\langle S a, v \rangle_{\mathrm{pts}} = \langle a, S^\top v \rangle_{\mathrm{alm}}$ holds to `float64` machine precision on `50,000` random sky points at `lmax=128`, independent of `epsilon`:

| Spin | `epsilon` | Relative adjoint error |
|---|---|---:|
| `0` | `1e-10` | `1.36e-16` |
| `0` | `1e-5` | `0.0` |
| `2` | `1e-10` | `1.93e-16` |
| `2` | `1e-5` | `0.0` |

Differentiating a weighted squared-error loss on 2-bin Seitz-Schneider reduced-shear ellipticities (`lmax=32`, `N=2000`, `"IAU"` convention) with respect to the input `kappa_alm` gives `max |JVP - VJP| / |VJP| = 2.11e-13` across 8 random unit directions and matches central finite differences with the expected $O(\varepsilon_{\mathrm{FD}}^2)$ scaling down to `1.12e-8` at $\varepsilon_{\mathrm{FD}} = 10^{-5}$.

![Autodiff vs finite-difference step scan for painted ellipticities](../figures/paint_grad_check.png)

### 4. Catalog Pseudo-$C_\ell$ of 4 Million Painted Points vs Nearest-Pixel Lookup

We drew one full-sky Gaussian convergence realization up to `lmax=2048` from a nonlinear CAMB $C_\ell^{\kappa\kappa}$ spectrum ($z \sim 0.5$–$1.5$ lensing source distribution), painted `4,000,000` uniformly distributed galaxies with lognormal weights, and measured unpixelized catalog pseudo-$C_\ell$ via `sht.adjoint_synthesis_points` after subtracting exact analytic shot/shape noise $N_\ell = \frac{2\pi}{W^2}\sum_i w_i^2 (e_{1,i}^2 + e_{2,i}^2)$ (where $W = \sum_i w_i$).
We compared `paint_sources` against nearest-pixel lookup (`hp.ang2pix`) on HEALPix maps synthesized from the same `shear_alm` at `nside=1024` and `nside=2048`.

- **Off-grid `paint_sources` (`g_true`):** recovers the input realization $C_\ell^{EE}$ flat across $\ell \in [10, 2048]$ with ratio `1.0021` in the highest bandpower ($\ell \in [1900, 2048]$) and `max |C_ell^BB| / C_ell^EE = 5.95e-3` (pure sampling variance).
- **Off-grid `paint_sources` (reduced shear + Seitz-Schneider, $\sigma_e = 0.02$):** ratio `0.9962` in $\ell \in [1900, 2048]$, zero pixel-window suppression.
- **Realistic shape noise ($\sigma_e = 0.26$, $N = 4\times 10^6$):** measured raw $C_\ell^{BB}$ mean over $\ell \in [100, 2000]$ is `2.3129e-7` versus analytic shot noise `2.3149e-7` (residual `-0.088%` of shot noise).
- **Nearest-pixel lookup:** suppressed tightly along the HEALPix pixel window $w_0(\ell)^2$, dropping to `0.7067` at `nside=1024` (vs $w_0^2 = 0.7031$, `-29.3%`) and `0.9187` at `nside=2048` (vs $w_0^2 = 0.9166$, `-8.1%`) in $\ell \in [1900, 2048]$.

![Catalog pseudo-Cl of 4M painted galaxies comparing off-grid painting against nearest-pixel HEALPix lookup](../figures/paint_pseudo_cl_pixel_window.png)

## Scaling and Production Chunking

All timings and uncontaminated peak RSS (`VmHWM`) measurements ran in fresh subprocesses on 16 cores of a Narval CPU node (64 cores, 249 GB RAM per node) using `benchmarks/bench_paint_scale.py`.

### Single-Bin Scaling (`reduced_shear=True`, both `kappa` and `gamma`, 16 threads)

| `lmax` | $N$ | Dtype / `epsilon` | `block_size` | Wall time (s) | Peak RSS `VmHWM` (GB) |
|---:|---:|---|---:|---:|---:|
| 2048 | `1e6` | `float64` / `1e-10` | `None` | 1.61 | 0.96 |
| 2048 | `1e7` | `float64` / `1e-10` | `None` | 1.81 | 2.48 |
| 2048 | `1e8` | `float64` / `1e-10` | `None` | 11.52 | 15.37 |
| 2048 | `1e8` | `float64` / `1e-10` | `16M` | 11.91 | 9.74 |
| 2048 | `1e8` | `float32` / `1e-5` | `16M` | 7.81 | 6.05 |
| 8192 | `1e6` | `float64` / `1e-10` | `None` | 7.05 | 10.03 |
| 8192 | `1e7` | `float64` / `1e-10` | `None` | 7.13 | 10.78 |
| 8192 | `1e8` | `float64` / `1e-10` | `None` | 18.22 | 19.31 |
| 8192 | `1e8` | `float64` / `1e-10` | `16M` | 60.12 | 18.16 |
| 8192 | `1e6` | `float32` / `1e-5` | `None` | 6.74 | 5.95 |
| 8192 | `1e7` | `float32` / `1e-5` | `None` | 6.57 | 6.43 |
| 8192 | `1e8` | `float32` / `1e-5` | `None` | 10.75 | 13.37 |

### Chunk-Size Sweep at `lmax=8192`, $N = 10^8$ (`float32`, `reduced_shear=True`, 16 threads)

| `block_size` | `synthesis_general` calls per field | Wall time (s) | Peak RSS `VmHWM` (GB) |
|---:|---:|---:|---:|
| `8M` | 13 | 71.50 | 11.25 |
| `16M` | 7 | 43.24 | 10.97 |
| `32M` | 4 | 25.62 | 11.51 |
| `None` | 1 | 10.75 | 13.37 |

### UNIONS Production Scale (`lmax=8192`, $1.4 \times 10^8$ Galaxies, 4 Tomographic Bins, 16 threads)

| Mode | Dtype / `epsilon` | `block_size` | Wall time (s) | Peak RSS `VmHWM` (GB) |
|---|---|---:|---:|---:|
| `reduced_shear=True` (`kappa + gamma`) | `float32` / `1e-5` | `None` (1 call/bin) | 44.24 | 20.29 |
| `reduced_shear=False` (`gamma` only) | `float32` / `1e-5` | `None` (1 call/bin) | 29.44 | 20.47 |
| `reduced_shear=True` (`kappa + gamma`) | `float64` / `1e-10` | `None` (1 call/bin) | 54.16 | 30.54 |
| `reduced_shear=False` (`gamma` only) | `float64` / `1e-10` | `None` (1 call/bin) | 37.19 | 30.04 |

![Wall time, peak RSS, and chunking trade-off across N=1e6 to 1e8 and lmax=2048, 8192](../figures/paint_scaling.png)

### Single-Node Capacity and Recommended Chunking

One Narval CPU node (64 cores, 249 GB RAM) handles UNIONS production (`nside=4096`, `lmax=8192`, `1.4e8` galaxies, 4 tomographic bins) comfortably with wide headroom, running **4 independent realizations concurrently** (16 cores and 20–31 GB each, ~80–125 GB total) in under a minute per batch.

The key chunking lesson runs opposite to the `8M`-row block default in `sp_validation/mocks/painted.py` and `architecture-draft.md` §1.2.
Because `ducc0.sht.synthesis_general` allocates a constant `lmax`-dependent oversampled NUFFT grid (~5–7 GB at `lmax=8192`) and already streams points against it internally, splitting `1e8` galaxies into `8M`-row chunks pays the full-sky SHT setup 13 times (`71.5 s`, `11.25 GB`) instead of once (`10.75 s`, `13.37 GB`)—a **6.6× wall-time penalty for only 2.1 GB of RAM saved**.
For UNIONS production, chunk **by tomographic bin** (one `synthesis_points` call per bin, ~35M galaxies per bin, `block_size=None`).
Use a finite `block_size` only when out-of-core I/O forces bounded row reads on a memory-constrained node (< 32 GB), and in that case group rows by `tomo_bin` first and keep `block_size >= 32M`–`40M`.

## Design Notes

- **`ducc0.sht.synthesis_general` is no longer experimental:** `ducc0 0.41.0` exposes `synthesis_general` and `adjoint_synthesis_general` directly under `ducc0.sht`.
- **`mode="GRAD_ONLY"` is slower than `mode="STANDARD"`:** at `lmax=8192`, $N = 10^7$ (`float32`, 16 threads), `mode="STANDARD"` finished in `2.83 s` versus `4.28 s` for `mode="GRAD_ONLY"`, so `synthesis_points` uses `mode="STANDARD"` unconditionally.
- **Minimal signature for `catalog.paint_sources`:** `architecture-draft.md` §2.2 couples `paint_sources` to `SurveyConditions.sky`, `TruthCatalog`, metacal recalibration, and discrete redshift draws (`clustered_z`). Keeping `paint_sources` as a pure array-level function over `(ra, dec, e_mod, weight, kappa_alm/shear_alm, tomo_bin, key)` keeps it cleanly differentiable end-to-end and independent of downstream catalogue/survey schemas.
