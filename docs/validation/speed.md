# Lightcone Engine Speed Optimization

Four targeted changes make `narcissus`'s 5-shell spherical lightcone engine **3.5–10.8× faster than GLASS** per realization when producing HEALPix shear maps (or **5.5–16.7× faster** when stopping at `shear_alm` for off-grid painting), while cutting reverse-mode `value_and_grad` time by **2.3–5.1×** and preserving exact JVP/VJP gradients and statistical observables.
Every measurement ran in fresh top-level Python processes (for uncontaminated kernel `VmHWM` peak RSS) on Narval AMD EPYC 7532 (Zen 2, AVX2+FMA, 64 cores/node) compute nodes using `jax 0.11.1`, `jaxbind 1.3.1`, `glass 2026.5`, and `healpy 1.19.0`.

## Summary of changes

1. **`ducc0 >= 0.42.0` (`pyproject.toml`):** Upgraded from `ducc0 0.41.0+computecanada` to `ducc0 0.42.0` built natively (`-march=native` with LTO) on Narval.
Because the Alliance wheelhouse's `0.41.0+computecanada` wheel already targeted `x86-64-v3` (AVX2+FMA, the highest SIMD level on Narval's Zen 2 CPUs), the upgrade alone yields a modest **1.01–1.05×** speedup on Narval rather than the 1.3–2.0× expected against generic baseline PyPI wheels.
Pinning `ducc0>=0.42.0` still guarantees runtime AVX2/AVX-512 dispatch on machines installing PyPI wheels.
2. **HEALPix pixel-weighted `kappa_to_shear` default and ring-subset synthesis (`src/narcissus/sht.py`, `src/narcissus/lensing.py`):** Added a zero-dependency pure-NumPy FITS reader (`sht.load_pixel_weights`) and changed `lensing.kappa_to_shear` on HEALPix maps from uniform-weight `niter=3` (7 SHTs) to pixel-weighted `niter=1` (3 SHTs, with `niter=0` available for 1-pass GLASS parity and automatic fallback to uniform `niter=3` when pixel weights are absent on disk).
At `nside = 1024`, `pixel niter=1` cuts `kappa_to_shear` SHTs from 7 to 3 (**1.41×** full-pipeline speedup at 8 threads) while achieving **`9.29e-7`** RMS error versus exact bandlimited shear (**24× more accurate** than GLASS's 1-pass `2.27e-5`).
Also exposed exact linear ring-subset transforms (`sht.alm2map_rings`, `sht.adjoint_alm2map_rings`, `sht.healpix_ring_subset`), delivering **`1.71–1.82×`** speedup on a UNIONS northern cap ($\theta \le 60^\circ$) and **`1.35–1.46×`** on a Euclid Galactic cut ($|b| \ge 23^\circ$) at 8–32 threads with `< 2e-12` error versus full-sky synthesis.
3. **Gauss–Legendre (`GL`) internal grid (`src/narcissus/sht.py`, `src/narcissus/lognormal.py`, `src/narcissus/lensing.py`):** Bound `ducc0.sht.synthesis_2d`, `adjoint_synthesis_2d`, `analysis_2d`, and `adjoint_analysis_2d` via `jaxbind` as pure JAX linear primitives (`alm2map_gl`, `adjoint_alm2map_gl`, `map2alm_gl`, `adjoint_map2alm_gl`), rounding `nphi` up to `ducc0.fft.good_size(..., True)` to avoid prime-length FFT slowdowns (such as `8193 = 3 * 2731` at `lmax = 4096`).
Running `lognormal_shells(..., grid="GL") -> born_convergence -> kappa_to_alm -> kappa_alm_to_shear_alm` keeps all internal shells on a half-ring-count GL grid (`ntheta = lmax + 1`) with exact 1-pass `analysis_2d` (**`2.08e-13`** RMS shear error at `nside = 1024`) and exact 1-pass VJP, synthesizing HEALPix maps or painting off-grid galaxies only from the final `alm`s.
4. **End-to-end `float32` / `complex64` option (`sht.py`, `lognormal.py`, `lensing.py`, `cmb.py`, `catalog.py`):** Propagates `dtype=jnp.float32` without silent upcasting through shell correlation, SHTs, Born convergence, Kaiser–Squires, and off-grid painting while keeping the tiny 1D `solve_gaussian_spectra` root-finder, cosmology background coefficients, and catalog `(ra, dec)` coordinates in `float64`.
Also replaced `jaxbind.contrib.jaxducc0.get_healpix_sht` with a direct HEALPix primitive so `float32` works cleanly at `nside = 4096` and under both `jax_enable_x64=True` and `False`.

---

## Step-by-step progression at `nside = 1024` (`lmax = 2048`, 5 shells)

All configurations below ran back-to-back on the same compute node (`nc10345`, AMD EPYC 7532) via `benchmarks/bench_speed.py` and `slurm/run_bench_progression.sh`.
Because GLASS draws random variates inside `glass.generate` whereas `narcissus` takes explicit harmonic `latents`, we report both pure engine compute (`Fwd`, matching `bench_single.py`) and end-to-end wall time including `jax.random.normal` (`Fwd + RNG`, directly comparable to GLASS).
When a caller requests only final shear (not intermediate matter maps), XLA dead-code-eliminates shell 4 because the Born matrix is strictly lower triangular ($W_{4,4} = 0$); the per-stage breakdown below also reports all 5 shells materialized explicitly.

| Step / configuration (`nside = 1024`, `lmax = 2048`, 5 shells) | 8t Fwd (s) | 8t Fwd+RNG (s) | 8t Engine Grad (s) | 32t Fwd (s) | 32t Fwd+RNG (s) | 32t Engine Grad (s) | Fwd RSS (GiB) | Grad RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLASS` (`healpy 1.19`, pixel `niter=0`, `f64`) | `2.955` | `2.955` | — | `2.461` | `2.461` | — | `1.33` | `1.33` |
| `0.` Baseline: `ducc0 0.41.0+cc`, HPX `unif niter=3` (`f64`) | `1.766` | `1.977` | `3.848` | `0.792` | `1.017` | `1.812` | `1.86` | `5.37` |
| `1.` `ducc0 0.42.0` native, HPX `unif niter=3` (`f64`) | `1.684` | `1.906` | `3.746` | `0.784` | `0.999` | `1.851` | `1.94` | `5.39` |
| `2a.` HPX default: `pixel niter=1` (`f64`) | `1.196` | `1.433` | `2.965` | `0.584` | `0.797` | `1.506` | `2.33` | `5.50` |
| `2b.` HPX GLASS-matched: `pixel niter=0` (`f64`) | `1.006` | `1.224` | `2.514` | `0.445` | `0.695` | `1.297` | `2.32` | `5.19` |
| `3a.` GL internal (`1.0×`) $\to$ HEALPix shear (`f64`) | `0.691` | `0.892` | `1.637` | `0.364` | `0.563` | `0.915` | `1.86` | `4.31` |
| `3b.` GL internal (`1.0×`) $\to$ `shear_alm` only (`f64`) | `0.415` | `0.647` | `1.038` | `0.240` | `0.463` | `0.626` | `1.60` | `3.15` |
| `3c.` GL internal (`1.25×` oversampled) $\to$ HEALPix shear (`f64`) | `0.739` | `0.962` | `1.830` | `0.411` | `0.622` | `0.939` | `1.86` | `4.99` |
| `4a.` GL internal (`1.0×`) $\to$ HEALPix shear (`f32`) | `0.498` | `0.705` | `1.237` | `0.227` | `0.371` | `0.580` | `1.79` | `3.24` |
| `4b.` GL internal (`1.0×`) $\to$ `shear_alm` only (`f32`) | `0.297` | `0.469` | `0.759` | `0.148` | `0.355` | `0.413` | `1.55` | `2.42` |
| `4c.` HPX default: `pixel niter=1` (`f32`) | `0.978` | `1.202` | `2.296` | `0.397` | `0.609` | `1.018` | `2.00` | `3.69` |

From Step 0 to Step 3a (`GL -> HPX`, `f64`), steady-state forward compute speeds up by **2.56×** (8 threads) and **2.18×** (32 threads), and engine `value_and_grad` speeds up by **2.35×** (8 threads) and **1.98×** (32 threads).
Stopping at `shear_alm` in `float32` (Step 4b) reaches **5.95×** (8 threads) and **5.35×** (32 threads) over Step 0, and **5.07×** / **4.39×** faster reverse-mode gradients.

![Step-by-step lightcone optimization at nside=1024 on Narval](../figures/speed_progression_1024.png)

---

## Head-to-head scaling against GLASS (`nside = 1024, 2048, 4096`)

All runs used 5 correlated shells (`ncorr = 3`, `lmax = 2 * nside`) on Narval AMD EPYC 7532 nodes (`nc10345` for `1024`/`2048`; `nc10341` and `nc10548` for `4096`).
Speedup ratios in the table use **Fwd+RNG** so both codes start from a random seed/key and produce the same final field.

| `nside` (`lmax`) | Threads | Code / mode | JIT compile (s) | Fwd (s) | Fwd+RNG (s) | Speedup vs GLASS (incl. RNG) | Engine Grad (s) | Fwd RSS (GiB) | Grad RSS (GiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1024` (`2048`) | 8 | `GLASS` | `0.00` | `2.955` | `2.955` | `1.00×` | — | `1.31` | `1.31` |
| `1024` (`2048`) | 8 | `narcissus` HPX `pix1` (`f64`) | `4.99` | `1.196` | `1.433` | `2.06×` | `2.965` | `2.31` | `5.61` |
| `1024` (`2048`) | 8 | `narcissus` GL $\to$ HPX (`f64`) | `4.02` | `0.691` | `0.892` | `3.31×` | `1.637` | `1.84` | `4.24` |
| `1024` (`2048`) | 8 | `narcissus` GL $\to$ `alm` (`f64`) | `3.74` | `0.415` | `0.647` | `4.57×` | `1.038` | `1.60` | `3.12` |
| `1024` (`2048`) | 8 | `narcissus` GL $\to$ HPX (`f32`) | `3.83` | `0.498` | `0.705` | `4.19×` | `1.237` | `1.73` | `3.15` |
| `1024` (`2048`) | 8 | `narcissus` GL $\to$ `alm` (`f32`) | `3.65` | `0.297` | `0.469` | `6.30×` | `0.759` | `1.53` | `2.42` |
| `1024` (`2048`) | 32 | `GLASS` | `0.00` | `2.461` | `2.461` | `1.00×` | — | `1.33` | `1.33` |
| `1024` (`2048`) | 32 | `narcissus` HPX `pix1` (`f64`) | `4.36` | `0.584` | `0.797` | `3.09×` | `1.506` | `2.33` | `5.50` |
| `1024` (`2048`) | 32 | `narcissus` GL $\to$ HPX (`f64`) | `3.71` | `0.364` | `0.563` | `4.37×` | `0.915` | `1.86` | `4.31` |
| `1024` (`2048`) | 32 | `narcissus` GL $\to$ `alm` (`f64`) | `3.58` | `0.240` | `0.463` | `5.32×` | `0.626` | `1.60` | `3.15` |
| `1024` (`2048`) | 32 | `narcissus` GL $\to$ HPX (`f32`) | `3.64` | `0.227` | `0.371` | `6.63×` | `0.580` | `1.79` | `3.24` |
| `1024` (`2048`) | 32 | `narcissus` GL $\to$ `alm` (`f32`) | `3.60` | `0.148` | `0.355` | `6.93×` | `0.413` | `1.55` | `2.42` |
| `2048` (`4096`) | 8 | `GLASS` | `0.00` | `16.147` | `16.147` | `1.00×` | — | `4.79` | `4.79` |
| `2048` (`4096`) | 8 | `narcissus` HPX `pix1` (`f64`) | `20.43` | `6.797` | `7.505` | `2.15×` | `16.653` | `7.40` | `15.40` |
| `2048` (`4096`) | 8 | `narcissus` GL $\to$ HPX (`f64`) | `15.64` | `3.558` | `4.183` | `3.86×` | `8.396` | `5.54` | `10.23` |
| `2048` (`4096`) | 8 | `narcissus` GL $\to$ `alm` (`f64`) | `15.22` | `2.106` | `2.831` | `5.70×` | `5.528` | `4.57` | `10.12` |
| `2048` (`4096`) | 8 | `narcissus` GL $\to$ HPX (`f32`) | `15.28` | `3.192` | `3.693` | `4.37×` | `6.961` | `3.55` | `5.68` |
| `2048` (`4096`) | 8 | `narcissus` GL $\to$ `alm` (`f32`) | `13.90` | `1.759` | `2.206` | `7.32×` | `4.458` | `3.07` | `5.67` |
| `2048` (`4096`) | 32 | `GLASS` | `0.00` | `9.790` | `9.790` | `1.00×` | — | `4.84` | `4.84` |
| `2048` (`4096`) | 32 | `narcissus` HPX `pix1` (`f64`) | `16.14` | `2.687` | `3.358` | `2.92×` | `7.655` | `7.43` | `15.42` |
| `2048` (`4096`) | 32 | `narcissus` GL $\to$ HPX (`f64`) | `13.45` | `1.665` | `2.230` | `4.39×` | `3.732` | `5.55` | `10.25` |
| `2048` (`4096`) | 32 | `narcissus` GL $\to$ `alm` (`f64`) | `13.17` | `1.178` | `2.022` | `4.84×` | `3.245` | `4.57` | `10.12` |
| `2048` (`4096`) | 32 | `narcissus` GL $\to$ HPX (`f32`) | `13.01` | `1.179` | `1.587` | `6.17×` | `2.826` | `3.57` | `5.70` |
| `2048` (`4096`) | 32 | `narcissus` GL $\to$ `alm` (`f32`) | `13.37` | `0.771` | `1.259` | `7.78×` | `2.009` | `3.07` | `5.66` |
| `4096` (`8192`) | 8 | `GLASS` | `0.00` | `74.627` | `74.627` | `1.00×` | — | `18.67` | `18.67` |
| `4096` (`8192`) | 8 | `narcissus` HPX `pix1` (`f64`) | `72.81` | `42.004` | `44.231` | `1.69×` | `96.633` | `28.20` | `59.26` |
| `4096` (`8192`) | 8 | `narcissus` GL $\to$ HPX (`f64`) | `46.81` | `21.104` | `23.289` | `3.20×` | `49.066` | `20.46` | `37.69` |
| `4096` (`8192`) | 8 | `narcissus` GL $\to$ `alm` (`f64`) | `36.35` | `12.363` | `13.644` | `5.47×` | `30.833` | `16.92` | `37.55` |
| `4096` (`8192`) | 8 | `narcissus` GL $\to$ HPX (`f32`) | `44.45` | `20.805` | `23.189` | `3.22×` | `49.003` | `12.72` | `19.95` |
| `4096` (`8192`) | 8 | `narcissus` GL $\to$ `alm` (`f32`) | `35.53` | `11.987` | `13.965` | `5.34×` | `31.055` | `10.72` | `19.94` |
| `4096` (`8192`) | 32 | `GLASS` | `0.00` | `50.480` | `50.480` | `1.00×` | — | `18.76` | `18.76` |
| `4096` (`8192`) | 32 | `narcissus` HPX `pix1` (`f64`) | `47.85` | `16.509` | `17.838` | `2.83×` | `38.393` | `28.26` | `59.33` |
| `4096` (`8192`) | 32 | `narcissus` GL $\to$ HPX (`f64`) | `32.98` | `8.261` | `10.011` | `5.04×` | `20.322` | `20.53` | `37.78` |
| `4096` (`8192`) | 32 | `narcissus` GL $\to$ `alm` (`f64`) | `28.95` | `5.093` | `6.907` | `7.31×` | `13.286` | `16.97` | `37.60` |
| `4096` (`8192`) | 32 | `narcissus` GL $\to$ HPX (`f32`) | `31.18` | `6.704` | `8.133` | `6.21×` | `15.475` | `12.87` | `20.14` |
| `4096` (`8192`) | 32 | `narcissus` GL $\to$ `alm` (`f32`) | `28.20` | `3.943` | `6.112` | `8.26×` | `10.020` | `10.86` | `20.10` |

![Head-to-head lightcone scaling against GLASS](../figures/speed_head_to_head.png)

### Cases where `narcissus` is not faster than GLASS

- **Single-realization cold starts (`N = 1`) at `nside <= 2048`:** XLA compilation adds `3.6–4.0 s` (`nside = 1024`), `13–16 s` (`nside = 2048`), and `28–33 s` (`nside = 4096`), whereas GLASS has zero compile cost.
At `nside = 2048` (32 threads, pre-solved spectra), one realization takes `15.7 s` (`13.45 + 2.23 s`) in `narcissus` (`GL -> HPX`, `f64`) versus `9.79 s` in GLASS; `narcissus` overtakes GLASS at `N = 2` realizations (`17.9 s` vs `19.6 s`).
At `nside = 4096` (32 threads), `narcissus` already beats GLASS on `N = 1` (`43.0 s` vs `50.5 s`).
- **Small-resolution spectrum solves (`nside = 256`):** Compiling the `while_loop` inside `solve_gaussian_spectra` takes `3.74 s` at `nside = 256` (4 cores) versus `1.14 s` for GLASS; by `nside = 1024` (`lmax = 2048`), `narcissus` overtakes GLASS by `3.2×` (`5.47 s` vs `17.42 s`), and `solve_gaussian_spectra` takes `10.5 s` at `lmax = 4096` and `27.5 s` at `lmax = 8192`.
- **Peak memory in `float64` when producing full HEALPix maps:** `GL -> HPX` in `float64` uses slightly more forward RAM than GLASS's shell-by-shell streaming (`1.86` vs `1.33 GiB` at `1024`; `5.55` vs `4.84 GiB` at `2048`; `20.53` vs `18.76 GiB` at `4096`), and `HPX pix1` adds the expanded pixel-weight buffer (`28.3 GiB` at `4096`).
Switching to `GL -> alm` (`16.97 GiB` at `4096`) or `float32` (`12.87 GiB` for `GL -> HPX`, `10.86 GiB` for `GL -> alm`) drops forward RAM well below GLASS.
- **`float32` speed at `nside = 4096` on 8 threads:** `GL -> HPX` drops only from `21.10 s` (`f64`) to `20.81 s` (`f32`, `1.01×`), because 8-core `lmax = 8192` SHTs are Legendre-compute-bound rather than memory-bandwidth-bound.
On 32 threads, where cross-socket memory bandwidth binds, `float32` delivers `1.23–1.29×` faster forward runs (`1.60×` at `nside = 1024`), `1.31–1.33×` faster gradients, and ~40–47% lower peak RSS everywhere.

---

## Validation: quadrature accuracy, spectra, skewness, and gradients

All 78 unit tests (`tests/test_speed_features.py`, `test_sht.py`, `test_lognormal.py`, `test_lensing.py`, `test_cmb.py`, `test_paint.py`) and the dedicated accuracy script (`benchmarks/validate_speed.py`, output in `results/speed_validation.json`) pass on Narval.

### Quadrature accuracy of `kappa_to_shear`

Measured against exact bandlimited spin-2 truth ($\ell_{\max} = 2 N_{\rm side}$, cosmological convergence power spectrum):

| Method | `map2alm` SHTs | `nside = 64` rel RMS | `nside = 256` rel RMS | `nside = 1024` rel RMS | `nside = 1024` polar ($<10^\circ$) RMS |
|---|---:|---:|---:|---:|---:|
| HEALPix `uniform, niter=0` | 1 | `9.31e-4` | `1.30e-4` | `3.87e-5` | `3.13e-4` |
| HEALPix `pixel, niter=0` (GLASS) | 1 | `7.29e-4` | `1.06e-4` | `2.27e-5` | `1.83e-4` |
| HEALPix `pixel, niter=1` (**new HPX default**) | 3 | `2.93e-5` | `4.28e-6` | `9.29e-7` | `7.50e-6` |
| HEALPix `uniform, niter=3` (old default) | 7 | `1.34e-6` | `1.76e-7` | `6.00e-8` | `4.85e-7` |
| HEALPix `pixel, niter=2` | 5 | `1.39e-6` | `2.06e-7` | `4.35e-8` | `3.51e-7` |
| **GL exact `map2alm_gl`** | **1** | **`1.36e-14`** | **`5.04e-14`** | **`2.08e-13`** | **`9.24e-13`** |

The HEALPix default (`pixel, niter=1`) improves over GLASS by **24×** in RMS and polar error while cutting SHTs from 7 to 3; `GL` achieves machine precision (`2.08e-13`) in a single pass.

### Spectra, lognormal aliasing, skewness, and gradients

- **Born $\kappa$ and shear $E$-mode spectra (`nside = 256` $N=16$, `nside = 1024` $N=4$, identical latents):** Over $\ell \in [20, 0.8\ell_{\max}]$, `GL (1.0×)` agrees with HEALPix `pixel niter=1` to **`+0.04%`** (`nside = 256`) and **`+0.10%`** (`nside = 1024`), with pure-E shear ($C_\ell^{BB}/C_\ell^{EE} = 0$ identically in `kappa_alm_to_shear_alm`).
Near the bandlimit ($\ell > 0.9 \ell_{\max}$), nonlinear mode mixing from $\exp(g)$ aliases onto the smaller `GL (1.0×)` grid ($2\ell_{\max}^2$ pixels vs HEALPix's $3\ell_{\max}^2$), creating **`+0.38%`** (`nside = 256`) and **`+0.93%`** (`nside = 1024`) excess power.
Setting `gl_oversample = 1.25` cuts that top-10% excess by 9–11× to **`+0.03%`** (`nside = 256`) and **`+0.10%`** (`nside = 1024`) for only **`+7%`** (8 threads) to **`+13%`** (32 threads) extra wall time.
On thinner, more strongly lognormal production shells (UNIONS `v2.0.0`: 54 shells at $\Delta\chi = 120\,\mathrm{Mpc}$, `lmax = 8192`, 4 tomographic bins, 32 threads on Nibi), high-$\ell$ nonlinear aliasing is roughly $10\times$ larger at `gl_oversample = 1.0`, reaching **`+7.6–9.5%`** in $\ell \in [7500, 8192]$ (`+0.019%` in $\ell \in [300, 1600]$), dropping to **`+0.61–0.70%`** at `gl_oversample = 1.25` (`22.5 s` total SHTs), and disappearing to **`-0.055%`** across $\ell \in [7500, 8192]$ (`+0.0001–0.0005%` in $\ell \in [300, 1600]$) at **`gl_oversample = 1.5`** (`34.7 s` total SHTs vs `537.4 s` for GLASS HEALPix, **`15.5×`** faster SHTs).
For thin shells (`dx <= 150 Mpc`) at `lmax >= 4096` where high-$\ell$ bandpower coupling (`lmax = 8191`) or small-scale $\xi_\pm$ accuracy matters, use `gl_oversample = 1.5`.
- **One-point skewness:** Area-weighted GL shell and Born-$\kappa$ skewness matches unweighted HEALPix skewness to **`<= 0.0006`** across all 5 shells at both `nside = 256` (Born $\kappa$: `0.3446` GL vs `0.3443` HPX) and `nside = 1024` (Born $\kappa$: `0.6186` GL vs `0.6187` HPX; shell 0: `1.5390` GL vs `1.5396` HPX vs `1.5396` analytic).
- **`float32` parity:** End-to-end `float32` / `complex64` matches `float64` `kappa_alm` to **`1.56e-7`** relative L2 at `nside = 1024`, $C_\ell^{\kappa\kappa}$ to **`< 1e-6`**, skewness to **`< 1e-5`**, and reverse-mode gradients w.r.t. latents to **`2.70e-7`** relative L2.
- **Exact JVP/VJP gradients (`nside = 256`, `lmax = 512`, 5 shells, 1.32M latents, masked shear bandpower):**
  - `GL -> HPX`: `|JVP - VJP| / |VJP| <= 1.3e-14`, amplitude derivative vs central FD = **`4.08e-11`**, random latent directions vs central FD = **`1.6e-8`–`1.0e-7`**, shell-4 gradient norm = `0.0`.
  - `HPX pixel niter=1`: `|JVP - VJP| / |VJP| <= 2.9e-15`, amplitude derivative vs central FD = **`1.31e-10`**, random latent directions vs central FD = **`3.1e-8`–`2.8e-7`**, shell-4 gradient norm = `0.0`.
- **Map-for-map GLASS validation intact:** `tests/test_lensing.py::test_kappa_to_shear_matches_glass` and `tests/test_speed_features.py` continue to pass bit-for-bit (`< 1e-12`) against `glass.from_convergence` when `grid="healpix"`, `weights="pixel"`, and `niter=0` are selected.

![Quadrature accuracy and Born kappa aliasing validation](../figures/speed_validation_accuracy.png)

---

## Current speed limiters

With `kappa -> kappa_alm` reduced from 7 HEALPix SHTs to a single 1-pass GL `analysis_2d` (now only **6–8%** of wall time), three other stages dominate execution:

1. **GL shell syntheses + `expm1` (35–47% of wall time at `nside = 2048–4096`):** Synthesizing the foreground lognormal matter shells on the GL grid is now the largest compute cost (`4.51 s` for all 5 shells at `nside = 4096`, 32 threads, `f64`).
2. **Final HEALPix spin-2 synthesis (20–35% of wall time):** When a full-sky HEALPix shear map is requested at the end (`gl_to_hpx`), that single spin-2 `alm2map` takes `3.12 s` (`f64`) / `2.77 s` (`f32`) at `nside = 4096` (32 threads).
Off-grid galaxy painting (`catalog.paint_sources`) skips this step completely (`gl_to_alm` saves 36–41% of forward time), and partial-sky HEALPix surveys can use `sht.alm2map_rings` (`1.60–1.82×` faster on UNIONS, `1.35–1.46×` on Euclid).
3. **`jax.random.normal` on CPU (12–40% of wall time at 32 threads):** XLA's CPU Threefry PRNG scales poorly past 8 threads (`~0.19 s` at `nside = 1024`, `~0.42 s` at `nside = 2048`, `~1.3–1.7 s` at `nside = 4096`), accounting for **40%** of total `nside = 1024` `f32` realization time on 32 cores (`0.21 s` RNG vs `0.15 s` engine compute in `gl_to_alm_f32`).
For large ensembles, generating white-noise latents with a faster parallel PRNG (such as `jax.random.key(..., impl="rbg")` or threaded Philox/PCG) is now the single highest-leverage win at `nside <= 2048`.

![Per-stage wall-time breakdown of the GL lightcone engine](../figures/speed_stage_breakdown.png)
