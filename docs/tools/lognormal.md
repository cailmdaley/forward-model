# `lognormal`: correlated matter shells

## What it does

`lognormal` turns the angular power spectra of a set of matter shells, $C_\ell^{ij}$, into full-sky maps of the matter overdensity $\delta$ in each shell, correlated between shells as the spectra say and lognormal in their one-point statistics, as in GLASS.
It solves for the Gaussian spectra whose lognormal transform reproduces the targets, correlates white noise across shells with them, synthesises each Gaussian shell, and exponentiates.
The random numbers are an explicit input (`latents`), so a realisation is a pure, differentiable function of the spectra and the noise: you can take gradients with respect to either, or hold the noise fixed and vary the cosmology.

## Use it

```python
import jax
import jax.numpy as jnp
from narcissus.fields import lognormal, sht

latents = lognormal.white_noise_latents(key, lmax, shape=(n_shells,))   # (S, (lmax + 1)**2) standard normals

delta = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3,
                                   ncorr_full_below_ell=50, nthreads=8)
# cls: (S, S, lmax + 1) shell spectra; delta: (S, npix) HEALPix maps
delta_gl = lognormal.lognormal_shells(cls, latents, lmax=lmax, ncorr=3,
                                      ncorr_full_below_ell=50, grid="GL", gl_oversample=1.5)
# delta_gl: (S, ntheta, nphi) on a Gauss-Legendre grid, for the fast lensing path
```

`cls` comes from [`theory.shell_cls`](theory.md) or [`lensing.camb_matter_shell_cls`](../validation/neutrinos.md); `shifts` sets the lognormal shift $\lambda$ (default 1.0), `ncorr` the largest shell lag correlated at high $\ell$ (`None` correlates all shells), `ncorr_full_below_ell` a multipole below which all shell pairs are solved and correlated with the full $(S, S)$ Cholesky factor (default 0; 50 retains distant-shell anticorrelations on large scales), `dtype=jnp.float32` halves memory.

**The latents.** `white_noise_latents` seeds XLA's counter-based random-number generator (Philox) from any JAX key; drawing five shells' latents at `lmax = 8192` takes 0.38 s in `float64` (0.24 s in `float32`) on 32 cores, against 1.21 s (1.58 s) with `jax.random.normal`'s default threefry generator and 4.4 s with NumPy's default generator, which GLASS uses (`results/landscape/latents.json`).
A key therefore seeds Philox, not `jax.random.normal`'s threefry, and gives a different sky from a `jax.random.normal(key, ...)` draw; `generator="threefry"` draws exactly `jax.random.normal`'s numbers.
Both generators give the same latents on a CPU node and an A100 up to rounding ($3 \times 10^{-15}$ in `float64`, $7 \times 10^{-7}$ in `float32`) and across JAX 0.10.2 and 0.12.1 up to $10^{-12}$ (`float64`); for an ensemble that must be regenerated on other machines or JAX versions, use `generator="threefry"`, whose bits JAX keeps stable for a key.
Any standard-normal array of that shape works as `latents`; for one realisation at a time with the least memory, draw them shell by shell inside [`lensing.stream_born_lensing_from_key`](lensing.md).
With `sht_backend="shtns"` the Gauss-Legendre syntheses run on SHTns, on a GPU if SHTns was built with CUDA ([`sht`](sht.md)).

`lognormal_shells` is the composition of four steps you can call separately, for example to solve the spectra once per cosmology and draw many realisations:

```python
gls = lognormal.solve_gaussian_spectra(cls, shifts=1.0, ncorr=3, ncorr_full_below_ell=50, nthreads=8)
gls, factor = lognormal.ensure_positive_definite(gls)                       # optional, for thin shells
alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=3, ncorr_full_below_ell=50)
variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
delta = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax)
```

**The solve.** `solve_gaussian_spectra` runs a Gauss-Newton root-finder on Gauss-Legendre Legendre transforms to `cltol = 1e-10`, and differentiates implicitly: the gradient solves one linear system rather than unrolling the iterations.
Called eagerly with `nthreads > 1`, it solves independent shell pairs in parallel threads.

**Thin shells.** Strongly lognormal neighbouring shells can produce Gaussian spectra that are not positive definite at high $\ell$.
`ensure_positive_definite` scales the cross-spectra, never the auto-spectra, at each multipole where the smallest correlation eigenvalue drops below `floor = 0.01`, and returns the factor so you can see where it acted; `lognormal_shells` does not call it.

**Oversampled exponentiation.** Passing `gen_lmax > lmax` to `lognormal_shells` (with `cls` and `latents` reaching `gen_lmax`), or passing `alms` at a higher band limit than `lmax` to `gaussian_alms_to_lognormal_shells`, evaluates $\exp(g)$ on an intermediate Gauss-Legendre grid with $2 n_\theta - 1 \ge 2\,\mathrm{gen\_lmax} + \ell_{\max}$ so quadratic products do not alias onto $\ell \le \ell_{\max}$, then band-limits back to `lmax` on the output grid.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Gaussian spectra from the solve, 5 shells | `glass.grf.solve` | 1.2e-6 to 2.2e-6 (GLASS's own `cltol = 1e-5`); better than 1e-8 with both at `1e-10` | [GLASS](../validation/glass.md#map-for-map) |
| Lognormal shells from identical Gaussian $a_{\ell m}$, `nside` 256 and 1024 | GLASS | 3.8e-14 and 1.5e-13 relative RMS | [GLASS](../validation/glass.md#map-for-map) |
| Shell spectra and skewness over ensembles of 40 and 16 skies | GLASS; analytic lognormal skewness | within sample variance; skewness within 0.96σ | [GLASS](../validation/glass.md#in-ensembles) |
| Low-$\ell$ hybrid Cholesky (`ncorr = 3`, `ncorr_full_below_ell = 50`), 56 shells to $z = 6$ | full Cholesky; CAMB `PxP` | removes the +1.1% ($\ell = 15$) and +6.3% ($\ell = 10$) banded overshoot; exact CMB closure for $\ell \ge 12$ | [`cmb`](cmb.md) |
| Shell spectra, skewness and excess kurtosis over 64 skies at `nside = 256`, five shells | GLASS, FLASK, a `healpy` pipeline; shifted-lognormal moments | all four codes: auto-spectra within 0.4% and adjacent cross-spectra within 0.9% of target for $\ell \ge 100$; skewness within 0.6%, kurtosis within 2.7% (about two standard errors) | [landscape](../validation/landscape/engine.md#accuracy) |
| `white_noise_latents` | standard normal | mean, variance, third and fourth moments within 5σ on $3 \times 65536$ draws; independent rows, also under `jax.vmap` | `tests/test_lognormal.py` |
| GL grid against HEALPix, convergence spectra | HEALPix path | +0.10% for $\ell \le 0.8\,\ell_{\max}$ at `nside = 1024`; +0.90% in the top decile, +0.09% with `gl_oversample = 1.25` | [speed](../validation/speed.md#accuracy-of-the-fast-modes) |
| Shell syntheses with `sht_backend="shtns"` on an A100, `nside` 1024 and 2048 | `ducc0` | 1.1e-12 and 2.1e-12 relative RMS (`float64`); gradients 1.1e-11 | [`sht`](sht.md) |
| Band-limit aliasing on nonlinear shells ($z = 0.07$ to $0.12$, $\sigma_g^2 = 0.32$ to $0.35$, top 15% of $\ell$) | target CAMB `delta_tot` | `GL 1.0x`: 1.0234 ± 0.0017 (`nside` 128) and 1.0205 ± 0.0029 (`nside` 256) auto; `gen_lmax = 3 nside - 1`: 1.0016 ± 0.0016 and 0.9967 ± 0.0026 auto, 1.0022 ± 0.0028 and 1.0006 ± 0.0036 cross | `results/gen_lmax_validation.json` |
| Solve time, `lmax = 2048`, 4 threads | GLASS | 3.3 s against 17.2 s | [speed](../validation/speed.md) |
| Wall time and memory, seed to shear | GLASS, FLASK, `healpy`, CoLoRe, `jax-fli` | 6.6× to 8.0× faster than GLASS (`float64`), 11× to 14× to shear $a_{\ell m}$ in `float32` | [speed](../validation/speed.md), [landscape](../validation/landscape/engine.md) |
| 54 shells 120 Mpc thick, `nside = 1024` | positive definiteness | smallest eigenvalue 1.1e-8, no shrinkage needed | `results/neutrino_validation.json` |

All numbers above were measured with `ducc0 0.42.0`.

![Skewness of each shell and of the Born convergence, narcissus against GLASS and the lognormal prediction](../figures/skewness_comparison.png)

*One-point skewness of each matter shell and of the Born convergence at `nside` 256 and 1024. `narcissus`, GLASS and the analytic lognormal value agree within the ensemble error on every shell.*

Because `solve_gaussian_spectra` solves the exact band-limited lognormal map by Gauss-Newton iteration, standard HEALPix at `lmax = 2 nside` (0.9998 ± 0.0016 at `nside` 128; 0.9999 ± 0.0029 at `nside` 256) and `GL` with `gl_oversample = 1.25` (1.0012 ± 0.0016; 1.0011 ± 0.0029) already remove the +2% spike seen on un-oversampled `GL 1.0x`.
Using `gen_lmax = 3 nside - 1` recovers the same unbiased spectra on both grids while returning explicitly band-limited maps; numbers in `results/gen_lmax_validation.json`, from

```bash
sbatch --account=<account> --cpus-per-task=4 --mem=16G --time=00:15:00 slurm/run.sh python scripts/validate_gen_lmax.py
```

![Band-limit aliasing of the lognormal transform with and without gen_lmax oversampling](../figures/gen_lmax_aliasing.png)

*Realised auto- and adjacent cross-spectra over target CAMB `delta_tot` on strongly nonlinear low-redshift shells (100 Mpc, $\sigma_g^2 = 0.32$ to $0.35$) at `nside = 128` (128 realisations) and `nside = 256` (32 realisations). Only un-oversampled `GL 1.0x` aliases near $\ell_{\max}$.*

## Limits

- **Lognormal, not N-body.** One-point statistics are lognormal and the shells reproduce two-point statistics only; higher-order statistics are only as good as the lognormal approximation.
- **Shells are correlated only up to lag `ncorr` above `ncorr_full_below_ell`.** Cross-spectra beyond `ncorr` are zero for $\ell \ge \mathrm{ncorr\_full\_below\_ell}$; set `ncorr_full_below_ell = 50` when large-scale cross-shell anticorrelations matter (for example CMB lensing).
- **Aliasing on un-oversampled GL grids.** The exponential creates power above `lmax`, which aliases onto a `gl_oversample = 1.0` grid near the band limit; use `gl_oversample = 1.25` (1.5 for shells 150 Mpc thick or thinner at `lmax >= 4096`; [speed](../validation/speed.md#accuracy-of-the-fast-modes)) or `gen_lmax > lmax`.
- **Compilation.** The first call compiles the solver; at `nside = 256` that makes the solve slower than GLASS's.
