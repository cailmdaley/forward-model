# `lognormal`: correlated matter shells

## What it does

`lognormal` turns the angular power spectra of a set of matter shells, $C_\ell^{ij}$, into full-sky maps of the matter overdensity $\delta$ in each shell, correlated between shells as the spectra say and lognormal in their one-point statistics, as in GLASS.
It solves for the Gaussian spectra whose lognormal transform reproduces the targets, correlates white noise across shells with them, synthesises each Gaussian shell, and exponentiates.
The random numbers are an explicit input (`latents`), so a realisation is a pure, differentiable function of the spectra and the noise: you can take gradients with respect to either, or hold the noise fixed and vary the cosmology.

## Use it

```python
import jax
import jax.numpy as jnp
from narcissus import lognormal, sht

n_real = 2 * sht.nalm(lmax) - lmax - 1
latents = jax.random.normal(key, (n_shells, n_real))          # one white-noise vector per shell

delta = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3, nthreads=8)
# cls: (S, S, lmax + 1) shell spectra; delta: (S, npix) HEALPix maps
delta_gl = lognormal.lognormal_shells(cls, latents, lmax=lmax, ncorr=3, grid="GL", gl_oversample=1.5)
# delta_gl: (S, ntheta, nphi) on a Gauss-Legendre grid, for the fast lensing path
```

`cls` comes from [`theory.shell_cls`](theory.md) or [`lensing.camb_matter_shell_cls`](../validation/neutrinos.md); `shifts` sets the lognormal shift $\lambda$ (default 1.0), `ncorr` the largest shell lag that is correlated (`None` correlates all shells), `dtype=jnp.float32` halves memory.

`lognormal_shells` is the composition of four steps you can call separately, for example to solve the spectra once per cosmology and draw many realisations:

```python
gls = lognormal.solve_gaussian_spectra(cls, shifts=1.0, ncorr=3, nthreads=8)  # once per cosmology
gls, factor = lognormal.ensure_positive_definite(gls)                       # optional, for thin shells
alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=3)         # (S, nalm), complex
variances = lognormal.cl2var(jnp.diagonal(gls, axis1=0, axis2=1).T)
delta = lognormal.gaussian_alms_to_lognormal_shells(alms, variances, nside, lmax=lmax)
```

**The solve.** `solve_gaussian_spectra` runs a Gauss-Newton root-finder on Gauss-Legendre Legendre transforms to `cltol = 1e-10`, and differentiates implicitly: the gradient solves one linear system rather than unrolling the iterations.
Called eagerly with `nthreads > 1`, it solves independent shell pairs in parallel threads.

**Thin shells.** Strongly lognormal neighbouring shells can produce Gaussian spectra that are not positive definite at high $\ell$.
`ensure_positive_definite` scales the cross-spectra, never the auto-spectra, at each multipole where the smallest correlation eigenvalue drops below `floor = 0.01`, and returns the factor so you can see where it acted; `lognormal_shells` does not call it.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Gaussian spectra from the solve, 5 shells | `glass.grf.solve` | 1.2e-6 to 2.2e-6 (GLASS's own `cltol = 1e-5`); better than 1e-8 with both at `1e-10` | [GLASS](../validation/glass.md#map-for-map) |
| Lognormal shells from identical Gaussian $a_{\ell m}$, `nside` 256 and 1024 | GLASS | 3.8e-14 and 1.5e-13 relative RMS | [GLASS](../validation/glass.md#map-for-map) |
| Shell spectra and skewness over ensembles of 40 and 16 skies | GLASS; analytic lognormal skewness | within sample variance; skewness within 0.96σ | [GLASS](../validation/glass.md#in-ensembles) |
| GL grid against HEALPix, convergence spectra | HEALPix path | +0.10% for $\ell \le 0.8\,\ell_{\max}$ at `nside = 1024`; +0.93% in the top decile, +0.10% with `gl_oversample = 1.25` | [speed](../validation/speed.md#accuracy-of-the-fast-modes) |
| Solve time, `lmax = 2048`, 4 threads | GLASS | 5.47 s against 17.42 s | [speed](../validation/speed.md) |
| 54 shells 120 Mpc thick, `nside = 1024` | positive definiteness | smallest eigenvalue 1.1e-8, no shrinkage needed | `results/neutrino_validation.json` |

The GLASS comparisons used `ducc0 0.41.0`; the speed and accuracy runs used `0.42.0`.

![Skewness of each shell and of the Born convergence, narcissus against GLASS and the lognormal prediction](../figures/skewness_comparison.png)

*One-point skewness of each matter shell and of the Born convergence at `nside` 256 and 1024. `narcissus`, GLASS and the analytic lognormal value agree within the ensemble error on every shell.*

## Limits

- **Lognormal, not N-body.** One-point statistics are lognormal and the shells reproduce two-point statistics only; higher-order statistics are only as good as the lognormal approximation.
- **Shells are correlated only up to lag `ncorr`.** Cross-spectra beyond it are set to zero.
- **Aliasing on the GL grid.** The exponential creates power above `lmax`, which aliases onto the GL grid near the band limit; for shells 150 Mpc thick or thinner at `lmax ≥ 4096`, use `gl_oversample = 1.5` ([speed](../validation/speed.md#accuracy-of-the-fast-modes)).
- **Compilation.** The first call compiles the solver; at `nside = 256` that makes the solve slower than GLASS's.
