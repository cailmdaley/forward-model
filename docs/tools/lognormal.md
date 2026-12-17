# `lognormal`: correlated matter shells

`lognormal` turns the angular power spectra of a set of matter shells, $C_\ell^{ij}$, into full-sky maps of the matter overdensity $\delta$ in each shell, correlated between shells as the spectra say and lognormal in their one-point statistics, as in GLASS.
It solves for the Gaussian spectra whose lognormal transform reproduces the targets, correlates white noise across shells with them, synthesises each Gaussian shell, and exponentiates.
The random numbers are an explicit input (`latents`), so a realisation is a pure, differentiable function of the spectra and the noise: you can take gradients with respect to either, or hold the noise fixed and vary the cosmology.

## Usage

```python
from narcissus.fields import lognormal

latents = lognormal.white_noise_latents(key, lmax, shape=(n_shells,))

delta = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3,
                                   ncorr_full_below_ell=50, nthreads=8)
# cls: (S, S, lmax + 1) shell spectra; delta: (S, npix) HEALPix maps

delta_gl = lognormal.lognormal_shells(cls, latents, lmax=lmax, ncorr=3,
                                      ncorr_full_below_ell=50, grid="GL", gl_oversample=1.5)
```

`cls` comes from [`theory.shell_cls`](theory.md) or from CAMB through [`lensing`](lensing.md).
`ncorr` sets the largest shell lag correlated at high $\ell$, and `ncorr_full_below_ell` a multipole below which all shell pairs are correlated, which keeps distant-shell anticorrelations on large scales.
`grid="GL"` returns shells on a Gauss-Legendre (GL) grid for the fast lensing path.
`white_noise_latents` uses JAX's Philox generator, so a key gives a different sky from `jax.random.normal(key, ...)`; pass `generator="threefry"` for bits that JAX keeps stable across versions and machines.
The four steps inside `lognormal_shells` (solve, correlate, synthesise, exponentiate) can also be called separately, for example to solve the spectra once per cosmology and draw many realisations; see the [API reference](../api/fields.md).
The solve uses Gauss-Newton iteration and differentiates implicitly, so a gradient costs one linear solve rather than unrolled iterations.

## Validation

- Gaussian spectra from the solve agree with `glass.grf.solve` to better than 1e-8 with both codes at `cltol = 1e-10`.
- Lognormal shells from identical Gaussian $a_{\ell m}$ agree with GLASS to 3.8e-14 and 1.5e-13 relative RMS at `nside` 256 and 1024.
- Over 64 skies at `nside = 256` with five shells, `narcissus`, GLASS, FLASK and a `healpy` pipeline all reproduce the auto-spectra within 0.4% and adjacent cross-spectra within 0.9% of target for $\ell \ge 100$; skewness is within 0.6% and kurtosis within 2.7% of the shifted-lognormal values.
- With `ncorr = 3` and `ncorr_full_below_ell = 50` on 56 shells to $z = 6$, the low-$\ell$ full correlation removes a +1.1% ($\ell = 15$) and +6.3% ($\ell = 10$) overshoot and gives exact CMB lensing closure for $\ell \ge 12$ (see [`cmb`](cmb.md)).
- On strongly nonlinear low-redshift shells, `gen_lmax = 3 nside - 1` brings the top 15% of multipoles to 1.0016 ± 0.0016 (`nside` 128) and 0.9967 ± 0.0026 (`nside` 256) of target, against 1.0234 ± 0.0017 and 1.0205 ± 0.0029 on an un-oversampled GL grid.

Speed and memory against GLASS are on the [benchmarks page](../benchmarks.md).

![Skewness of each shell and of the Born convergence, narcissus against GLASS and the lognormal prediction](../figures/skewness_comparison.png)

*`narcissus`, GLASS and the analytic lognormal skewness agree within the ensemble error on every shell and on the Born convergence.*

## Limits

- One-point statistics are lognormal and only two-point statistics are matched; higher-order statistics are only as good as the lognormal approximation.
- Cross-spectra beyond lag `ncorr` are zero above `ncorr_full_below_ell`; set `ncorr_full_below_ell = 50` when large-scale cross-shell correlations matter, as for CMB lensing.
- The exponential creates power above `lmax`, which aliases near the band limit on a `gl_oversample = 1.0` grid; use `gl_oversample = 1.25` (1.5 for shells 150 Mpc thick or thinner at `lmax >= 4096`) or `gen_lmax > lmax`.
- Thin, strongly lognormal neighbouring shells can give Gaussian spectra that are not positive definite at high $\ell$; `ensure_positive_definite` repairs them but is not called by default.
- The first call compiles the solver; at `nside = 256` that makes the solve slower than GLASS's.
