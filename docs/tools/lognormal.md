# `lognormal`: correlated matter shells

`lognormal` turns the angular power spectra of a set of matter shells, $C_\ell^{ij}$, into full-sky maps of the matter overdensity $\delta$ in each shell, as GLASS does.
The maps are correlated between shells as the spectra specify, and lognormal in their one-point statistics.
`lognormal_shells` works in four steps:

1. It solves for the Gaussian spectra whose lognormal transform reproduces the target spectra.
2. It correlates white noise across shells with those Gaussian spectra.
3. It synthesizes each Gaussian shell.
4. It exponentiates.

You pass the random numbers explicitly as `latents`, so a realization is a pure, differentiable function of the spectra and the noise.
You can take gradients with respect to either, or hold the noise fixed and vary the cosmology.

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

Get `cls` from [`theory.shell_cls`](theory.md) or from CAMB through [`lensing`](lensing.md).
`ncorr` sets the largest shell lag that `lognormal_shells` correlates at high $\ell$.
`ncorr_full_below_ell` sets a multipole below which it correlates all shell pairs, which keeps distant-shell anticorrelations on large scales.
Pass `grid="GL"` to get shells on a Gauss-Legendre (GL) grid for the fast lensing path.
`white_noise_latents` uses JAX's Philox generator, so a key gives a different sky from `jax.random.normal(key, ...)`.
For bits that JAX keeps stable across versions and machines, pass `generator="threefry"`.
You can also call the four steps separately, for example to solve the spectra once per cosmology and draw many realizations; see the [API reference](../api/fields.md).
The solver uses Gauss-Newton iteration and differentiates implicitly, so a gradient costs one linear solve rather than unrolled iterations.

## Validation

- Gaussian spectra from the solver agree with `glass.grf.solve` to better than 1e-8 with both codes at `cltol = 1e-10`.
- Lognormal shells from identical Gaussian $a_{\ell m}$ agree with GLASS to 3.8e-14 and 1.5e-13 relative RMS at `nside` 256 and 1024.
- Over 64 skies at `nside = 256` with five shells, `narcissus`, GLASS, FLASK, and a `healpy` pipeline all reproduce the auto-spectra within 0.4% and adjacent cross-spectra within 0.9% of target for $\ell \ge 100$; skewness is within 0.6% and kurtosis within 2.7% of the shifted-lognormal values.
- With `ncorr = 3` and `ncorr_full_below_ell = 50` on 56 shells to $z = 6$, the low-$\ell$ full correlation removes a +1.1% ($\ell = 15$) and +6.3% ($\ell = 10$) overshoot, and CMB lensing closure is exact for $\ell \ge 12$ (see [`cmb`](cmb.md)).
- On strongly nonlinear low-redshift shells, `gen_lmax = 3 nside - 1` brings the top 15% of multipoles to 1.0016 ± 0.0016 (`nside` 128) and 0.9967 ± 0.0026 (`nside` 256) of target, against 1.0234 ± 0.0017 and 1.0205 ± 0.0029 on an un-oversampled GL grid.

For speed and memory against GLASS, see the [benchmarks page](../benchmarks.md).

![Skewness of each shell and of the Born convergence, narcissus against GLASS and the lognormal prediction](../figures/skewness_comparison.png)

*`narcissus`, GLASS, and the analytic lognormal skewness agree within the ensemble error on every shell and on the Born convergence.*

## Limitations

- One-point statistics are lognormal, and `lognormal` matches only two-point statistics; higher-order statistics are only as good as the lognormal approximation.
- Cross-spectra beyond lag `ncorr` are zero above `ncorr_full_below_ell`.
  When large-scale cross-shell correlations matter, as for CMB lensing, set `ncorr_full_below_ell = 50`.
- The exponential creates power above `lmax`, which aliases near the band limit on a `gl_oversample = 1.0` grid.
  Use `gl_oversample = 1.25` (1.5 for shells 150 Mpc thick or thinner at `lmax >= 4096`) or `gen_lmax > lmax`.
- For thin, strongly lognormal neighboring shells, the Gaussian spectra can fail to be positive definite at high $\ell$.
  `ensure_positive_definite` repairs them, but `lognormal_shells` doesn't call it by default.
- The first call compiles the solver, so at `nside = 256` the solve is slower than GLASS's.
