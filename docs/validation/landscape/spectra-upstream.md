# Upstream candidates found while benchmarking angular power spectra

Problems found in other codes while comparing them with `narcissus.spectra`. Nothing has been filed upstream.

## CCL 3.3.0: FKEM non-Limber fails on tracers with more than one component

`pyccl.angular_cl(..., non_limber_integration_method="FKEM")` raises

```
ValueError: could not broadcast input array from shape (3,256) into shape (256,)
```

for any tracer built from more than one component: a `NumberCountsTracer` with redshift-space distortions or magnification bias, or a `WeakLensingTracer` with intrinsic alignments.
In `pyccl/nonlimber/_nonlimber_FKEM.py`, `_chi_integrands` loops over the components `i` of a tracer but assigns the transfer functions of all components at once:

```python
transfers[i] = np.array(clt.get_transfer(np.log(k), avg_as[i]))   # shape (n_components, n_k)
```

Indexing the component, `clt.get_transfer(np.log(k), avg_as[i])[i]`, looks like the intended line.
The workaround used in `scripts/validate_spectra.py` builds one single-component tracer per term (density, redshift-space distortions, magnification; shear, alignments) through the public constructors and sums the spectra of every pair.

## CCL 3.3.0: multipoles above `l_limber` in an FKEM call are not the plain Limber spectra

With `non_limber_integration_method="FKEM"`, the multipoles above `l_limber` come back from a different Limber integration than a plain `angular_cl` call.
For lens bin 5 of N5K crossed with a `CMBLensingTracer`, narcissus divided by the FKEM call is 1.17 at $\ell = 300$ (above `l_limber = 200`, so Limber in both) and between 1.17 and 1.32 at every $\ell$ from 2 to 300, while the plain Limber call agrees with narcissus to $2\times10^{-5}$.
The FKEM call warns `Nchi must be a positive integer. Setting to match tracer with fewest chi samples`; the `CMBLensingTracer` samples its kernel at 100 points by default, which would be too coarse for a galaxy bin 300 Mpc wide (an inference, not checked in CCL's code).
For the redshift-space-distortion term alone, the two calls differ by a factor of about 60 at $\ell \ge 200$ (the FKEM call's value is within 10% of narcissus's Limber form).
Reproduce with single-component tracers and `ccl.angular_cl(cosmo, t1, t2, ell, l_limber=200, non_limber_integration_method="FKEM")` against `ccl.angular_cl(cosmo, t1, t2, ell)`.

## CCL 3.3.0: FKEM accuracy degrades above `l_limber` of a few hundred

On the N5K problem, CCL's FKEM gives a spurious $\chi^2$ of 4.4 with `l_limber=200`, 1.1 with `l_limber=400`, and 22.6 with `l_limber=1000` (one core, about 10 s per data vector; `results/landscape/spectra.json`).
The rise at high `l_limber` is the behaviour `narcissus.spectra` showed before its Limber subtraction was evaluated on the same FFTLog grid and kernel interpolation as the exact projection: the non-Limber correction is a small difference of two large numbers, and evaluating the two with different quadratures leaves an error of the size of the correction itself.
This is an inference from that experience, not from reading CCL's code.

## jax-cosmo 0.1.0: does not import without `pkg_resources`

`jax_cosmo/__init__.py` imports `pkg_resources`, which recent environments without `setuptools < 81` lack; installing `setuptools<81` alongside it works around it.

## FAST-PT 4.1.1: `J_k_tensor` cache keyed on `id(X)`

FAST-PT caches `J_k_tensor` results on `id(X)` for the X tuples it has not registered. When X objects are built in a loop, Python reuses freed ids and `J_k_tensor` silently returns the previous X's result. CCL's usage is unaffected (its X objects are registered).
The Alliance wheelhouse's `fast_pt` 3.1.0 does not run under NumPy 2 (`np.int`, `np.row_stack`, `np.trapz`); the validation uses `fast-pt` 4.1.1 from PyPI.

## CCL 3.3.0: perturbation-theory path resamples P_nl

`EulerianPTCalculator`, at its default 20 points per decade in $k$, resamples the nonlinear power spectrum; that alone moves high-redshift clustering spectra by about 0.5% near $\ell \approx 700$ (0.06σ at Stage IV) relative to CCL's plain tracers.
