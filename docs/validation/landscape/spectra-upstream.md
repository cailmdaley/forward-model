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

## CCL 3.3.0: FKEM accuracy degrades above `l_limber` of a few hundred

On the N5K problem, CCL's FKEM gives a spurious $\chi^2$ of 4.4 with `l_limber=200`, 1.1 with `l_limber=400`, and 22.6 with `l_limber=1000` (one core, about 10 s per data vector; `results/landscape/spectra.json`).
The rise at high `l_limber` is the behaviour `narcissus.spectra` showed before its Limber subtraction was evaluated on the same FFTLog grid and kernel interpolation as the exact projection: the non-Limber correction is a small difference of two large numbers, and evaluating the two with different quadratures leaves an error of the size of the correction itself.
This is an inference from that experience, not from reading CCL's code.

## jax-cosmo 0.1.0: does not import without `pkg_resources`

`jax_cosmo/__init__.py` imports `pkg_resources`, which recent environments without `setuptools < 81` lack; installing `setuptools<81` alongside it works around it.
