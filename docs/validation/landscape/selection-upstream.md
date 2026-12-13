# Upstream notes from the selection benchmarks

Issues found in other codes while benchmarking [`selection`](../../tools/selection.md). Nothing has been filed.

## CARDiAC 1.1.6 (`abaleato/CARDiAC`) does not import under SciPy ≥ 1.14 and NumPy 2.5

- `cardiac.fields` and `cardiac.bias_integrals` import `scipy.integrate.quadrature`, removed in SciPy 1.15.
- `cardiac.spectrum` imports `scipy.ndimage.filters` (deprecated namespace) and calls `scipy.interpolate.interp2d`, removed in SciPy 1.14; the code comment notes it relies on `interp2d` for speed, including its habit of sorting the query arrays (the caller undoes it with `np.flipud`).
- `cardiac.utils` imports `numba` at module level, and the current Numba release refuses NumPy 2.5; Numba is only used for the cosmic-shear kernels.

`scripts/validate_selection.py cardiac` runs it by substituting a fixed-order Gauss–Legendre `quadrature`, a `RegularGridInterpolator` replacement for linear `interp2d` that keeps the sorted-output convention, and a no-op `numba.jit`. A fix upstream would replace `quadrature` with `scipy.integrate.quad` or `fixed_quad`, and `interp2d` with `RegularGridInterpolator` evaluated at the paired `(chi, k)` points, which would also remove the `np.diagonal(np.flipud(...))` evaluation of a full grid.
