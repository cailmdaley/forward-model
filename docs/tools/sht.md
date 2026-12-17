# `sht`: spherical harmonic transforms

`sht` moves fields between harmonic coefficients $a_{\ell m}$ and the sphere, for spin 0 (density, convergence) and spin 2 (shear).
It works on HEALPix maps (full or partial), Gauss-Legendre (GL) grids, and arbitrary positions such as real galaxies.
Every transform is a JAX function backed by `ducc0`, with its exact adjoint registered as the derivative, so it works under `jax.jit`, `jax.grad` and `jax.vmap` in `float64` or `float32`.
The other tools build on it; you call it directly to make maps, measure spectra, or write your own transform-based statistic.

## Usage

```python
from narcissus.fields import sht

m = sht.alm2map(alm, nside, lmax, spin=0, nthreads=8)        # HEALPix synthesis
alm = sht.map2alm(m, lmax, spin=0, niter=3)                   # HEALPix analysis, iterated

g = sht.alm2map_gl(alm, lmax, spin=0)                         # Gauss-Legendre grid
alm = sht.map2alm_gl(g, lmax, spin=0)                         # exact in one pass

vals = sht.synthesis_points(alm, ra, dec, lmax, spin=2)       # (2, N) at galaxy positions
cl = sht.alm2cl(alm1, alm2)
```

Spin-2 arrays are `[E, B]` in harmonic space and `[gamma1, gamma2]` (HEALPix sign convention) on the sphere; positions are `(ra, dec)` in degrees.
HEALPix pixel centres are not a quadrature grid, so `map2alm` refines its estimate with `niter` Richardson iterations, optionally with pixel weights; on a GL grid the analysis is exact.
`backend="shtns"` runs spin-0 GL transforms on SHTns, on a GPU when SHTns is built with CUDA.
`cosine_taper` applies a smooth, differentiable scale cut that does not ring.
The full list is in the [API reference](../api/fields.md).

## Validation

- Spin-0 synthesis inside the lightcone matches `healpy` (through GLASS) to 3.6e-14 and 1.5e-13 relative RMS at `nside` 256 and 1024.
- `synthesis_points` at all `nside = 128` pixel centres (`lmax = 256`, spin 0 and 2) matches `hp.alm2map` and `hp.alm2map_spin` to 9.3e-12 relative RMS at `epsilon = 1e-10`, and 2.7e-7 in `float32`.
- The adjoint of `synthesis_points` satisfies the dot-product identity to 2.7e-16 (spin 0) and 1.9e-16 (spin 2).
- Shear analysis from a bandlimited convergence map: GL reaches 2.1e-13; HEALPix with pixel weights and `niter = 1` reaches 9.3e-7 at `nside = 1024`.
- Against `healpy`, `jax-healpy`, SHTns, `s2fft` and `torch-harmonics` for `lmax` 512 to 8192, all agree with `ducc0` to $2 \times 10^{-10}$ or better; `ducc0` is the fastest on CPUs except SHTns on GL grids.

Speed and memory against GLASS are on the [benchmarks page](../benchmarks.md).
Measurements used `ducc0 0.42.0`.

![Shear quadrature error against nside for each analysis method](../figures/speed_validation_accuracy.png)

*Left panel: each extra HEALPix iteration buys about an order of magnitude in shear accuracy, and the GL analysis sits at machine precision.*

## Limits

- HEALPix analysis is never exact: with pixel weights, `niter = 1` leaves $10^{-6}$ relative error at `nside = 1024`, worst near the poles.
- Pixel-weight files stop at `nside = 4096`; above that, use uniform weights with iteration.
- `synthesis_points` differentiates with respect to $a_{\ell m}$ only; positions are fixed inputs.
- Triangular coefficients only (`mmax = lmax`).
- GPUs serve spin-0 GL transforms only, through SHTns (2.1× faster on an A100 than `ducc0` on 32 cores at `lmax = 8192`); HEALPix and spin-2 transforms stay on the CPU.
