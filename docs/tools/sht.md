# `sht`: spherical harmonic transforms

## What it does

`sht` moves fields between harmonic coefficients $a_{\ell m}$ and the sphere, for spin 0 (density, convergence) and spin 2 (shear), on three kinds of points: full or partial HEALPix maps, Gauss-Legendre grids, and arbitrary positions such as real galaxies.
Every transform is a JAX function backed by `ducc0`, with its exact adjoint registered as the derivative, so it works under `jax.jit`, `jax.grad` and `jax.vmap` in `float64` or `float32`.
Spin-0 transforms on Gauss-Legendre grids can instead run on SHTns, on a GPU when SHTns is built with CUDA.
The other tools build on it; you call it directly to make maps, measure spectra, or write your own transform-based statistic.

Conventions throughout: HEALPix `m`-major triangular $a_{\ell m}$ packing, RING ordering, spin-2 arrays as `[E, B]` in harmonic space and `[gamma1, gamma2]` (HEALPix sign convention) on the sphere, `(ra, dec)` in degrees.

## Use it

```python
from narcissus.fields import sht

m = sht.alm2map(alm, nside, lmax, spin=0, nthreads=8)            # (npix,); spin=2: (2, nalm) -> (2, npix)
alm = sht.map2alm(m, lmax, spin=0, niter=3, weights=None)         # HEALPix analysis, Richardson-iterated
w = sht.load_pixel_weights(nside)                                 # HEALPix pixel weights, (npix,)

g = sht.alm2map_gl(alm, lmax, spin=0, oversample=1.0)             # Gauss-Legendre grid, shape sht.gl_shape(lmax)
alm = sht.map2alm_gl(g, lmax, spin=0)                             # exact in one pass
g = sht.alm2map_gl(alm, lmax, backend="shtns")                    # spin 0 on SHTns (GPU if built with CUDA)

vals = sht.synthesis_points(alm, ra, dec, lmax, spin=2)           # (2, N) at galaxy positions, no pixel window
alm_t = sht.adjoint_synthesis_points(vals, ra, dec, lmax, spin=2) # its exact transpose

ring = sht.healpix_ring_subset(nside, theta_max=np.radians(60))   # only the rings a footprint needs
cap = sht.alm2map_rings(alm, ring["theta"], ring["nphi"], ring["phi0"], ring["ringstart"], lmax)
cl = sht.alm2cl(alm1, alm2)
alm_cut = sht.cosine_taper(alm, l_min=2, l_cut=96, l_width=32)      # smooth scale cut
```

Every map-side function has its adjoint (`adjoint_alm2map`, `adjoint_map2alm`, `adjoint_alm2map_gl`, `adjoint_map2alm_gl`, `adjoint_alm2map_rings`).
`nalm(lmax)` gives the number of coefficients; `almxfl` filters by $\ell$.
`cosine_taper` keeps $\ell_{\min} \le \ell \le \ell_{\rm cut} - \ell_{\rm width}$ and rolls off to zero at $\ell_{\rm cut}$ with a raised cosine, for scale cuts that do not ring; it is differentiable in the cut and the width.

**HEALPix analysis is approximate, Gauss-Legendre analysis is exact.**
HEALPix pixel centres are not a quadrature grid, so `map2alm` runs `niter` steps of Richardson iteration, each costing one synthesis and one adjoint synthesis, with uniform weights by default or pixel weights if you pass `weights=`.
Its derivative is the exact transpose of the operator actually evaluated, at the same cost.
On a Gauss-Legendre grid (`ntheta ≥ lmax + 1`), `map2alm_gl` is exact in one pass, which is why the lightcone can run internally on that grid; see [speed](../validation/speed.md).
`gl_shape` rounds the ring count up to a multiple of four and the number of longitudes to an even FFT-friendly length, so the same grid runs on SHTns's GPU transforms, which need both.

**Which transform library.** On CPUs `ducc0` is the fastest library for HEALPix grids and for spin 2, and SHTns matches it on Gauss-Legendre grids.
On an A100, SHTns is faster than `ducc0` on 32 cores for spin-0 Gauss-Legendre transforms at every band limit we use; `backend="shtns"` uses it (and `lognormal_shells(..., sht_backend="shtns")` puts the shell syntheses there).
The measurements, with `healpy`, `jax-healpy`, `s2fft` and `torch-harmonics`, are on the [landscape page](../validation/landscape/engine.md#spherical-harmonic-transforms).

`load_pixel_weights` looks in its `datapath` argument, `HEALPY_DATAPATH`, `<repo>/.healpy_data`, `~/.healpy` and the astropy download cache; `has_pixel_weights(nside)` says whether a file was found.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Spin-0 synthesis inside the lightcone, `nside` 256 and 1024 | `healpy` (through GLASS) | 3.6e-14 and 1.5e-13 relative RMS | [GLASS](../validation/glass.md) |
| `synthesis_points` at all `nside = 128` pixel centres, spin 0 and 2, `lmax = 256` | `hp.alm2map`, `hp.alm2map_spin` | 9.3e-12 relative RMS (`epsilon = 1e-10`), 3.6e-14 (`1e-12`), 2.7e-7 (`float32`, `1e-5`) | `results/catalog_validation.json` |
| Adjoint of `synthesis_points`, 50,000 points, `lmax = 128` | dot-product identity | 2.7e-16 (spin 0), 1.9e-16 (spin 2) | `results/catalog_validation.json` |
| Shear analysis accuracy by method, `nside` 64 to 1024 | exact bandlimited shear | GL 2.1e-13; HEALPix pixel weights `niter = 1`, 9.3e-7 at `nside = 1024` | [speed](../validation/speed.md#accuracy-of-the-fast-modes) |
| `alm2map_rings` on a cap and a Galactic cut | full-sky synthesis | below 1.9e-12 | `results/speed_validation.json` |
| `cosine_taper` on a point source, `nside = 64`, `l_cut = 96`, `l_width = 32` | hard cut at the same $\ell$ | ringing beyond 15° down 7.5× in RMS and 12.5× in peak; window matches the analytic form to 1e-14 | `tests/test_sht.py` |
| `alm2map`, `map2alm` for every spin and `niter`; adjoints; gradients through a nonlinearity | `healpy`; dot-product identities; finite differences | to test tolerance | `tests/test_sht.py` |
| Transform speed and accuracy, `lmax` 512 to 8192, 32 cores and an A100 | `healpy`, `jax-healpy`, SHTns, `s2fft`, `torch-harmonics` | all agree with `ducc0` to $2 \times 10^{-10}$ or better; `ducc0` fastest on CPUs except SHTns on GL grids (up to 1.5× faster at `lmax = 2048`, level at 8192) | [landscape](../validation/landscape/engine.md#spherical-harmonic-transforms) |
| `backend="shtns"`: synthesis, analysis, both adjoints and a gradient, `lmax = 64` | `ducc0` | $10^{-10}$ relative; gradients to $10^{-9}$ | `tests/test_sht.py` |

All measurements above used `ducc0 0.42.0`.

![Shear quadrature error against nside for each analysis method](../figures/speed_validation_accuracy.png)

*Left panel: relative error of shear recovered from a bandlimited convergence map. Each extra HEALPix iteration buys about an order of magnitude; the exact GL analysis sits at machine precision. (The right panel belongs to the [speed page](../validation/speed.md).)*

## Limits

- **HEALPix analysis never becomes exact.** With pixel weights, `niter = 1` leaves $10^{-6}$ relative error at `nside = 1024`, worst near the poles; use the GL grid or more iterations when that matters.
- **Pixel-weight files stop at `nside = 4096`.** Above that, pass uniform weights with iteration.
- **Positions are not differentiable.** `synthesis_points` differentiates with respect to $a_{\ell m}$ only; `(ra, dec)` are fixed inputs.
- **Off-grid accuracy is set by `epsilon`**, `1e-10` by default in `float64` and `1e-5` in `float32` (`ducc0` will not go below about `1e-6` in single precision).
- **Triangular coefficients only** (`mmax = lmax`).
- **GPUs for spin-0 Gauss-Legendre transforms only.** `ducc0` has no GPU path; `backend="shtns"` runs spin-0 GL transforms on an A100 2.1× faster than `ducc0` on 32 cores at `lmax = 8192` (0.28 s against 0.58 s), but HEALPix and spin-2 transforms stay on the CPU. SHTns must be built with CUDA (it has no Alliance wheel), compiles its kernels on first use (10 to 40 s), and agrees with `ducc0` to $2 \times 10^{-10}$ at `lmax = 8192` on the GPU.
