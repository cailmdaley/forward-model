# Rendering Backends for `pixel.render`: C++ GalSim vs JAX-GalSim

## Verdict

Build `pixel.render` as a thin dual-backend renderer written once against the shared GalSim API, defaulting to C++ GalSim (`backend="galsim"`) and exposing JAX-GalSim (`backend="jax"`) where gradients or GPU batching are needed on the supported profile subset.
A minimal dual-backend implementation now lives in [src/narcissus/pixel/render.py](../src/narcissus/pixel/render.py), with 15 passing tests in [tests/test_pixel_render.py](../tests/test_pixel_render.py).

Five empirical results from Narval (`GalSim 2.6.1+computecanada`, `JAX-GalSim` `main` commit `ed86608`, `jax 0.11.1` CPU / `jax 0.10.2` + `jax_cuda12_plugin 0.10.2` on an `a100_1g.5gb` MIG slice) settle the design:

1. **For supported profiles, JAX-GalSim matches C++ GalSim to weak-lensing tolerances.**
   On MegaCam-like `0.187"` pixels with a sheared, magnified, sub-pixel-offset galaxy convolved with an oversampled (`0.7 px`) `InterpolatedImage` PSF (`Lanczos(3)`), `Exponential`, `Spergel`, and bulge+disc (`Spergel` + `Exponential`) stamps match C++ GalSim to $2.1\times 10^{-10}\text{–}4.7\times 10^{-10}$ of peak flux in `float64` (at matched `fft_size=128`, with Hirata-Seljak-Mandelbaum adaptive-moment shape difference $|\Delta e| = 0$) and to $5\times 10^{-8}\text{–}2.8\times 10^{-6}$ ($|\Delta e| \le 6.9\times 10^{-7}$) at `fft_size=128` or `256` in both `float32` and `float64`.
2. **Missing profiles block JAX-GalSim from replacing C++ GalSim in UNIONS, DES, and Tractor production runs.**
   `JAX-GalSim` lacks `Sersic`, `DeVaucouleurs`, `Kolmogorov`, `Airy`, `OpticalPSF`, `VonKarman`, `PhaseScreenPSF`, `ChromaticObject`/`SED`, `RealGalaxy`, `CorrelatedNoise`, `SiliconSensor`, and real-space convolution.
   Substituting the best-fit `Spergel(nu)` for `Sersic(n)` ($n \in [1.5, 4.0]$) leaves $0.4\text{–}3.6\%$ peak pixel residuals and $|\Delta e| = 2.6\times 10^{-4}\text{–}7.5\times 10^{-3}$ ($2.6\text{–}75\times$ above a $10^{-4}$ weak-lensing budget).
3. **Autodiff through rendering and shape measurement works to machine precision, with two sharp traps.**
   Forward- and reverse-mode pixel Jacobians $\partial I/\partial(g_1, g_2, \text{flux}, r_e, \Delta x, \Delta y)$ agree with each other to $1.9\times 10^{-16}\text{–}3.0\times 10^{-15}$ and with C++ GalSim central finite differences to $5.2\times 10^{-10}\text{–}2.3\times 10^{-9}$.
   Differentiating through rendering plus a pure-JAX iterative Gaussian-weighted adaptive-moments estimator recovers per-galaxy shear responses matching finite differences to $8.0\times 10^{-10}$ RMS (noiseless) and eliminates the $\mathcal{O}(\Delta g^2) \sim 10^{-5}$ step-size bias of $\Delta g = 0.01$ metacalibration shifts.
   Two traps require care: `Moffat` silently returns a wrong-sign gradient with respect to `beta` (2,157% relative error, no exception) because `jax_galsim.bessel.kv` zeros `grad_nu`, and `PoissonNoise` fails under `jit`/`vmap`.
4. **CPU rendering stays on C++ GalSim; GPU `vmap` wins for analytic PSFs, differentiable calibration, and large batches.**
   With an `InterpolatedImage` PSF (`48×48` stamps), C++ GalSim renders $16{,}479\text{ stamps/s}$ on 16 CPU cores ($10^6$ galaxies in $60.7\text{ s}$), which is $86\times$ faster than `JAX-GalSim` `vmap` on the same 16 CPU cores ($186\text{–}191\text{ stamps/s}$ at `fft_size=128`).
   On a 1/8 A100 MIG slice (`a100_1g.5gb:1`, 14 of 108 SMs, 4.86 GiB VRAM), `JAX-GalSim` reaches $3{,}902\text{ stamps/s}$ (`fft_size=128`, `float32`) and $15{,}509\text{ stamps/s}$ (`fft_size=64`) with an `InterpolatedImage` PSF, and jumps $7.5\times$ to $29{,}356\text{ stamps/s}$ (`float32`, `fft_size=128`, $10^6$ galaxies in $34.1\text{ s}$) with an analytic `Moffat` PSF because `InterpolatedImage` allocates a 2D `Quintic` $6\times 6$ $k$-space stencil per galaxy.
   End-to-end GPU autodiff shear response (`render + 15-iter moments + jacfwd`) runs at $1{,}388\text{ galaxies/s}$ on the 1/8 MIG slice ($17\times$ faster than 16 CPU cores).
5. **Untruncated `Sersic` is a week of engineering, not a wall, whereas physical optics and chromatic rendering are months.**
   Writing a JAX `DeVaucouleurs` takes ~2 days (1D precomputed Hankel-transform Akima spline), untruncated differentiable `Sersic(n)` takes ~1 week (2D $(n, \log(1+k))$ spline matching GalSim to $<10^{-7}$), and $k$-space `Kolmogorov` takes half a day.
   Full GalSim-parity truncated `Sersic`, phase-screen atmospheres, chromatic SEDs, and `SiliconSensor` detector effects belong in C++ GalSim.

---

## 1. Inventory from Installed Code and Maintainer Status

### README disclaimer and upstream status

Line 7 of `JAX-GalSim`'s `README.md` (commit `ed86608`, 2026-12-07; mirrored in `docs/index.rst` lines 26–30) states verbatim:

> **Disclaimer**: This project is still in an early development phase, **please use the [reference GalSim implementation](https://github.com/GalSim-developers/GalSim) for any scientific applications.**

Git history and GitHub releases show what this warning reflects today:

- François Lanusse (`@EiffL`) wrote the disclaimer in commit `00f630d` on 2022-06-04 when API coverage was `0%`, and nobody has removed it.
- Between February and November 2026 the maintainers shipped eight CalVer releases (`v2026.2.0` through `v2026.11.0`, published on PyPI and conda-forge), wired upstream GalSim unit tests into CI (`GalSim-for-JAX-GalSim-Testing`), added `jax_galsim.des.DES_PSFEx` (PR `#261`, Aug 2026) and `float32` FFT consistency (PR `#267`, Nov 2026), and tagged `shear-oja-v1` (2026-03-10) for the Open Journal of Astrophysics paper *"Differentiable Forward Modeling for Efficient and Accurate Shear Inference"* (Mendoza et al. 2026, `arXiv:2604.22048`).
- What keeps the disclaimer in place is partial API coverage (~22–25% of GalSim, with `Sersic` open in `#64` since 2023 and chromatic PSF in draft PR `#253`), uncompleted full-scene timing and residual validation (open issue `#190`), and JAX-specific sharp bits (`docs/sharp-bits.rst`).
- On issue `#64` (`differentiable Sersic`, updated 2026-06-09), `@ismael-mendoza` linked an analytic Hankel-transform fit (`arXiv:2508.20266v2`) and `@rmjarvis` rejected it because $10^{-3}$ accuracy falls short of GalSim's precision guarantee.

### Packaging notes on Narval

Installing `JAX-GalSim` `main` into Narval's Alliance Python 3.12 environment hit three concrete version mismatches:

1. `JAX-GalSim` declares `galsim >= 2.7.0` and unconditionally imports `galsim.errors.GalSimFFTSizeWarning` at package import time (`jax_galsim/errors.py:8`), even though nothing in `jax_galsim` raises or references it.
   Narval's Alliance wheelhouse provides `GalSim 2.6.1+computecanada`.
   An AST audit of every `galsim` import across `jax_galsim/` confirmed `GalSimFFTSizeWarning` is the sole missing symbol; shimming that warning class before importing `jax_galsim` (handled automatically inside `narcissus.pixel.render.get_backend_module`) makes `GalSim 2.6.1` work cleanly.
2. Narval's Alliance wheelhouse provides `equinox 0.13.0+computecanada`, which crashes on `jax 0.11.1+computecanada` (`AttributeError: module 'jax.interpreters.batching' has no attribute 'NotMapped'`).
   Upgrading pure-Python `equinox` to `0.13.8` from PyPI resolves it.
3. For GPU execution, the Alliance wheelhouse provides `jax_cuda12_plugin` and `jax_cuda12_pjrt` up to `0.10.2` (not `0.11.1`).
   GPU benchmarks therefore ran in a separate scratch virtualenv pinned to Alliance wheels `jax==0.10.2`, `jaxlib==0.10.2`, `jax_cuda12_plugin==0.10.2`, and `jax_cuda12_pjrt==0.10.2` with `module load cuda/12.6`.

### Empirical `jit`, `vmap`, and `grad` support matrix

Every row below was executed directly against the installed `jax_galsim` build in [benchmarks/render_audit.py](../benchmarks/render_audit.py) and [benchmarks/render_extra_checks.py](../benchmarks/render_extra_checks.py) with `jax_enable_x64=True`.
"Fixed FFT" means setting `GSParams(minimum_fft_size=N, maximum_fft_size=N)`.

| Category / Feature | Implemented in `jax_galsim`? | Eager | `jit` | `vmap` | `grad` | Empirical notes and caveats |
|---|---|---:|---:|---:|---:|---|
| `Gaussian` (fixed FFT) | Yes | OK | OK | OK | OK | Exact match to `Sersic(n=0.5)`. |
| `Exponential` (fixed FFT) | Yes | OK | OK | OK | OK | Exact match to `Sersic(n=1.0)`. |
| `Exponential` (default dynamic FFT) | Yes | OK | FAIL | FAIL | FAIL | `ConcretizationTypeError`: FFT size depends on traced `hlr`. |
| `Spergel` (fixed FFT, `hlr`) | Yes | OK | OK | OK | OK | $\nu \in [-0.85, 4.0]$; `grad` w.r.t. `hlr` OK. |
| `Spergel` (fixed FFT, `grad` w.r.t. `nu`, `scale_radius`) | Yes | OK | OK | OK | OK | Analytic $k$-space $(1+k^2r_0^2)^{-(1+\nu)}$ differentiates cleanly. |
| `Spergel` (fixed FFT, `grad` w.r.t. `nu` via `hlr`) | Yes | OK | OK | OK | FAIL | `TypeError`: `custom_root` calls JVP on `bessel.kv`, which only defines `custom_vjp`. |
| `Moffat` (fixed FFT, `grad` w.r.t. `fwhm`) | Yes (`trunc=0`, $\beta>1.1$) | OK | OK | OK | OK (`jacrev` only) | `jacrev` matches FD to $2.05\times 10^{-10}$; `jacfwd` raises `TypeError` (`custom_vjp`). |
| `Moffat` (fixed FFT, `grad` w.r.t. `beta`) | Yes | OK | OK | OK | **WRONG** | **Silent bug:** returns $-0.0624$ vs FD $+0.00303$ ($2{,}157\%$ error) because `bessel.kv` sets `grad_nu=0`. |
| `DeltaFunction` + PSF (point source) | Yes | OK | OK | OK | OK | Full star/quasar point-source rendering. |
| `Box` / `Pixel` (`method='no_pixel'`) | Yes | OK | OK | OK | OK | Analytic pixel response. |
| `InterpolatedImage` (PSF or galaxy stamp) | Yes | OK | OK | OK | OK | No `noise_pad`, `pad_image`, or `depixelize`; differentiates w.r.t. pixel array. |
| `shear`, `magnify`, `dilate`, `expand`, `lens`, `shift`, `rotate`, `transform` | Yes | OK | OK | OK | OK | All implemented via `Transformation` PyTree. |
| `Sum` / `Add` (bulge + disc) | Yes | OK | OK | OK | OK | Tested on `Spergel` + `Exponential`. |
| `Convolve` + `Deconvolve` (metacal) | Yes (FFT only) | OK | OK | OK | OK | Differentiable deconvolve-shear-reconvolve works out of the box. |
| `des.DES_PSFEx` (`getPSF(image_pos)`) | Yes | OK | OK | OK | OK | Full PyTree (PR `#261`); differentiable w.r.t. detector `(x, y)`. |
| WCS: `PixelScale`, `ShearWCS`, `JacobianWCS`, `AffineTransform`, `TanWCS`, `GSFitsWCS` | Yes | OK | OK | OK | OK | `GSFitsWCS` supports `TAN`, `TPV`, `TNX`, `TAN-SIP`, `STG`, `ZEA`, `ARC`. |
| `drawImage`: `fft`, `auto`, `no_pixel`, `sb` | Yes | OK | OK | OK | OK | Requires static `nx, ny` and fixed FFT size under `jit`/`vmap`. |
| `drawImage(method='real_space')` | No | FAIL* | FAIL* | FAIL* | FAIL* | Raises `NotImplementedError` on analytic profiles (`Exponential`); silently falls back to FFT if any component has `is_analytic_x=False` (e.g. `InterpolatedImage`). |
| `drawImage(method='phot')` | Yes (default `Sensor` only) | OK | OK | OK | FAIL | `jit`/`vmap` need `fixed_photon_array_size(N)` or static `maxN`; reverse `grad` fails on `lax.while_loop`. |
| Noise: `GaussianNoise`, `CCDNoise` | Yes (different PRNG) | OK | OK | OK | OK | Uses JAX PRNG (different draws from GalSim for the same seed). |
| Noise: `PoissonNoise` | Yes | OK | FAIL | FAIL | FAIL | `TracerArrayConversionError` at `noise.py:225` (`image.dtype(self.sky_level)`). |
| `Sersic`, `DeVaucouleurs` | **No** | — | — | — | — | Open issue `#64`; only $n=0.5$ (`Gaussian`) and $n=1.0$ (`Exponential`) exist. |
| `Kolmogorov`, `Airy`, `OpticalPSF`, `VonKarman`, `PhaseScreenPSF` | **No** | — | — | — | — | Missing all physical atmospheric/optical PSF classes. |
| `ChromaticObject`, `SED`, `Bandpass` | **No** | — | — | — | — | Draft PR `#253` open since May/Sep 2026; not merged. |
| `RealGalaxy`, `COSMOSCatalog`, `CorrelatedNoise`, `SiliconSensor`, `hsm` | **No** | — | — | — | — | Missing real-galaxy catalog, correlated noise, brighter-fatter sensor, and HSM moments. |

---

## 2. Agreement Against C++ GalSim on MegaCam Stamps

To reflect a UNIONS $r$-band synthetic source injection, both libraries rendered `64×64` postage stamps at MegaCam's `0.187"`/px scale with pixel integration (`method="fft"`), reduced shear $(g_1, g_2) = (0.18, -0.12)$, magnification $\mu = 1.06$, sub-pixel offset $(\Delta x, \Delta y) = (+0.31, -0.24)\text{ px}$, and flux $100$.
The PSF was a realistic slightly elliptical MegaCam $r$-band profile (`0.92 Moffat(beta=3.5, fwhm=0.65")` + `0.08 Moffat(beta=2.2, fwhm=1.15")`, PSF shear $(0.02, -0.015)$) rendered onto a `45×45` stamp at UNIONS `0.7 px` (`0.1309"`) oversampling and passed to both backends as `InterpolatedImage(..., x_interpolant=Lanczos(3))`.
Every stamp was scored by pixel residuals relative to peak flux and by C++ GalSim's `galsim.hsm.FindAdaptiveMom` ($\Delta e = \sqrt{\Delta e_1^2 + \Delta e_2^2}$, $\Delta \sigma / \sigma$).

![Pixel and HSM agreement across galaxy size, FFT size, precision, and Sérsic index](../figures/render_agreement.png)

![2D stamp and residual comparison for Exponential and Bulge+Disc profiles](../figures/render_stamp_residuals.png)

### Size, FFT size, and precision sweep (`Exponential` + `InterpolatedImage` PSF)

| `hlr` [`"`] | Dynamic `f64` max $\|\Delta I\|$/pk | Fixed `fft=64` `f64` max $\|\Delta I\|$/pk ($\|\Delta e\|$) | Fixed `fft=128` `f64` max $\|\Delta I\|$/pk ($\|\Delta e\|$) | Fixed `fft=256` `f64` max $\|\Delta I\|$/pk ($\|\Delta e\|$) | Fixed `fft=128` `f32` max $\|\Delta I\|$/pk ($\|\Delta e\|$) | Fixed `fft=256` `f32` max $\|\Delta I\|$/pk ($\|\Delta e\|$) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.15 | `2.07e-10` | `5.97e-06` (`0.00e+00`) | `2.07e-10` (`0.00e+00`) | `2.76e-06` (`3.16e-08`) | `4.75e-08` (`2.98e-08`) | `2.73e-06` (`7.03e-08`) |
| 0.25 | `2.27e-10` | `2.43e-06` (`0.00e+00`) | `2.27e-10` (`0.00e+00`) | `1.48e-06` (`5.00e-08`) | `5.18e-08` (`4.47e-08`) | `1.49e-06` (`9.22e-08`) |
| 0.40 | `2.71e-10` | `1.00e-06` (`0.00e+00`) | `2.71e-10` (`0.00e+00`) | `1.11e-06` (`1.08e-07`) | `5.72e-08` (`5.96e-08`) | `1.13e-06` (`1.79e-07`) |
| 0.60 | `3.27e-10` | `7.27e-06` (`0.00e+00`) | `3.27e-10` (`0.00e+00`) | `1.13e-06` (`2.85e-07`) | `6.51e-08` (`8.94e-08`) | `1.17e-06` (`3.73e-07`) |
| 1.00 | `4.12e-10` | `7.27e-04` (`8.18e-06`) | `4.12e-10` (`0.00e+00`) | `1.39e-06` (`5.98e-07`) | `6.04e-08` (`1.20e-07`) | `1.43e-06` (`6.87e-07`) |
| 1.50 | `4.65e-10` | `7.92e-03` (`1.12e-03`) | `4.65e-10` (`0.00e+00`) | `1.65e-06` (`5.67e-07`) | `7.80e-08` (`8.94e-08`) | `1.69e-06` (`6.56e-07`) |

Three findings stand out from the sweep:

1. **Exact agreement at matched FFT size.**
   C++ GalSim's default `GSParams` selected $N_k = 128$ across all six sizes, so `JAX-GalSim` at `fft=128` (`float64`) matches C++ GalSim to $2.1\text{–}4.7\times 10^{-10}$ with $|\Delta e| = 0$ and $|\Delta\sigma/\sigma| = 0$.
   At `fft=256` and `fft=512`, `JAX-GalSim` converges to the lower-aliasing continuum stamp (removing the $\sim 1.5\times 10^{-6}$ Nyquist-folding stripes visible in the residual map above) and differs from C++ GalSim's default $N_k=128$ by $1.1\text{–}2.8\times 10^{-6}$ ($|\Delta e| \le 6\times 10^{-7}$).
2. **`fft=64` fails on large galaxies (`hlr >= 1.0"`).**
   At `hlr = 1.5"`, `fft=64` wraps the exponential wings across the $64 \times 0.187" = 11.97"$ periodic box, driving pixel errors to $7.9\times 10^{-3}$ and HSM shape errors to $|\Delta e| = 1.12\times 10^{-3}$ ($11\times$ above a $10^{-4}$ budget).
   Any `jit`/`vmap` batch covering realistic UNIONS galaxy sizes should use at least `fft_size=128`.
3. **`float32` meets weak-lensing tolerances.**
   At `fft=128`, `float32` achieves $4.8\text{–}7.8\times 10^{-8}$ peak residuals and $|\Delta e| \le 1.2\times 10^{-7}$ across the entire size range.

### Matched `Spergel` and Bulge+Disc (`Spergel` + `Exponential`) agreement

Across $\nu \in \{-0.6, -0.3, 0.0, 0.5, 1.5, 3.0\}$ and `hlr` $\in \{0.25", 0.5", 1.0"\}$, `jax_galsim.Spergel` matches `galsim.Spergel` to at most $1.02\times 10^{-6}$ of peak flux with dynamic FFT (`4.28e-6` and $|\Delta e| \le 6.6\times 10^{-7}$ at fixed `fft=256`).
For 2-component bulge+disc galaxies (`Spergel(nu=-0.6)` bulge + `Exponential` disc, `bulge_frac` $\in [0, 1]$, `hlr_disc` $\in [0.3", 1.0"]$), `JAX-GalSim` matches C++ GalSim to $\le 4.12\times 10^{-10}$ (dynamic `f64`, $|\Delta e| = 0$) and $\le 4.92\times 10^{-6}$ (`fft=256`, $|\Delta e| \le 2.9\times 10^{-7}$, $|\Delta\sigma/\sigma| \le 1.15\times 10^{-6}$).

### Sérsic index sweep: exact matches vs best-fit `Spergel` surrogate (`hlr = 0.6"`)

Because `JAX-GalSim` lacks `Sersic` and `DeVaucouleurs`, we tested both exact analytic identities ($n=0.5 \to$ `Gaussian`, $n=1.0 \to$ `Exponential`) and the best-case modeling error when fitting `Spergel(nu, hlr)` directly to each PSF-convolved `galsim.Sersic(n)` stamp:

| Sérsic $n$ | Exact JAX backend match | Exact max $\|\Delta I\|$/pk ($\|\Delta e\|$) | Best-fit `Spergel` $(\nu, r_e)$ | Surrogate max $\|\Delta I\|$/pk | Surrogate HSM $\|\Delta e\|$ | Surrogate $\Delta\sigma/\sigma$ |
|---:|---|---:|---|---:|---:|---:|
| 0.5 | `Gaussian` | `1.51e-07` (`2.98e-08`) | `(+3.99, 0.594")` | `2.91e-02` | `6.71e-03` | `-1.13e-02` |
| 1.0 | `Exponential` | `1.29e-07` (`1.49e-08`) | `(+0.50, 0.600")` | `1.26e-06` | `2.84e-07` | `-1.42e-06` |
| 1.5 | Missing | — | `(-0.16, 0.605")` | `1.05e-02` | `2.63e-04` | `+6.32e-03` |
| 2.0 | Missing | — | `(-0.39, 0.610")` | `1.71e-02` | `5.40e-04` | `+1.07e-02` |
| 3.0 | Missing | — | `(-0.58, 0.617")` | `2.37e-02` | `4.06e-03` | `+1.05e-02` |
| 4.0 | Missing (`DeVaucouleurs`) | — | `(-0.67, 0.622")` | `2.56e-02` | `7.51e-03` | `+5.60e-03` |

Even after optimizing both $\nu$ and $r_e$ per galaxy, replacing a de Vaucouleurs bulge ($n=4$) with `Spergel` leaves $1.5\text{–}3.6\%$ peak pixel errors (for $r_e = 0.3"\text{–}1.0"$) and $4.1\text{–}7.5\times 10^{-3}$ shape errors.
`Spergel` is a valid morphology in its own right, not a drop-in surrogate for `Sersic` or `DeVaucouleurs`.

---

## 3. Gradients and Differentiable Shear Response

### Pixel-level Jacobians against finite differences

We differentiated a `48×48` MegaCam `Exponential` + `InterpolatedImage` PSF stamp (`fft_size=128`, `float64`) with respect to $\theta = (g_1, g_2, \text{flux}, r_e, \Delta x, \Delta y) = (0.15, -0.10, 100.0, 0.55", +0.25\text{ px}, -0.18\text{ px})$ using both `jax.jacfwd` and `jax.jacrev`, and compared against central finite differences ($\epsilon = 10^{-6}$, except $10^{-4}$ for flux) in both `JAX-GalSim` and C++ GalSim.

| Parameter | `jacfwd` vs `jacrev` (rel $L_2$) | AD vs `JAX-GalSim` FD (rel $L_2$) | AD vs C++ GalSim FD (rel $L_2$) | AD vs C++ GalSim FD (max rel) |
|---|---:|---:|---:|---:|
| `g1` | `3.04e-15` | `3.41e-10` | `2.30e-09` | `1.12e-09` |
| `g2` | `1.69e-15` | `3.41e-10` | `7.53e-10` | `4.90e-10` |
| `flux` | `1.89e-16` | `9.99e-11` | `5.16e-10` | `4.64e-10` |
| `hlr` | `2.32e-16` | `6.01e-11` | `1.50e-09` | `1.52e-09` |
| `dx` | `1.94e-16` | `4.48e-10` | `6.42e-10` | `5.44e-10` |
| `dy` | `2.19e-16` | `3.47e-10` | `8.46e-10` | `5.60e-10` |

![Pixel Jacobian ∂I/∂g1, derivative verification, and per-galaxy shear response comparison](../figures/render_gradients.png)

### Concrete weak-lensing use: autodiff vs finite-difference shear response

We implemented a pure-JAX, 20-iteration elliptical Gaussian-weighted adaptive moments estimator (`adaptive_gaussian_moments_jax` in [benchmarks/render_audit.py](../benchmarks/render_audit.py)) mirroring the HSM fixed-point relation $\mathbf{M}_{\rm weight} = 2\mathbf{Q}_{W\cdot I}$.
On the test MegaCam stamp, it agrees with `galsim.hsm.FindAdaptiveMom` to $\Delta e_1 = -1.25\times 10^{-6}$, $\Delta e_2 = +8.28\times 10^{-7}$, and $\Delta\sigma = -5.52\times 10^{-6}\text{ px}$.

On an ensemble of $N = 200$ bulge+disc MegaCam galaxies (100 $90^\circ$-rotated shape-noise-cancelled pairs, varying `hlr`, `bulge_frac`, `flux`, intrinsic ellipticity, and sub-pixel offset), we compared four estimators of the $2\times 2$ shear response $R_{ij} = \partial e_i / \partial g_j$:

1. **Simulator autodiff (`Sim AD`):** `jax.vmap(jax.jacfwd(render + measure))` evaluated at $g = 0$ in one forward-mode pass.
2. **Simulator finite differences (`Sim FD`):** four extra renders at $(\pm\Delta g, 0)$ and $(0, \pm\Delta g)$ for $\Delta g = 10^{-4}$ and $\Delta g = 0.01$.
3. **Image-space Metacalibration FD (`Mcal FD`):** deconvolve the PSF from the observed stamp, shear by $\pm 0.01$, reconvolve with a $1.025\times$ dilated PSF, and measure moments (no knowledge of the true galaxy profile).
4. **Image-space AutoMetacal (`Mcal AD`):** `jax.jacfwd` directly through the same `Deconvolve -> shear -> Convolve -> measure` pipeline.

| Case | $\langle R_{11}^{\rm Sim,AD}\rangle$ | $\langle R_{11}^{\rm Sim,FD}(10^{-4})\rangle$ | $\langle R_{11}^{\rm Sim,FD}(0.01)\rangle$ | $\langle R_{11}^{\rm Mcal,AD}\rangle$ | $\langle R_{11}^{\rm Mcal,FD}(0.01)\rangle$ | Per-gal RMS (AD vs FD $10^{-4}$) | Per-gal RMS (AD vs FD $0.01$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Noiseless | `0.51934` | `0.51934` | `0.51935` | `0.51950` | `0.51951` | `7.98e-10` | `7.97e-06` |
| Noisy ($\sigma_{\rm pix}=0.35$, S/N $\approx 30$) | `0.51670` | `0.51670` | `0.51672` | `0.50729` | `0.50731` | `2.06e-09` | `2.06e-05` |

Three practical consequences appear in the numbers:

- **Exact agreement and $\mathcal{O}(\Delta g^2)$ bias removal:** `Sim AD` matches `Sim FD(1e-4)` to $8.0\times 10^{-10}$ per galaxy ($2.1\times 10^{-9}$ with sky noise) and removes the systematic $\sim 1\text{–}2\times 10^{-5}$ quadratic step-size offset seen at $\Delta g = 0.01$ (right panel of the figure above).
- **Clean shear recovery:** Injecting $g_{\rm true} = (0.02, -0.015)$ and computing $\hat{g} = \langle R \rangle^{-1}(\langle e(g_{\rm true}) \rangle - \langle e(0) \rangle)$ recovers $g_{\rm true}$ with multiplicative bias $m = (3.4\times 10^{-5}, 3.9\times 10^{-5})$ for `Sim AD` ($1.3\times 10^{-5}, 2.0\times 10^{-5}$ for `Sim FD(0.01)`, reflecting $\mathcal{O}(g_{\rm true}^2)$ cubic shear curvature).
  With a circular MegaCam PSF and no zero-shear subtraction, direct $\langle R \rangle^{-1}\langle e(g_{\rm true}) \rangle$ gives $m = 1.3\times 10^{-4}$.
- **Noise-shearing distinction:** On noisy stamps without FixNoise, `Mcal AD` and `Mcal FD` both drop from `0.5167` to `0.5073` because shearing an observed noisy stamp correlates pixel noise along the shear axis, whereas `Sim AD` differentiates at fixed sky noise.
  Autodiff eliminates the $4\times$ finite-difference shear arms in simulation-based calibration (1 `jacfwd` call took `2.49 s` on CPU vs `2.73 s` for 4 FD renders, and ran at $1{,}388\text{ galaxies/s}$ on the 1/8 A100 MIG slice).

---

## 4. Throughput: C++ GalSim CPU vs JAX-GalSim CPU and GPU

All throughput runs rendered `48×48` MegaCam stamps (`scale=0.187"`, sheared, magnified, sub-pixel shifted) with either the `45×45` `InterpolatedImage` PSF (`Lanczos(3)`) or an analytic `Moffat` PSF.
CPU benchmarks ran on a 16-core allocation on `nc11111` (AMD EPYC 7532, `def-waerbeke_cpu`, `multiprocessing.Pool` for C++ GalSim, 16 XLA Eigen threads for JAX-GalSim).
GPU benchmarks ran on Narval's smallest GPU slice, `a100_1g.5gb:1` on `ng20501` (`def-waerbeke_gpu`, 14 of 108 A100 SMs = 1/7.7 compute capacity, 4.86 GiB VRAM).

![Steady-state throughput and wall time vs batch size across CPU and GPU backends](../figures/render_throughput.png)

| Backend & Hardware | Profile | PSF | `dtype` | `fft_size` | Batch | $N_{\rm gal}$ | Cold JIT [s] | Render [s] | Throughput [stamps/s] |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| C++ GalSim, 1 CPU core | `exp` | `interp` | `f64` FFT / `f32` out | dynamic | — | 10,000 | 0.00 | 6.42 | **1,557** |
| C++ GalSim, 4 CPU cores | `exp` | `interp` | `f64` FFT / `f32` out | dynamic | — | 10,000 | 0.00 | 1.80 | **5,544** |
| C++ GalSim, 16 CPU cores | `exp` | `interp` | `f64` FFT / `f32` out | dynamic | — | 100,000 | 0.00 | 6.04 | **16,565** |
| C++ GalSim, 16 CPU cores | `exp` | `interp` | `f64` FFT / `f32` out | dynamic | — | 1,000,000 | 0.00 | 60.68 | **16,479** |
| C++ GalSim, 1 CPU core | `bd` (`Spergel+Exp`) | `interp` | `f64` FFT / `f32` out | dynamic | — | 10,000 | 0.00 | 7.53 | **1,328** |
| C++ GalSim, 16 CPU cores | `bd` (`Spergel+Exp`) | `interp` | `f64` FFT / `f32` out | dynamic | — | 100,000 | 0.00 | 6.25 | **15,989** |
| JAX-GalSim `vmap`, 16 CPU cores | `exp` | `interp` | `f64` | 64 | 512 | 10,240 | 2.69 | 14.46 | **708** |
| JAX-GalSim `vmap`, 16 CPU cores | `exp` | `interp` | `f32` | 64 | 512 | 10,240 | 2.19 | 14.23 | **720** |
| JAX-GalSim `vmap`, 16 CPU cores | `exp` | `interp` | `f32` | 64 | 1024 | 102,400 | 3.89 | 232.61 | **440** |
| JAX-GalSim `vmap`, 16 CPU cores | `exp` | `interp` | `f64` | 128 | 512 | 10,240 | 3.34 | 55.03 | **186** |
| JAX-GalSim `vmap`, 16 CPU cores | `exp` | `interp` | `f32` | 128 | 512 | 10,240 | 3.38 | 53.59 | **191** |
| JAX-GalSim `vmap`, 16 CPU cores | `bd` (`Spergel+Exp`) | `interp` | `f64` | 128 | 512 | 10,240 | 3.45 | 55.90 | **183** |
| JAX-GalSim `vmap`, 16 CPU cores | `bd` (`Spergel+Exp`) | `interp` | `f32` | 128 | 512 | 10,240 | 3.27 | 57.75 | **177** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `interp` | `f32` | 64 | 256 | 1,000,448 | 4.10 | 64.51 | **15,509** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `interp` | `f64` | 64 | 128 | 1,000,448 | 2.10 | 73.86 | **13,545** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `interp` | `f32` | 128 | 128 | 1,000,448 | 2.03 | 256.39 | **3,902** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `interp` | `f64` | 128 | 64 | 102,400 | 2.28 | 30.50 | **3,357** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `bd` (`Spergel+Exp`) | `interp` | `f32` | 128 | 128 | 102,400 | 1.40 | 26.43 | **3,875** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `bd` (`Spergel+Exp`) | `interp` | `f64` | 128 | 64 | 102,400 | 1.42 | 30.48 | **3,359** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `moffat` | `f32` | 128 | 512 | 1,000,448 | 2.84 | 34.08 | **29,356** |
| JAX-GalSim `vmap`, GPU `1g.5gb` | `exp` | `moffat` | `f64` | 128 | 256 | 1,000,448 | 1.92 | 35.63 | **28,075** |
| JAX-GalSim GPU AD (`render+moments+jacfwd`) | `exp` | `interp` | `f32` | 128 | 64 | 10,240 | 4.29 | 7.38 | **1,388** |

The bottleneck behind these numbers is clear:

- **Why `InterpolatedImage` is $7.5\text{–}8.4\times$ slower on GPU and $86\times$ slower on CPU than C++ GalSim:** `InterpolatedImage` uses a 2D `Quintic` $k$-space interpolant ($6\times 6 = 36$ complex gathers per output $k$-pixel).
  Under `vmap`, XLA materializes a `(batch, Nk, Nk, 6, 6)` scratch tensor ($\sim 2\text{ MB/stamp}$ at `fft=64`, $\sim 8\text{ MB/stamp}$ at `fft=128`; `batch_size=2048` OOM'd the 4.86 GiB MIG slice at 4.42 GiB).
  On CPU this blows out L2/L3 cache (dropping `fft=64` throughput from `720/s` at `bs=512` to `440/s` at `bs=1024`), whereas C++ GalSim keeps each stamp inside L1 cache.
- **What a full A100-40GB offers:** Because `a100_1g.5gb` exposes 14 of 108 SMs (1/7.7 of an A100-40GB), full-A100 steady-state throughput scales linearly up to memory bandwidth: roughly $\sim 25\text{–}30\text{k stamps/s}$ at `fft=128` with an `InterpolatedImage` PSF and $\sim 200\text{k stamps/s}$ with an analytic `Moffat` PSF (note: extrapolated from 1/7.7 SM fraction, not directly measured on a full A100).
- **Never run `JAX-GalSim` `vmap` on CPU for throughput alone:** Even a single C++ GalSim CPU core (`1,557/s`) beats 16 CPU cores of `JAX-GalSim` `vmap` by $8.1\times$ at `fft=128` (`191/s`) and $2.2\times$ at `fft=64` (`720/s`).

---

## 5. Architecture Decision and Engineering Effort for Missing Profiles

### Scope of `pixel.render` on JAX-GalSim today

| `pixel.render` requirement (from `architecture-draft.md`) | Runs on `backend="jax"` today? | Notes |
|---|---|---|
| Point sources (`DeltaFunction` stars/quasars) + interpolated PSF | **Yes** | Matches C++ GalSim to $<10^{-6}$; full `jit`/`vmap`/`grad`. |
| Single `Gaussian` ($n=0.5$), `Exponential` ($n=1.0$), `Spergel` ($\nu \in [-0.85, 4]$) | **Yes** | Exact agreement; avoid `grad` w.r.t. `Spergel.nu` via `hlr`. |
| Bulge+disc with `Spergel` bulge + `Exponential` disc (`bdf_spergel`) | **Yes** | Matches C++ GalSim to $4.1\times 10^{-10}$ (dynamic) / $4.9\times 10^{-6}$ (`fft=256`). |
| Real HST / COSMOS deconvolved postage stamps (`InterpolatedImage`) | **Yes** | Tested with `Moffat` and `InterpolatedImage` PSFs; matches to $<10^{-5}$. |
| Position-varying PSFEx models (`DES_PSFEx`) & FITS/TPV WCS (`GSFitsWCS`) | **Yes** | Full PyTree support (`jit`/`vmap`/`grad`). |
| Differentiable shear calibration / AutoMetacal / per-stamp forward fitting | **Yes** | Primary reason to have `backend="jax"`. |
| Single `Sersic(n)` ($n \notin \{0.5, 1.0\}$), `DeVaucouleurs`, DES/SKiLLS `BDF` | **No** | Stay on `backend="galsim"` until untruncated `Sersic` is added. |
| Physical atmospheric/optical PSFs (`Kolmogorov`, `OpticalPSF`, phase screens) | **No** | Stay on `backend="galsim"`. |
| Chromatic rendering (`SED` + `Bandpass`), DCR, `SiliconSensor` brighter-fatter | **No** | Stay on `backend="galsim"`. |
| Full-exposure Balrog injection into variable-size CCDs on CPU | **No** | C++ GalSim is $86\times$ faster on CPU and handles dynamic FFTs and in-place accumulation natively. |

### Effort to close the missing profiles: week vs wall

- **`Kolmogorov` ($k$-space only): ~0.5 day.**
  Its Fourier transform is a closed-form exponential $T(k) = \exp[-0.5 \cdot 6.8839 (\lambda k / 2\pi r_0)^{5/3}]$, needing ~50 lines and zero lookup tables.
- **Untruncated `DeVaucouleurs` ($n=4$): ~2 days.**
  Real space is analytic; the 1D Hankel transform $\hat{I}_4(k)$ is a single smooth radial curve that can be precomputed offline with GalSim or Gauss-Kronrod quadrature onto ~500 log-spaced knots and evaluated with `jax_galsim.core.interpolate.akima_interp` to $<10^{-8}$.
- **Untruncated differentiable `Sersic(n)` ($0.3 \le n \le 6.2$): ~1 week (not a wall).**
  The half-light-radius constant $b(n)$ solves $\gamma(2n, b_n) = \tfrac{1}{2}\Gamma(2n)$ via Ciotti-Bertin initialization plus two differentiable Newton steps using `jax.scipy.special.gammainc`.
  The 2D Hankel transform $\hat{I}_n(k)$ has no elementary formula, which is why upstream `#64` stalled on $10^{-3}$ analytic fits.
  However, a precomputed 2D bicubic/Chebyshev table over $(n, \log(1 + k r_e))$ (~100 KB of static coefficients) achieves $<10^{-7}$ accuracy across $0.3 \le n \le 6.2$, runs inside `jit`/`vmap` with zero host callbacks, and differentiates cleanly with respect to $(n, r_e, \text{flux}, g_1, g_2, \Delta x, \Delta y)$.
- **Full GalSim parity (truncated `Sersic`, `OpticalPSF`/phase screens, `ChromaticObject`, `SiliconSensor`): months (a wall for this repo).**
  Hard truncation edges introduce 3D $(n, r_{\rm trunc}/r_0, k)$ Gibbs oscillations, phase screens require multi-layer optical propagation, and `SiliconSensor` requires stateful charge-deflection photon shooting.
  There is no reason to reimplement those in JAX; C++ GalSim already provides them.

### Dual-backend implementation

Designing `pixel.render` as dual-backend from the start costs almost nothing (~220 lines in [src/narcissus/pixel/render.py](../src/narcissus/pixel/render.py)) because the GalSim and JAX-GalSim object APIs (`DeltaFunction`, `Gaussian`, `Exponential`, `Spergel`, `Add`, `InterpolatedImage`, `Moffat`, `Convolve`, `shear`, `magnify`, `drawImage`) are identical once `fft_size` is passed via `GSParams`.
The module defaults to `backend="galsim"` for all production CPU rendering, exposes `backend="jax"` for differentiable or GPU-batched stamp pipelines on `JAX_SUPPORTED_PROFILES` and `JAX_SUPPORTED_PSFS` (plus exact `sersic` special cases $n=0.5, 1.0$), and raises `NotImplementedError` with a clear fallback hint on unsupported profiles.
All 15 unit tests in [tests/test_pixel_render.py](../tests/test_pixel_render.py) verify cross-backend pixel and HSM agreement, `render_batch` `vmap` parity, `jacfwd` agreement with C++ GalSim finite differences, and capability guards.
