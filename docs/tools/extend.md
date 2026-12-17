# `extend`: conditional high-redshift shell extension

## What it does

`extend` continues a finite lightcone of simulated matter shells (for example, from [`nbody`](nbody.md) ending around $z \approx 1.5$–$2$) out to last scattering with lognormal shells drawn conditionally on the Gaussianised shells before them (Fusari, Jeffrey & Joachimi 2026, arXiv:2612.18793; reference code [`glass.ext.extend`](https://github.com/glass-dev/glass.ext.extend)).
Whereas the residual tail in [`cmb`](cmb.md) matches $\kappa_{\rm CMB}$ power with an uncorrelated Gaussian map, `extend` preserves the cross-boundary correlation between the last simulated shells and the high-redshift matter that lenses the CMB, including the large-scale anticorrelation between adjacent shells.

Each kept base shell is Gaussianised via $g_i = \ln(\max(\delta_i / \lambda_i + 1, \epsilon)) - \bar g_i$ and transformed to spherical harmonics.
For each extension shell $s$, the per-multipole conditional Gaussian weights $A_\ell = \Sigma_{\ell,n}^{-1} \Sigma_{\ell,12}$ and innovation standard deviation $\sigma_\ell = \sqrt{\max(0, G_\ell^{ss} - \Sigma_{\ell,12}^{\sf T} A_\ell)}$ are solved in one batched call across all $\ell$ (using `condition._safe_solve_spd`), and the drawn shell stays in harmonic space as it enters the conditioning window for subsequent shells (avoiding `glass.ext.extend`'s extra round-trip SHT per shell).
Every function is pure JAX with explicit harmonic white-noise `latents`, differentiable with respect to the base shells, target spectra, shifts, and latents.

## Use it

```python
import jax.numpy as jnp
from narcissus.fields import extend, lognormal, sht

# Uniform-in-scale-factor extension edges from z = 2 to z = 1090
z_ext_edges = extend.scale_factor_grid(2.0, 1090.0, 12)

# cls covers the B kept conditioning base shells followed by E extension shells: (B + E, B + E, lmax + 1)
latents = lognormal.white_noise_latents(key, lmax, shape=(n_ext,))
ext_shells = extend.extend_shells(
    base_shells[-n_base:],
    cls,
    latents,
    nside=nside,
    shifts=1.0,
    lmax=lmax,
    ncorr=4,
    ncorr_full_below_ell=50,
    nthreads=2,
)
```

For dynamic conditioning windows matching `glass.ext.extend`'s comoving correlation length $\Delta\chi$, pass `chi` (all $B + E$ shell comoving distances) and `delta_chi` (in the same units).
To solve the Gaussian spectra once and draw many realisations, compose the four building blocks directly:

```python
gls = lognormal.solve_gaussian_spectra(cls, shifts=1.0, ncorr=4, ncorr_full_below_ell=50, nthreads=2)
base_g = extend.gaussianize_shells(base_shells[-n_base:], shifts=1.0)
base_alms = jnp.stack([sht.map2alm(g, lmax, spin=0, niter=3, nthreads=2) for g in base_g])
ext_alms = extend.extend_gaussian_alms(base_alms, gls, latents, lmax=lmax, ncorr=4, ncorr_full_below_ell=50)
ext_var = lognormal.cl2var(jnp.diagonal(gls[n_base:, n_base:], axis1=0, axis2=1).T)
ext_shells = lognormal.gaussian_alms_to_lognormal_shells(ext_alms, ext_var, nside, lmax=lmax, nthreads=2)
```

`ridge` adds a relative diagonal stabiliser $\text{ridge} \cdot \mathrm{tr}(\Sigma_{\ell,n}) / K \cdot I$ before solving (default `0.0` for the exact conditional Gaussian; `glass.ext.extend` uses `1e-2`).
`lmin` zeroes multipoles strictly below it (default `0`; `glass.ext.extend` uses `2`).
`conditional_shell_weights` exposes the per-multipole `(gain, std)` pair for a single shell, and `window_sizes_from_chi` computes the per-shell dynamic window sizes.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Single conditional draw, `nside` 64, `lmax` 128, $K = 3$, identical spectra, base $a_{\ell m}$ and draws (`lmin = 2`, `ridge = 1e-2`) | `glass.ext.extend.sampler.generate_next_shell_conditional` | $6.51 \times 10^{-16}$ relative RMS (via `healpy.alm2map`), $9.42 \times 10^{-15}$ (via `ducc0`) |
| `gaussianize_shells` and `scale_factor_grid` | `glass.ext.extend.sampler` | $9.22 \times 10^{-17}$ relative RMS; $3.07 \times 10^{-15}$ max relative error |
| Conditional mean with `ncorr = None`, zero innovation | [`condition.condition_hr_operators`](condition.md) | $< 10^{-12}$ (`tests/test_extend.py`) |
| Reverse-mode gradients of `extend_shells`, `nside` 16, `lmax` 24 | central finite differences (`eps = 1e-6`) | `base_shells` $4.79 \times 10^{-9}$, `shell_cls` $1.28 \times 10^{-9}$, `shifts` $3.50 \times 10^{-9}$, `latents` $6.02 \times 10^{-9}$ |
| $\kappa_{\rm CMB}$ auto-spectrum, $\ell \in [20, 500]$ | discrete Born theory | $1.0007 \pm 0.0007$ (extension); $1.0004 \pm 0.0006$ (uncorrelated tail); $0.3835 \pm 0.0003$ (base only) |
| $\kappa_{\rm CMB} \times \delta(z = 1.83)$, $\ell \in [20, 500]$ | discrete Born theory | $1.0013 \pm 0.0021$ (extension); $0.9897 \pm 0.0020$ (uncorrelated tail) |
| $\kappa_{\rm CMB} \times \delta(z = 1.83)$, $\ell \in [20, 100]$ | discrete Born theory | $0.9930 \pm 0.0083$ (extension); $0.9650 \pm 0.0082$ (uncorrelated tail) |
| $\kappa_{\rm ext} \times \delta(z = 1.83)$, $\ell \in [20, 150]$ | cross-boundary Born theory | $1.096 \pm 0.126$ (extension); $0.056 \pm 0.136$ (uncorrelated tail) |

On synthetic shells with adjacent correlation $\rho = 0.65$, `glass.ext.extend`'s `ridge = 1e-2` shifts the conditional mean by 2.1% relative to `ridge = 0.0`, so `extend` defaults to `0.0`.
The ensemble uses a Planck-like flat $\Lambda$CDM cosmology ($\sum m_\nu = 0.06$ eV, CAMB `mead2020`, `delta_tot` shells), 10 base shells to $z = 2$ and 12 scale-factor-spaced extension shells from $z = 2$ to $z = 1090$, 24 realisations at `nside = 256`, `lmax = 512`, `ncorr = 4`, `ncorr_full_below_ell = 50`, `float64`.

**Speed and memory** (8 extension shells, $K = 4$, `float64`, 2 CPU threads on `lensing`, after JIT warmup; peak RSS is `/proc/self/status` `VmHWM` from standalone processes):

| Resolution | `narcissus.fields.extend` | `glass.ext.extend` | Speedup | Peak RSS (`narcissus` / `glass.ext.extend`) |
|---|---:|---:|---:|---:|
| `nside = 256`, `lmax = 512` | 0.546 s | 4.279 s | 7.8× | 695 MB / 223 MB |
| `nside = 512`, `lmax = 1024` | 2.495 s | 17.696 s | 7.1× | 1433 MB / 570 MB |

The speedup comes from batching the per-$\ell$ linear solve and keeping generated shells in harmonic space instead of running an extra `map2alm` per shell. `narcissus`'s higher RSS reflects the JAX/XLA runtime and holding all 8 output `alm`s and maps together rather than streaming shell by shell.

Reproduce (numbers in `results/extend_validation.json`):

```bash
OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
    python scripts/validate_extend.py
```

![CMB lensing auto- and cross-spectra for conditional extension versus uncorrelated tail](../figures/extend_validation.png)

*24 realisations at `nside = 256`, `lmax = 512` (10 base shells to $z = 2$, 12 extension shells to $z = 1090$). Left: both conditional extension and the uncorrelated `cmb` tail recover the full $\kappa_{\rm CMB}$ auto-spectrum. Middle: in cross-correlation with the last base shell ($z = 1.83$), the conditional extension follows full theory while the uncorrelated tail tracks the base-only curve. Right: isolating the $z > 2$ contribution, $\kappa_{\rm ext} \times \delta_{\rm last}$ recovers the cross-boundary signal (including the negative anticorrelation below $\ell \approx 30$), whereas $\kappa_{\rm tail} \times \delta_{\rm last}$ vanishes.*

## Limits

- **Lognormal beyond the boundary.** Extension shells are lognormal, not N-body, so non-Gaussianity above the base lightcone is only lognormal.
- **Shift floor on empty pixels.** `gaussianize_shells` clamps $\delta / \lambda + 1$ at `floor = 1e-12` before taking the logarithm; for sparse N-body shells with $\delta = -1$, choose $\lambda > 1$ or be aware that empty pixels saturate at the clamp.
- **Reduced-resolution validation.** Validated here at `nside = 256`–`512` on 2 CPU cores; full `nside = 2048` / 100-shell benchmarks (and streaming memory measurement) remain to be run on a cluster.
