# Born Quadrature and Lognormal `gen_lmax` Oversampling (`fwdmodel.lensing` + `fwdmodel.lognormal`)

Truncated-support 16-node Gauss–Legendre Born shell quadrature (`born_quadrature_weights`, wired into `born_source_weights`, `born_cmb_weights`, `born_cmb_convergence`, `born_lensing`, and `stream_born_lensing`) and oversampled `gen_lmax` lognormal shell synthesis (`lognormal_shells`, `gaussian_alms_to_lognormal_shells`, `stream_born_convergence`, and `stream_born_lensing`).

All functions are pure JAX, composable under `jax.jit`, `jax.grad`, `jax.jvp`, and `jax.vmap`, and work identically across HEALPix, Gauss–Legendre (`GL`), and checkpointed streaming paths in both `float64` and `float32`.

---

## 1. What They Do

### Truncated-support Born quadrature (`fwdmodel.lensing`)
- **`born_quadrature_weights(chi_edges, chi_sources, omega_m0, *, omega_k0=0.0, omega_de0=None, omega_r0=0.0, z_of_chi=None, n_quad=16)`**: integrates each shell's Born lensing weight over its truncated support $[\chi_{{\rm lo}, j}, \min(\chi_{{\rm hi}, j}, \chi_s)]$ using `n_quad`-node Gauss–Legendre quadrature (default `16`, folded NumPy constants):
  $$w_j(\chi_s) = \frac{3}{2}\,\Omega_{m0} \int_{\chi_{{\rm lo}, j}}^{\min(\chi_{{\rm hi}, j}, \chi_s)} d\chi \, (1 + z(\chi)) \, \chi \, \frac{D_M(\chi, \chi_s)}{D_M(\chi_s)}, \qquad (\chi_s > \chi_{{\rm lo}, j}).$$
  Truncating the upper limit at $\min(\chi_{{\rm hi}, j}, \chi_s)$ keeps the integrand smooth on every shell and never integrates across the $1 - \chi/\chi_s$ kink, while capturing intra-shell self-lensing when sources lie inside shell $j$. Accepts contiguous `(S + 1,)` or per-shell `(S, 2)` `chi_edges` in dimensionless Hubble-distance units $D_M / D_H$, scalar or multi-dimensional `chi_sources`, and an optional custom `z_of_chi` callable (defaulting to exact 4-step Newton inversion of `flat_lcdm_background`, roundtrip accuracy `6.4e-13` over $z \in [0, 1090]$).
- **`born_source_weights(..., chi_edges=None, chi_sources=None, z_of_chi=None, omega_de0=None, omega_r0=0.0, n_quad=16)`** and **`born_cmb_weights(..., chi_edges=None, ...)`**: use `born_quadrature_weights` whenever `chi_edges` is provided (and preserve exact GLASS point-sampled parity when `chi_edges is None`). `born_cmb_convergence`, `born_lensing`, and `stream_born_lensing` accept and forward the same arguments on both HEALPix and `GL` grids, retaining shell $S - 1$ in `stream_born_lensing` when `chi_edges` is supplied so intra-shell self-lensing on the final shell is preserved.

### Oversampled `gen_lmax` lognormal synthesis (`fwdmodel.lognormal` + `fwdmodel.lensing`)
- **`lognormal_shells(..., lmax=None, gen_lmax=None)`** and **`gaussian_alms_to_lognormal_shells(..., lmax=None, gen_lmax=None)`**: when `gen_lmax > lmax` (e.g. `gen_lmax = 3 * nside - 1` with output `lmax = 2 * nside`), solves `gls`, correlates white-noise `latents` of length `(gen_lmax + 1)^2`, and computes point variances up to `gen_lmax`. To prevent nonlinear $\exp(g)$ mode-mixing products from aliasing onto $\ell \le l_{\max}$, each shell is synthesized and exponentiated on an anti-aliased `GL` grid satisfying $2 n_\theta - 1 \ge 2\,\text{gen\_lmax} + l_{\max}$, low-pass filtered in a single exact pass via `sht.map2alm_gl(..., lmax=lmax)`, and synthesized onto the requested output grid (`"healpix"` or `"GL"`).
- **`stream_born_convergence(..., lmax=None, gen_lmax=None)`** and **`stream_born_lensing(..., lmax=None, gen_lmax=None)`**: accumulate all shells on the anti-aliased `GL` grid inside the checkpointed `jax.lax.scan` and perform the `map2alm_gl -> output` low-pass projection once per output convergence map at the end, matching stacked `lognormal_shells -> born_lensing` to machine precision (`< 1e-12` in `float64`, `< 1e-5` in `float32`).

---

## 2. Validation Summary

All checks ran on Narval compute nodes (`def-waerbeke_cpu`, `float64`, `ducc0 >= 0.42.0`, CAMB `mead2020`, Planck-like cosmology $H_0 = 67.66$, $\Omega_b h^2 = 0.02242$, $\Omega_c h^2 = 0.11933$, $\sum m_\nu = 0.06\,\mathrm{eV}$, $A_s = 2.105 \times 10^{-9}$, $n_s = 0.9665$). Metrics are stored in `results/lensing_accuracy_validation.json` and reproduced by `benchmarks/validate_lensing_accuracy.py` and `pytest tests/`.

### 2.1 Thick-Shell Born Quadrature vs 512-Node Reference and CAMB Lensing

Across thick contiguous shells spanning $z \in [0, 3]$ ($\Delta\chi \approx 163\text{–}1628\,\mathrm{Mpc}$) with 60 source distances crossing inside shells, 3 continuous $n(z)$ source bins, and the CMB plane at $z_* = 1090$, 16-node truncated-support Gauss–Legendre hits float64 machine precision against a 512-node reference (`< 1.4e-15` max relative error, 9 orders of magnitude tighter than the `< 1e-6` bar), whereas naive full-shell 16-node GL across the $\max(0, 1 - \chi/\chi_s)$ kink suffers `8%–26%` max relative error:

| Shell count ($z \in [0, 3]$, $\Delta\chi$) | Naive full-shell GL (`n=16`) | Truncated-support `born_quadrature_weights` (`n=16`) | `born_source_weights` (`n=16`) | `born_cmb_weights` (`n=16`) |
|---|---:|---:|---:|---:|
| 4 shells ($\approx 1628\,\mathrm{Mpc}$) | `1.16e-1` | **`8.73e-16`** | **`3.43e-16`** | **`3.90e-16`** |
| 8 shells ($\approx 814\,\mathrm{Mpc}$) | `7.94e-2` | **`7.68e-16`** | **`2.92e-16`** | **`4.09e-16`** |
| 16 shells ($\approx 407\,\mathrm{Mpc}$) | `2.64e-1` | **`6.97e-16`** | **`4.15e-16`** | **`4.63e-16`** |
| 40 shells ($\approx 163\,\mathrm{Mpc}$) | `2.13e-1` | **`1.36e-15`** | **`4.35e-16`** | **`4.44e-16`** |

On top-hat `delta_tot` shells (`glass.tophat_windows`, $\ell \in [100, 800]$) for three Euclid-like source bins ($z \sim 0.45, 0.95, 1.65$) against exact continuum CAMB `SplinedSourceWindow(source_type="lensing")`:

| Top-hat $\Delta\chi$ ($S$ shells to $z=3$) | Source auto `WxW`: GLASS point (Bins 0, 1, 2) | Source auto `WxW`: GL-16 truncated (Bins 0, 1, 2) | CMB $\times$ src `PxW`: GLASS point (Bins 0, 1, 2) | CMB $\times$ src `PxW`: GL-16 truncated (Bins 0, 1, 2) |
|---|---:|---:|---:|---:|
| `500 Mpc` (14) | `+1.17%, +1.41%, +0.93%` | `-3.20%, -0.43%, -0.04%` | `+2.75%, +1.04%, +0.53%` | `+0.35%, +0.50%, +0.30%` |
| `300 Mpc` (22) | `+1.44%, +0.80%, +0.31%` | `-1.04%, -0.04%, +0.09%` | `+5.50%, +1.05%, +0.27%` | `+0.28%, +0.30%, +0.22%` |
| `150 Mpc` (44) | `+2.46%, +0.74%, -0.17%` | **`-0.10%, +0.10%, +0.10%`** | `+10.24%, +1.77%, +0.08%` | **`+0.22%, +0.17%, +0.13%`** |

At $\Delta\chi = 150\,\mathrm{Mpc}$, truncated-support GL-16 weights bring all three source-bin cosmic shear auto-spectra within `0.10%` of continuum CAMB and $\kappa_{\rm CMB} \times \kappa_{\rm src}$ within `0.13%–0.22%`.

![Thick-shell Born quadrature convergence and top-hat CAMB lensing comparison](plots/lensing_accuracy_quadrature.png)

### 2.2 `gen_lmax` Lognormal Oversampling vs `GL` and HEALPix Baselines

We validated `gen_lmax = 3 * nside - 1` with output `lmax = 2 * nside` on three adjacent nonlinear low-$z$ CAMB `delta_tot` matter shells ($z_{\rm eff} = 0.069, 0.092, 0.116$, $\Delta\chi = 100\,\mathrm{Mpc}$, shell 0 Gaussian point variance $\sigma_g^2 = 0.32$ at `nside = 128` and $0.35$ at `nside = 256`) across $N = 128$ (`nside = 128`) and $N = 32$ (`nside = 256`) full-sky realizations. Table values show $(2\ell + 1)$-weighted ratios against target $C_\ell$ in the top 15% multipole band ($\ell \in [0.85\,\ell_{\max}, \ell_{\max}]$) where $\exp(g)$ mode-mixing aliasing peaks:

| Method | `nside = 128` ($N=128$) auto top-15% | `nside = 128` cross $0\times 1$ top-15% | `nside = 256` ($N=32$) auto top-15% | `nside = 256` cross $0\times 1$ top-15% |
|---|---:|---:|---:|---:|
| `GL 1.0x` (`lmax = 2 * nside`) | `1.0234 ± 0.0017` (`+14.0σ`) | `1.0090 ± 0.0033` (`+2.7σ`) | `1.0205 ± 0.0029` (`+7.0σ`) | `1.0077 ± 0.0039` (`+1.9σ`) |
| `GL 1.25x` (`lmax = 2 * nside`) | `1.0012 ± 0.0016` (`+0.8σ`) | `1.0037 ± 0.0032` (`+1.2σ`) | `1.0011 ± 0.0029` (`+0.4σ`) | `1.0031 ± 0.0040` (`+0.8σ`) |
| `HEALPix` (`lmax = 2 * nside`) | `0.9998 ± 0.0016` (`-0.1σ`) | `1.0035 ± 0.0031` (`+1.1σ`) | `0.9999 ± 0.0029` (`0.0σ`) | `1.0030 ± 0.0040` (`+0.7σ`) |
| **`GL` (`gen_lmax = 3 * nside - 1`)** | **`1.0016 ± 0.0016` (`+1.0σ`)** | **`1.0022 ± 0.0028` (`+0.8σ`)** | **`0.9967 ± 0.0026` (`-1.3σ`)** | **`1.0006 ± 0.0036` (`+0.2σ`)** |
| **`HEALPix` (`gen_lmax = 3 * nside - 1`)** | **`1.0016 ± 0.0016` (`+1.0σ`)** | **`1.0022 ± 0.0028` (`+0.8σ`)** | **`0.9967 ± 0.0026` (`-1.3σ`)** | **`1.0006 ± 0.0036` (`+0.2σ`)** |

Two practical findings stand out:
- Because `solve_gaussian_spectra` uses Gauss–Newton iteration (unlike `KaRMMa 2.0`'s non-iterative direct inverse) and HEALPix already carries $4 N_{\rm side} - 1$ rings, standard `HEALPix (lmax = 2 * nside)` and `GL (oversample = 1.25, lmax = 2 * nside)` already avoid the `+2.1%–2.3%` aliasing spike of `GL (oversample = 1.0)`.
- When `gen_lmax = 3 * nside - 1` is requested to include higher-$\ell$ Gaussian modes before exponentiation, enforcing $2 n_\theta - 1 \ge 2\,\text{gen\_lmax} + l_{\max}$ on the intermediate `GL` grid eliminates the `+0.75%–0.91%` residual aliasing that occurs if `exp(g)` is evaluated directly on a `nside` HEALPix map or an un-oversampled `gen_lmax` `GL` grid.

![Lognormal gen_lmax oversampling auto and cross power spectra](plots/lensing_accuracy_gen_lmax.png)

### 2.3 Parity, Streaming, and Gradient Verification

Covered by `tests/test_lensing.py` and `tests/test_lognormal.py` (full suite `143/143` passed):
- `born_quadrature_weights` (`n_quad = 16`, flat and $\Omega_{k0} = \pm 0.02$, `(S + 1,)` and `(S, 2)` `chi_edges`, `born_source_weights`, `born_cmb_weights`, and custom CAMB `z_of_chi`): matches 512-node reference (`< 1e-12` analytic, `< 1e-7` piecewise-linear `jnp.interp` table) and passes `|JVP - VJP| < 1e-12` and `|VJP - FD| < 1e-6` w.r.t. `(omega_m0, chi_edges, chi_sources, nz_weights)`.
- Stacked `born_lensing` (`return_shells = True/False`) and checkpointed `stream_born_lensing` agree to `< 1e-12` (`float64`) / `< 1e-5` (`float32`) in value and gradients across both `HEALPix` and `GL` grids, including nonzero last-shell self-lensing under `chi_edges` and `gen_lmax > lmax` oversampling.
- `lognormal_shells(..., lmax=lmax, gen_lmax=gen_lmax)` passes `|JVP - VJP| < 1e-12` and `|VJP - FD| < 1e-6` w.r.t. both `shell_cls` amplitude and `latents` on both `HEALPix` and `GL` grids.
