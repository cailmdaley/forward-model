# CMB Lensing Convergence Plane & Observation Model (`narcissus.lensing` + `narcissus.cmb`)

Differentiable JAX implementation of the CMB lensing convergence plane at $z_* = 1090$ (Born projection of simulated matter shells plus an uncorrelated Gaussian $z > z_{\max}$ tail) and its survey observation model (harmonic signal response $R_\ell$, analysis filter $F_\ell$, spatial mask $M(\hat n)$, optional separate noise spatial envelope $M_n(\hat n)$, and reconstruction noise drawn from $N_\ell$ with an explicit PRNG key or real harmonic latents).

All functions are pure JAX with no internal RNG, composable under `jax.jit`, `jax.grad`, and `jax.vmap`, and carry no implicit HEALPix pixel windows.

---

## 1. What It Does

### Lightcone Born projection (`narcissus.lensing`)
- **`born_cmb_weights(z_eff, w_lens, chi, h_over_h0, chi_cmb, omega_m0, omega_k0=0.0)`**: returns the `(S,)` vector of exact Born lensing weights for a source plane at $\chi_{\rm CMB} = D_M(z_*)/D_H$,
  $$w_{{\rm CMB}, j} = \frac{3}{2}\,\Omega_{m0}\,\frac{x_j \, D_M(z_j, z_*)/D_H}{x_*}\,\frac{1 + z_j}{E_j}\,w_j, \qquad j = 0, \dots, S - 1,$$
  algebraically identical to advancing GLASS's three-term recurrence `MultiPlaneConvergence.add_plane(zeros, z_cmb)`.
- **`born_cmb_convergence(..., cl_tail=None, tail_latents=None, tail_key=None)`**: contracts `w_cmb` with `delta_shells` and, when `cl_tail` is provided, adds an independent Gaussian $z > z_{\max}$ convergence map synthesized from `cl_tail` using explicit `tail_latents` or `tail_key`.
- **`born_source_weights(...)`** and **`born_lensing(..., nz_weights=None, chi_cmb=None, cl_tail=None, return_shells=True)`**: unified multi-plane Born projection returning a JAX pytree `BornLensingResult(kappa_shells, kappa_sources, kappa_cmb)`. Setting `return_shells=False` contracts `nz_weights` directly via `born_source_weights` without materializing `(S, npix)` per-shell convergence maps.
- **`flat_lcdm_background(z, omega_m0, omega_de0=None, omega_r0=0.0, n_quad=32)`**: integrates in $u = (1 + z)^{-1/2}$ so 32-point Gauss-Legendre quadrature remains smooth and accurate through recombination ($z_* = 1090$).

### Gaussian harmonic synthesis & observation model (`narcissus.cmb`)
- **`white_noise_latents(key, lmax, shape=())`**, **`gaussian_alm(cl, *, latents=None, key=None)`**, **`gaussian_map(cl, nside, ...)`**: explicit-latent / explicit-key isotropic Gaussian spherical harmonic draws with safe zero-mode derivatives (`grad = 0` where $C_\ell \le 0$).
- **`tail_power_spectrum(cl_full, cls_shells, w_cmb)`**: computes the power-matched high-$z$ residual spectrum $C_\ell^{\rm tail} = \max(0, C_\ell^{\kappa\kappa,\rm full} - \mathbf{w}_{\rm CMB}^T \mathbf{C}_\ell^{\delta\delta} \mathbf{w}_{\rm CMB})$.
- **`observe_cmb(kappa_cmb, *, response_ell, filter_ell, mask, noise_cl, noise_latents, key, noise_mask, input_is_alm)`**:
  - Shared spatial mask (`noise_mask=None`, single synthesis SHT):
    $$\hat\kappa_{\rm obs}(\hat n) = M(\hat n)\,\mathcal{Y}\!\left[F_\ell\!\left(R_\ell\,\kappa_{\ell m} + n_{\ell m}\right)\right](\hat n),$$
    giving full-sky auto-spectrum $F_\ell^2(R_\ell^2 C_\ell^{\kappa\kappa} + N_\ell)$ and cross-spectrum $F_\ell R_\ell C_\ell^{\kappa X}$.
  - Separate signal/noise spatial envelopes (`noise_mask` provided, e.g. SPT-3G $S B^6$ signal vs $S B^{4.69}$ noise or ACT local noise RMS):
    $$\hat\kappa_{\rm obs}(\hat n) = M(\hat n)\,\mathcal{Y}\!\left[F_\ell R_\ell\,\kappa_{\ell m}\right](\hat n) + M_n(\hat n)\,\mathcal{Y}\!\left[F_\ell\,n_{\ell m}\right](\hat n).$$

---

## 2. Validation Summary

All tests and validation ensembles ran on Narval compute nodes (`def-waerbeke_cpu`, `float64`, `ducc0` SHTs, CAMB `mead2020`, Planck-like cosmology $H_0 = 67.66$, $\Omega_b h^2 = 0.02242$, $\Omega_c h^2 = 0.11933$, $\sum m_\nu = 0.06\text{ eV}$, $A_s = 2.105 \times 10^{-9}$, $n_s = 0.9665$). Metrics are saved in `results/cmbkappa_validation.json` and reproduced by `benchmarks/validate_cmbkappa.py` and `pytest tests/`.

### 2.1 Deterministic Parity vs GLASS & Background Accuracy
| Check | Reference | Precision |
|---|---|---|
| `flat_lcdm_background(z=1090)` vs CAMB (with $\Omega_{r0}$) | CAMB background | $< 2 \times 10^{-4}$ rel. ($1.7 \times 10^{-12}$ quadrature convergence 32 vs 96 pts) |
| `born_cmb_convergence` vs `born_convergence` zero-plane recurrence ($\Omega_k \in \{0, \pm 0.02\}$) | Algebraic recurrence | $< 10^{-13}$ rel., $< 10^{-14}$ abs. |
| `born_cmb_convergence` vs GLASS `add_plane(zeros, 1090)` (56 shells, $\Delta\chi = 150\text{ Mpc}$, $z_{\max} = 6$) | `glass.MultiPlaneConvergence` | `2.78e-10` rel. RMS at `nside=512`; `2.77e-10` at `nside=1024` (CAMB `angular_diameter_distance2` spline difference) |
| `observe_cmb` shared-mask vs `noise_mask=mask` | Internal equivalence | $< 10^{-13}$ rel. |
| Full pytest suite (`test_cmb`, `test_lensing`, `test_lognormal`, `test_sht`) | GLASS, healpy, CAMB, central FD | 39/39 passed |

### 2.2 Tail Fraction $f_{\rm tail}(\ell, z_{\max})$ and `dr1_cmbx` 56-Shell Closure Audit

CAMB Limber CMB lensing integrals agree with CAMB's full Boltzmann `PxP` to median $2.3 \times 10^{-4}$ (max $1.1 \times 10^{-3}$) across $\ell \in [50, 2048]$. The fraction of $\kappa_{\rm CMB}$ power residing at $z > z_{\max}$ remains large even for deep lightcones:

| $z_{\max}$ | $\ell = 30$ | $\ell = 100$ | $\ell = 300$ | $\ell = 1000$ | $\ell = 2000$ |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 51.9% | 74.8% | 83.3% | 82.1% | 76.1% |
| 2.0 | 25.6% | 47.3% | 59.5% | 61.7% | 54.5% |
| 3.0 (`v1`) | 15.2% | 31.4% | 42.2% | 47.1% | 41.4% |
| 4.0 | 10.1% | 22.2% | 31.3% | 37.1% | 32.7% |
| 6.0 (`dr1_cmbx`) | 5.5% | 12.9% | 19.5% | 24.7% | 22.2% |
| 10.0 | 2.4% | 6.1% | 10.0% | 13.8% | 12.4% |
| 20.0 | 0.7% | 2.0% | 3.6% | 5.2% | 4.9% |

![Tail power fraction vs z_max and 56-shell closure audit](../figures/tail_fraction_vs_zmax.png)

Replicating the `dr1_cmbx` 56-shell setup (`glass.distance_grid(cosmo, 0, 6.0, dx=150.0)` + `glass.linear_windows`, `ncorr=3`) exposes four subtleties:

1. **Accidental cancellation of two $\sim 0.5\text{–}0.7\%$ biases in the hard-split tail.**
   - `glass.linear_windows` terminates at $z_{\rm outer} = 6.301$ ($\chi = 8550\text{ Mpc}$), with its last triangular window peaking at $z_N = 5.941$ ($\chi = 8400\text{ Mpc}$) and tapering linearly to zero at $z_{\rm outer}$. Hard-splitting the tail kernel at $z_{\rm outer}$ omits the tapering half-shell $[z_N, z_{\rm outer}]$, creating a **$-0.5\%$ deficit** (brown dash-dot vs purple in the right panel above).
   - Simultaneously, `glass.ext.camb.matter_cls` calls CAMB `SplinedSourceWindow(source_type="counts")`, which computes CDM+baryon density $\delta_{cb}$ rather than total matter $\delta_{\rm tot}$. Multiplying $\delta_{cb}$ by total $\Omega_{m0}$ in `MultiPlaneConvergence` over-counts free-streaming massive neutrinos ($f_\nu = 0.00453$ for $\sum m_\nu = 0.06\text{ eV}$) by $(1 - f_\nu)^{-2} - 1 = +0.91\%$ on shell convergence power ($+0.6\text{–}0.7\%$ on the $\sim 75\%$ shell share of $C_\ell^{\kappa\kappa}$, green vs purple).
   - In `dr1_cmbx`'s `Ω_m` + hard-split recipe (red), those two errors cancel to $\sim 0.1\%$ over $\ell \in [300, 1000]$, while leaving $\kappa_{\rm CMB} \times \kappa_{\rm src}$ biased $+0.7\text{–}0.9\%$ high against CAMB Weyl lensing.
2. **Low-$\ell$ overshoot from `ncorr=3`.** Below $\ell \approx 40$, distant shell pairs $|i - j| > 3$ carry negative spherical-Bessel cross-correlations. Truncating at `ncorr=3` drops them and inflates $C_\ell^{\kappa\kappa,\rm shells}$ by $+1.4\%$ at $\ell=30$ and $+4.8\%$ at $\ell=15$ (red vs orange), causing $C_\ell^{\rm shells}$ alone to exceed $C_\ell^{\kappa\kappa,\rm full}$ for $\ell \le 18$.
3. **Outer grid overshoot.** `glass.distance_grid(cosmo, 0, 6.0, dx=150.0)` steps past $z=6.0$ to $z_{\rm outer} = 6.301$, so splitting a tail at literal $z=6.0$ instead of `zb[-1]` double-counts $[6.0, 6.301]$.
4. **Asymmetric pixel-window baking.** `dr1_cmbx` multiplies shell spectra and $C_\ell^{\rm tail}$ by $w_0(\ell)^2$ before `alm2map` while drawing $N_\ell$ without $w_0(\ell)^2$. `narcissus` keeps continuous fields unwindowed and places any harmonic transfer explicitly in `observe_cmb(..., response_ell=...)`.

### 2.3 Ensemble Validation (`nside = 512` and `1024`, 56 Shells to $z = 6$)

Ensembles of 56-shell correlated lognormal skies (`ncorr=3`, power-matched `tail_power_spectrum`, SPT/ACT-like $R_\ell$, top-hat $F_\ell$, and $N_\ell$) were run at `nside=512, lmax=1024` ($N = 24$, 9.7 s/realization) and `nside=1024, lmax=2048` ($N = 12$, 48.6 s/realization). Solved Gaussian shell spectra remained strictly positive definite at every multipole (`min_eig = 1.05e-8` at `lmax=1024`, `2.87e-9` at `lmax=2048`).

| Statistic (band-averaged, $\ell \ge 50$ or $100$) | `nside=512` ($N=24$) mean ($z_{\rm rms}$) | `nside=1024` ($N=12$) mean ($z_{\rm rms}$) |
|---|---:|---:|
| $\kappa_{\rm CMB}^{\rm shells}$ auto / Born trunc. theory | `0.9995` (`0.92`) | `0.9999` (`1.36`) |
| $\kappa_{\rm CMB}^{\rm shells+tail}$ auto / CAMB full `PxP` | `0.9992` (`0.77`) | `1.0002` (`1.18`) |
| Observed $\hat\kappa_{\rm obs}$ auto / $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$ | `0.9994` (`0.67`) | `1.0006` (`0.56`) |
| $\kappa_{\rm CMB} \times \delta_i$ ($z=0.33, 1.02, 2.53, 5.01$) / Born theory | `0.9981, 1.0002, 0.9996, 0.9915` (`0.86–1.29`) | `1.0072, 0.9968, 0.9985, 1.0078` (`0.73–1.67`) |
| Observed $\hat\kappa_{\rm obs} \times \delta(z=1.02)$ / $F_\ell R_\ell C_\ell^{\kappa\delta}$ | `0.9999` (`0.78`) | `1.0001` (`0.84`) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$ (Bins 0, 1, 2) / Born theory | `1.0014, 1.0004, 0.9999` (`0.94–1.08`) | `1.0001, 0.9997, 0.9997` (`0.89–1.14`) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$ (Bins 0, 1, 2) / CAMB `PxW` | `1.0008, 1.0066, 1.0089` (expected $+0.9\%$ `cb` offset) | `1.0043, 1.0080, 1.0089` (expected $+0.9\%$ `cb` offset) |
| Tail null $r_\ell$: $\kappa_{\rm tail} \times \{\kappa_{\rm shells}, \delta(z=1.02), \kappa_{\rm src,1}\}$ | `mean_r <= 0.0018` (`z_rms = 0.67–1.00`) | `mean_r <= 0.0019` (`z_rms = 0.79–1.19`) |

![Ensemble validation at nside=512](../figures/ensemble_cmb_spectra_nside512.png)

![Ensemble validation at nside=1024](../figures/ensemble_cmb_spectra_nside1024.png)

### 2.4 End-to-End Gradient Validation (`nside = 256`, `lmax = 512`)

We differentiated a masked $\hat\kappa_{\rm obs} \times (M_g \delta_g)$ bandpower ($\ell \in [100, 300]$, overlapping footprints $f_{\rm sky,\kappa}=0.346$, $f_{\rm sky,g}=0.322$, overlap $0.259$) end-to-end through `lognormal_shells` (implicit-diff solver + `iternorm` + `ducc0` SHTs) $\to$ `born_lensing` (shells + $z > z_{\max}$ tail) $\to$ `observe_cmb` ($R_\ell, F_\ell, M_\kappa, N_\ell$) $\to$ `map2alm` $\to$ `alm2cl` (`1.30 s` per `jax.value_and_grad` on 4 CPU cores):

| Parameter | Autodiff vs central FD max relative error |
|---|---:|
| Spectrum amplitude $A_{C_\ell}$ (scales matter $C_\ell$ and $C_\ell^{\rm tail}$) | `5.6e-12` ($\epsilon=10^{-5}$), `5.8e-11` ($\epsilon=10^{-6}$) |
| CMB response amplitude $A_R$ | `6.0e-12` ($\epsilon=10^{-5}$), `7.3e-11` ($\epsilon=10^{-6}$) |
| Matter latents $z_{\rm matter}$ (5 unit directions in $\mathbb{R}^{1.58\times 10^6}$) | `4.3e-9` to `5.0e-7` |
| CMB tail latents $z_{\rm tail}$ (5 unit directions in $\mathbb{R}^{2.63\times 10^5}$) | `4.0e-9` to `1.3e-7` |
| CMB recon noise latents $z_{\rm noise}$ (5 unit directions in $\mathbb{R}^{2.63\times 10^5}$) | `1.2e-8` to `5.2e-6` (max on $1.6\times 10^{-15}$ near-orthogonal dir, float64 floor) |

![Gradients of masked kappa_CMB x galaxy bandpower](../figures/cmb_x_gal_gradients.png)
