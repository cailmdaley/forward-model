# CMB Lensing Convergence Plane & Observation Model (`fwdmodel.lensing` + `fwdmodel.cmb`)

Differentiable JAX implementation of the CMB lensing convergence plane at $z_* = 1090$ (Born projection of simulated matter shells plus an uncorrelated Gaussian $z > z_{\max}$ tail) and its survey observation model (harmonic signal response $R_\ell$, analysis filter $F_\ell$, spatial mask $M(\hat n)$, optional separate noise spatial envelope $M_n(\hat n)$, and reconstruction noise drawn from $N_\ell$ with an explicit PRNG key or real harmonic latents).

All functions are pure JAX with no internal RNG, composable under `jax.jit`, `jax.grad`, and `jax.vmap`, and carry no implicit HEALPix pixel windows.

---

## 1. What It Does

### Lightcone Born projection (`fwdmodel.lensing`)
- **`born_cmb_weights(z_eff, w_lens, chi, h_over_h0, chi_cmb, omega_m0, omega_k0=0.0)`**: returns the `(S,)` vector of exact Born lensing weights for a source plane at $\chi_{\rm CMB} = D_M(z_*)/D_H$,
  $$w_{{\rm CMB}, j} = \frac{3}{2}\,\Omega_{m0}\,\frac{x_j \, D_M(z_j, z_*)/D_H}{x_*}\,\frac{1 + z_j}{E_j}\,w_j, \qquad j = 0, \dots, S - 1,$$
  algebraically identical to advancing GLASS's three-term recurrence `MultiPlaneConvergence.add_plane(zeros, z_cmb)`.
- **`born_cmb_convergence(..., cl_cmb_full=None, shell_cls=None, ncorr=None, ncorr_full_below_ell=0, cl_tail=None, tail_latents=None, tail_key=None)`**: contracts `w_cmb` with `delta_shells` on either 1D HEALPix or 2D Gauss-Legendre (`GL`) maps. Passing `(cl_cmb_full, shell_cls)` adds an independent Gaussian $z > z_{\max}$ tail synthesized from the power-matched residual `cmb.tail_power_spectrum(cl_cmb_full, shell_cls, w_cmb, ncorr=ncorr, ncorr_full_below_ell=ncorr_full_below_ell)` using explicit `tail_latents` or `tail_key`, avoiding the $-0.5\%$ outer tapering half-shell deficit of a hard redshift split at $z_{\rm outer}$. An explicit `cl_tail` may be supplied instead.
- **`born_source_weights(...)`**, **`born_lensing(...)`**, and **`stream_born_lensing(...)`**: stacked and checkpointed streaming multi-plane Born projections returning a JAX pytree `BornLensingResult(kappa_shells, kappa_sources, kappa_cmb)`. Both `born_lensing` and `stream_born_lensing` accept `(cl_cmb_full, shell_cls, ncorr, ncorr_full_below_ell)` on both HEALPix and `GL` grids.
- **`flat_lcdm_background(z, omega_m0, omega_de0=None, omega_r0=0.0, n_quad=32)`**: integrates in $u = (1 + z)^{-1/2}$ so 32-point Gauss-Legendre quadrature remains smooth and accurate through recombination ($z_* = 1090$).

### Low-$\ell$ full-Cholesky hybrid shell correlation (`fwdmodel.lognormal`)
- **`solve_gaussian_spectra(..., ncorr=None, ncorr_full_below_ell=0)`**, **`correlate_latents(..., ncorr=None, ncorr_full_below_ell=0)`**, and **`lognormal_shells(..., ncorr=None, ncorr_full_below_ell=0)`**: when `ncorr` truncates distant shell pairs ($|i - j| > n_{\rm corr}$) and `ncorr_full_below_ell > 0` (e.g. `50`), multipoles $\ell < n_{\rm corr,full}$ retain all $(S, S)$ shell pairs via full Cholesky factorization while $\ell \ge n_{\rm corr,full}$ use banded `iternorm` of lag `ncorr`. Distant pairs are solved only on $\ell < n_{\rm corr,full}$, preserving negative low-$\ell$ spherical-Bessel cross-correlations across HEALPix, `GL`, `float64`, and `float32` paths with exact autodiff.

### Gaussian harmonic synthesis & observation model (`fwdmodel.cmb`)
- **`white_noise_latents(key, lmax, shape=())`**, **`gaussian_alm(cl, *, latents=None, key=None)`**, **`gaussian_map(cl, nside, ...)`**: explicit-latent / explicit-key isotropic Gaussian spherical harmonic draws with safe zero-mode derivatives (`grad = 0` where $C_\ell \le 0$).
- **`tail_power_spectrum(cl_full, cls_shells, w_cmb, *, ncorr=None, ncorr_full_below_ell=0)`**: computes the power-matched high-$z$ residual spectrum $C_\ell^{\rm tail} = \max(0, C_\ell^{\kappa\kappa,\rm full} - \mathbf{w}_{\rm CMB}^T \mathbf{C}_\ell^{\delta\delta,\rm eff} \mathbf{w}_{\rm CMB})$, masking `cls_shells` to match the retained shell pairs of `(ncorr, ncorr_full_below_ell)` so $C_\ell^{\rm shells} + C_\ell^{\rm tail} = C_\ell^{\kappa\kappa,\rm full}$ wherever $C_\ell^{\rm shells} \le C_\ell^{\kappa\kappa,\rm full}$.
- **`observe_cmb(kappa_cmb, *, response_ell, filter_ell, mask, noise_cl, noise_latents, key, noise_mask, input_is_alm)`**:
  - Shared spatial mask (`noise_mask=None`, single synthesis SHT):
    $$\hat\kappa_{\rm obs}(\hat n) = M(\hat n)\,\mathcal{Y}\!\left[F_\ell\!\left(R_\ell\,\kappa_{\ell m} + n_{\ell m}\right)\right](\hat n),$$
    giving full-sky auto-spectrum $F_\ell^2(R_\ell^2 C_\ell^{\kappa\kappa} + N_\ell)$ and cross-spectrum $F_\ell R_\ell C_\ell^{\kappa X}$.
  - Separate signal/noise spatial envelopes (`noise_mask` provided, e.g. SPT-3G $S B^6$ signal vs $S B^{4.69}$ noise or ACT local noise RMS):
    $$\hat\kappa_{\rm obs}(\hat n) = M(\hat n)\,\mathcal{Y}\!\left[F_\ell R_\ell\,\kappa_{\ell m}\right](\hat n) + M_n(\hat n)\,\mathcal{Y}\!\left[F_\ell\,n_{\ell m}\right](\hat n).$$

---

## 2. Validation Summary

All tests and validation ensembles ran on Narval compute nodes (`def-waerbeke_cpu`, `float64`, `ducc0` SHTs, CAMB `mead2020`, Planck-like cosmology $H_0 = 67.66$, $\Omega_b h^2 = 0.02242$, $\Omega_c h^2 = 0.11933$, $\sum m_\nu = 0.06\text{ eV}$, $A_s = 2.105 \times 10^{-9}$, $n_s = 0.9665$). Metrics are saved in `results/cmbkappa_validation.json` and reproduced by `benchmarks/validate_cmbkappa.py` and `pytest tests/`.

### 2.1 Deterministic Parity vs GLASS, GL Parity & Background Accuracy
| Check | Reference | Precision |
|---|---|---|
| `flat_lcdm_background(z=1090)` vs CAMB (with $\Omega_{r0}$) | CAMB background | $< 2 \times 10^{-4}$ rel. ($1.7 \times 10^{-12}$ quadrature convergence 32 vs 96 pts) |
| `born_cmb_convergence` vs `born_convergence` zero-plane recurrence ($\Omega_k \in \{0, \pm 0.02\}$) | Algebraic recurrence | $< 10^{-13}$ rel., $< 10^{-14}$ abs. |
| `born_cmb_convergence` vs GLASS `add_plane(zeros, 1090)` (56 shells, $\Delta\chi = 150\text{ Mpc}$, $z_{\max} = 6$) | `glass.MultiPlaneConvergence` | `2.79e-10` rel. RMS at `nside=512`; `2.77e-10` at `nside=1024` (CAMB `angular_diameter_distance2` spline difference) |
| `stream_born_lensing` (`GL`, `1.25×` oversample) vs HEALPix `pixel niter=1` (56 shells + power-matched tail) | Internal `C_ell` parity ($\ell \in [10, 0.9\ell_{\max}]$) | `1.32e-4` median rel. diff at `nside=512`; `1.28e-4` at `nside=1024` |
| `observe_cmb` shared-mask vs `noise_mask=mask` | Internal equivalence | $< 10^{-13}$ rel. |
| Full pytest suite (`tests/`) | GLASS, healpy, CAMB, central FD | 138/138 passed |

### 2.2 Tail Fraction $f_{\rm tail}(\ell, z_{\max})$ and 56-Shell Closure Audit

CAMB Limber CMB lensing integrals agree with CAMB's full Boltzmann `PxP` to median $2.3 \times 10^{-4}$ (max $1.1 \times 10^{-3}$) across $\ell \in [50, 2048]$. The fraction of $\kappa_{\rm CMB}$ power residing at $z > z_{\max}$ remains large even for deep lightcones:

| $z_{\max}$ | $\ell = 10$ | $\ell = 30$ | $\ell = 100$ | $\ell = 300$ | $\ell = 1000$ | $\ell = 2000$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 33.2% | 51.9% | 74.8% | 83.3% | 82.1% | 76.1% |
| 2.0 | 14.9% | 25.6% | 47.3% | 59.5% | 61.7% | 54.5% |
| 3.0 (`v1`) | 8.6% | 15.2% | 31.4% | 42.2% | 47.1% | 41.4% |
| 4.0 | 5.6% | 10.1% | 22.2% | 31.3% | 37.1% | 32.7% |
| 6.0 (`dr1_cmbx`) | 3.0% | 5.5% | 12.9% | 19.5% | 24.7% | 22.2% |
| 10.0 | 1.3% | 2.4% | 6.1% | 10.0% | 13.8% | 12.4% |
| 20.0 | 0.4% | 0.7% | 2.0% | 3.6% | 5.2% | 4.9% |

![Tail power fraction vs z_max and 56-shell closure audit](plots/tail_fraction_vs_zmax.png)

Auditing the 56-shell setup (`glass.distance_grid(cosmo, 0, 6.0, dx=150.0)` + `glass.linear_windows`, $z_{\rm outer} = 6.301$) clarifies four effects:

1. **Total-matter shell spectra (`target="delta_tot"`) remove the CDM + neutrino excess.**
   `glass.ext.camb.matter_cls` calls CAMB `SplinedSourceWindow(source_type="counts")`, which projects pure synchronous-gauge CDM overdensity $\delta_{\rm cdm}$ rather than total matter $\delta_{\rm tot}$ (see `docs/neutrino-cb-check.md`). Weighted by total $\Omega_{m0}$ in Born projection, raw `"counts"` shells carry a $+0.91\%$ neutrino free-streaming excess plus a redshift-growing CDM-vs-baryon lag (`+0.2–0.7%`), totaling $+1.0\%$ on $C_\ell^{\kappa\kappa,\rm shells}$. Using `lensing.camb_matter_shell_cls(..., target="delta_tot")` removes both biases identically.
2. **Power-matched residual tail (`cmb.tail_power_spectrum`) eliminates the hard-split deficit.**
   `glass.linear_windows` terminates at $z_{\rm outer} = 6.301$ ($\chi = 8550\text{ Mpc}$), with its last triangular window peaking at $z_N = 5.941$ ($\chi = 8400\text{ Mpc}$) and tapering linearly to zero at $z_{\rm outer}$. A hard redshift split at $z_{\rm outer}$ omits that tapering half-shell ($-0.5\%$ on $C_\ell^{\kappa\kappa}$, leaving `hard_split_tot_hyb_ratio = 0.990–0.993` over $\ell \in [100, 2000]$ alongside finite-shell smoothing). Passing `(cl_cmb_full, shell_cls)` to `born_cmb_convergence` / `born_lensing` / `stream_born_lensing` uses `cmb.tail_power_spectrum`, yielding exact `1.00000` analytic closure against CAMB `PxP` across all $\ell \in [12, 2048]$.
3. **Low-$\ell$ hybrid Cholesky (`ncorr_full_below_ell = 50`) eliminates the `ncorr = 3` overshoot.**
   With pure `ncorr = 3`, dropping negative distant-shell ($|i - j| > 3$) spherical-Bessel cross-correlations inflates $C_\ell^{\kappa\kappa,\rm shells} / C_\ell^{\kappa\kappa,\rm CAMB}$ to `1.0616` at $\ell = 10$, `1.0359` at $\ell = 12$, `1.0104` at $\ell = 15$, and `0.9577` at $\ell = 30$, forcing shells alone above CAMB `PxP` through $\ell \le 17$. Enabling `ncorr_full_below_ell = 50` matches all-pairs (`ncorr=None`) Born shells to 5 digits across $\ell < 50$ (`1.0086` at $\ell = 10$, `0.9970` at $\ell = 12$, `0.9848` at $\ell = 15$, `0.9712` at $\ell = 20$, `0.9529` at $\ell = 30$), so `shells + tail` closes to `1.00000` for all $\ell \ge 12$. The residual `+0.86%` at $\ell = 10$ (`+0.23%` at $\ell = 11$) is present identically for all-pairs (`ncorr=None`), non-Limber CAMB windows (`limber_windows=False`), and continuously integrated `w_cmb`: it reflects the intrinsic low-$\ell$ difference between Born projection of synchronous-gauge $\delta_{\rm tot}$ and CAMB's Weyl potential `PxP` at horizon scales, not shell-correlation truncation.
4. **No implicit pixel-window baking.** `fwdmodel` keeps continuous fields unwindowed and places any harmonic transfer explicitly in `observe_cmb(..., response_ell=...)`.

### 2.3 Ensemble Validation (`nside = 512` and `1024`, 56 Shells to $z = 6$)

Ensembles of 56-shell correlated lognormal skies (`delta_tot`, `ncorr=3`, `ncorr_full_below_ell=50`, power-matched `tail_power_spectrum` via `stream_born_lensing`, SPT/ACT-like $R_\ell$, top-hat $F_\ell$, and $N_\ell$) ran at `nside=512, lmax=1024` ($N = 24$, `5.81 s/realization`, `19.7 s` spectrum solve) and `nside=1024, lmax=2048` ($N = 16$, `22.3 s/realization`, `58.4 s` spectrum solve) on 8 Narval CPU cores. Solved Gaussian shell spectra remain strictly positive definite at every multipole without regularization (`min_eig = 9.40e-8` on $\ell \in [1, 49]$ and `2.82e-9` on $\ell \in [50, 2048]$ at `lmax = 2048`).

Table values below are $(2\ell + 1)$-weighted band averages across $\ell \in [10, \ell_{\max}]$ ($\ell \in [30, 0.85\ell_{\max}]$ for filtered $\hat\kappa_{\rm obs}$):

| Statistic | `nside=512` ($N=24$) ratio ± SE ($z$) | `nside=1024` ($N=16$) ratio ± SE ($z$) |
|---|---:|---:|
| $\kappa_{\rm CMB}^{\rm shells}$ auto / Born hybrid theory ($\ell \in [10, \ell_{\max}]$) | `0.99948 ± 0.00038` (`-1.35σ`) | `0.99966 ± 0.00030` (`-1.12σ`) |
| $\kappa_{\rm CMB}^{\rm shells+tail}$ auto / CAMB full `PxP` ($\ell \in [10, \ell_{\max}]$) | `0.99941 ± 0.00046` (`-1.28σ`) | `0.99955 ± 0.00020` (`-2.25σ`) |
| $\kappa_{\rm CMB}^{\rm shells+tail}$ auto / CAMB full `PxP` ($\ell \in [10, 50]$) | `0.99750 ± 0.00571` (`-0.44σ`) | `1.00373 ± 0.00576` (`+0.65σ`) |
| Observed $\hat\kappa_{\rm obs}$ auto / $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$ | `0.99940 ± 0.00038` (`-1.59σ`) | `0.99993 ± 0.00021` (`-0.36σ`) |
| $\kappa_{\rm CMB} \times \delta_i$ ($z=0.33, 1.02, 2.53, 5.01$) / CAMB `PxW` | `1.0017, 0.9981, 0.9957, 1.0007` | `1.0006, 0.9970, 0.9994, 1.0004` |
| Observed $\hat\kappa_{\rm obs} \times \delta(z=1.02)$ / $F_\ell R_\ell C_\ell^{\kappa\delta}$ | `0.99700 ± 0.00344` (`-0.87σ`) | `1.00584 ± 0.00282` (`+2.07σ`) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$ (Bins 0, 1, 2) / discrete Born theory | `0.99957, 0.99950, 0.99956` (`-0.3 to -0.6σ`) | `0.99989, 0.99991, 0.99975` (`-0.1 to -0.4σ`) |
| $\kappa_{\rm CMB} \times \kappa_{\rm src}$ (Bins 0, 1, 2) / CAMB `PxW` | `0.99212, 0.99657, 0.99789` | `0.99297, 0.99757, 0.99866` |
| Tail null $r_\ell$: $\kappa_{\rm tail} \times \{\kappa_{\rm shells}, \delta(z=1.02), \kappa_{\rm src,1}\}$ | `|mean_r| <= 0.0028` (`z_rms = 0.87–1.07`) | `|mean_r| <= 0.0026` (`z_rms = 0.87–1.37`) |

**Note on $\kappa_{\rm CMB} \times \kappa_{\rm src}$ vs continuum CAMB `PxW`:** Against the mocks' exact discrete Born theory, all three source bins match unity to $< 0.05\%$ (`0.99989, 0.99991, 0.99975` at `nside=1024`). Against continuum CAMB `PxW`, Bin 2 ($z \sim 1.65$) matches within `0.13%` (`0.99866 ± 0.00060`), while Bin 1 ($z \sim 0.95$) sits at `-0.24%` (`0.99757 ± 0.00088`) and Bin 0 ($z \sim 0.45$) at `-0.70%` (`0.99297 ± 0.00136`). This matches the exact analytic discrete-Born / CAMB `PxW` ratio (`0.9915–0.9939` for Bin 0, `0.9967–0.9984` for Bin 1, `0.9981–0.9991` for Bin 2 over $\ell \in [100, 2000]$) and arises from two finite-shell discretization effects at $\Delta\chi = 150\text{ Mpc}$: radial smoothing across 150 Mpc shells (largest at low $z$ where $\Delta\chi/\chi \approx 9\%$) and GLASS's strictly lower-triangular `born_weights_matrix` dropping intra-shell self-lensing across the $1 - \chi/\chi_s$ kink (accounting for $\sim 0.5\%$ of Bin 0's deficit; see truncated-support quadrature in `fwdmodel.lensing`).

![Ensemble validation at nside=512](plots/ensemble_cmb_spectra_nside512.png)

![Ensemble validation at nside=1024](plots/ensemble_cmb_spectra_nside1024.png)

### 2.4 End-to-End Gradient Validation (`nside = 256`, `lmax = 512`)

We differentiated a masked $\hat\kappa_{\rm obs} \times (M_g \delta_g)$ bandpower ($\ell \in [100, 300]$, overlapping footprints $f_{\rm sky,\kappa}=0.346$, $f_{\rm sky,g}=0.322$, overlap $0.259$, `delta_tot`, `ncorr=3`, `ncorr_full_below_ell=50`, power-matched residual tail) end-to-end through `lognormal_shells` $\to$ `born_lensing` $\to$ `observe_cmb` ($R_\ell, F_\ell, M_\kappa, N_\ell$) $\to$ `map2alm` $\to$ `alm2cl` (`1.68 s` per `jax.value_and_grad` on 8 CPU cores):

| Parameter | Autodiff vs central FD max relative error |
|---|---:|
| Spectrum amplitude $A_{C_\ell}$ (scales matter $C_\ell$ and $C_\ell^{\rm full}$) | `5.2e-12` ($\epsilon=10^{-5}$), `7.6e-11` ($\epsilon=10^{-6}$) |
| CMB response amplitude $A_R$ | `6.7e-12` ($\epsilon=10^{-5}$), `8.6e-11` ($\epsilon=10^{-6}$) |
| Matter latents $z_{\rm matter}$ (5 unit directions in $\mathbb{R}^{1.58\times 10^6}$) | `3.7e-8` to `6.0e-7` |
| CMB tail latents $z_{\rm tail}$ (5 unit directions in $\mathbb{R}^{2.63\times 10^5}$) | `2.7e-9` to `3.1e-8` |
| CMB recon noise latents $z_{\rm noise}$ (5 unit directions in $\mathbb{R}^{2.63\times 10^5}$) | `1.4e-8` to `2.7e-5` (max on $2.0\times 10^{-15}$ near-orthogonal dir, float64 floor) |

![Gradients of masked kappa_CMB x galaxy bandpower](plots/cmb_x_gal_gradients.png)
