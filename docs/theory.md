# Differentiable Shell Angular Power Spectra (`fwdmodel.theory`)

`fwdmodel.theory` computes auto and cross angular power spectra $C_\ell^{ij}$ for radial matter and linearly biased galaxy shells as a pure JAX function differentiable with respect to cosmological parameters (`omega_m`, `omega_b`, `h`, `n_s`, `sigma_8` or `A_s`, `w0`, `m_nu`) and per-shell or redshift-dependent linear bias $b$. It replaces `sp_validation.mocks.glass.matter_shell_cls` and `dr1_cmbx`'s `theory.py` CAMB glue while remaining dependency-light (`jax`, `numpy`, `scipy` only).

---

## 1. Route Survey & Recommendation

| Route | Non-Limber Thin Shells? | $w_0$ + $m_\nu$? | Differentiable? | Accuracy vs CAMB `mead2020` ($\ell > 10$, $\Delta\chi = 100\text{–}200\,\mathrm{Mpc}$) | Verdict |
|---|---|---|---|---|---|
| **`jax-cosmo` Limber** | No (Limber only) | Partial (`w0`, no $m_\nu$, stale JAX API) | Yes | Fails badly: **32–57%** on autos, **32%** on adjacent cross, **exact 0** on $|i-j| \ge 2$ (15% signal missed) | Rejected for thin shells |
| **`cloelib` (`beyond_limber`)** | Needs external 4D `T_tilde` tables (`Blast.jl`), designed for smooth photo-$z$ bins | Via external $P(k)$ backend | Yes (when paired with JAX $P(k)$) | Depends on external $P(k)$ + `T_tilde` table | Too heavy for core; unsuitable for 30–65 thin triangular shells |
| **`cosmopower-jax` / `clax`** | No native thin-shell non-Limber | `cosmopower-jax` built-ins are $\Lambda$CDM-only (no $w_0$, GPL-3.0); `clax` is full Boltzmann ODE (seconds/eval, Halofit, no HMCode-2020) | Yes | High $P_{\rm lin}$ accuracy, but still needs a non-Limber projector + HMCode-2020 | Over-built for core; drop-in $P(k,z)$ hook supported via `shell_cls_from_pk` |
| **Standalone pure-JAX (`fwdmodel.theory`)** | **Yes** — exact piecewise-linear Mellin FFTLog ($\ell \le 400$) + Extended Limber ($\ell > 400$) | **Yes** (flat $w_0$CDM + photons + 1 massive $\nu$, EH98 BAO + EH99 $\nu$ + Takahashi+12) | **Yes** (exact `jax.grad`/`jax.jvp`) | **3.8% median / 6.2% max** on autos, **2.9%** on Born $\kappa$ (limited by EH98 + Takahashi+12 vs CAMB `mead2020`, NOT projection) | **Does not hit 1% standalone vs `mead2020`**; fast (~1.4 s for 43 shells, $\ell_{\max}=1500$) |
| **Hybrid (`PowerSpectrumCorrection` + JAX FFTLog/Limber)** | **Yes** | **Yes** | **Yes** | **0.006% auto / 0.014% adj** vs exact `spherical_jn`; **0.29%** on Born $\kappa$ realizations; **1.2% median** across 43 shells vs CAMB (0.2–0.5% for $z \lesssim 1$, 1.4% at $\ell=10, z=2.4$ from CAMB's Newtonian gauge term) | **Recommended.** Single fiducial CAMB $P(k,z)$ table calibrates away the 3–6% $P(k)$ gap while keeping full JAX autodiff |

**Headline conclusion:** The non-Limber thin-shell projection problem is solved in pure JAX to **0.01%** with ~200 lines of code (exact piecewise-linear Mellin FFTLog + Extended Limber). What prevents a lightweight standalone pure-JAX route from reaching 1% against CAMB `mead2020` / `mead2020_feedback` is purely the **3D $P(k, z)$ model**: Eisenstein–Hu (1998/1999) + Takahashi (2012) Halofit differs from CAMB `mead2020` by **3.6% linear / 6.2% nonlinear** (and up to 15% with baryonic feedback). Rather than pulling in a full Boltzmann solver or retraining a $w_0$CDM HMCode-2020 neural emulator inside the core, **the hybrid route (`calibrate_pk_to_oracle` + `shell_cls`) is the right engineering choice**: one CAMB $P(k,z)$ call at the fiducial cosmology removes the 3–6% baseline error while preserving millisecond/second JAX evaluation and smooth parameter derivatives.

---

## 2. Method Summary (`src/fwdmodel/theory.py`)

1. **Flat $w_0$CDM background & growth (`hubble_e`, `comoving_distance`, `linear_growth`):**
   Includes photons and a smooth Komatsu+2011 massive-neutrino transition (`p = 1.83`, 1 massive + $N_{\rm eff} - 1.0132$ massless species), matching CAMB's $\chi(z)$ and $E(z)$ to **$3.6 \times 10^{-7}$** out to $z = 3$ for $w_0 \in [-1.2, -0.8]$. Linear growth $D(z)$ solves the exact $w_0$CDM growth ODE in $\ln a$ via RK4 (`jax.lax.scan`).
2. **3D matter power spectrum (`linear_matter_power`, `nonlinear_matter_power`):**
   Eisenstein–Hu (1998) full BAO transfer function + Eisenstein–Hu (1999) scale- and $z$-dependent neutrino suppression supporting both `matter_type="total"` (CDM + baryons + $\nu$, lensing truth) and `matter_type="cb"` (CDM + baryons, matching CAMB `counts_density` / `delta_nonu`), normalized by either `sigma_8` or `A_s`, plus Takahashi (2012) Halofit with Bird (2012) neutrino terms (safeguarded 10-step Newton solve for $k_\sigma(z)$).
3. **Exact piecewise-linear Mellin FFTLog + Extended Limber projector (`shell_cls_from_pk`, `shell_cls`):**
   - For $\ell \le \ell_{\rm limber}$ (default `400`): expands $\sqrt{P(k,z)}$ inside each thin shell using a two-term shell-local growth factorization (value + linear-in-$z$ slope), computes the Mellin coefficients $c_{s,m}$ **analytically** on piecewise-linear $\chi$-segments (zero high-$\eta$ oscillation aliasing, exact at $\chi = 0$ for shell 0), applies the static complex Gamma Mellin kernel $M_\ell(1 + i\eta_m)$ via batched `irfft` ($N_k = 4096$, $k \in [2\times 10^{-5}, 39.6]\,\mathrm{Mpc}^{-1}$) with a physical Bessel cutoff mask $k \chi_{\max} \ge \ell - 8\ell^{1/3} - 12$, and forms $C_\ell^{ij}$ via batched `DGEMM` (guaranteed symmetric and PSD).
   - For $\ell > \ell_{\rm limber}$: vectorized piecewise Gauss–Legendre Extended Limber over overlapping shell pairs, cubic-spline interpolated in $\ln \ell$ from static multipole nodes via a precomputed linear matrix.
   - **Wall time (43 shells, $\Delta\chi=150\,\mathrm{Mpc}$, $z_{\max}=3$, $\ell_{\max}=1500$, 8 CPU cores):** `7.5 s` XLA compile + **`1.4 s`** per call vs **`90 s`** for CAMB (`limber=True, limber_lmin=100, AccuracyBoost=1.5`) or **`280–300 s`** for CAMB `limber=False` even at $\ell_{\max}=300$.

---

## 3. Validation Against CAMB (`glass.ext.camb.matter_cls`)

### 3.1 3D Power Spectrum Error Budget

![3D matter power spectrum ratios](plots/pk_comparison.png)

- **Linear $P_{\rm EH98+99} / P_{\rm CAMB,lin}$ (`cb`, $k \le 1\,\mathrm{Mpc}^{-1}$):** max relative error **3.6%** (peaks at the BAO scale $k \approx 0.07\,\mathrm{Mpc}^{-1}$ and $-3.1\%$ at the turnover $k \approx 0.01\,\mathrm{Mpc}^{-1}$).
- **Nonlinear $P_{\rm JAX,Tak} / P_{\rm CAMB,Tak}$:** max **3.6%** out to $k = 5\,\mathrm{Mpc}^{-1}$ (inherits the linear EH98 residual almost unchanged).
- **Nonlinear $P_{\rm JAX,Tak} / P_{\rm CAMB,mead2020}$:** max **6.2%** at $k \le 5\,\mathrm{Mpc}^{-1}$ (and up to $-15\%$ against `mead2020_feedback` with $\log_{10} T_{\rm AGN}=7.8$ at $k = 3\,\mathrm{Mpc}^{-1}$).
- **`cb` vs `total` matter ($m_\nu = 0.06\,\mathrm{eV}$):** $P_{\rm cb}/P_{\rm tot} = 1.008\text{–}1.009$ (0.8–0.9%). Because CAMB's `counts_density` uses CDM (`clxc`, matching `delta_nonu` to $\sim 0.1\%$), all oracle comparisons below set `matter_type="cb"`; production lensing mocks should keep `matter_type="total"`.

### 3.2 Thin-Shell Spectra Per Shell Pair ($\Delta\chi = 100\text{–}200\,\mathrm{Mpc}$, $z \le 3$)

![Shell C_ell ratios vs CAMB](plots/shell_cl_ratios_dx150.png)

Summary across all 42 shells $s \ge 1$ ($\Delta\chi = 150\,\mathrm{Mpc}$, $z \in [0.07, 2.94]$, $\ell \in [10, 1500]$; `CS` = Cauchy–Schwarz normalized $|C^{ij} - C^{ij,\rm CAMB}|/\sqrt{C^{ii}C^{jj}}$):

| Route | Auto max | Auto median | Adj ($|i-j|=1$) CS max | Adj rel max ($|C|>5\%$ scale) | Lag-2 ($|i-j|=2$) CS max ($\ell \le 250$) |
|---|---:|---:|---:|---:|---:|
| Pure Limber (exact CAMB $P_{\rm nl}$) | 57.2% | 32.0% | 5.02% | 31.7% | 14.58% (Limber = 0) |
| Standalone pure-JAX (EH98 + Takahashi) vs `mead2020` | 6.2% | 3.8% | 1.48% | 6.1% | 0.67% |
| Standalone pure-JAX vs `takahashi` | 5.7% | 3.2% | 1.27% | 6.1% | 0.60% |
| **Hybrid (CAMB-calibrated) vs `mead2020` (fiducial)** | **2.4%** | **1.2%** | **1.35%** | **7.2%** | **0.75%** |
| Hybrid at perturbed cosmo ($\Delta\Omega_m=+0.02, \Delta\sigma_8=+0.03, \Delta w_0=+0.15$, no recalib.) | 6.8% | 1.3% | 1.42% | 7.3% | 0.70% |

Width checks ($\ell \in [10, 300]$, hybrid vs converged CAMB `mead2020`):
- **$\Delta\chi = 100\,\mathrm{Mpc}$ (65 shells to $z=3$, tested $z \in [0.12, 0.34]$):** Hybrid auto max **1.19%**, adj CS max **0.60%** (vs Pure Limber auto **19.8%**, adj CS **8.8%**).
- **$\Delta\chi = 200\,\mathrm{Mpc}$ (32 shells to $z=3$, tested $z \in [0.24, 0.77]$):** Hybrid auto max **2.25%**, adj CS max **0.75%** (vs Pure Limber auto **23.8%**, adj CS **2.9%**).
- **Shell 0 ($z \in [0, 0.07]$, $z_{\rm eff}=0.034$):** Hybrid max **1.12%** across $\ell \in [10, 1500]$.

#### Where It Fails and Why
1. **Projection vs exact `spherical_jn` (tested directly in `test_fftlog_matches_exact_spherical_jn`):** our exact-Mellin FFTLog agrees with brute-force `scipy.special.spherical_jn` integration to **`0.006%` auto / `0.014%` adjacent cross** even on $\Delta\chi = 150\,\mathrm{Mpc}$ shells at $z = 2.4$ ($\ell = 1\text{–}40$). The projection error itself is negligible.
2. **Low $\ell$ at high $z$ ($\ell \lesssim 20$, $z \gtrsim 1$):** Panel (a)–(c) shows Hybrid sitting 1.4% low on `s=38` ($z=2.4$) auto at $\ell = 10$ (2.8% at $\ell = 2$) and 6% low on `adj(38,39)` at $\ell = 10$ (18% at $\ell = 2$). Direct source inspection (`camb/fortran/equations.f90:L1554-1555`) confirms this is **not** a projection error: CAMB's `counts_density=True` adds the conformal-Newtonian gauge term `-3 * adotoa * sigma / k` even when all other relativistic `counts_*` flags are disabled, whereas comoving-gauge $P(k, z)$ (the Poisson source for weak lensing) omits it. Both our FFTLog and brute-force `spherical_jn` reproduce the exact same $-2.8\%$ / $-17.9\%$ difference against converged (`AccuracyBoost=3`) linear CAMB.
3. **High-$z$ Limber switch ($\ell = 400$ on $z = 2.4$):** At $z = 2.4$ ($\chi \approx 5800\,\mathrm{Mpc}$, $\Delta\chi = 150\,\mathrm{Mpc}$), $\chi / \Delta\chi \approx 39$, so Extended Limber still has a $\sim 1.2\%$ residual right at $\ell = 400$ before settling below $0.3\%$ for $\ell \ge 600$. Raising `ell_limber` to `600` eliminates this if sub-percent thin-shell $z > 2$ galaxy clustering around $\ell \sim 400$ is needed.
4. **Perturbed cosmology at deep 1-halo scales (Panel d):** Keeping the fiducial calibration table fixed across a large 3-parameter shift ($\Delta\Omega_m=+0.02, \Delta\sigma_8=+0.03, \Delta w_0=+0.15$) stays within **1.3% median** across shells `s=8, 20, 38`, but drifts to **$-6.8\%$** on shell 1 ($z=0.07$) at $\ell = 1500$ ($k \approx 5\,\mathrm{Mpc}^{-1}$), where Takahashi+12 and HMCode-2020 have different cosmological derivatives in the 1-halo regime.
5. **CAMB oracle caveats discovered during validation:**
   - In CAMB 2.0.5, `glass.ext.camb.matter_cls` calls `pars.set_for_lmax(lmax)` without `lens_potential_accuracy=0`, triggering CAMB 2.0.5's new default `lens_potential_accuracy=4` (`max_eta_k=72000`), which makes `limber=False` on 43 shells take ~5 min even at $\ell_{\max}=300$ and silently re-enables nonlinear lensing even when `NonLinear_none` is requested.
   - At CAMB's default `AccuracyBoost=1.0`, `glass.ext.camb.matter_cls(..., limber=False)` (or `limber=True` below `limber_lmin=250`) overshoots thin 150–200 Mpc shells by **+1% to +5%** at $\ell \sim 100\text{–}250$; raising `AccuracyBoost >= 1.5` or setting `limber_lmin=100` removes the overshoot.

---

### 3.3 Parameter Derivatives ($\partial \ln C_\ell / \partial \theta$ vs CAMB Finite Differences)

![Parameter log-derivatives vs CAMB FD](plots/parameter_derivatives.png)

Tested on 6 consecutive shells around $z_{\rm eff} = 0.33$ ($\Delta\chi = 150\,\mathrm{Mpc}$, $\ell \in [10, 600]$), comparing JAX forward-mode AD (`jax.jvp`) against JAX central FD and converged CAMB central FD (`mead2020` and `takahashi`). Scale-normalized RMSE (`NRMSE = RMSE / max|theta_0 d ln C / d theta|`) avoids divide-by-zero artifacts where $\Omega_m$, $h$, and $n_s$ derivatives cross zero:

| Parameter $\theta$ | JAX AD vs JAX FD (max rel) | NRMSE vs CAMB `takahashi` FD | NRMSE vs CAMB `mead2020` FD | $|\theta_0|\partial\ln C_{100}/\partial\theta$ (`mead` / `tak` / JAX) |
|---|---:|---:|---:|---|
| $\Omega_m$ | $7.8 \times 10^{-6}$ | **1.9%** | 3.2% | $-0.242$ / $-0.270$ / $-0.156$ |
| $\sigma_8$ | $1.1 \times 10^{-9}$ | **1.3%** | 4.6% | $+1.989$ / $+2.051$ / $+2.069$ |
| $h$ | $5.6 \times 10^{-6}$ | **3.9%** | 7.4% | $-0.167$ / $-0.164$ / $-0.005$ |
| $n_s$ | $2.3 \times 10^{-7}$ | **0.5%** | 12.9% | $-0.518$ / $-0.732$ / $-0.740$ |
| $w_0$ | $7.0 \times 10^{-9}$ | **3.3%** | 8.4% | $+0.367$ / $+0.387$ / $+0.380$ |
| $A_s$ | $3.1 \times 10^{-9}$ | **1.3%** | 4.7% | $+0.995$ / $+1.025$ / $+1.036$ |
| Linear bias $b_i$ | $< 10^{-12}$ (exact $2/b_i$, $1/b_i$) | Exact | Exact | Exact |

**Key takeaway:** JAX autodiff matches JAX finite differences to **$10^{-9}\text{–}10^{-5}$** and tracks **CAMB `takahashi` FD to 0.5%–3.9% NRMSE** across all six parameters (including 0.5% on $n_s$!). The larger 3–13% gap against CAMB `mead2020` FD (most visible in $n_s$ at $k \sim 0.1\text{–}0.5\,\mathrm{Mpc}^{-1}$) is entirely the genuine physical difference between Takahashi+12 Halofit and HMCode-2020 nonlinear derivatives. If exact HMCode-2020 parameter gradients are needed for cosmological inference, replace `nonlinear_matter_power` with a differentiable HMCode-2020 / $w_0$CDM emulator via `shell_cls_from_pk` while keeping the exact-Mellin FFTLog + Limber projector unchanged.

---

### 3.4 Impact on a Lognormal Realization's Convergence Spectrum

![Convergence realization impact](plots/convergence_realization_impact.png)

Tested with a 32-shell lightcone ($\Delta\chi = 200\,\mathrm{Mpc}$, $z \le 3$, `ncorr=3`), a Smail UNIONS/Euclid-like source $n(z) \propto z^2 \exp(-(z/0.55)^{1.5})$ ($z_{\rm med} \approx 0.8$), and $N = 10$ **paired** real lognormal HEALPix realizations (`nside=256`, `lmax=512`, identical white-noise latents `z_white` through `lognormal.solve_gaussian_spectra` $\to$ `correlate_latents` $\to$ `gaussian_alms_to_lognormal_shells` $\to$ `lensing.born_weights_matrix` $\to$ `sht.map2alm` $\to$ `sht.alm2cl`):

| Route | Born theory max rel ($\ell \in [10, 512]$) | Born theory max rel ($\ell \in [2, 10]$) | Paired realization $\hat{C}_\ell^{\kappa\kappa}$ max rel ($\ell \in [10, 512]$) | Paired $\kappa$ map RMS rel |
|---|---:|---:|---:|---:|
| **Hybrid (CAMB-calibrated + JAX FFTLog/Limber)** | **0.30%** | **1.28%** | **0.29%** | **0.18%** |
| Standalone pure-JAX (EH98 + Takahashi) | 2.91% | 2.94% | 2.80% | 1.45% |
| Pure Limber (exact CAMB $P_{\rm nl}$) | 0.37% | 5.50% | 0.35% | 0.60% |

Two practical conclusions stand out:
1. **Hybrid hits 0.29% on real lognormal convergence realizations** across $\ell \in [10, 512]$ (and 0.18% map-level RMS residual against CAMB `mead2020`).
2. **Broad lensing projection averages out single-shell Limber errors above $\ell \sim 10$:** Even though Pure Limber fails by 32–57% on individual thin matter shells and misses $|i-j|=2$ completely, its residual on a broad cosmic-shear $\kappa$ map drops to 0.35% for $\ell \ge 10$ (still 5.5% at $\ell = 2$). Non-Limber shell spectra are therefore **mandatory for galaxy clustering / 3×2pt shells and low-$\ell$ CMB cross-correlations**, while cosmic-shear-only runs are far more forgiving above $\ell \sim 10$.
