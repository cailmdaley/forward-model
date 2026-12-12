# Differentiable Shell Angular Power Spectra (`narcissus.theory`)

`narcissus.theory` computes auto and cross angular power spectra $C_\ell^{ij}$ for radial matter and linearly biased galaxy shells as a pure JAX function differentiable with respect to cosmological parameters (`omega_m`, `omega_b`, `h`, `n_s`, `sigma_8` or `A_s`, `w0`, `m_nu`, `log10_T_AGN`) and per-shell or redshift-dependent linear bias $b$. It replaces `sp_validation.mocks.glass.matter_shell_cls` and `dr1_cmbx`'s `theory.py` CAMB glue while keeping our exact-Mellin FFTLog + Extended Limber shell projector (`shell_cls_from_pk`) decoupled from the 3D $P(k, z)$ source.

---

## 1. Route Survey & Recommendation

| Route | Non-Limber Thin Shells? | $w_0$ + $m_\nu$ + Feedback? | Differentiable under `jit`? | Accuracy vs CAMB `mead2020` ($\ell > 10$, $\Delta\chi = 150\,\mathrm{Mpc}$) | Verdict |
|---|---|---|---|---|---|
| **`jax-cosmo` Limber** | No (Limber only) | Partial (`w0`, no $m_\nu$, stale JAX API) | Yes | Fails badly: **32–57%** on autos, **32%** on adjacent cross, **exact 0** on $|i-j| \ge 2$ (15% signal missed) | Rejected for thin shells |
| **`cloelib` (`beyond_limber`)** | Needs external 4D `T_tilde` tables (`Blast.jl`), designed for smooth photo-$z$ bins | Via external $P(k)$ backend | Yes (when paired with JAX $P(k)$) | Depends on external $P(k)$ + `T_tilde` table | Unsuitable for 30–65 thin triangular shells |
| **Standalone pure-JAX (`shell_cls`)** | **Yes** — exact piecewise-linear Mellin FFTLog ($\ell \le 400$) + Extended Limber ($\ell > 400$) | `w0` + `m_nu` (no baryonic feedback; EH98+99 + Takahashi+12) | **Yes** (`jax.grad`/`jax.jvp`) | **3.8% median / 6.2% max** on autos, **2.9%** on Born $\kappa$ (limited by EH98 + Takahashi+12 vs `mead2020`) | Zero external deps; does not hit 1% vs `mead2020` |
| **Hybrid (`calibrate_pk_to_oracle` + `shell_cls`)** | **Yes** | `w0` + `m_nu` (fiducial feedback only) | **Yes** | Fiducial: **1.2% median / 2.3% max** auto (**0.29%** Born $\kappa$); Perturbed ($\Delta\Omega_m=+0.02, \Delta\sigma_8=+0.03, \Delta w_0=+0.15$): drifts to **3.6% med / 8.4% max**; gradients 3.2–12.9% NRMSE vs `mead2020` FD | Good fallback when `cloelib` is unavailable |
| **`cloelib@cmbx` (`make_cloelib_pk`) + `shell_cls_from_pk`** | **Yes** (our projector) | **Yes** — `w0`, traced `m_nu`, `log10_T_AGN`, `total` & `cb`, linear/Halofit/`mead2020`/`mead2020_feedback` | **Yes** (all 8 params + bias under `jax.jit`) | **0.18%** 3D $P(k,z)$ (no CAMB calib); Fiducial: **1.19% med / 2.34% max** auto; Perturbed: **1.22% med / 2.21% max** auto; gradients **0.08%–1.26%** NRMSE vs CAMB `mead2020` FD | **Recommended primary source** — mocks and CLOE likelihood share one theory code |

**Headline conclusion:** Our pure-JAX exact-Mellin FFTLog + Extended Limber projector (`shell_cls_from_pk`) solves the thin-shell non-Limber projection to **0.01%**. Pairing it with `make_cloelib_pk` (backed by Cail's `cailmdaley/cloelib@cmbx` fork) brings mocks and the CLOE likelihood onto a single theory backend: zero CAMB calibration is needed, 3D $P(k, z)$ matches CAMB to **0.18%** across fiducial and perturbed $w_0$CDM cosmologies, parameter gradients match CAMB `mead2020` / `mead2020_feedback` finite differences to **0.08%–1.26% NRMSE**, and the neural-network table adds only **2–7 ms** to a **1.36 s** 43-shell evaluation.

---

## 2. Method & `matter_type` Convention (`src/narcissus/theory.py`)

### 2.1 `matter_type`: Total Matter (`"total"`) vs CDM + Baryons (`"cb"`)

Every $P(k, z)$ source (`make_cloelib_pk`, `CloelibPowerSpectrum`, `linear_matter_power`, `nonlinear_matter_power`, `calibrate_pk_to_oracle`, and `shell_cls`) exposes `matter_type: str = "total"` explicitly and validates `matter_type in ("total", "cb")`:

- **`matter_type="total"` (default — required for weak lensing / convergence mocks):** Total matter $\delta_m = (1 - f_\nu)\delta_{cb} + f_\nu \delta_\nu$, which sources the gravitational potential $\Phi$ via Poisson's equation and therefore governs Born convergence $\kappa$ and cosmic shear $\gamma$.
- **`matter_type="cb"`:** Cold dark matter + baryons $\delta_{cb}$ (`delta_nonu`), used for galaxy clustering and for apples-to-apples validation against `glass.ext.camb.matter_cls`, whose `counts_density=True` uses CDM (`clxc`, matching `delta_nonu` to $\sim 0.1\%$). For $m_\nu = 0.06\,\mathrm{eV}$, $P_{cb} / P_{\rm tot} \approx 1.0046$ at $k = 0.01\,\mathrm{Mpc}^{-1}$ (below $k_{\rm fs}$) and $1.008\text{–}1.009$ for $k \ge 0.05\,\mathrm{Mpc}^{-1}$.

### 2.2 Core Projector & $P(k, z)$ Sources

1. **Flat $w_0$CDM background & growth (`hubble_e`, `comoving_distance`, `linear_growth`):**
   Includes photons and a smooth Komatsu+2011 massive-neutrino transition (`p = 1.83`, 1 massive + $N_{\rm eff} - 1.0132$ massless species), matching CAMB's $\chi(z)$ and $E(z)$ to **$3.6 \times 10^{-7}$** out to $z = 3$ for $w_0 \in [-1.2, -0.8]$.
2. **Exact piecewise-linear Mellin FFTLog + Extended Limber projector (`shell_cls_from_pk`):**
   - For $\ell \le \ell_{\rm limber}$ (default `400`): expands $\sqrt{P(k,z)}$ inside each thin shell using a two-term shell-local growth factorization (value + linear-in-$z$ slope), computes Mellin coefficients $c_{s,m}$ **analytically** on piecewise-linear $\chi$-segments (zero high-$\eta$ oscillation aliasing, exact at $\chi = 0$ for shell 0), applies the static complex Gamma Mellin kernel $M_\ell(1 + i\eta_m)$ via batched `irfft` ($N_k = 4096$, $k \in [2\times 10^{-5}, 39.6]\,\mathrm{Mpc}^{-1}$) with physical Bessel cutoff $k \chi_{\max} \ge \ell - 8\ell^{1/3} - 12$, and forms $C_\ell^{ij}$ via batched `DGEMM` (symmetric, PSD).
   - For $\ell > \ell_{\rm limber}$: vectorized piecewise Gauss–Legendre Extended Limber over overlapping shell pairs, cubic-spline interpolated in $\ln\ell$ via a static linear matrix.
3. **`cloelib@cmbx` $P(k, z)$ source (`make_cloelib_pk` / `CloelibPowerSpectrum`):**
   ```python
   pk_fn = theory.make_cloelib_pk(
       z_max=3.2,
       nonlinear_model="mead2020_feedback",  # "mead2020_feedback" | "mead2020" | "halofit" | "linear"
       matter_type="total",                  # "total" (lensing default) | "cb" (clustering / CAMB oracle)
       model="wcdm",                         # "wcdm" (traced w0 & m_nu) | "lcdm"
       log10_T_AGN=7.8,                      # overridden by cosmo.log10_T_AGN when set
       n_mnu=1,                              # 0, 1, 2, or 3
   )
   cls = theory.shell_cls_from_pk(cosmo, windows, lmax=1500, pk_fn=pk_fn)
   ```
   - Wraps `cloelib.cosmology.cosmopower_jax_cosmology` (`CosmoPowerJAXwCDMPerturbations` / `CosmoPowerJAXLCDMPerturbations`, covering Euclid DR1 CosmoPower-JAX linear, `mead2020_feedback`, and Halofit emulators on $k \in [10^{-5}, 49.2]\,\mathrm{Mpc}^{-1}$, extended to $500\,\mathrm{Mpc}^{-1}$), plus `cloelib.cosmology.hmcode2020_feedback_jax.FeedbackResponse` to strip baryonic feedback for dark-matter-only `"mead2020"` (with optional `correction_reference` CAMB correction).
   - Projects `ln P` onto a uniform `(z, ln k)` table (`48 x 800`) via `cloelib.cosmology.cosmopower_jax_traced.spline_matrix` and evaluates arbitrary 1D/2D `(k, z)` queries with 4-point Lagrange interpolation (`lagrange4`) and power-law edge continuation.
   - Supports both `A_s` and `sigma_8` normalization (differentiably inverting `sigma_8 -> A_s` via `cloelib`'s `sigma8_0()` emulator).
4. **Built-in pure-JAX & hybrid fallback (`linear_matter_power`, `nonlinear_matter_power`, `calibrate_pk_to_oracle`, `shell_cls`):**
   Eisenstein–Hu (1998/1999) + Takahashi (2012) Halofit + Bird (2012) $\nu$, with optional fiducial CAMB `PowerSpectrumCorrection`.

---

## 3. `cloelib@cmbx` Validation: Accuracy, Gradients, Speed & Blockers

![cloelib@cmbx vs Hybrid and CAMB](../figures/cloelib_vs_hybrid.png)

### 3.1 3D $P(k, z)$ Accuracy vs CAMB (`delta_tot`, $k \in [10^{-4}, 5]\,\mathrm{Mpc}^{-1}$, $z \in [0, 3]$, zero calibration)

| Cosmology | CAMB DE model | `cloelib` `mead2020_feedback` max rel | `cloelib` `mead2020` (via `FeedbackResponse`) max rel |
|---|---|---:|---:|
| Fiducial $\Lambda$CDM ($w_0=-1, m_\nu=0.06\,\mathrm{eV}$) | PPF | **0.175%** | **0.182%** |
| $w_0 = -0.85, m_\nu = 0.06\,\mathrm{eV}$ | PPF | **0.171%** | **0.613%** |
| $w_0 = -0.85, m_\nu = 0.06\,\mathrm{eV}$ | Fluid (`cs2=1`) | 3.05% @ $k=10^{-4}$ (**0.171%** for $k \ge 10^{-3}$) | 3.05% @ $k=10^{-4}$ (**0.613%** for $k \ge 10^{-3}$) |
| $m_\nu = 0.12\,\mathrm{eV}$ | PPF | **0.200%** | **0.201%** |
| Perturbed ($\Delta\Omega_m=+0.02, \Delta\sigma_8=+0.03, \Delta w_0=+0.15$) | PPF | **0.209%** | **0.802%** |

Fiducial `linear` max error is **0.115%**, and `halofit` vs CAMB `takahashi` is **0.350%**. The small `0.6–0.8%` residual of dark-matter-only `mead2020` at $w_0 = -0.85$ (`z=2, k=5`) comes from `cloelib`'s `FeedbackResponse.growth` assuming flat $\Lambda$CDM growth (`w0=-1`), whereas `mead2020_feedback` uses the $w$CDM network directly (`0.17–0.21%`).

### 3.2 Thin-Shell $C_\ell^{ij}$ Accuracy ($\Delta\chi = 150\,\mathrm{Mpc}$, 43 shells to $z = 3$, $\ell \in [10, 1500]$)

All oracle checks use `matter_type="cb"` to match CAMB `counts_density`:

| Route | Auto max | Auto median | Adj ($|i-j|=1$) CS max | Lag-2 ($|i-j|=2$) CS max ($\ell \le 250$) |
|---|---:|---:|---:|---:|
| Hybrid (fiducial CAMB calib) vs CAMB `mead2020` (fid) | 2.30% | 1.19% | 1.33% | 0.76% |
| **`cloelib@cmbx` `mead2020` (no calib) vs CAMB `mead2020` (fid)** | **2.34%** | **1.19%** | **1.33%** | **0.76%** |
| **`cloelib@cmbx` `mead2020_feedback` vs CAMB `mead2020_feedback` (fid)** | **2.45%** | **1.22%** | **1.36%** | **0.75%** |
| Hybrid (fixed fid calib) vs CAMB `mead2020` (perturbed, PPF) | 8.40% | 3.55% | 1.85% | 0.40% |
| **`cloelib@cmbx` `mead2020` (no calib) vs CAMB `mead2020` (perturbed, PPF)** | **2.21%** | **1.22%** | **1.26%** | **0.72%** |

At fiducial cosmology, uncalibrated `cloelib@cmbx` is indistinguishable from the CAMB-calibrated hybrid (remaining ~1–2% at $\ell \sim 10, z=2.4$ and $\ell=400, z=2.4$ is CAMB's conformal-Newtonian gauge term and the Limber switch, not $P(k,z)$). Away from fiducial cosmology, `cloelib@cmbx` stays flat at **1.22% median / 2.21% max** while the fixed-calibration hybrid drifts to **8.40% max**.

### 3.3 Gradients Under `jax.jit` & Parameter Derivatives vs CAMB FD

Gradients flow cleanly under `jax.jit` (`jax.grad` and `jax.jvp`) through `make_cloelib_pk` + `shell_cls_from_pk` for **all 8 cosmological/baryonic parameters and linear bias**, tested on 6 shells around $z_{\rm eff} = 0.33$ ($\ell \in [10, 600]$):

| Parameter $\theta$ | Model | `cloelib` AD vs JAX FD (max rel) | **`cloelib` AD NRMSE vs CAMB FD** | Prior Hybrid (Takahashi) NRMSE vs CAMB `mead2020` FD |
|---|---|---:|---:|---:|
| $\Omega_m$ | `mead2020` | $4.7 \times 10^{-7}$ | **0.56%** | 3.2% |
| $\sigma_8$ | `mead2020` | $1.1 \times 10^{-10}$ | **0.08%** | 4.6% |
| $h$ | `mead2020` | $6.3 \times 10^{-6}$ | **1.26%** | 7.4% |
| $n_s$ | `mead2020` | $1.7 \times 10^{-7}$ | **0.20%** | 12.9% |
| $w_0$ | `mead2020` | $2.8 \times 10^{-9}$ | **1.11%** | 8.4% |
| $A_s$ | `mead2020` | $2.1 \times 10^{-10}$ | **0.09%** | 4.7% |
| $m_\nu$ | `mead2020` | $2.7 \times 10^{-8}$ | **0.49%** | — |
| $\log_{10} T_{\rm AGN}$ | `mead2020_feedback` | $2.7 \times 10^{-7}$ | **0.34%** | — |

### 3.4 Cost Per Call Under `jax.jit` (8 CPU Cores, Narval)

| Operation | Compile | Runtime |
|---|---:|---:|
| Isolated `cloelib` $P(k,z)$ table (`48 z x 800 k`, `mead2020_feedback`, f64 / f32) | 0.29 s / 0.28 s | **2.62 ms** / **1.82 ms** |
| Isolated `cloelib` $P(k,z)$ table (`48 z x 800 k`, `mead2020` + `FeedbackResponse`, f64 / f32) | 1.60 s / 1.63 s | **7.33 ms** / **6.10 ms** |
| Full 43 shells, $\ell_{\max}=1500$ (`cloelib` `mead2020`, f64 / f32) | 6.90 s / 6.61 s | **1.36 s** / **1.36 s** |
| Full 43 shells, $\ell_{\max}=1500$ (`cloelib` `mead2020_feedback`, f64 / f32) | 3.99 s / 4.16 s | **2.20 s** / **2.18 s** |
| Full 43 shells, $\ell_{\max}=1500$ **`jax.value_and_grad`** (`cloelib` `mead2020_feedback`, f64) | 8.88 s | **1.65 s** |
| Hybrid CAMB-calibrated (43 shells, $\ell_{\max}=1500$) | 1.38 s | **1.38 s** |
| CAMB oracle (`AccuracyBoost=1.5, limber_lmin=100`, 43 shells, $\ell_{\max}=1500$) | — | **90–107 s** |

Over 99% of a 43-shell `shell_cls_from_pk` evaluation is the FFTLog/Limber projection; `cloelib`'s emulator table is negligible (`2–7 ms`).

### 3.5 `cloelib@cmbx` Blockers & Packaging Issues Found

1. **`pyproject.toml` runtime dependencies break normal `pip install` on Alliance clusters:** `cloelib@cmbx` lists dev/profiling/unused packages (`ty==0.0.99`, `pytest-cov`, `pyinstrument`, `cosmolib`) in `[project].dependencies`. Installing without `--no-deps` fails trying to build `ty==0.0.99` from source (requires Rust/`maturin`). Workaround: install `hatchling`/`hatch-vcs` from the Alliance wheelhouse (`--no-index`), `interpax` and `cosmopower-jax` (and its pure-Python dep `jaxkd`) from PyPI on the login node, then `pip install --no-deps --no-build-isolation git+https://github.com/cailmdaley/cloelib.git@cmbx`.
2. **Offline compute nodes vs runtime `.npz` downloads:** `cloelib.cosmology.cosmopower_jax_cosmology.emulator_data()` downloads `.npz` files from GitHub (`cosmopower-organization/Euclid-DR1-matter-emulators`) on first use via `urllib.request.urlretrieve`. On clusters with offline compute nodes, the needed `.npz` files must be pre-cached in `cloelib/cosmology/emulator-data-jax/` from the login node.
3. **`TracedBackground` / `TracedNonLinearPerturbations` limitations (why `CloelibPowerSpectrum` wraps `CosmoPowerJAX*Perturbations` + `FeedbackResponse` directly):**
   - `TracedBackground` hardcodes flat $\Lambda$CDM (`ValueError` on `w0 != -1`) and calls `float(mnu)` (blocking `jax.grad` w.r.t. `m_nu`).
   - `TracedNonLinearPerturbations` hardcodes `CosmoPowerJAXLCDMPerturbations`, never exposes `matter_power_spectrum_cb` (`cb`), and `TracedLinearPerturbations.matter_power_spectrum` raises `NotImplementedError`.
   - `hmcode2020_feedback_jax.FeedbackResponse.growth` hardcodes flat $\Lambda$CDM $E(a)$ (causing the mild `0.6–0.8%` residual for dark-matter-only `mead2020` at $w_0 = -0.85, z=2, k=5$).
   - `load_pk_emulator` / `load_sigma_emulator` in `cosmopower_jax_cosmology.py` are uncached, so repeated eager (unjitted) calls re-read `.npz` files from disk (under `jax.jit` the weights are baked into XLA constants at compile time).

---

## 4. Baseline Pure-JAX / Hybrid Validation & Convergence Map Impact

### 4.1 3D Power Spectrum Error Budget (Standalone Pure-JAX vs CAMB)

![3D matter power spectrum ratios](../figures/pk_comparison.png)

- **Linear $P_{\rm EH98+99} / P_{\rm CAMB,lin}$ (`cb`, $k \le 1\,\mathrm{Mpc}^{-1}$):** max relative error **3.6%** (BAO peak and turnover).
- **Nonlinear $P_{\rm JAX,Tak} / P_{\rm CAMB,Tak}$:** max **3.6%** out to $k = 5\,\mathrm{Mpc}^{-1}$.
- **Nonlinear $P_{\rm JAX,Tak} / P_{\rm CAMB,mead2020}$:** max **6.2%** at $k \le 5\,\mathrm{Mpc}^{-1}$ (up to $-15\%$ vs `mead2020_feedback`).

### 4.2 Thin-Shell Spectra Across Routes ($\Delta\chi = 100\text{–}200\,\mathrm{Mpc}$, $z \le 3$)

![Shell C_ell ratios vs CAMB](../figures/shell_cl_ratios_dx150.png)

- **Projection vs exact `spherical_jn` (`test_fftlog_matches_exact_spherical_jn`):** **0.006% auto / 0.014% adjacent cross** on $\Delta\chi = 150\,\mathrm{Mpc}$ shells at $z = 2.4$ ($\ell = 1\text{–}40$).
- **Width checks ($\ell \in [10, 300]$, hybrid vs converged CAMB `mead2020`):** $\Delta\chi = 100\,\mathrm{Mpc}$ auto max **1.19%**, adj CS **0.60%** (Pure Limber: 19.8% / 8.8%); $\Delta\chi = 200\,\mathrm{Mpc}$ auto max **2.25%**, adj CS **0.75%** (Pure Limber: 23.8% / 2.9%); Shell 0 max **1.12%**.
- **Low-$\ell$ / high-$z$ CAMB gauge offset ($\ell \lesssim 20, z \gtrsim 1$):** CAMB's `counts_density=True` adds `-3*adotoa*sigma/k` (`camb/fortran/equations.f90:L1554-1555`) even when other relativistic flags are disabled, giving a 1.4% (auto) / 6% (adj) offset at $\ell=10, z=2.4$ vs comoving-gauge Poisson-source $P(k,z)$ (reproduced identically by brute-force `spherical_jn`).
- **High-$z$ Limber switch:** At $z = 2.4$ ($\chi / \Delta\chi \approx 39$), `ell_limber=400` leaves a ~1.2% step right at $\ell=400$; pass `ell_limber=600` if sub-percent thin-shell $z>2$ clustering at $\ell \sim 400$ is required.
- **CAMB 2.0.5 / `glass.ext.camb` oracle traps:** `glass.ext.camb.matter_cls` triggers CAMB 2.0.5's new default `lens_potential_accuracy=4` (`max_eta_k=72000`), and default `AccuracyBoost=1.0` overshoots thin 150–200 Mpc shells by +1% to +5% at $\ell \sim 100\text{–}250$; use `AccuracyBoost >= 1.5` (and `limber_lmin=100` when `limber=True`).

### 4.3 Parameter Derivatives (Standalone/Hybrid Baseline)

![Parameter log-derivatives vs CAMB FD](../figures/parameter_derivatives.png)

Standalone/hybrid JAX AD tracks CAMB `takahashi` FD to **0.5%–3.9% NRMSE**, but differs from CAMB `mead2020` FD by **3.2%–12.9%** due to Takahashi+12 vs HMCode-2020 — the exact gap closed to **0.08%–1.26%** by `make_cloelib_pk` above.

### 4.4 Impact on a Lognormal Realization's Convergence Spectrum

![Convergence realization impact](../figures/convergence_realization_impact.png)

Tested with a 32-shell lightcone ($\Delta\chi = 200\,\mathrm{Mpc}$, $z \le 3$, `ncorr=3`), a Smail UNIONS/Euclid-like source $n(z) \propto z^2 \exp(-(z/0.55)^{1.5})$ ($z_{\rm med} \approx 0.8$), and $N = 10$ **paired** real lognormal HEALPix realizations (`nside=256`, `lmax=512`):

| Route | Born theory max rel ($\ell \in [10, 512]$) | Born theory max rel ($\ell \in [2, 10]$) | Paired realization $\hat{C}_\ell^{\kappa\kappa}$ max rel ($\ell \in [10, 512]$) | Paired $\kappa$ map RMS rel |
|---|---:|---:|---:|---:|
| **Hybrid (CAMB-calibrated + JAX FFTLog/Limber)** | **0.30%** | **1.28%** | **0.29%** | **0.18%** |
| Standalone pure-JAX (EH98 + Takahashi) | 2.91% | 2.94% | 2.80% | 1.45% |
| Pure Limber (exact CAMB $P_{\rm nl}$) | 0.37% | 5.50% | 0.35% | 0.60% |

Because `cloelib@cmbx` agrees with fiducial CAMB `mead2020` to `0.18%` in 3D $P(k,z)$ and reproduces the hybrid's thin-shell $C_\ell^{ij}$ to `< 0.05%` across all shells, its lensing realization accuracy matches the `0.3%` Born convergence floor without any fiducial CAMB calibration and holds that accuracy across cosmology variations. Broad lensing projection averages out single-shell Limber errors above $\ell \sim 10$ (still 5.5% at $\ell = 2$), while galaxy clustering / 3×2pt shells and low-$\ell$ CMB cross-correlations strictly require non-Limber shell spectra.
