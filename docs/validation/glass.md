# Validation of `narcissus` against GLASS

## Summary

`narcissus` implements a standalone, end-to-end differentiable spherical lightcone engine in JAX backed by `ducc0` (`>= 0.42.0`) via `jaxbind` (`1.3.1`), with no runtime dependency on GLASS or `healpy`.
Head-to-head tests against GLASS (`v2026.5`) at `nside = 256` (`lmax = 512`) and `nside = 1024` (`lmax = 2048`) on a 5-shell Planck-like flat $\Lambda$CDM lightcone establish four results:

1. **Deterministic agreement to float64 precision across every matched stage.**
   Feeding identical correlated Gaussian $a_{\ell m}$ coefficients into both codes gives map-level relative RMS residuals of $3.5 \times 10^{-14}$ (`nside = 256`) and $1.4 \times 10^{-13}$ (`nside = 1024`) on Gaussian and lognormal matter shells, $5.8 \times 10^{-12}$ on Born convergence (limited by a $\sim 10^{-12}$ spline offset between CAMB's `angular_diameter_distance2` and flat $\chi(z_2) - \chi(z_1)$), and $5.8 \times 10^{-12}$ on spin-2 shear when both codes use identical HEALPix pixel weights.
2. **Every discrepancy above float64 noise is traced and understood.**
   The $1.2\text{–}2.2 \times 10^{-6}$ difference in solved Gaussian spectra comes from GLASS's default `cltol = 1e-5` versus `narcissus`'s `cltol = 1e-10`.
   The $2.36 \times 10^{-4}$ (`nside = 256`) and $5.74 \times 10^{-5}$ (`nside = 1024`) shear difference between default `narcissus` (`niter = 3` uniform weights) and `glass.from_convergence` (`use_pixel_weights = True`) is a polar quadrature error inside `healpy`, which silently ignores `iter > 0` when pixel weights are enabled; against a high-accuracy reference (`pixel weights, niter = 5`), `narcissus` is $13\times$ more accurate at `nside = 256` and $5.3\times$ more accurate at `nside = 1024`.
3. **Statistical agreement across two-point and three-point statistics.**
   Over ensembles of $N = 40$ (`nside = 256`) and $N = 16$ (`nside = 1024`) skies, auto and adjacent-cross matter $C_\ell$, Born $C_\ell^{\kappa\kappa}$, and shear $C_\ell^{EE}$ agree with GLASS and theory within sample variance (mean $C_\ell^{EE}$ ratio $1.0006$ with band RMS $z$-score $0.99$ at `nside = 256` and $1.05$ at `nside = 1024`; B-mode leakage $C_\ell^{BB}/C_\ell^{EE} < 10^{-13}$).
   One-point skewness matches GLASS within $|\Delta/\sigma| < 1$ on all five shells and on Born $\kappa$, and tracks the analytic lognormal prediction $(e^{\sigma_g^2} + 2)\sqrt{e^{\sigma_g^2} - 1}$.
4. **3–10× faster CPU throughput than GLASS plus exact end-to-end reverse-mode gradients.**
   On 4 CPU cores in fresh processes (`ducc0 0.41.0+computecanada`, direct zero-copy complex `alm` `jaxbind` primitives), the Gauss–Legendre (`GL`) internal grid cuts steady-state per-realization wall time to `0.047 s` (`0.065 s` incl. JAX RNG) vs `0.185 s` for GLASS at `nside = 256` and `0.952 s` (`1.160 s` incl. RNG) vs `3.698 s` for GLASS at `nside = 1024` (`0.541 s` / `0.748 s` incl. RNG when stopping at `shear_alm` for off-grid painting; `0.861 s` / `1.094 s` incl. RNG in `float32`), while the `nside = 1024` Gaussian-spectrum solve is `3.0×` faster (`5.71 s` vs `17.36 s`).
   On 32 cores across `nside = 1024–2048` on merged `main`, `narcissus` reaches `5.7–6.5×` (`f64`, HEALPix shear output) up to `9.1–10.2×` (`f32`, `shear_alm` output) over GLASS including RNG (`11.7–19.7×` compute-only), with forward and gradient peak RSS below GLASS in `float32` (and `nside = 4096, S = 20` checkpointed streaming `value_and_grad` fitting in `74.2 GiB` in `float64` / `38.3 GiB` in `float32`).
   Reverse-mode autodiff computes exact gradients of masked shear E-mode bandpower ($\ell \in [100, 300]$, $f_{\rm sky} = 0.25$) with respect to both the $1.32 \times 10^6$ latent modes and an overall $C_\ell$ amplitude, matching central finite differences to $4.1 \times 10^{-11}$ (`GL`) and $8.9 \times 10^{-12}$ (`HEALPix`) on the amplitude and $1.6 \times 10^{-8}\text{–}3.1 \times 10^{-7}$ on latent directions.

---

## Setup and conventions

All validation runs execute on Narval CPU compute nodes (`def-waerbeke_cpu`, 4 cores, `OMP_NUM_THREADS=4`, `jax_enable_x64=True`) using `jax 0.11.1`, `ducc0 0.41.0`, `jaxbind 1.3.1`, `glass 2026.5`, `healpy 1.19.0`, and `camb 2.0.5`.
The benchmark script is [validate_vs_glass.py](benchmarks/validate_vs_glass.py), with isolated per-code timing and memory runs in [bench_single.py](benchmarks/bench_single.py).

- **Cosmology:** flat $\Lambda$CDM with $H_0 = 67.36\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $\Omega_b h^2 = 0.02237$, $\Omega_c h^2 = 0.1200$, $\sum m_\nu = 0.06\,\mathrm{eV}$, $n_s = 0.9649$, $A_s = 2.1 \times 10^{-9}$, and `mead2020` nonlinear power spectrum.
- **Shells:** five linear triangular radial windows spanning $z \in [0, 1.5]$ built with `glass.distance_grid(cosmo, 0.0, 1.5, num=6)` and `glass.linear_windows`, giving effective redshifts $z_{\rm eff} = [0.175, 0.369, 0.588, 0.841, 1.140]$.
- **Spectra:** matter shell $C_\ell^{ij}$ computed with `glass.ext.camb.matter_cls(..., limber=True)`, truncated at `lmax = 2 * nside` (`512` and `2048`) without applying a spin-0 pixel window, correlated up to lag `ncorr = 3`, with lognormal shift $\lambda = 1.0$.
- **Harmonic and lensing conventions:** HEALPix RING pixel ordering, HEALPix $m$-major triangular `alm` packing, real isometric latent vector $z \in \mathbb{R}^{2 N_{\rm alm} - \ell_{\max} - 1}$ with independent $\mathcal{N}(0, 1)$ entries, and spin-2 Kaiser-Squires relation $E_{\ell m}^\gamma = -\sqrt{(\ell+2)(\ell-1)/[\ell(\ell+1)]}\,\kappa_{\ell m}$ ($B_{\ell m}^\gamma = 0$), multiplied by $w_2(\ell)/w_0(\ell)$ when matching `glass.from_convergence(..., discretized=True)`.

---

## HEALPix `map2alm` quadrature and gradient semantics

HEALPix pixel centers do not form an exact quadrature grid on the sphere.
Writing $Y$ for `alm2map` (`ducc0.sht.synthesis`), $Y^T$ for its exact spherical-harmonic adjoint `adjoint_alm2map` (`ducc0.sht.adjoint_synthesis`), and $W$ for the diagonal pixel quadrature weight matrix (uniform pixel area $4\pi / N_{\rm pix}$ by default, or expanded ring/pixel weights via `sht.expand_ring_weights` / `sht.expand_pixel_weights`), the Gram matrix satisfies $Y^T W Y \neq I$.

`narcissus.sht.map2alm` evaluates `niter` steps of Richardson iteration:

$$a^{(0)} = Y^T W m, \qquad a^{(k)} = a^{(k-1)} + Y^T W \bigl(m - Y a^{(k-1)}\bigr),$$

which defines the linear operator $M_k = \sum_{j=0}^{k} (I - Y^T W Y)^j Y^T W$.
Because every step composes exact linear transpose primitives $(Y, Y^T)$ registered directly on complex `alm` arrays through `jaxbind.get_linear_call` with fixed diagonal weights $W$, reverse-mode differentiation produces the exact algebraic transpose $M_k^T = W Y \sum_{j=0}^{k} (I - Y^T W Y)^j$ of the discrete operator actually evaluated in the forward pass.

Two practical consequences follow for gradients:

1. **Exactness vs. continuum inverse.**
   The algebraic gradient passes dot-product adjoint checks to $10^{-12}\text{–}10^{-13}$ and central finite-difference checks to $10^{-7}$–$10^{-11}$ for any `niter >= 0` and any weight vector $W$.
   At `niter = 0`, however, $M_0 Y = Y^T W Y \neq I$, so both the forward round-trip `alm2map -> map2alm` and its gradient carry the HEALPix quadrature residual ($\sim 10^{-3}$ with uniform weights at `lmax = 2 * nside`).
   With `niter = 3`, the residual on bandlimited fields drops to $\sim 10^{-5}$ with uniform weights (and $\sim 10^{-7}$ with ring or pixel weights).
2. **Reverse-pass cost.**
   Backpropagating through `map2alm(..., niter=k)` executes $k + 1$ syntheses and $k$ adjoint syntheses, matching the $2k + 1$ SHT cost of the forward pass.

---

## Differentiable Gaussian-spectrum solver

`narcissus.lognormal.solve_gaussian_spectrum` solves the same nonlinear root problem as `glass.grf.solve`:

$$F(G; C, s) = \mathcal{P}_n \mathcal{L}^{-1}\!\Bigl(s \bigl[\exp(\mathcal{L}(\mathcal{Z}_N G)) - 1\bigr]\Bigr) - C = 0,$$

where $\mathcal{Z}_N$ zero-pads $G$ from $n = \ell_{\max} + 1$ to $N = n + \text{pad}$ ($\text{pad} = 2n$), $\mathcal{P}_n$ truncates back to $n$, $s = \lambda_1 \lambda_2$, and $\mathcal{L}, \mathcal{L}^{-1}$ are $m = 0$ Gauss-Legendre Legendre transforms executed by `ducc0.sht.synthesis_2d` / `adjoint_synthesis_2d` via `jaxbind` (removing any runtime dependence on `flt` or `transformcl`).
When `fix_monopole=True`, $G_0 = 0$ is held fixed and the $\ell = 0$ residual is masked out.

Instead of unrolling reverse-mode autodiff through the variable-iteration Gauss-Newton backtracking loop, `solve_gaussian_spectrum` differentiates implicitly via `@jax.custom_jvp` and `jax.lax.custom_linear_solve`.
Writing $D_\ell = (2\ell + 1)/(4\pi)$ and $F'(\theta) = s \exp(\xi_G(\theta)) > 0$, the Jacobian satisfies $J_G = D_n^{-1/2} S D_n^{1/2}$ where $S = \Pi \mathcal{P}_n S_{\rm GL}^T \operatorname{diag}(W_{\rm GL} F') S_{\rm GL} \mathcal{Z}_N \Pi + (I - \Pi)$ is strictly symmetric positive definite on $\mathbb{R}^n$.
Both forward-mode (JVP) and reverse-mode (VJP) linear solves therefore invert the same SPD operator $S$ with preconditioned conjugate gradient using the nearly exact preconditioner $M^{-1} = \Pi \mathcal{P}_n S_{\rm GL}^T \operatorname{diag}(W_{\rm GL} / F') S_{\rm GL} \mathcal{Z}_N \Pi + (I - \Pi)$, converging in $\sim 4$–$8$ iterations.
The convergence criterion uses `|fl| / (|cl| + 1e-12 * max(|cl|))`, avoiding GLASS's divide-by-zero warnings and spurious non-convergence flags on identically zero Limber cross-spectra (`|i - j| >= 2`).

---

## Deterministic stage-by-stage comparison

Both codes received the exact same correlated Gaussian $a_{\ell m}$ arrays (drawn once from `gls_glass` with `ncorr = 3`) and were compared pixel-by-pixel after every stage.

| Stage | Quantity | `nside = 256` max abs | `nside = 256` rel RMS | `nside = 1024` max abs | `nside = 1024` rel RMS | Cause |
|---|---|---:|---:|---:|---:|---|
| 0 | Gaussian solve $G_{ij}(\ell)$ (Cauchy-Schwarz) | `1.84e-12` | `1.21e-06` | `2.49e-13` | `2.22e-06` | GLASS default `cltol = 1e-5` vs `narcissus` `1e-10` |
| 1 | Gaussian shells $g_i$ (worst shell) | `1.36e-12` | `3.57e-14` | `2.65e-11` | `1.45e-13` | Float64 `ducc0` vs `libsharp2` rounding |
| 2a | Lognormal $\delta_i$ (identical $\sigma_g^2$, worst shell) | `2.33e-12` | `3.78e-14` | `3.39e-11` | `1.54e-13` | Float64 rounding |
| 2b | Lognormal $\delta_i$ (each code's own $\sigma_g^2$, worst shell) | `4.99e-08` | `5.20e-08` | `1.31e-07` | `1.00e-07` | Propagated Stage 0 `cltol` difference in $\sigma_g^2$ |
| 3 | Born convergence $\kappa_4$ (shell 4) | `3.09e-13` | `5.84e-12` | `7.19e-13` | `5.67e-12` | CAMB `angular_diameter_distance2` spline vs flat $\chi_2 - \chi_1$ |
| 4a | Shear $\gamma$ (matched pixel weights, `niter = 0`) | `1.58e-13` | `5.85e-12` | `4.81e-13` | `5.68e-12` | Propagated from Stage 3 |
| 4b | Shear $\gamma$ (`narcissus` unif `niter = 3` vs GLASS default) | `2.92e-04` | `2.36e-04` | `4.57e-04` | `5.74e-05` | `healpy` single-pass polar quadrature error (see below) |

### Interrogating every residual above float64 noise

1. **Stage 0 solver offset ($1.2\text{–}2.2 \times 10^{-6}$):**
   `glass.solve_gaussian_spectra` hardcodes `cltol = 1e-5`, whereas `narcissus.lognormal.solve_gaussian_spectra` solves to `cltol = 1e-10` (so the implicit derivative's root residual is negligible).
   This tolerance difference changes the shell Gaussian variance $\sigma_g^2$ by $5 \times 10^{-10}$ to $6.5 \times 10^{-7}$, which shifts $\delta = \exp(g - \sigma_g^2/2) - 1$ by $\le 10^{-7}$ in Stage 2b.
   When both solvers run at `cltol = 1e-10` (tested in [test_lognormal.py](tests/test_lognormal.py)), they agree to better than `1e-8`.
2. **Stage 3 Born convergence offset ($5.8 \times 10^{-12}$ on shell 4):**
   Shells 1 and 2 match to $4 \times 10^{-14}$ (`nside = 256`) and $1.5 \times 10^{-13}$ (`nside = 1024`), then shell 3 reaches $4.7 \times 10^{-13}$ and shell 4 reaches $5.8 \times 10^{-12}$.
   In GLASS, `Cosmology.transverse_comoving_distance([z1, z2], z3)` evaluates CAMB's `angular_diameter_distance2` routine, whose internal spline differs from flat $\chi(z_3) - \chi(z_1)$ at the $10^{-12}$ level.
3. **Stage 4b shear polar residual ($2.36 \times 10^{-4}$ at `nside = 256`, $5.74 \times 10^{-5}$ at `nside = 1024`):**
   `glass.from_convergence` calls `healpy.map2alm(..., use_pixel_weights=True)`.
   In `healpy 1.19.0`, enabling `use_pixel_weights=True` silently runs `iter = 0` (a single quadrature pass) even though `iter = 3` is the default argument; verified directly at `nside = 32`, `iter = 0, 1, 3` with `use_pixel_weights=True` return bit-identical arrays.
   At `lmax = 2 * nside`, single-pass pixel weights leave quadrature errors concentrated near the north and south poles, clearly visible in the bottom-right panels of the residual maps below.
   Comparing both codes against a high-accuracy reference (`pixel weights + niter = 5`):
   - At `nside = 256`: `narcissus` (`uniform, niter = 3`) has relative RMS `1.78e-5` (`max = 2.00e-5`), whereas GLASS has `2.34e-4` (`max = 2.80e-4`) — $13.1\times$ larger.
   - At `nside = 1024`: `narcissus` (`uniform, niter = 3`) has relative RMS `1.07e-5` (`max = 8.76e-5`), whereas GLASS has `5.61e-5` (`max = 3.97e-4`) — $5.3\times$ larger.
   When `narcissus` is given the same single-pass pixel weights (`niter = 0, weights = w_pix`), Stage 4a matches GLASS to $5.8 \times 10^{-12}$ (purely the Stage 3 Born offset).

![Deterministic stage-by-stage residuals at nside=256](../figures/residual_maps_nside256.png)

![Deterministic stage-by-stage residuals at nside=1024](../figures/residual_maps_nside1024.png)

---

## Statistical ensemble validation

Independent ensembles of $N = 40$ realizations at `nside = 256` (`lmax = 512`) and $N = 16$ realizations at `nside = 1024` (`lmax = 2048`) were generated with `narcissus` and `GLASS` and analyzed with identical `niter = 3` uniform-weight `map2alm`.

### Angular power spectra

| Resolution | $N_{\rm ens}$ | Mean $C_\ell^{\kappa\kappa}$ (`fwd/GLASS`, $\ell \ge 20$) | $\kappa\kappa$ RMS $z$-score | Mean $C_\ell^{EE}$ (`fwd/GLASS`, $\ell \ge 20$) | $EE$ RMS $z$-score | $C_\ell^{BB}/C_\ell^{EE}$ (`narcissus`) | $C_\ell^{BB}/C_\ell^{EE}$ (`GLASS`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nside = 256` (`lmax = 512`) | 40 | `1.0006` | `0.99` | `1.0006` | `0.99` | `7.45e-14` | `8.82e-14` |
| `nside = 1024` (`lmax = 2048`) | 16 | `1.0006` | `1.05` | `1.0007` | `1.05` | `2.51e-15` | `2.78e-15` |

All matter auto-spectra, adjacent cross-spectra, Born convergence spectra, and shear E-mode spectra agree with both GLASS and the input theory curves across the full multipole range within expected cosmic-variance error bands, with pure-E shear ($B/E < 10^{-13}$).

![Ensemble C_ell ratios at nside=256](../figures/cl_ratios_nside256.png)

![Ensemble C_ell ratios at nside=1024](../figures/cl_ratios_nside1024.png)

### One-point skewness

| Field | `nside = 256` analytic | `nside = 256` `narcissus` | `nside = 256` GLASS | $\Delta/\sigma$ | `nside = 1024` analytic | `nside = 1024` `narcissus` | `nside = 1024` GLASS | $\Delta/\sigma$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shell 0 ($z = 0.18$) | `0.8555` | `0.8571 ± 0.0017` | `0.8558 ± 0.0017` | `+0.53` | `1.5396` | `1.5389 ± 0.0016` | `1.5403 ± 0.0015` | `-0.66` |
| Shell 1 ($z = 0.37$) | `0.5348` | `0.5359 ± 0.0012` | `0.5344 ± 0.0011` | `+0.96` | `0.9621` | `0.9616 ± 0.0008` | `0.9621 ± 0.0007` | `-0.44` |
| Shell 2 ($z = 0.59$) | `0.4040` | `0.4030 ± 0.0010` | `0.4023 ± 0.0009` | `+0.58` | `0.6828` | `0.6831 ± 0.0005` | `0.6829 ± 0.0006` | `+0.23` |
| Shell 3 ($z = 0.84$) | `0.3183` | `0.3182 ± 0.0007` | `0.3186 ± 0.0008` | `-0.36` | `0.5177` | `0.5175 ± 0.0004` | `0.5170 ± 0.0004` | `+0.89` |
| Shell 4 ($z = 1.14$) | `0.2542` | `0.2538 ± 0.0010` | `0.2542 ± 0.0008` | `-0.30` | `0.4071` | `0.4073 ± 0.0004` | `0.4069 ± 0.0004` | `+0.71` |
| Born $\kappa$ (shell 4) | — | `0.3448 ± 0.0010` | `0.3437 ± 0.0010` | `+0.77` | — | `0.6188 ± 0.0006` | `0.6193 ± 0.0006` | `-0.62` |

![One-point skewness comparison](../figures/skewness_comparison.png)

---

## Timing and peak memory

Each configuration ran as a fresh top-level Python process on the same Narval AMD EPYC 7532 node (`nc10927`, `ducc0 0.41.0+computecanada`, `jax 0.11.1`, `jaxbind 1.3.1`, `glass 2026.5`, `healpy 1.19.0`, zero-copy complex `alm` `jaxbind` bindings), measuring steady-state wall time over 5 realizations (3 at `nside = 2048`, after 1 JIT warmup for `narcissus`) and kernel `VmHWM` peak RSS from `/proc/self/status` via [bench_speed.py](benchmarks/bench_speed.py) and [run_main_bench.sh](slurm/run_main_bench.sh).
Measuring `VmHWM` in fresh top-level processes avoids the Linux `fork()` pitfall where child processes inherit the parent's high-water mark.
For step-by-step optimization ablations and `nside = 4096–8192` scaling studies, see [docs/speed.md](docs/speed.md) and [docs/scaling.md](docs/scaling.md).

### 4-core head-to-head (`nside = 256` and `1024`, 5 shells)

| Resolution | Code / mode (4 cores) | Solve $G_{ij}(\ell)$ (s) | JIT compile (s) | Per-realization Fwd (s) | Fwd + RNG (s) | Fwd peak RSS (MB) | Engine `value_and_grad` (s) | Masked `value_and_grad` (s) | Grad peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nside = 256` (`lmax = 512`) | `GLASS` (`pixel niter=0`, `f64`) | `1.37` | `0.00` | `0.185 ± 0.002` | `0.185` | `220` | — | — | — |
| `nside = 256` (`lmax = 512`) | `narcissus` HPX `pixel niter=1` (`f64`) | `4.27` | `0.63` | `0.083 ± 0.003` | `0.098` | `938` | `0.193` | `0.298` | `1,558` |
| `nside = 256` (`lmax = 512`) | `narcissus` GL $\to$ HPX (`f64`) | `3.84` | `0.53` | `0.047 ± 0.001` | `0.065` | `787` | `0.102` | `0.215` | `1,235` |
| `nside = 256` (`lmax = 512`) | `narcissus` GL $\to$ `alm` (`f64`) | `3.84` | `0.57` | `0.024 ± 0.001` | `0.040` | `646` | `0.065` | — | `716` |
| `nside = 256` (`lmax = 512`) | `narcissus` GL $\to$ HPX (`f32`) | `3.84` | `0.58` | `0.034 ± 0.001` | `0.045` | `569` | `0.088` | `0.185` | `781` |
| `nside = 1024` (`lmax = 2048`) | `GLASS` (`pixel niter=0`, `f64`) | `17.36` | `0.00` | `3.698 ± 0.013` | `3.698` | `1,336` | — | — | — |
| `nside = 1024` (`lmax = 2048`) | `narcissus` HPX `pixel niter=1` (`f64`) | `5.83` | `5.64` | `1.997 ± 0.013` | `2.275` | `2,210` | `4.400` | `6.833` | `4,559` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ HPX (`f64`) | `5.71` | `4.17` | `0.952 ± 0.005` | `1.160` | `1,909` | `2.087` | `4.748` | `4,133` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ `alm` (`f64`) | `5.71` | `3.78` | `0.541 ± 0.003` | `0.748` | `1,621` | `1.290` | — | `1,864` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ HPX (`f32`) | `5.71` | `4.08` | `0.861 ± 0.024` | `1.094` | `1,355` | `1.920` | `4.195` | `2,372` |

### 32-core head-to-head (`nside = 1024` and `2048`, 5 shells)

| Resolution | Code / mode (32 cores) | JIT compile (s) | Per-realization Fwd (s) | Fwd + RNG (s) | Speedup vs GLASS (incl. RNG) | Fwd peak RSS (MB) | Engine `value_and_grad` (s) | Grad peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `nside = 1024` (`lmax = 2048`) | `GLASS` (`pixel niter=0`, `f64`) | `0.00` | `2.871 ± 0.170` | `2.871` | `1.00×` | `1,364` | — | — |
| `nside = 1024` (`lmax = 2048`) | `narcissus` HPX `pixel niter=1` (`f64`) | `4.20` | `0.424 ± 0.012` | `0.644` | `4.46×` | `2,319` | `0.994` | `4,492` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ HPX (`f64`) | `3.62` | `0.245 ± 0.015` | `0.440` | `6.53×` | `1,842` | `0.589` | `4,057` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ `alm` (`f64`) | `3.47` | `0.176 ± 0.006` | `0.364` | `7.89×` | `1,626` | `0.448` | `2,093` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ HPX (`f32`) | `3.54` | `0.189 ± 0.012` | `0.371` | `7.74×` | `1,367` | `0.445` | `2,420` |
| `nside = 1024` (`lmax = 2048`) | `narcissus` GL $\to$ `alm` (`f32`) | `3.51` | `0.146 ± 0.008` | `0.314` | `9.15×` | `1,257` | `0.348` | `1,343` |
| `nside = 2048` (`lmax = 4096`) | `GLASS` (`pixel niter=0`, `f64`) | `0.00` | `10.026 ± 0.576` | `10.026` | `1.00×` | `4,961` | — | — |
| `nside = 2048` (`lmax = 4096`) | `narcissus` HPX `pixel niter=1` (`f64`) | `15.71` | `2.091 ± 0.022` | `2.704` | `3.71×` | `7,297` | `5.137` | `9,070` |
| `nside = 2048` (`lmax = 4096`) | `narcissus` GL $\to$ HPX (`f64`) | `13.06` | `1.156 ± 0.023` | `1.756` | `5.71×` | `5,371` | `2.804` | `6,630` |
| `nside = 2048` (`lmax = 4096`) | `narcissus` GL $\to$ `alm` (`f64`) | `12.59` | `0.747 ± 0.052` | `1.337` | `7.50×` | `4,578` | `1.896` | `5,496` |
| `nside = 2048` (`lmax = 4096`) | `narcissus` GL $\to$ HPX (`f32`) | `12.71` | `0.929 ± 0.012` | `1.384` | `7.25×` | `3,511` | `2.250` | `3,807` |
| `nside = 2048` (`lmax = 4096`) | `narcissus` GL $\to$ `alm` (`f32`) | `12.69` | `0.578 ± 0.025` | `0.980` | `10.23×` | `3,106` | `1.511` | `3,268` |

Key observations from the merged `main` benchmark tables (full `nside = 4096–8192` scaling tables in [docs/speed.md](docs/speed.md) and [docs/scaling.md](docs/scaling.md)):

- **Steady-state forward throughput:** On 4 cores with the GL internal grid (`f64`), `narcissus` runs `3.9×` (`2.8×` incl. RNG) faster than GLASS at `nside = 256` and `3.9×` (`3.2×` incl. RNG) faster at `nside = 1024` while producing HEALPix shear maps with `2.1e-13` quadrature error instead of GLASS's `2.3e-5` polar residual; stopping at `shear_alm` for off-grid painting reaches `6.8×` (`4.9×` incl. RNG) at `nside = 1024`.
  On 32 cores at `nside = 1024–2048`, `narcissus` reaches `5.7–6.5×` (`GL -> HPX`, `f64`), `7.5–7.9×` (`GL -> alm`, `f64`), and `9.1–10.2×` (`GL -> alm`, `f32`) over GLASS including RNG.
- **Spectrum solve scaling:** At `nside = 256`, `narcissus`'s `3.84 s` solve is dominated by one-time XLA compilation of the `while_loop` solver; at `nside = 1024`, `ducc0`'s Gauss-Legendre Legendre transforms overtake `transformcl`/`flt` by `3.04×` (`5.71 s` vs `17.36 s`) while converging to `cltol = 1e-10` instead of `1e-5` and emitting zero warnings on zero cross-spectra.
- **Reverse-mode cost and peak memory:** Removing the `alm` double-packing around `jaxbind` cuts 32-core `value_and_grad` time by `25–42%` and gradient peak RSS by `35–46%` compared to the packed real-`alm` binding (`2.09 s` / `1.29 s` at `nside = 1024` on 4 cores; `2.80 s` / `1.90 s` at `nside = 2048` on 32 cores).
  With the linear-memory `correlate_latents` split and checkpointed `stream_born_lensing` scan, 20-shell `nside = 4096` (`lmax = 8192`) `value_and_grad` runs in `62.1 s` at `74.2 GiB` peak RSS (`GL`, `float64`), `49.9 s` at `38.3 GiB` (`GL`, `float32`), and `114.0 s` at `79.2 GiB` (`HEALPix`, `float64`) on 32 cores (versus `963 GiB` before the fix).

---

## End-to-end gradients

To demonstrate gradients GLASS cannot produce, we differentiate the masked shear E-mode bandpower of shell 4 over a northern-cap survey footprint ($f_{\rm sky} = 0.249$, $\theta < 60^\circ$) in the band $\ell \in [100, 300]$ at `nside = 256` (`lmax = 512`, 5 shells, $1{,}315{,}845$ real white-noise latent parameters):

$$P_E^{\rm masked}(A, z) = \frac{1}{201} \sum_{\ell=100}^{300} \hat{C}_\ell^{EE}\!\Bigl(M \cdot \gamma\bigl(A \, C_\ell^{\rm shell}, z\bigr)\Bigr).$$

A single `jax.value_and_grad` call differentiates end-to-end through `solve_gaussian_spectra` (implicit differentiation), banded `iternorm` latent correlation, five spin-0 `ducc0` syntheses, pixel-space `expm1`, the Born convergence recurrence, spin-2 `kappa_to_shear`, sky masking, spin-2 `map2alm`, and `alm2cl` in `1.39 s` (steady state; value $P_E^{\rm masked} = 1.091 \times 10^{-9}$).

| Derivative check | Autodiff | Central FD | Relative error | FD step |
|---|---:|---:|---:|---:|
| $\partial P_E^{\rm masked} / \partial A$ (`eps = 1e-5`) | `1.0881945204e-09` | `1.0881945204e-09` | `1.01e-11` | `1e-5` |
| $\partial P_E^{\rm masked} / \partial A$ (`eps = 1e-6`) | `1.0881945204e-09` | `1.0881945204e-09` | `8.92e-12` | `1e-6` |
| Random latent direction 0 ($\nabla_z P_E \cdot \hat{v}_0$) | `1.2556938e-14` | `1.2556938e-14` | `1.72e-08` | `1e-4` |
| Random latent direction 1 ($\nabla_z P_E \cdot \hat{v}_1$) | `7.5008918e-15` | `7.5008903e-15` | `1.91e-07` | `1e-4` |
| Random latent direction 2 ($\nabla_z P_E \cdot \hat{v}_2$) | `9.0409055e-16` | `9.0409083e-16` | `3.08e-07` | `1e-4` |
| Random latent direction 3 ($\nabla_z P_E \cdot \hat{v}_3$) | `-1.1748301e-14` | `-1.1748304e-14` | `2.04e-07` | `1e-4` |
| Random latent direction 4 ($\nabla_z P_E \cdot \hat{v}_4$) | `1.0549514e-14` | `1.0549513e-14` | `4.80e-08` | `1e-4` |
| Single mode (shell 1, $\ell = 150, m = 0$, in-band) | `-1.1798004e-13` | `-1.1798004e-13` | `8.03e-09` | `1e-4` |
| Single mode (shell 2, $\ell = 250, m = 0$, in-band) | `-6.9329145e-16` | `-6.9329006e-16` | `2.00e-06` | `1e-4` |
| Single mode (shell 3, $\ell = 50, m = 0$, out-of-band) | `4.0831092e-15` | `4.0831103e-15` | `2.73e-07` | `1e-4` |

Three physical features appear in the gradient diagnostic plot below:

1. **Exact zero gradient on shell 4 (`||grad_z[4]||_2 = 0.0`):**
   The Born transfer matrix $W$ is strictly lower triangular ($W_{4,4} = 0$, because matter at the source plane does not lens itself), and the shell-correlation factor (`iternorm` / Cholesky) is also lower triangular ($a^{(i)}$ for foreground shells $i < 4$ depends only on latents $z^{(j)}$ with $j \le i < 4$).
   Latent vector $z^{(4)}$ therefore affects only $\delta_4$ and never enters $\kappa_4$, so $\nabla_{z^{(4)}} P_E^{\rm masked} \equiv 0$ identically.
2. **Non-zero out-of-band sensitivity ($\ell < 100$ and $\ell > 300$):**
   The strong low-$\ell$ peak ($\ell \lesssim 20$) and high-$\ell$ tail are largest in Shell 0 ($z_{\rm eff} = 0.18$, highest variance $\sigma_g^2$) because the lognormal map $(1 + \delta) \propto \exp(g)$ couples long-wavelength super-survey modes multiplicatively into small-scale bandpower (beat coupling), while the $f_{\rm sky} = 0.25$ sky mask couples neighboring multipoles across the band edges.
3. **Finite-difference cancellation floor:**
   For the smallest single-mode derivative (`-6.93e-16`, shell 2 at $\ell = 250$) on an observable of scale `1.09e-9`, a step $\epsilon = 10^{-4}$ perturbs the objective by only $1.4 \times 10^{-19}$ ($\sim 10^{-10}$ of $P_E^{\rm masked}$), setting the float64 finite-difference floor around $2 \times 10^{-6}$.
   On the $O(10^{-9})$ amplitude derivative $\partial P_E^{\rm masked}/\partial A$, central finite differences match reverse-mode autodiff to $8.9 \times 10^{-12}$.

![Gradient sensitivity spectrum and finite-difference verification](../figures/gradient_diagnostic.png)

---

## Runtime dependencies and licences

`narcissus` has four direct runtime dependencies (listed in [pyproject.toml](pyproject.toml)); `glass`, `healpy`, `camb`, `cosmology-*`, `scipy`, `matplotlib`, and `pytest` are test- and validation-only dependencies.

| Runtime package | Installed version | Licence | Notes for package licensing |
|---|---|---|---|
| `ducc0` | `0.42.0` | **GPL-2.0-or-later** | Copyleft; determines effective combined distribution licence unless the SHT backend is made optional/pluggable (for example, MIT `s2fft` default with optional `ducc0` plugin). |
| `jaxbind` | `1.3.1` | **BSD-2-Clause** | Permissive (Max-Planck-Society); wraps `ducc0` as linear JAX FFI primitives. |
| `jax` / `jaxlib` | `0.11.1` | **Apache-2.0** | Permissive (with Apache-2.0 `ml_dtypes` and MIT `opt_einsum`). |
| `numpy` | `2.5.3` | **BSD-3-Clause** | Permissive. |

---

## Next steps

1. **Pluggable SHT backend and licence boundary:** split `sht.py` behind a thin backend protocol so `ducc0` (CPU, GPL-2.0-or-later) is an optional extra alongside a permissive GPU backend (`s2fft` from `main` for `nside <= 1024`, or host-callback `ducc0` from GPU arrays at `nside >= 2048`).
2. **Multi-kind field basis and matter-holding PD regularization:** extend `lognormal_shells` to interleaved `[matter, galaxy, source]` bases with per-$\ell$ log-barrier/shrinkage positive-definite regularization holding the matter block fixed (eliminating the main duplication between `sp_validation` and `dr1_cmbx`).
3. **Off-grid `ducc0` evaluation and survey observing layer:** bind `ducc0.sht.experimental.synthesis_general` (and its adjoint) via `jaxbind` for zero-pixel-window galaxy shear painting, plus CMB-$\kappa$ source plane + tail completion and Hoffman-Ribak $a_{\ell m}$ conditioning.
4. **Differentiable cosmology / shell-$C_\ell$ front-end:** connect `shell_cls` to a JAX theory provider (`cloelib` + `CosmoPower-JAX` or a JAX FFTLog non-Limber shell integrator) so gradients propagate all the way to cosmological parameters $(\Omega_m, \sigma_8, w_0, A_{\rm IA})$ rather than only $C_\ell$ amplitudes.
