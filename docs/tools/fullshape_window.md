# `fullshape.window`: 3D survey window, wide-angle, fiber assignment, and photo-$z$ smearing

## What it does

`narcissus.fullshape.window` provides the pure-JAX differentiable observational forward-modeling operators that map intrinsic 3D redshift-space galaxy power-spectrum multipoles $P_\ell(k)$ (or 2D $P(k, \mu)$) to survey-observed multipoles $\tilde{P}_\ell(k)$:

- **3D survey window convolution (`build_window_matrix`, `convolve_pk_multipoles`)** from configuration-space window multipoles $Q_p^{(n)}(s)$ (measured from a survey's randoms with `fullshape.estimators.window_multipoles`) via exact-Mellin low-ringing FFTLog spherical Hankel transforms (`fftlog_spherical_hankel`), following `pypower`/`desilike` (Beutler & McDonald 2021) conventions. Differentiable with respect to both theory $P_\ell(k)$ and window multipoles $Q_p(s)$.
- **Global and radial integral constraints (`global_integral_constraint_window`, `radial_integral_constraint_window`, `apply_integral_constraint`)** following de Mattia & Ruhlmann-Kleider (2019), enforcing $\tilde{P}_0^{\rm GIC}(0) = 0$ and supporting multi-shell radial selection subtractions or precomputed shuffled-random matrices.
- **Yamamoto wide-angle expansion (`build_wide_angle_matrix`, `wide_angle_pk_multipoles`, `wide_angle_xi_coupling`)** at orders $(ks)^{-1}$ and $(ks)^{-2}$ in the first-point (end-point) LOS convention, plus pair-weighted **effective-redshift and LOS evolution kernels** (`effective_redshift`, `los_evolution_average`, `radial_selection_alpha`).
- **Fiber-assignment / PIP / angular-upweighting hooks** for DESI and Euclid spectroscopy: analytic $\theta$-cut window modification (`theta_cut_window_multipoles`, `apply_theta_cut_to_window`), Bianchi & Percival (2017) PIP+ANG pair-count ratios (`pip_angular_upweights`), and the Hahn et al. (2017) top-hat fiber-collision multipole model (`fiber_collision_tophat_delta_pk`).
- **Spectrophotometric / photo-$z$ radial smearing (`photoz_multipole_matrix`, `apply_photoz_smearing`, `apply_photoz_smearing_2d`, `los_photoz_multipole_matrix`)** supporting Gaussian $e^{-(k_\parallel \sigma_z c / H)^2}$, Lorentzian, double-Gaussian, and Cauchy tails plus catastrophic outlier dilution $(1 - f_{\rm cat})^2$ (auto) and $(1 - f_{\rm cat, A})(1 - f_{\rm cat, B})$ (cross), tuned to remain accurate to $10^{-12}$ into the strong $k_\parallel$-damping regime ($k\sigma_r \le 50$) relevant for SPHEREx/LSx and higher-$z$ $\sigma_{\rm NMAD} \sim 0.01$ galaxy samples.

## Use it

```python
import jax.numpy as jnp
from narcissus.fullshape import window as fsw

# 1. Wide-angle expansion matrix M: plane-parallel (0, 2, 4) -> (0,0), (2,0), (4,0), (1,1), (3,1)
M_wa, projs = fsw.build_wide_angle_matrix(k_in, ells_in=(0, 2, 4), orders=(0, 1))
ells_wa = tuple(e for e, _ in projs)
orders_wa = tuple(n for _, n in projs)

# 2. Optional DESI/Euclid theta-cut on configuration-space window Q_p(s)
q0_cut = fsw.apply_theta_cut_to_window(s_win, q0, theta_cut_rad=0.05 * jnp.pi / 180.0, chi_eff=1500.0)
q_win = {0: q0_cut, 1: q1}

# 3. 3D window matrix W_{\ell\ell'}^{(n)}(k_out, k_in) + Global Integral Constraint
W = fsw.build_window_matrix(
    k_out, k_in, s_win, q_win, ells_out=(0, 2, 4), ells_in=ells_wa, wa_orders_in=orders_wa
)
W_gic = fsw.global_integral_constraint_window(W, s_win, q_win)

# 4. Photo-z radial smearing (e.g., higher-z sigma_NMAD = 0.01 or SPHEREx/LSx)
sigma_r = fsw.sigma_r_from_sigma_nmad(sigma_nmad=0.01, z=1.0, H_z=178.0)  # Mpc/h
S_pz = fsw.photoz_multipole_matrix(
    k_in, sigma_r, model="double_gaussian", f_tail=0.1, sigma_r_tail=2.5 * sigma_r, f_cat=0.02
)

# 5. End-to-end differentiable forward model (supports jax.jit and jax.grad)
pk_obs = fsw.observe_pk_multipoles(pk_in, W_gic, wide_angle_matrix=M_wa, photoz_matrix=S_pz)
```

## Checked against

All checks are verified in `tests/test_fullshape_window.py` (run on Slurm via `slurm/run_tests.sh tests/test_fullshape_window.py`):

| What | Reference | Agreement |
|---|---|---|
| Gaunt couplings $A_{\ell\ell'}^p$ | Wilson et al. (2017) / `pypower` exact rationals | $< 10^{-14}$ |
| FFTLog spherical Hankel ($\ell = 0\dots 5$) | Exact analytic Gaussian-Bessel integral | $< 10^{-6}$ relative to peak |
| Isotropic window $W_{00}(k, k')$ | Exact closed-form Gaussian window kernel | $< 2 \times 10^{-3}$ relative; matrix vs direct FFTLog $< 10^{-11}$ |
| Anisotropic window ($Q_0, Q_2, Q_4$) | Direct configuration-space Wilson et al. (2017) multiplication | $< 3 \times 10^{-3}$ relative |
| GIC & 1-shell RIC | Analytic $e^{-k^2 R^2 / 2}$ window power; $\tilde{P}_0^{\rm GIC}(0) = 0$ | $< 2 \times 10^{-3}$ analytic; 1-shell RIC vs GIC $< 10^{-12}$ |
| Wide-angle $M^{(1)}, M^{(2)}$ | Direct configuration-space $s^n G^{(n)} \xi^{(0)}(s)$ via FFTLog | $< 5 \times 10^{-3}$ ($n=1$), $< 10^{-2}$ ($n=2$); exact $G^{(n)}$ rationals to $10^{-13}$ |
| $\theta$-cut & Hahn top-hat fiber collisions | Direct Gauss-Legendre & `scipy.special.j1` quadrature | $< 10^{-12}$ |
| Photo-$z$ smearing up to $k\sigma_r = 50$ ($\sigma_{\rm NMAD} \sim 0.01$) | Exact $\frac{\sqrt{\pi}}{2 k\sigma_r}\operatorname{erf}(k\sigma_r)$ & 2D $P(k,\mu)$ projection across 4 tail models | $< 10^{-11}$ |
| Full-pipeline JAX autodiff (`jax.grad` + `jax.jit`) | Central finite differences wrt $(b_1, f, Q_2, \sigma_{\rm NMAD}, f_{\rm cat}, D_{\rm fc}, f_s)$ | $< 10^{-4}$ relative |

## Limits

- **FFTLog grids require concrete, strictly increasing, even-length log-spaced grids** inside `fftlog_spherical_hankel`; pass static `k_fft_range` / `s_fft_range` when wrapping `build_window_matrix` inside `jax.jit`.
- **Wide-angle differential operators** (`build_wide_angle_matrix`) use 3-point Lagrange differentiation in $\ln k$ ($O((\Delta\ln k)^2)$ accuracy); use $\gtrsim 100$ $k$-points across the theory support for sub-percent $O((ks)^{-2})$ accuracy.
- **Hahn et al. (2017) fiber-collision model** implements the leading uncorrelated top-hat term; correlated 2D convolution is handled via the $\theta$-cut window modification (`apply_theta_cut_to_window`) or PIP+ANG pair upweights.
- **No external `pypower`/`desilike` dependency**: conventions match `pypower`/`desilike` (`firstpoint` LOS, real-stored odd wide-angle multipoles with $i^\ell$ absorbed, normalized $Q_0^{(0)}(0)=1$), so matrices can be compared or interchanged directly when `pypower` is installed.
