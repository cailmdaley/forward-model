# `fullshape.window`: 3D survey window, wide-angle, fiber assignment, and photo-$z$ smearing

`fullshape.window` maps the intrinsic redshift-space power-spectrum multipoles $P_\ell(k)$ to the multipoles a survey observes, in JAX and differentiable with respect to both the theory and the window.
It convolves with the survey window, built from window multipoles $Q_p(s)$ measured on the randoms, in the conventions of `pypower` and `desilike` (Beutler & McDonald 2021), and applies the global and radial integral constraints of de Mattia & Ruhlmann-Kleider (2019).
It adds wide-angle terms to order $(ks)^{-2}$, corrections for fibre assignment (angular cuts, pairwise-inverse-probability weights, the Hahn et al. 2017 fibre-collision model), and radial smearing by photometric-redshift errors with Gaussian or heavier tails and catastrophic outliers.

## Usage

```python
from narcissus.fullshape import window as fsw

M_wa, projs = fsw.build_wide_angle_matrix(k_in, ells_in=(0, 2, 4), orders=(0, 1))
W = fsw.build_window_matrix(k_out, k_in, s_win, {0: q0, 1: q1}, ells_out=(0, 2, 4),
                            ells_in=tuple(e for e, _ in projs), wa_orders_in=tuple(n for _, n in projs))
W_gic = fsw.global_integral_constraint_window(W, s_win, {0: q0, 1: q1})

sigma_r = fsw.sigma_r_from_sigma_nmad(sigma_nmad=0.01, z=1.0, H_z=178.0)    # Mpc/h
S_pz = fsw.photoz_multipole_matrix(k_in, sigma_r, model="double_gaussian", f_tail=0.1,
                                   sigma_r_tail=2.5 * sigma_r, f_cat=0.02)

pk_obs = fsw.observe_pk_multipoles(pk_in, W_gic, wide_angle_matrix=M_wa, photoz_matrix=S_pz)
```

`q0`, `q1` are window multipoles from [`estimators.window_multipoles`](fullshape-estimators.md); `apply_theta_cut_to_window` imposes a fibre-collision angular cut on them.
The photometric-redshift `model` is `"gaussian"`, `"lorentzian"`, `"double_gaussian"` or `"cauchy"`, and `f_cat` dilutes the signal by $(1 - f_{\rm cat})^2$.
The whole chain runs under `jax.jit` and `jax.grad`.

## Validation

| What | Reference | Agreement |
|---|---|---|
| Angular coupling coefficients | Wilson et al. (2017) and `pypower` exact rationals | $< 10^{-14}$ |
| Window convolution, isotropic and anisotropic | closed-form Gaussian window; direct configuration-space multiplication | $< 2 \times 10^{-3}$, $< 3 \times 10^{-3}$ |
| Wide-angle terms, orders 1 and 2 | direct configuration-space calculation | $< 5 \times 10^{-3}$, $< 10^{-2}$ |
| Photometric-redshift smearing up to $k\sigma_r = 50$, four tail models | exact analytic projection | $< 10^{-11}$ |
| Gradients through the whole chain | central finite differences | $< 10^{-4}$ relative |

Numbers from `tests/test_fullshape_window.py`.

## Limits

- The FFTLog grids must be concrete, log-spaced and of even length; pass static `k_fft_range` and `s_fft_range` when calling `build_window_matrix` under `jax.jit`.
- Wide-angle derivatives are three-point finite differences in $\ln k$; use about 100 or more $k$-points for sub-percent accuracy at second order.
- The Hahn et al. (2017) model is the leading uncorrelated top-hat term; correlated fibre collisions go through the angular-cut window or pairwise weights.
- `pypower` and `desilike` are not dependencies, but their conventions are matched, so matrices can be compared directly.
