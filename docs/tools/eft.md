# `eft`

Pure-JAX 1-loop EFTofLSS nonlinear galaxy bias (`McDonald & Roy 2009` + counterterm $b_{k^2}$ + residual shot noise $P_{\rm shot}$), compatible with `jax.jit`, `jax.grad`, and `jax.vmap`.

## What it does

Computes the 1-loop galaxy-galaxy and galaxy-matter power spectra $P_{gg}(k, z)$, $P_{gm}(k, z)$ and projects them to tomographic angular power spectra $C_\ell^{gg}$ and $C_\ell^{gm}$ (or galaxy-lensing $C_\ell^{g\kappa}$). The matter term `"dd"` uses `narcissus.theory.shell_cls_from_pk` (exact FFTLog non-Limber at $\ell \le \ell_{\rm limber}$ + Extended Limber above), while the 7 signed 1-loop bias and counterterm spectra (`d1d2`, `d2d2`, `d1s2`, `d2s2`, `s2s2`, `sig3nl`, `k2dd`) are projected in one vectorized Extended-Limber pass using cosmology-independent precomputed FFTLog tables bundled in `src/narcissus/data/fastpt_nlbias_tables.npz`.

## How to call it

```python
import jax.numpy as jnp
from narcissus import eft, theory

cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
params = eft.EftBiasParams(
    b1=jnp.array([1.3, 1.5, 1.7]),
    b2=jnp.array([0.1, 0.25, 0.4]),
    bk2=jnp.array([-0.5, -0.8, -1.0]),  # Mpc^2
    P_shot=jnp.array([0.0, 0.0, 0.0]),  # Mpc^3
    coevolution=True,                   # sets bs2 = -4/7(b1-1), b3nl = 32/315(b1-1)
)
cl_gg, cl_gm = eft.shell_cls_eft(cosmo, lens_windows, lmax=600, params=params, return_gm=True)
```

For fast MCMC / HMC bias sampling at fixed cosmology, call `basis = eft.shell_cls_eft_basis(cosmo, lens_windows, lmax=600)` once and combine with `eft.combine_eft_basis(basis, params)`. For galaxy-lensing cross-spectra $C_\ell^{g\kappa}$, build differentiable lensing convergence kernels with `kappa_win = eft.lensing_kappa_window(cosmo, z_grid, nz)` — which applies the required $W_\kappa(z) = q_\kappa(\chi)\cdot (c / H(z))$ convention (dimensionless per unit $z$, NOT raw $q_\kappa(\chi)$ in $\mathrm{Mpc}^{-1}$) — and call `eft.cross_cls_eft_gm(cosmo, lens_windows, [kappa_win], lmax=600, params=params, normalize_matter=False)` (Extended Limber; defaults to `matter_type="total"`, whereas `shell_cls_eft` defaults to `"cb"`). For `cloelib` integration, `eft.JaxNonlinearBiasLoopComputer` implements the `NonlinearBiasLoopComputer` protocol.

## What it was checked against

- **FAST-PT `one_loop_dd_bias_b3nl` (`fast-pt` v3.1.0)** across two cosmologies ($\Lambda$CDM Planck 2018 and shifted $\Omega_m = 0.27, \sigma_8 = 0.76$): all 7 scalar FFTLog $J_k$ kernels match to `1.5e-16`–`2.8e-12` (`max_abs_over_peak`), and `P_1loop` / `sig3nl` match to `<= 1.27e-6` (`river2/benchmark_eft.py`, Slurm `30225610`).
- **Speed on 4-thread CPU:** `3.07 ms` single call, `2.84 ms` batched (`vmap`), `9.31 ms` end-to-end `value_and_grad` vs `4.26 ms` NumPy FAST-PT.
- **Autodiff & linear limit (`tests/test_eft.py`):** `jax.grad` matches central finite differences to `< 1e-4` relative error across `(omega_m, sigma_8, h, b1, b2, bk2, P_shot, dz)` including coevolution derivatives; setting nonlinear parameters to zero reproduces `theory.shell_cls(..., bias=b1)` to `< 2e-11` relative (`< 2e-20` absolute).

## Limits

- The 7 signed 1-loop loop spectra use Extended Limber (not FFTLog non-Limber, which requires $\sqrt{P(k)} \ge 0$); this is sub-0.1% accurate because 1-loop bias is negligible at low $\ell$ where non-Limber matters.
- Valid in the perturbative 1-loop regime ($k \lesssim 0.25\text{--}0.35\,h/\mathrm{Mpc}$, i.e. $R_{\min} \gtrsim 4\,\mathrm{Mpc}/h$); does not include RSD or magnification (add those via the radial windows or transfer layer).
