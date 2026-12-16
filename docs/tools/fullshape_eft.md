# `narcissus.fullshape.eft`

## What it does

Pure-JAX, end-to-end differentiable 1-loop Eulerian EFTofLSS redshift-space galaxy clustering theory:

- **1-loop FFTLog redshift-space $P_g(k, \mu)$** (Simonovic et al. 2018; Aviles et al. 2021; Noriega et al. 2022, arXiv:2208.02791) with full bias basis $(b_1, b_2, b_{s^2}, b_{3\text{nl}})$, counterterms $(c_0, c_2, c_4, \tilde{c})$, and stochastic terms $(P_{\text{shot}}, a_0, a_2)$.
- **Differentiable IR resummation** via orthonormal DST-I wiggle/no-wiggle split (Hamann et al. 2010) and anisotropic damping $\Sigma^2_{\text{tot}}(\mu)$ (Baldauf et al. 2015; Ivanov & Sibiryakov 2018).
- **Exact Alcock-Paczynski multipoles** $P_\ell(k)$ ($\ell = 0, 2, 4$) for arbitrary $(\alpha_\parallel, \alpha_\perp)$ via Gauss-Legendre quadrature.
- **Differentiable FFTLog spherical Hankel transform** $P_\ell(k) \to \xi_\ell(s)$ ($\ell = 0, 2, 4$) and **projected correlation function** $w_p(r_p)$ via $\pi = r_p \sinh(u)$ Gauss-Legendre quadrature.
- **Cosmology bridge** from `narcissus.cosmology.theory.Cosmology` (`eft_multipoles_from_cosmology`, `eft_xi_from_cosmology`).

The third-order nonlocal bias enters as $2 b_1 b_{3\text{nl}} \sigma_3^2(k) P_L(k)$ in $P_{gg}$ and $b_{3\text{nl}} \sigma_3^2(k) P_L(k)$ in $P_{g\theta}$ (and in $P_{gm}$ in `fullshape.joint`), with
$\sigma_3^2(k) = \frac{105}{16} \int \frac{d^3q}{(2\pi)^3} P_L(q) \left[D_2(-\mathbf{q}, \mathbf{k}) S_2(\mathbf{q}, \mathbf{k}-\mathbf{q}) + \frac{8}{63}\right]$
(McDonald & Roy 2009 Eqs. 17, 22; Saito et al. 2014 Eqs. 10, 12, A22; Beutler et al. 2017 Eqs. 24, 25, 37), so that coevolution gives $b_{3\text{nl}} = \frac{32}{315}(b_1 - 1)$ (`coevolution_bias`).
`sigma3_sq(k, k_in, pk_in)` returns $\sigma_3^2(k)$; it goes to $k^2 \int dq\, P_L(q) / 2\pi^2$ as $k \to 0$. FAST-PT's `sig3nl` is $\frac{64}{315}\sigma_3^2 P_L$, paired there with $b_{3\text{nl}} = b_1 - 1$.

Core functions use standard spectroscopic units: $k$ in $h\,\mathrm{Mpc}^{-1}$, $P(k)$ in $(\mathrm{Mpc}/h)^3$, and $s, r_p, \pi_{\max}$ in $\mathrm{Mpc}/h$.

## How to call it

```python
import jax.numpy as jnp
from narcissus.cosmology.theory import Cosmology
from narcissus.fullshape.eft import (
    EFTParams,
    coevolution_bias,
    eft_multipoles_from_cosmology,
    eft_xi_from_cosmology,
    xi_to_wp,
)

cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111)
b1 = 1.85
bs2, b3nl = coevolution_bias(b1)
params = EFTParams(b1=b1, b2=-0.45, bs2=bs2, b3nl=b3nl, c0=-2.5, c2=-6.0, P_shot=3000.0)

k_obs = jnp.linspace(0.01, 0.25, 49)
pk_ells = eft_multipoles_from_cosmology(cosmo, z=0.5, k_obs=k_obs, params=params)  # (3, 49)

s = jnp.geomspace(1.0, 200.0, 120)
xi_ells = eft_xi_from_cosmology(cosmo, z=0.5, s=s, params=params)  # (3, 120)
wp = xi_to_wp(s, xi_ells, rp=jnp.geomspace(2.0, 40.0, 15), pi_max=60.0)  # (15,)
```

For fast likelihood sampling at fixed cosmology, precompute `loop_table = eft_loop_table(k_lin, pk_lin, f0)` once and call `eft_multipoles(loop_table, k_obs, params, alpha_par=..., alpha_perp=...)`.

## What it was checked against

Validated by `python scripts/validate_fullshape_eft.py` and `pytest -v tests/test_fullshape_eft.py` (10/10 tests passing):

- **`FOLPS-nu` parity** ($z = 0.5$, Planck 2018 cosmology, $k \in [0.01, 0.25]\,h\,\mathrm{Mpc}^{-1}$, full bias + counterterm + stochastic vector):
  - No AP: max error vs peak is **0.0073%** ($P_0$), **0.0067%** ($P_2$), **0.0219%** ($P_4$).
  - With AP ($\Omega_{m,\text{fid}} = 0.28$, $\alpha_\parallel = 0.9757$, $\alpha_\perp = 0.9878$): **0.0165%** ($P_0$), **0.0345%** ($P_2$), **0.0906%** ($P_4$).
  - Runtime (4 CPU cores, JIT): 1-loop table **26.8 ms** vs 181.0 ms (6.8× faster); multipoles **1.02 ms** vs 39.1 ms (38× faster).
- **$\sigma_3^2(k)$ of the $b_{3\text{nl}}$ term** (`python scripts/validate_fullshape_sigma3.py`, `fastpt` 3.1.0 on `PYTHONPATH`; 4 CPUs, 16G, 10 min; Planck-like cosmology, $z = 0$, $k \in [10^{-4}, 1]\,\mathrm{Mpc}^{-1}$), against direct quadrature of the McDonald & Roy (2009) integral:
  - `sigma3_sq`: max relative error **$3.9 \times 10^{-4}$** (and `fullshape.joint.one_loop_bias_basis`, which calls it: $4.3 \times 10^{-4}$). The quadrature itself meets the analytic $k \to 0$ limit to $6 \times 10^{-5}$ at $k = 10^{-4}\,\mathrm{Mpc}^{-1}$.
  - FAST-PT `sig3nl` $/\, \sigma_3^2 P_L$ = **0.20317–0.20318** ($64/315 = 0.20317$); its kernel equals $\frac{128}{315} r^2 I_R(r)$ to $2 \times 10^{-11}$.
  - For $b_1 = 2$ under coevolution at $z = 0$ the term is 6.3% (10.7%) of $P_{gg}$ at $k = 0.1\,(0.3)\,\mathrm{Mpc}^{-1}$.
- **Analytic Hankel & $w_p$ checks** (Gaussian $P_\ell(k) = k^\ell e^{-k^2 R^2 / 2}$ with $R = 12\,\mathrm{Mpc}/h$):
  - `pk_to_xi_multipoles`: max relative error vs peak **$1.2 \times 10^{-7}$** ($\ell=0$), **$5.6 \times 10^{-8}$** ($\ell=2$), **$1.2 \times 10^{-7}$** ($\ell=4$).
  - `xi_to_wp`: max relative error vs peak **$1.8 \times 10^{-9}$**.
- **Autodiff (`jax.grad` / `jax.jacrev` vs centered finite differences)**:
  - All 11 `EFTParams` + $(\alpha_\parallel, \alpha_\perp)$ through $P_\ell(k)$: **$2.1 \times 10^{-8}$** max relative error.
  - Through $\xi_\ell(s)$ and $w_p(r_p)$: **$2.1 \times 10^{-7}$**.
  - End-to-end `Cosmology` (`omega_m`, `omega_b`, `h`, `n_s`, `sigma_8`, `w0`): **$2.7 \times 10^{-12}$ – $2.9 \times 10^{-9}$**.

## Limits

- Perturbative 1-loop EFTofLSS validity is $k \lesssim 0.25\text{–}0.30\,h\,\mathrm{Mpc}^{-1}$ (redshift- and tracer-dependent).
- Default `eft_loop_table` uses EdS kernels (`fk_ratio=None`); pass scale-dependent `fk_ratio = f(k)/f0` for massive-neutrino `fk`-kernels.
- `eft_xi_multipoles` excludes the pure constant shot-noise term ($P_{\text{shot}} \mapsto \delta_D(\mathbf{s})$ at $s = 0$) and applies a mild UV Gaussian damping (`k_damp=1.0 h/Mpc` by default) to avoid finite-$k_{\max}$ ringing.
- `float64` (`jax_enable_x64=True`) is recommended for FFTLog loop matrices and Hankel transforms.
