# `fullshape.eft`: one-loop redshift-space galaxy clustering

`fullshape.eft` predicts the redshift-space galaxy power-spectrum multipoles $P_\ell(k)$ ($\ell = 0, 2, 4$) at one loop in the effective field theory of large-scale structure (EFTofLSS), in JAX and differentiable with respect to every bias, counterterm, and cosmological parameter.
It computes the loops by FFTLog (Simonovic et al. 2018; Noriega et al. 2022), with infrared resummation of the baryon acoustic oscillations (BAO) and exact Alcock–Paczynski (AP) distortions for any $(\alpha_\parallel, \alpha_\perp)$.
An FFTLog Hankel transform gives the correlation-function multipoles $\xi_\ell(s)$, and a line-of-sight integral gives the projected correlation function $w_p(r_p)$.
Units are spectroscopic: $k$ in $h\,\mathrm{Mpc}^{-1}$, $P$ in $(\mathrm{Mpc}/h)^3$, and separations in $\mathrm{Mpc}/h$.

## Usage

```python
import jax.numpy as jnp
from narcissus.cosmology.spectra import coevolution_bias
from narcissus.cosmology.theory import Cosmology
from narcissus.fullshape.eft import EFTParams, eft_multipoles_from_cosmology, eft_xi_from_cosmology, xi_to_wp

cosmo = Cosmology(omega_m=0.3153, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.8111)
bs2, b3nl = coevolution_bias(1.85)
params = EFTParams(b1=1.85, b2=-0.45, bs2=bs2, b3nl=b3nl, c0=-2.5, c2=-6.0, P_shot=3000.0)

k_obs = jnp.linspace(0.01, 0.25, 49)
pk_ells = eft_multipoles_from_cosmology(cosmo, z=0.5, k_obs=k_obs, params=params)  # (3, 49)

s = jnp.geomspace(1.0, 200.0, 120)
xi_ells = eft_xi_from_cosmology(cosmo, z=0.5, s=s, params=params)                   # (3, 120)
wp = xi_to_wp(s, xi_ells, rp=jnp.geomspace(2.0, 40.0, 15), pi_max=60.0)            # (15,)
```

`EFTParams` has fields for the bias $(b_1, b_2, b_{s^2}, b_{3\rm nl})$, the counterterms $(c_0, c_2, c_4, \tilde c)$, and the stochastic terms $(P_{\rm shot}, a_0, a_2)$.
To sample at fixed cosmology, build `eft_loop_table(k_lin, pk_lin, f0)` once and call `eft_multipoles(loop_table, k_obs, params, alpha_par=..., alpha_perp=...)`.
We define the third-order bias as Saito et al. (2014) do, so coevolution gives $b_{3\rm nl} = \frac{32}{315}(b_1 - 1)$; FAST-PT pairs its `sig3nl` with $b_{3\rm nl} = b_1 - 1$ instead.

## Validation

| What | Reference | Agreement |
|---|---|---|
| $P_0$, $P_2$, $P_4$ at $z = 0.5$, $k \in [0.01, 0.25]\,h\,\mathrm{Mpc}^{-1}$, no AP | `FOLPS-nu` | 0.0073%, 0.0067%, 0.0219% of the peak |
| Same, with AP ($\alpha_\parallel = 0.9757$, $\alpha_\perp = 0.9878$) | `FOLPS-nu` | 0.0165%, 0.0345%, 0.0906% |
| $\sigma_3^2(k)$ of the $b_{3\rm nl}$ term | direct quadrature of McDonald & Roy (2009) | $4.3 \times 10^{-5}$ |
| Hankel transform to $\xi_\ell$ | analytic Gaussian $P_\ell(k)$ | $1.2 \times 10^{-7}$ of the peak |
| Gradients through $P_\ell(k)$, all 11 `EFTParams` and $(\alpha_\parallel, \alpha_\perp)$ | central finite differences | $2.1 \times 10^{-8}$ |

On 4 CPU cores under JIT, the multipoles take 1.02 ms against 39.1 ms for `FOLPS-nu`, and the one-loop table takes 26.8 ms against 181.0 ms.
`validation/validate_fullshape_eft.py` produces these numbers.

## Limitations

- One-loop EFTofLSS is valid to $k \lesssim 0.25$–$0.30\,h\,\mathrm{Mpc}^{-1}$, depending on redshift and tracer.
- The loop kernels are Einstein–de Sitter by default; for massive neutrinos, pass `fk_ratio` $= f(k)/f_0$.
- `fullshape.eft` leaves the constant shot-noise term (a delta function at $s = 0$) out of $\xi_\ell(s)$.
- To suppress ringing, `eft_xi_multipoles` and `eft_xi_from_cosmology` apply a mild Gaussian damping at high $k$ (`k_damp=1.0`).
- For the FFTLog matrices and Hankel transforms, use `float64` (`jax_enable_x64=True`).
