# `gptg`: generalized point-transformed Gaussian shells

`gptg` draws correlated matter shells like [`lognormal`](lognormal.md), but with the more flexible two-tailed point transforms of Zhong et al. (2025, arXiv:2411.04759, PRD 111, 103507).
It maps a correlated unit-variance Gaussian field $x \sim \mathcal{N}(0, 1)$ through a smooth function whose underdense and overdense slopes are independent.
The shells reproduce the target auto- and cross-shell angular power spectra $C_\ell^{ij}$ exactly, without the rigid void floor at $-\lambda$ of the shifted lognormal.
`gptg` offers two transforms:

- **DoubleLog ($G_4^{\rm inv}$), four parameters:** $h(x) = e^{a_1 x - a_1^2 / 2} \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t)`.
- **GPTG ($G_5^{\rm inv}$), five parameters:** $h(x) = \bigl(e^{a_1 x - a_1^2 / 2} + b x\bigr) \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t, b)`.

`gptg` normalizes both to zero mean and unit variance by Gauss–Hermite quadrature, then scales shell $i$ by $\sigma_i = \sqrt{\mathrm{cl2var}(C_\ell^{ii})}$.
With $a_1 = a_2 = \alpha$ and $b = 0$, the transform is the exact shifted lognormal with $\sigma_g = \alpha$ and $\lambda = \sigma / \sqrt{e^{\alpha^2} - 1}$.
`gptg` maps correlations between shells through the orthonormal probabilists' Hermite (Mehler) expansion $\xi_Y^{ij}(\rho) = \sum_{k=1}^K c_{i,k} c_{j,k} \rho^k$, and inverts it with the Gauss–Newton solver and implicit differentiation of `lognormal`.
Every function is pure JAX and differentiable with respect to `shell_cls`, `params`, and `latents`.

## Usage

```python
import jax.numpy as jnp
from narcissus.fields import gptg, lognormal

# Fit parameters to an empirical reference shell or convergence map
params = jnp.stack([gptg.fit_gptg_params(ref_shell, five_param=False) for ref_shell in ref_shells])

# One-shot generation (or compose solve_gptg_spectra + lognormal.correlate_latents + gaussian_alms_to_gptg_shells)
latents = lognormal.white_noise_latents(key, lmax, shape=(n_shells,))
shells = gptg.gptg_shells(cls, params, latents, nside=nside, lmax=lmax, order=32, n_quad=96, nthreads=2)
```

`lognormal_params(shift, std)` returns the parameter vector `(alpha, alpha, 0, 1)` of a shifted lognormal.
`solve_gptg_spectra` returns `(gls, scales)`, where `gls` are unit-variance Gaussian spectra.

## Validation

- In the exact lognormal limit (2 shells, `nside = 32`, `lmax = 64`, `shifts = [0.7, 1.3]`, Gaussian variance matched to the band-limited `cl2var(gls_ln)`), the spectrum solve agrees with `lognormal` to $7.67 \times 10^{-12}$ maximum relative error, and the maps to $1.68 \times 10^{-12}$ relative RMS.
- Reverse-mode gradients of `gptg_shells` (`nside = 8`, `lmax = 12`, `order = 24`) agree with central finite differences to $7.73 \times 10^{-10}$ (`shell_cls`), $2.96 \times 10^{-9}$ (`params`), and $1.17 \times 10^{-10}$ (`latents`).
- For 2 particle-mesh (PM) shells with distinct five-parameter transforms (`nside = 256`, `lmax = 512`, 12 realizations, $\ell \in [30, 250]$), the recovered spectra are 1.002 (`auto0`), 0.989 (`auto1`), and 0.998 (`cross01`) of target.
- With 2 shells on 2 CPU threads, after warmup, the solve and map generation take 1.16 s and 0.17 s at `nside = 256` (`lmax = 512`), and 1.55 s and 0.63 s at `nside = 512` (`lmax = 1024`), against 0.79, 0.10, 0.86, and 0.33 s for `lognormal`.

We also compared higher-order statistics on a PM convergence map from `nbody.pm_shells` (WMAP9 cosmology of Takahashi et al. 2017, $64^3$ particles, $2\times$ mesh, $L = 600\,h^{-1}$Mpc, 10 shells to $z = 1.03$, `nside = 256`, smoothed at 20 arcmin; $\text{skew}_{\rm ref} = 0.348$, $\text{kurt}_{\rm ref} = 0.282$; 12 realizations):

| Model | $C_\ell$ / target ($\ell \in [30, 250]$) | Skewness / ref. | Excess kurtosis / ref. | Mean $|P/P_{\rm ref} - 1|$ ($\nu \in [-3, -1.75]$) |
|---|---:|---:|---:|---:|
| Shifted lognormal (skew-matched) | 1.003 | 1.003 | 0.784 | 0.044 |
| DoubleLog ($G_4^{\rm inv}$) | 1.002 | 0.958 | 0.923 | 0.029 |
| 5-param GPTG ($G_5^{\rm inv}$) | 1.002 | 0.921 | 0.890 | 0.052 |

DoubleLog and $G_5^{\rm inv}$ recover the excess kurtosis much better than the shifted lognormal (0.923 and 0.890 against 0.784).
They keep the deep-void minimum counts ($\nu = -3.25, -2.75$) near 0.97 of truth, where the shifted lognormal drops to 0.79–0.88.
For comparison, skewness-fitted lognormal shells on the full-resolution Takahashi et al. (2017) `r000` lightcone at 5 arcmin give a PDF ratio of 0.407 at $\nu = -2.625$ (`results/nbody_validation.json`).

Numbers in `results/gptg_validation.json`, from `scripts/validate_gptg.py` on 2 threads.

![GPTG power spectrum, PDF, peak and minimum counts against shifted lognormal and PM](../figures/gptg_validation.png)

*12 realizations at `nside = 256` against the 20-arcmin $64^3$ PM map: power spectrum (left), one-point PDF ratio, with the `r000` 5-arcmin shifted-lognormal void-floor drop dotted (middle), and peak (solid) and minimum (dashed) counts (right).*

## Limitations

- Like `lognormal`, `gptg` is a local point transform: it creates no halos, and its only bispectrum is the one the one-point PDF implies.
- You must calibrate the parameters: `fit_gptg_params` fits the quantiles of a reference map, and doesn't predict parameters from cosmology alone.
- Zhong et al. (2025) release no code for the transforms, so we have no reference implementation to compare against.
- We haven't run the full Takahashi et al. (2017) `r000` 20-shell fit at `nside = 1024` (32 GB per shell file) or the 5-arcmin higher-order-statistics check; both need a cluster where `NBODY_WORK` is staged.
