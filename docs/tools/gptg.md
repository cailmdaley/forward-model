# `gptg`: generalized point-transformed Gaussian shells

`gptg` is an alternative to the shifted lognormal transform in [`lognormal`](lognormal.md), implementing the two-tailed analytical point transforms of Zhong et al. (2025, arXiv:2411.04759, PRD 111, 103507).
It maps a correlated unit-variance Gaussian field $x \sim \mathcal{N}(0, 1)$ through a smooth function whose underdense and overdense slopes are independent, reproducing the exact target auto- and cross-shell angular power spectra $C_\ell^{ij}$ without the shifted lognormal's rigid $-\lambda$ void floor:

- **4-parameter DoubleLog ($G_4^{\rm inv}$):** $h(x) = e^{a_1 x - a_1^2 / 2} \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t)`.
- **5-parameter GPTG ($G_5^{\rm inv}$):** $h(x) = \bigl(e^{a_1 x - a_1^2 / 2} + b x\bigr) \bigl(1 + e^{(x - x_0) t}\bigr)^{(a_2 - a_1)/t}$, `params = (a1, a2, x0, t, b)`.

Both are normalised to zero mean and unit variance by Gauss–Hermite quadrature, then scaled by $\sigma_i = \sqrt{\mathrm{cl2var}(C_\ell^{ii})}$.
Setting $a_1 = a_2 = \alpha$ and $b = 0$ recovers the exact shifted lognormal with $\sigma_g = \alpha$ and $\lambda = \sigma / \sqrt{e^{\alpha^2} - 1}$.
Correlation mapping uses the orthonormal probabilists' Hermite (Mehler) expansion $\xi_Y^{ij}(\rho) = \sum_{k=1}^K c_{i,k} c_{j,k} \rho^k$ (for pairs with the same or different transform parameters), inverted in harmonic space with the same Gauss–Newton solver and implicit differentiation as [`lognormal`](lognormal.md).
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

`gptg.lognormal_params(shift, std)` returns the `(alpha, alpha, 0, 1)` vector matching a shifted lognormal.
`gptg.solve_gptg_spectra` returns `(gls, scales)`, where `gls` are unit-variance Gaussian spectra; `gptg.hermite_coefficients`, `gptg.gaussian_to_gptg_spectrum`, `gptg.solve_gptg_spectrum`, and `gptg.transform` expose the building blocks.

## Validation

- **Exact lognormal limit** (2 shells, `nside = 32`, `lmax = 64`, `shifts = [0.7, 1.3]`, matching the band-limited Gaussian variance `cl2var(gls_ln)`): spectrum solve agrees with `lognormal` to $7.67 \times 10^{-12}$ max relative error; maps agree to $1.68 \times 10^{-12}$ relative RMS.
- **Reverse-mode gradients** of `gptg_shells` (`nside = 8`, `lmax = 12`, `order = 24`) against central finite differences: `shell_cls` $7.73 \times 10^{-10}$, `params` $2.96 \times 10^{-9}$, `latents` $1.17 \times 10^{-10}$.
- **Multi-shell cross-spectrum recovery** (2 PM shells with distinct 5-parameter transforms, `nside = 256`, `lmax = 512`, 12 realisations, $\ell \in [30, 250]$): `auto0` 1.002, `auto1` 0.989, `cross01` 0.998 of target.
- **Higher-order statistics on a PM convergence map** (`nbody.pm_shells`, WMAP9 cosmology of Takahashi et al. 2017, $64^3$ particles, $2\times$ mesh, $L = 600\,h^{-1}$Mpc, 10 shells to $z = 1.03$, `nside = 256`, smoothed at 20 arcmin; $\text{skew}_{\rm ref} = 0.348$, $\text{kurt}_{\rm ref} = 0.282$; 12 realisations). For context, on the full-resolution Takahashi et al. (2017) `r000` lightcone at 5 arcmin (`results/nbody_validation.json`, $\text{skew}_{\rm ref} = 1.255$), skewness-fitted lognormal shells give skewness ratio 0.926, `peaks_dev_sigma_max = 4.0`, `minima_dev_sigma_max = 11.3`, and a PDF ratio of 0.407 at $\nu = -2.625$:

| Model | $C_\ell$ / target ($\ell \in [30, 250]$) | Skewness / ref. | Excess kurtosis / ref. | Mean $|P/P_{\rm ref} - 1|$ ($\nu \in [-3, -1.75]$) |
|---|---:|---:|---:|---:|
| Shifted lognormal (skew-matched) | 1.003 | 1.003 | 0.784 | 0.044 |
| DoubleLog ($G_4^{\rm inv}$) | 1.002 | 0.958 | 0.923 | 0.029 |
| 5-param GPTG ($G_5^{\rm inv}$) | 1.002 | 0.921 | 0.890 | 0.052 |

Both DoubleLog and $G_5^{\rm inv}$ recover excess kurtosis substantially better than shifted lognormal (0.923 and 0.890 vs 0.784) and keep the deep-void minimum counts ($\nu = -3.25, -2.75$) near 0.97 of truth where shifted lognormal drops to 0.79–0.88.
On this mildly non-Gaussian 20-arcmin map, uniform-in-$z$ quantile matching slightly over-weights noisy extreme-tail pixels ($z \in [4, 5]$) on a single sky, pulling $G_5^{\rm inv}$'s skewness slightly below $G_4^{\rm inv}$.

- **Speed** (2 shells, 2 CPU threads on `lensing`, after warmup): at `nside = 256` (`lmax = 512`), solve is 1.16 s vs 0.79 s (`lognormal`) and map generation is 0.17 s vs 0.10 s; at `nside = 512` (`lmax = 1024`), solve is 1.55 s vs 0.86 s and generation is 0.63 s vs 0.33 s.

Numbers in `results/gptg_validation.json`, from:

```bash
OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
    python scripts/validate_gptg.py
```

![GPTG power spectrum, PDF, peak and minimum counts against shifted lognormal and PM](../figures/gptg_validation.png)

*12 realisations at `nside = 256` against the 20-arcmin $64^3$ PM convergence map. Left: all three models reproduce the target power spectrum. Middle: one-point PDF ratio to the PM map (with the Takahashi et al. `r000` 5-arcmin shifted-lognormal void-floor drop shown dotted for reference). Right: peak (solid) and minimum (dashed) counts.*

## Limits

- **Local point transform.** Like lognormal, GPTG creates no halos and only the bispectrum implied by the one-point PDF.
- **Parameters must be calibrated.** `fit_gptg_params` fits empirical quantiles of a reference map; it does not predict parameters from cosmology alone.
- **No public reference code.** Zhong et al. (2025) releases no code for the transforms; validation is against the exact `lognormal` limit, multi-shell spectral recovery, and a reduced-resolution $64^3$ PM lightcone.
- **Reduced-resolution validation.** The full Takahashi et al. (2017) `r000` 20-shell fit at `nside = 1024` (32 GB per shell file) and 5-arcmin HOS check remain to be run on a cluster where `NBODY_WORK` is staged.
