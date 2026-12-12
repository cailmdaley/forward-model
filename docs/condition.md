# Constrained Realizations (`fwdmodel.condition`)

`fwdmodel.condition` provides pure-JAX, end-to-end differentiable constrained realization tools with explicit white-noise latents and no internal RNG:

1. **`condition_hr` (+ `condition_hr_operators`, `min_norm_cross_cov`)**: exact per-$\ell$ harmonic-space Hoffman–Ribak conditioning of correlated Gaussian shell $a_{\ell m}$s, unifying the three legacy implementations (`dr1_cmbx`, `sp_validation` branch `feat/unions-synthetic-toolbox`, and `data-conditioned-sbi/src/dcsbi/glass_sim.py`).
2. **`condition_hr_masked_resid`**: 1-step pixel-masked residual Hoffman–Ribak conditioning (`HR-masked-resid`) for masked HEALPix maps with homogeneous noise, reusing `condition_hr_operators` and the memory-safe shell-scan projection/gain path.
3. **`solve_map_latents` / `masked_convergence_neg_log_posterior`**: gradient-based MAP and Perturbed-Data MAP (Randomize-then-Optimize, RTO) conditioning of the Gaussian or lognormal + Born convergence forward model on masked, noisy pixel-space convergence maps via `jax.value_and_grad` and L-BFGS-B. Calling `solve_map_latents(..., model="lognormal")` emits a `UserWarning` flagging that `LN-MAP` and uncorrected `LN-RTO` are biased and not valid posterior samples.

---

## 1. Unifying the Three Legacy Hoffman–Ribak Implementations

All three legacy implementations solve a special case of per-$\ell$ multivariate Gaussian conditioning for $S$ shell harmonic modes $a_{\ell m}$ given $M$ observed modes $d_{\ell m}$:

$$a_{\rm cond} = a_{\rm sim} + K_\ell (d_{\rm obs} - d_{\rm sim}), \qquad K_\ell = C_{ad,\ell} S_{{\rm obs},\ell}^{-1}, \qquad d_{\rm sim} = H_\ell^T a_{\rm sim} + L_{R,\ell} u_{\rm noise},$$

where $H_\ell = C_\ell^{-1} C_{ad,\ell}$ and $R_\ell = S_{{\rm obs},\ell} - C_{ad,\ell}^T C_\ell^{-1} C_{ad,\ell} \succeq 0$. For a noisy linear combination $d = W a + n$, this simplifies directly to $C_{ad} = C W^T$, $H = W^T$, $S_{\rm obs} = W C W^T + N$, and $R = N$ without inverting $C_\ell$.

| Aspect | `dcsbi/glass_sim.py` (inspected from source) | `dr1_cmbx` `feat/glass-constrained` (`cail` `0ef9b38`, from `pando` spec/scripts) | `sp_validation` `feat/unions-synthetic-toolbox` (unpushed on Fir, from `pando` tapestry/fiber) | `fwdmodel.condition.condition_hr` |
|---|---|---|---|---|
| **Sampling method** | Direct per-$\ell$ `eigh(C_cond)` ($S\times S$ eigendecomposition; breaks pairing with unconstrained draws) | Two-pass Hoffman–Ribak over banded `iternorm` (`ncorr`) | Two-pass Hoffman–Ribak over banded `iternorm` (`ncorr`) | Single-call pure-JAX Hoffman–Ribak over full Cholesky or banded `ncorr` |
| **Observation model** | Multi-observable ($M\ge 1$) linear $d=Wa+n$ with diagonal $N_\ell$ and $C_{ad}=C_G W^T$ | Scalar ($M=1$) external $\kappa_{\rm in}$ with observable minimum-norm $c = C_G A (A^T C_G A)^{-1} t_L$ (Stein's lemma) | Both Mode A (external $\kappa_{\rm CMB}$, Stein's lemma) and Mode B (noisy multi-bin Wiener draws) | Both linear `(obs_weights, noise_cov)` (scalar, diagonal, or full $M\times M$) and external `(cross_cov, obs_cov)` + `min_norm_cross_cov` |
| **Realizability cap (`f_cond_cap`)** | None (unneeded for $C_{ad}=C_G W^T$, $N\ge 0$) | Caps $f_{\rm pre} = h^T c / C_{\rm in}$ at `0.98` via $s_\ell = \sqrt{0.98/f_{\rm pre}}$; production gate forbids $s_\ell \ne 1$ in $\ell\in[100,3000]$ | Caps $f_{\rm pre}$ at `0.98` (Mode A) | Optional `f_cond_cap` for any $M\ge 1$ via $\lambda_{\max}(S^{-1/2} F S^{-1/2})$, audited in `condition_hr_operators` |
| **Pixel window** | Unpixelized | Bakes $P_\ell$ into `gls`, `P * kappa_in`, `P^2 * C_in` | Unpixelized | Unpixelized (`obs_weights` may be `(M, S, nl)` if an explicit filter is wanted) |
| **RNG & differentiability** | Internal `np.random.Generator`; NumPy loop over $\ell$ | Internal `SeedSequence([seed, 0x434D4258])` | Internal `SeedSequence` | Explicit `(latents, noise_latents)`; JIT-compiled & differentiable w.r.t. all array inputs |

---

## 2. Validation of `condition_hr`

Tested on 5 correlated Planck18 CAMB matter shells ($z \in [0, 1.5]$, `ncorr=3`, `lmax=128`, conditioned on $\ell \in [2, 64]$ with a noisy Born convergence observation having $\text{SNR}=1$ at $\ell=40$, $N=500$ draws), plus unit tests in [tests/test_condition.py](../tests/test_condition.py):

- **Value-for-value vs `dcsbi._draw_multivariate_alms`**: exact conditional mean $\mu_{\ell m} = K_\ell d_{\ell m}$ agrees to **max abs $8.7\times 10^{-18}$, rel $5.2\times 10^{-16}$**; per-$\ell$ Wiener gain $K_\ell$ and conditional covariance $C_{{\rm cond},\ell}$ agree to $< 10^{-13}$.
- **Value-for-value vs `dr1_cmbx` two-pass external-field formula** (with `min_norm_cross_cov` and active `f_cond_cap=0.98`): agrees to **$< 10^{-13}$ relative** across all $(\ell, m)$.
- **Exact `iternorm` banded covariance**: $L L^T$ of `lognormal._iternorm_weights` matches band-truncated `gls` to $< 10^{-13}$; unconditioned modes ($\ell > \ell_{\rm cond}$ or $\ell < \ell_{\min}$) are **bit-identical** to `lognormal.correlate_latents`; noiseless linear conditioning satisfies $W a_{\rm cond} = d_{\rm obs}$ to $< 10^{-12}$.
- **Ensemble conditional mean & covariance ($N=500$, 1905 $(i, j, \ell)$ entries)**:
  - Mean reduced $\chi^2 = 0.994$ across $\ell \in [2, 128]$.
  - Projected $\kappa$ conditional variance ratio $\hat{C}_{\rm cond} / C_{\rm cond}^{\rm analytic} = 1.0010$ ($\ell \le 64$) and $1.0001$ ($\ell > 64$).
  - Normalized covariance pulls across all $(i, j, \ell)$: mean $+0.019$, std $0.977$, max $|z| = 3.49$.
- **Gradients (`jax.grad` / `jax.jvp` / `jax.vjp`) vs central finite differences**: relative error $< 10^{-6}$ in `test_condition.py` w.r.t. `gls`, `obs_alm`, `obs_weights`, `noise_cov`, `latents`, and `noise_latents`, and $< 5.3\times 10^{-11}$ VJP-FD / $< 8.6\times 10^{-15}$ JVP-VJP transpose across all 10 `condition` cases in [tests/test_gradients.py](../tests/test_gradients.py), including `min_norm_cross_cov(..., eigenvalue_rtol=...)` on both zero-$\ell_{0,1}$ (`2.22e-11`) and rank-deficient $\ell \ge 2$ (`1.72e-11`) projections via the constant-rank Moore–Penrose `custom_jvp` in `_safe_pinv_spd`.
- **Exact masked Gaussian RTO unit test (`nside=8, lmax=10`)**: L-BFGS-B MAP matches dense matrix-inversion posterior mean $(I + A^T W A)^{-1} A^T W d$ to $< 10^{-6}$, and 120 RTO draws match the closed-form posterior mean and pixel variance inside and outside the half-sky mask within Monte Carlo error.
- **`condition_hr_masked_resid` unit tests (`nside=32, lmax=64, S=3`, northern cap $\theta < 65^\circ$, $N=80$ paired draws)**:
  - Matches the inline `HR-masked-resid` formula value-for-value to `< 1e-14`, returns bit-identical unconstrained `a_sim` on an empty mask, and matches full-sky `condition_hr` to `4.77e-6` relative L2 (`niter=3`).
  - Preserves outside-mask variance (`Var_out / Var_uncond = 0.9985`; far exterior $\theta > 100^\circ$: `1.0001`), fixing naive `HR-masked`'s outside-mask zero-pull (`0.5937`), while cutting inside-mask low-pass ($\ell \le 20$) residual RMS to `0.6761×` unconstrained (`0.7777×` full-band).
  - Supports both linear (`obs_weights`, auto-derived homogeneous white noise from `sigma_pix` or explicit `noise_cov`) and external-field (`cross_cov`, `obs_cov`, `projection`, `f_cond_cap`) modes.
- **Runtime warnings on biased lognormal modes**: `solve_map_latents(..., model="lognormal")` emits `UserWarning` for both `LN-MAP` and uncorrected `LN-RTO`, while `model="gaussian"` (exact masked Gaussian RTO) runs silently.

![Hoffman-Ribak validation](condition_hr_validation.png)

---

## 3. Gradient-Based Conditioning on Masked, Noisy Lognormal Convergence Maps

### Experimental setup
Five Planck18 CAMB lognormal matter shells ($z \in [0, 1.5]$, `ncorr=3`, shift $\lambda=1$) projected by exact Born weights onto a source plane at $z_s = 1.5$, evaluated at **`nside=256, lmax=512`** ($N=20$ ensemble draws) and **`nside=512, lmax=1024`** ($N=8$ ensemble draws) on 8 CPU cores (Narval `def-waerbeke_cpu`).

- **Mask**: extragalactic cap ($\theta < 70^\circ$) with five $5^\circ\text{--}6^\circ$ circular holes punched out ($f_{\rm sky} = 0.316$).
- **Noise**: white pixel noise with fixed physical power spectrum $N_\ell = C_{100}^{\kappa\kappa} = 1.518 \times 10^{-8}$ ($\text{SNR} = 1$ at $\ell = 100$; $\sigma_{\rm pix} = 0.0308$ at `nside=256` and $0.0616$ at `nside=512`).
- **Truth**: $\text{std}(\kappa) = 0.0097$ (`nside=256`, skewness $0.288$) and $0.0126$ (`nside=512`, skewness $0.378$).

### Methods compared
- **Deterministic posterior modes (zero latent noise, apples-to-apples):**
  - `LN-MAP`: L-BFGS-B minimization of $\frac{1}{2}\|M(d - \kappa_{\rm LN}(z))/\sigma_{\rm pix}\|^2 + \frac{1}{2}\|z\|^2$ from $z = 0$ (verified unique to $2.3\text{--}3.5\times 10^{-6}$ relative RMS against random initialization).
  - `G-MAP`: same masked L-BFGS-B optimization for the linear Gaussian convergence model $\kappa_G(z)$.
  - `HR-masked-mean` / `HR-fullsky-mean`: zero-latent harmonic Wiener means from `condition_hr` on $M \cdot d$ and on the unmasked oracle map.
- **Constrained realization ensembles (paired white-noise latents):**
  - `HR-masked`: naive `condition_hr` on `map2alm(M * d)` followed by lognormal shell synthesis.
  - `HR-masked-resid`: steelman non-iterative harmonic HR masking the pixel-space residual $M(d - \kappa_{{\rm sim},G} - n_{\rm sim})$ before applying diagonal harmonic gain $K_\ell$.
  - `HR-fullsky`: oracle harmonic HR given the unmasked noisy map.
  - `G-RTO->LN`: exact masked Gaussian RTO via engine gradients, mapping the resulting Gaussian shell alms through the lognormal transform.
  - `LN-RTO`: perturbed-data MAP (uncorrected RTO) directly through the nonlinear lognormal forward model.

### Quantitative results

#### Deterministic modes (`nside=256` / `nside=512`)

| Mode | `nside` | Wall (s) | Iters | $\bar{\kappa}_{\rm out}$ | LP RMS in (centered) | $r(\ell \approx 6,\,25,\,100,\,\ell_{\max})$ | $\text{Var}_{\rm in}/\text{Var}_{\rm true}$ | $\text{Var}_{\rm out}/\text{Var}_{\rm true}$ | Skew (in / out) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| `LN-MAP` | 256 | 3.69 | 16 | $-0.00191$ | `0.00298` (`0.00265`) | `0.849, 0.878, 0.729, 0.345` | `0.330` | `0.0015` | `0.298 / 5.71` |
| `G-MAP` | 256 | 2.80 | 13 | $+0.00005$ | `0.00267` (`0.00267`) | `0.854, 0.874, 0.727, 0.344` | `0.323` | `0.0012` | `0.036 / -0.42` |
| `HR-masked-mean` | 256 | 0.10 | — | $+0.00002$ | `0.00267` (`0.00267`) | `0.849, 0.875, 0.727, 0.344` | `0.322` | `0.0005` | `0.036 / 0.76` |
| `HR-fullsky-mean` | 256 | 0.10 | — | $+0.00004$ | `0.00264` (`0.00264`) | `0.851, 0.873, 0.728, 0.345` | `0.324` | `0.3248` | `0.037 / 0.05` |
| `LN-MAP` | 512 | 16.76 | 18 | $-0.00335$ | `0.00360` (`0.00261`) | `0.929, 0.858, 0.673, 0.228` | `0.226` | `0.0012` | `0.381 / 4.64` |
| `G-MAP` | 512 | 10.98 | 12 | $+0.00002$ | `0.00261` (`0.00261`) | `0.934, 0.858, 0.672, 0.227` | `0.214` | `0.0006` | `0.067 / -2.30` |
| `HR-masked-mean` | 512 | 0.28 | — | $+0.00000$ | `0.00261` (`0.00261`) | `0.934, 0.858, 0.672, 0.227` | `0.213` | `0.0002` | `0.068 / -1.95` |
| `HR-fullsky-mean` | 512 | 0.28 | — | $+0.00004$ | `0.00259` (`0.00259`) | `0.930, 0.860, 0.672, 0.227` | `0.214` | `0.2142` | `0.067 / 0.04` |

#### Constrained sample ensembles (`nside=256`, $N=20$; `nside=512`, $N=8$; 8 CPU threads)

| Ensemble | `nside` | Median wall / draw | Iters | LP RMS (in / edge / out) | $\text{Var}$ ratio (in / out) | High-$\ell$ $C_\ell / C_\ell^{\rm th}$ (in / out) | Skew (in / out) | Single-draw $r(\ell \approx 6,\,25,\,100)$ |
|---|---:|---:|---:|---|---|---|---|---|
| `Unconstrained` | 256 | `0.043 s` | — | `0.00628 / 0.00634 / 0.00622` | `1.001 / 1.000` | `1.001 / 1.000` | `0.279±0.003 / 0.279±0.002` | `0.095, 0.023, 0.001` |
| `HR-masked` | 256 | `0.100 s` | — | `0.00370 / 0.00369 / 0.00510` | `0.996 / 0.672` | `0.995 / 0.751` | `0.282±0.002 / 0.228±0.001` | `0.741, 0.787, 0.537` |
| `HR-masked-resid` | 256 | `0.088 s` | — | `0.00374 / 0.00382 / 0.00620` | `1.000 / 1.000` | `0.997 / 1.001` | `0.283±0.002 / 0.279±0.002` | `0.737, 0.787, 0.536` |
| `G-RTO->LN` | 256 | `2.88 s` | 13.1 | `0.00374 / 0.00385 / 0.00620` | `0.999 / 1.001` | `0.996 / 1.002` | `0.287±0.002 / 0.279±0.002` | `0.766, 0.779, 0.531` |
| `LN-RTO` | 256 | `4.35 s` | 19.4 | `0.00378 / 0.00388 / 0.00620` | `1.018 / 0.995` | `1.016 / 0.996` | `0.305±0.002 / 0.279±0.002` | `0.688, 0.780, 0.534` |
| `HR-fullsky` (oracle) | 256 | `0.105 s` | — | `0.00367 / 0.00359 / 0.00365` | `0.996 / 1.004` | `0.995 / 1.005` | `0.283±0.002 / 0.290±0.001` | `0.748, 0.786, 0.538` |
| `Unconstrained` | 512 | `0.182 s` | — | `0.00625 / 0.00611 / 0.00622` | `1.001 / 1.000` | `0.999 / 1.000` | `0.371±0.003 / 0.372±0.001` | `-0.049, 0.004, 0.010` |
| `HR-masked` | 512 | `0.280 s` | — | `0.00372 / 0.00374 / 0.00508` | `1.002 / 0.777` | `0.999 / 0.857` | `0.382±0.002 / 0.329±0.001` | `0.825, 0.739, 0.449` |
| `HR-masked-resid` | 512 | `0.375 s` | — | `0.00371 / 0.00381 / 0.00621` | `1.002 / 1.000` | `1.001 / 1.000` | `0.380±0.002 / 0.372±0.001` | `0.844, 0.717, 0.449` |
| `G-RTO->LN` | 512 | `10.99 s` | 12.0 | `0.00372 / 0.00382 / 0.00620` | `0.998 / 1.001` | `0.995 / 1.001` | `0.377±0.002 / 0.372±0.001` | `0.801, 0.739, 0.450` |
| `LN-RTO` | 512 | `21.54 s` | 23.1 | `0.00392 / 0.00400 / 0.00620` | `1.047 / 0.987` | `1.043 / 0.987` | `0.424±0.002 / 0.368±0.001` | `0.704, 0.733, 0.455` |
| `HR-fullsky` (oracle) | 512 | `0.280 s` | — | `0.00369 / 0.00367 / 0.00369` | `1.001 / 0.999` | `0.997 / 1.002` | `0.381±0.002 / 0.378±0.001` | `0.820, 0.741, 0.450` |

![Masked maps nside=256](condition_maps_nside256.png)
![Masked diagnostics nside=256](condition_diagnostics_nside256.png)
![Masked maps nside=512](condition_maps_nside512.png)
![Masked diagnostics nside=512](condition_diagnostics_nside512.png)
![One-point skewness comparison](condition_skewness.png)

---

## 4. Honest Assessment: What Differentiability Buys (and What It Doesn't)

1. **Pure MAP is not a posterior sample — and on a lognormal field it also has a negative mean offset.**
   In `LN-MAP`, modes outside the mask and noise-dominated small scales shrink to $z = 0$, collapsing small-scale power to $0.05\text{--}0.12\times$ inside the mask and variance to $0.001\times$ outside the mask. Worse, because $\delta_s = \exp(g_s - \sigma_s^2/2) - 1$, setting $g_s \to 0$ outside the mask produces a constant negative offset $\bar{\kappa}_{\rm out} \approx -\frac{1}{2}\sum_s w_s \sigma_s^2$ (`-0.0019` at `nside=256`, `-0.0034` at `nside=512`), blowing up outside-mask skewness to `4.6–5.7`.

2. **Uncorrected Perturbed-Data MAP (RTO) is exact for the masked Gaussian model, but biased on the nonlinear lognormal model.**
   - For the linear masked Gaussian forward model (`G-RTO`), the Jacobian $J_f$ is constant, so solving $\min_z \frac{1}{2}\|W^{1/2}(d - f(z)) + \eta\|^2 + \frac{1}{2}\|z - z_0\|^2$ produces an **exact** posterior sample on arbitrary masks and spatially inhomogeneous noise maps. Mapping those Gaussian shell alms through the lognormal transform (`G-RTO->LN`) preserves small-scale $C_\ell$ (`0.995–1.002`) and skewness (`0.377 ± 0.002` in, `0.372 ± 0.001` out) with zero bias, in 12–13 L-BFGS-B iterations (`2.9 s` at `nside=256`, `11.0 s` at `nside=512`).
   - For the nonlinear lognormal model (`LN-RTO`), uncorrected RTO omits the Riemannian volume factor $\sqrt{\det(I + \sigma^{-2} J_f(z)^T M J_f(z))}$. Because $\partial \delta_s / \partial g_s = e^{g_s - \sigma_s^2/2}$ increases exponentially with $g_s$, omitting this Jacobian biases shell 0's Gaussian mean positive inside the mask (`+0.024` at `nside=256`, `+0.069` at `nside=512`), multiplying small-scale inside-mask power by $e^{2\bar{g}_{\rm in}}$ (`+1.6%` at `nside=256`, `+4.3%` at `nside=512`), inflating inside-mask skewness (`+9%` to `+14%`), and creating a balancing negative shift outside the mask (`-1.3%`) that degrades $r(\ell \approx 6)$ from `0.80` to `0.70`.
   - **What makes it a true non-Gaussian posterior sample:** HMC or NUTS (directly consuming `masked_convergence_neg_log_posterior`'s `jax.value_and_grad`) or Metropolis-adjusted RTO using the exact Jacobian determinant (intractable at $D \sim 10^6$, leaving HMC/NUTS as the practical exact route, at $\sim 10\text{--}50$ `value_and_grad` calls per effective sample).

3. **On a homogeneous-noise convergence mask, the gain of differentiating through the lognormal likelihood over masked Gaussian conditioning is small.**
   - Naive harmonic `HR-masked` fails badly **outside** the mask (`0.20×` power at low $\ell$, `0.67–0.78×` total variance, `-11%` to `-18%` skewness) because masked zeros are treated as observed zeros.
   - However, a 1-step pixel-masked residual heuristic (`HR-masked-resid`, `0.09 s` / `0.38 s`) already fixes the outside-mask zero-pull and comes within ~1% of `G-RTO->LN` on this large contiguous homogeneous-noise cap, at ~30× lower cost.
   - Comparing deterministic modes (`LN-MAP` vs `G-MAP`), the lognormal likelihood improves $r(\ell)$ by at most $\Delta r \le 0.004$ and gives the same centered large-scale RMS (`0.00261` vs `0.00261` at `nside=512`).
   - **Where differentiability genuinely wins** is (a) **spatially inhomogeneous noise** $\sigma_p$ and complex/disconnected masks where no scalar harmonic $N_\ell$ exists (`G-RTO->LN` is exact and takes only 12–13 iterations in white-noise coordinates because the Hessian condition number is $1 + \max_\ell \text{SNR}_\ell \sim 10$), (b) **spin-2 masked shear conditioning** (conditioning directly on masked $(\gamma_1, \gamma_2)$ without E/B leakage), and (c) **exact HMC/NUTS** on high-SNR, strongly non-Gaussian tracers (e.g. low-$z$ galaxy density shells) where the Gaussian approximation actually breaks down.
