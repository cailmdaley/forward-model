# `condition`: constrained realisations

## What it does

`condition` draws matter shells that are consistent with an observed map: realisations of the lognormal lightcone whose projection matches the data where the data say something and is random where it doesn't.
It does this in two ways.

**Harmonic conditioning (Hoffman–Ribak).** For Gaussian shell $a_{\ell m}$ and observed modes $d_{\ell m}$, an unconstrained draw $a_{\rm sim}$ is corrected by the per-$\ell$ Wiener gain, $a_{\rm cond} = a_{\rm sim} + K_\ell (d_{\rm obs} - d_{\rm sim})$ with $K_\ell = C_{ad,\ell} S_{{\rm obs},\ell}^{-1}$.
`condition_hr` does this exactly, in one call, for a linear observation $d = W a + n$ (one or several observables, diagonal or full noise) or for an external field given its cross-covariance with the shells (a CMB-lensing map, say).
Modes outside the conditioned range are bit-identical to an unconstrained draw from the same latents, so constrained and unconstrained mocks stay paired.
It replaces three earlier implementations (`dr1_cmbx`, `sp_validation` and `dcsbi`) with one that takes explicit latents and is differentiable.

**Masked maps in one step.** `condition_hr_masked_resid` applies the same gain to the masked pixel-space residual between the observed map and the unconstrained draw's projection, so the unobserved sky keeps its full variance.
It needs homogeneous noise.

**Gradient-based conditioning in pixel space.** Harmonic conditioning needs isotropic noise and a full sky.
For a masked map with any noise, `solve_map_latents` minimises the negative log-posterior of the white-noise latents through the lognormal and Born forward model with L-BFGS-B, using `jax.value_and_grad`.
Passing a perturbed prior mean and noise (`prior_mean=`, `pix_noise_std=`) turns the mode-finder into randomise-then-optimise (RTO): one posterior draw per solve, exact when the forward model is linear.

## Use it

```python
from narcissus.fields import condition

a_cond = condition.condition_hr(gls, obs_alm, latents,
                                obs_weights=W, noise_cov=N_ell,          # or cross_cov=, obs_cov=
                                noise_latents=u, lmax_cond=64, ncorr=3)  # (S, nalm) Gaussian shell alm
ops = condition.condition_hr_operators(gls, obs_weights=W, noise_cov=N_ell)   # gain, conditional covariance, audit
a_cond = condition.condition_hr_masked_resid(gls, obs_map, mask, latents,
                                             obs_weights=W, sigma_pix=sigma)  # masked map, homogeneous noise

z, info = condition.solve_map_latents(data_map, inv_var_map, gls, variances, born_weights, nside,
                                      model="gaussian",                  # or "lognormal"
                                      prior_mean=z0, pix_noise_std=eps)  # omit both for the MAP
kappa = condition.forward_convergence_map(z, gls, variances, born_weights, nside, model="lognormal")
```

`gls` are the Gaussian shell spectra from [`lognormal`](lognormal.md); `born_weights` from [`lensing`](lensing.md).
For an external field, `min_norm_cross_cov(gls, A, t)` gives the minimum-norm shell cross-covariance that reproduces target cross-spectra $t_\ell$, and `f_cond_cap=0.98` caps the conditioned fraction when that cross-covariance is not realisable.
`masked_convergence_neg_log_posterior` and `make_map_value_and_grad` expose the objective, for a sampler such as HMC.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Conditional mean, five shells, `lmax` 128 | `dcsbi._draw_multivariate_alms` | 5.2e-16 relative (8.7e-18 absolute); gain and conditional covariance < 1e-13 |
| External-field conditioning with `f_cond_cap = 0.98` | `dr1_cmbx` two-pass formula, re-implemented in the tests | < 1e-13 relative |
| Noiseless conditioning | the constraint $W a = d$ | < 1e-12 |
| 500 conditioned draws: mean and covariance | analytic conditional posterior | reduced $\chi^2$ 0.994; covariance pulls mean +0.019, std 0.977 over 1905 entries |
| `condition_hr` gradients | central finite differences | < 1e-6 relative for every array input |
| Masked Gaussian MAP and 120 RTO draws, `nside` 8 | dense posterior mean and variance | < 1e-6; variance within Monte Carlo error |
| `condition_hr_masked_resid`, cap $\theta < 65°$, `nside` 32, 80 paired draws | unconstrained variance outside the mask | 0.9985 (0.594 for `condition_hr` on the masked map); equals `condition_hr` on a full sky to 4.8e-6 |
| Derivative of `min_norm_cross_cov` at zero or repeated eigenvalues | central finite differences | 2.2e-11 and 1.7e-11 ([gradients](../validation/gradients.md)) |

The table's first and fourth rows are in `results/condition_metrics.json`; the others are assertions in `tests/test_condition.py`.

A second experiment conditions a lognormal convergence map on a masked, noisy observation: five shells to $z = 1.5$, one source plane, a 32% cap with five holes, white noise with signal-to-noise one at $\ell = 100$; `nside` 256 (20 draws) and 512 (8 draws), 8 threads.

| Method | Inside-mask variance / truth | Outside-mask variance / truth | Time per draw, `nside` 512 |
|---|---:|---:|---:|
| `condition_hr` on the masked map | 0.996, 1.002 | 0.672, 0.777 | 0.28 s |
| `condition_hr_masked_resid` | 1.000, 1.002 | 1.000, 1.000 | 0.38 s |
| Gaussian RTO, then lognormal transform | 0.999, 0.998 | 1.001, 1.001 | 11.0 s |
| RTO through the lognormal model | 1.018, 1.047 | 0.995, 0.987 | 21.5 s |

Pairs are `nside` 256, 512; the masked-residual row was measured with the same recipe written inline in `scripts/validate_condition.py`, which the module function matches to 1e-14.

![Cross-correlation with truth and power inside and outside the mask for each conditioning method at nside 512](../figures/condition_diagnostics_nside512.png)

*Bottom right: harmonic conditioning on the masked map pulls the unobserved sky toward zero (red), and the lognormal MAP collapses it (purple); every sampling method recovers full power. Bottom left: RTO through the lognormal model sits about 4% high at small scales inside the mask.*

```bash
sbatch --account=<account> --cpus-per-task=8 --mem=24G --time=0:45:00 slurm/run.sh python scripts/validate_condition.py
```

## Limits

- **`solve_map_latents(model="lognormal")` warns** when called, for the two reasons that follow.
- **A MAP is not a sample.** The lognormal MAP shrinks unobserved modes to zero latent, which in a lognormal field is a negative mean ($\bar\kappa_{\rm out} = -0.0019$ at `nside` 256, $-0.0034$ at 512) and almost no variance outside the mask.
- **RTO is exact only for a linear model.** Through the lognormal transform it omits a Jacobian factor and inflates small-scale power inside the mask by +1.6% (`nside` 256) to +4.3% (512). Draw Gaussian RTO samples and transform them, or run HMC on `masked_convergence_neg_log_posterior`.
- **On a contiguous mask with homogeneous noise, gradients buy little:** `condition_hr_masked_resid` comes within about 1% of Gaussian RTO at about 30 times lower cost. Gradient-based conditioning pays off with inhomogeneous noise, complicated masks, masked shear, or strongly non-Gaussian tracers.
- **Harmonic conditioning is Gaussian** and conditions shell $a_{\ell m}$ before the lognormal transform; it applies no pixel window.
- Conditioning on shear maps directly is not implemented.
