# `recipes`: end-to-end forward models

A recipe composes `narcissus` stage tools into one deterministic forward model for a specific analysis.
Each recipe is a short module in `narcissus.recipes` (50 to 150 lines) with no base classes, no registries, and no configuration layers.
A recipe fixes its own modeling choices (lognormal shells, reduced shear, IAU spin-2 convention) in code, so `cond` holds only required survey inputs.
You draw explicit random arrays once, pass them with your parameters through `simulate` to get every intermediate product, or pass them with your data through `log_density` for explicit-likelihood and field-level inference.

## Signatures

Every recipe exposes three plain functions:

```python
draw_latents(key, cond) -> dict              # only place a PRNG key appears
simulate(theta, latents, cond) -> dict       # deterministic; returns the trace
log_density(theta, latents, data, cond) -> scalar
```

- `theta`: dict of cosmological, nuisance, and emulator-error parameters (scalars and arrays).
- `latents`: dict of standard-normal or uniform-$[0, 1)$ arrays.
- `cond`: dict of static, required survey inputs (`shells`, `nside`, `lmax`, `cosmo_fixed`, `priors`, masks, noise levels, source positions, band edges, and observer callables). Close over `cond` when you call `jax.jit`, and write a lambda over a leaf of `cond` when you differentiate with respect to a survey or selection parameter.
- `log_density` reuses the forward helpers from `simulate`, summing the parameter log prior from `numpyro.distributions`, $-\frac{1}{2}\sum z^2$ over the normal field latents, and the Gaussian noise log-probability on `data`.

## Trace keys and catalog schema

`simulate` returns a dict keyed by the stages of the forward model, omitting stages the recipe does not have.

| Key | Contents | `cmb_lensing` | `shear` |
|---|---|---|---|
| `f` | True sky fields (`delta`, `kappa`, `kappa_ia`, `shear_alm`) | Yes | Yes |
| `c` | True galaxy catalog: `ra`, `dec`, `e_int` `(n, 2)`, `gamma` `(n, 2)`, `e` `(n, 2)`, `kappa`, `weight`, `tomo_bin` | No | Yes |
| `c_hat` | Measured catalog from `cond["observe"](c, cond, latents["observe"])`: `ra`, `dec`, `p_det`, `weight`, `e` `(n, 2)` | No | Yes |
| `f_hat` | Observed or reconstructed map (`(npix,)` or `(n_bins, 2, npix)`) | Yes | Yes |
| `d` | Summary data vector (pseudo-$C_\ell$ bandpowers in JAX via `fields.sht.pseudo_cl_bandpowers`) | Yes | Yes |

The `c` and `c_hat` dicts use one shared schema across `galaxies.catalog.paint_catalog`, `observe.analytic`, `observe.emulated`, and `observe.pixels`.

## Usage

### CMB lensing (`narcissus.recipes.cmb_lensing`)

```python
import jax, jax.numpy as jnp, numpy as np, numpyro.distributions as dist
from narcissus.cosmology import theory
from narcissus.recipes import cmb_lensing

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 2.0, 8)),
    "nside": 32, "lmax": 48, "mask": mask, "noise_sigma": 0.015,
    "ell_edges": np.array([4, 12, 20, 30, 40, 48]),
    "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
latents = cmb_lensing.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond))(theta, latents)
lp = jax.jit(lambda th, z: cmb_lensing.log_density(th, z, trace["f_hat"], cond))(theta, latents)
```

`cmb_lensing` builds a cosmology with `theory.cosmology_from_theta`, computes hybrid shell spectra with `theory.shell_cls_from_pk`, draws lognormal matter shells with `lognormal.lognormal_shells`, projects Born CMB lensing plus a high-$z$ Gaussian tail with `lensing.born_cmb_lensing`, adds masked pixel noise, and computes spin-0 bandpowers with `sht.pseudo_cl_bandpowers`.

### Cosmic shear (`narcissus.recipes.shear`)

```python
import jax, jax.numpy as jnp, numpy as np, numpyro.distributions as dist
from narcissus.cosmology import theory
from narcissus.observe import analytic
from narcissus.recipes import shear

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 1.8, 12)),
    "z_nz": z_nz, "nz": nz, "nside": 32, "lmax": 40,
    "ra": ra, "dec": dec, "tomo_bin": tomo_bin, "weight": np.ones(len(ra)),
    "ell_edges": np.array([4, 12, 20, 28, 36]), "sigma_e": 0.26, "sigma_meas": 0.02,
    "response": 0.85, "observe": analytic.observe, "draw_observe_latents": analytic.draw_latents,
    "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811), "a_ia": jnp.asarray(0.5), "m": jnp.zeros(2), "dz": jnp.zeros(2)}
latents = shear.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
```

`shear` shifts `nz` by `theta["dz"]`, projects Born tomographic convergence with `lensing.born_tomographic_convergence` and NLA alignments with `fields.alignments`, paints galaxies at the conditioned `(ra, dec)` positions with `catalog.paint_catalog`, runs `cond["observe"]`, bins weighted shear maps with `catalog.weighted_shear_maps`, and measures tomographic E-mode bandpowers with `sht.pseudo_cl_bandpowers`.
To swap in the transfer-function emulator without changing the recipe, set `"observe": emulated.observe`, `"draw_observe_latents": emulated.draw_latents`, and `"transfer": model` in `cond`.

## Validation

Run the recipe test suite under the `jaxtyping` + `beartype` import hook with:

```bash
OMP_NUM_THREADS=2 pytest tests/test_recipes.py
```

- **Shapes and observer drop-in parity (`jax.eval_shape`)**: verified every trace key and scalar `log_density` output for both recipes, and verified identical `jax.eval_shape` traces and finite gradients in `shear` when switching `cond["observe"]` between `observe.analytic.observe` and `observe.emulated.observe` with a fitted `TransferModel`.
- **Gradients (`jax.test_util.check_grads`, `fwd` and `rev`, `eps = 1e-6`, `rtol = 1e-4`)**: verified `d` and `log_density` with respect to every parameter in `theta` and every latent array in `latents` for both recipes.
- **Adjoint identity (`jax.linear_transpose`)**: verified $\langle A z, y \rangle = \langle z, A^\top y \rangle$ to $10^{-12}$ relative error for linear Gaussian shells mapped to `f_hat` in both recipes.
- **Ensemble closure against exact `cosmology.spectra` + `observe.selection.expected_cls`** (Hartlap-corrected full covariance):
  - `cmb_lensing` (64 lognormal simulations, `nside = 32`, `lmax = 48`, 6 shells with tail, apodized mask, `noise_sigma = 0.015`): bandpower ratios `1.0021` to `1.0084`, $\chi^2 / \text{dof} = 0.87 / 5$ ($\text{PTE} = 0.972$).
  - `shear` (96 lognormal simulations, `nside = 32`, `lmax = 40`, 24 equal-distance shells, 2 bins, `a_ia = 0.8`, `m = [0.03, -0.02]`, `dz = [0.02, -0.015]`, partial-sky footprint, `sigma_e = 0.005`, `sigma_meas = 0.001`, `response = 0.85`): bandpower ratios `0.962` to `1.031` across pairs `(0, 0)`, `(0, 1)`, and `(1, 1)`, $\chi^2 / \text{dof} = 14.35 / 12$ ($\text{PTE} = 0.279$).
- **Field-level posterior coverage (`narcissus.inference.sample`, `method = "mclmc"`)**: `scripts/validate_cmb_lensing_coverage.py` draws independent prior truths and noisy masked maps, samples `(sigma_8, latents["matter"], latents["tail"])` jointly from `cmb_lensing.log_density`, and checks empirical interval coverage:
  - 10 trials on this CPU (`OMP_NUM_THREADS=2 python scripts/validate_cmb_lensing_coverage.py --n-trials 10 --nside 8 --lmax 8 --n-shells 2 --noise-sigma 0.0015 --method mclmc --num-warmup 100 --num-samples 200 --num-chains 2 --seed 100`): 68% empirical coverage `7/10 = 0.700 +/- 0.145` (nominal binomial SE `0.148`), 90% coverage `10/10`, mean $z = +0.287 \pm 0.243$, mean posterior std `0.0608` (tightening prior std `0.0800` on all 10 trials), PIT KS $p = 0.435$, $\max \hat{R} = 1.114$.
  - Cluster command for 100 trials at `nside = 16`:
    `OMP_NUM_THREADS=4 python scripts/validate_cmb_lensing_coverage.py --n-trials 100 --nside 16 --lmax 16 --n-shells 3 --noise-sigma 0.003 --method mclmc --num-warmup 200 --num-samples 400 --num-chains 4`.
- **Throughput (jitted on this CPU, `OMP_NUM_THREADS=2`, `float64`)**: `cmb_lensing` (`nside = 32`, `lmax = 48`, 6 shells with tail) runs at `5.90` simulations/s (`169.5 ms`) varying `theta` and `5.17` simulations/s (`193.4 ms`) at fixed `theta`; `shear` (`nside = 32`, `lmax = 40`, 8 shells, 2 bins, 17,536 galaxies) runs at `4.55` simulations/s (`219.9 ms`) varying `theta` and `4.26` simulations/s (`234.8 ms`) at fixed `theta`.

## Limitations

- `cmb_lensing` models uncorrelated pixel noise in `f_hat` and `log_density`; for colored reconstruction noise $N_\ell$ or harmonic filtering, pass `f["kappa"]` to `fields.cmb.observe_cmb`.
- `shear` conditions on fixed source positions `(ra, dec)` and models NLA intrinsic alignments; it does not include source clustering or TATT quadratic terms.
- `shear.log_density` evaluates a pixel-space Gaussian likelihood on weighted shear maps `f_hat`, which assumes the weak-shear linear-ellipticity limit for the per-pixel variance.
