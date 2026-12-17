# `recipes`: end-to-end forward models

A recipe composes `narcissus` stage tools into one deterministic forward model for a specific analysis.
Each recipe is a short module in `narcissus.recipes` with no base classes, no registries, and no configuration layers.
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
- `cond`: dict of static settings and fixed survey conditions (`shells`, `nside`, `lmax`, masks, noise levels, source positions, band edges, priors, and optional `observe` callable). Close over `cond` when you call `jax.jit`, and write a lambda over a leaf of `cond` when you differentiate with respect to a survey or selection parameter.
- `log_density` sums the parameter log prior from `numpyro.distributions`, $-\frac{1}{2}\sum z^2$ over the normal field latents, and the Gaussian noise log-probability on `data`.

## Trace keys

`simulate` returns a dict keyed by the objects of the forward model, omitting stages the recipe does not have.

| Key | Contents | `cmb_lensing` | `shear` |
|---|---|---|---|
| `f` | True sky fields (`delta`, `kappa`, `kappa_ia`, `shear_alm`) | Yes | Yes |
| `c` | True galaxy catalog (dict of equal-length 1D arrays) | No | Yes |
| `c_hat` | Measured catalog from `cond["observe"](c, cond, latents["observe"])`, rows aligned with `c`, plus `weight` | No | Yes |
| `f_hat` | Observed or reconstructed map (`(npix,)` or `(n_bins, 2, npix)`) | Yes | Yes |
| `d` | Summary data vector (pseudo-$C_\ell$ bandpowers in JAX via `fields.sht`) | Yes | Yes |

## Usage

### CMB lensing (`narcissus.recipes.cmb_lensing`)

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.recipes import cmb_lensing

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 2.0, 6)),
    "nside": 32, "lmax": 48, "mask": mask, "noise_sigma": 0.015,
    "ell_edges": np.array([4, 12, 20, 30, 40, 48]),
}
theta = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811)}
latents = cmb_lensing.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond))(theta, latents)
lp = jax.jit(lambda th, z: cmb_lensing.log_density(th, z, trace["f_hat"], cond))(theta, latents)
```

`cmb_lensing` computes shell spectra with `cosmology.theory`, generates lognormal (or Gaussian, with `matter_model="gaussian"`) matter shells with `fields.lognormal`, projects them with Born CMB lensing plus an optional high-$z$ Gaussian tail (`include_tail=True`), adds masked pixel noise, and measures spin-0 pseudo-$C_\ell$ bandpowers with `fields.sht`.

### Cosmic shear (`narcissus.recipes.shear`)

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.recipes import shear

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 1.8, 10)),
    "z_nz": z_nz, "nz": nz, "nside": 32, "lmax": 40,
    "ra": ra, "dec": dec, "tomo_bin": tomo_bin,
    "ell_edges": np.array([4, 12, 20, 28, 36]), "sigma_e": 0.26, "response": 0.85,
}
theta = {
    "omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811),
    "a_ia": jnp.asarray(0.5), "m": jnp.zeros(2), "dz": jnp.zeros(2),
}
latents = shear.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
```

`shear` shifts `nz` by `theta["dz"]`, builds matter shells, projects Born lensing and NLA intrinsic alignments, paints galaxies at the fixed `(ra, dec)` positions in `cond` with `galaxies.catalog.paint_sources`, runs `cond["observe"](c, cond, latents["observe"])` (defaulting to `shear.default_observe`, which applies response, multiplicative bias `m`, and measurement noise), bins weighted shear maps `f_hat`, and computes tomographic E-mode pseudo-$C_\ell$ bandpowers `d`.

## Validation

Run the full recipe test suite with `OMP_NUM_THREADS=2 pytest tests/test_recipes.py` (which runs under the `jaxtyping` import hook with `beartype`).

- **Shapes (`jax.eval_shape`)**: verified every trace key and scalar `log_density` output for both recipes, plus custom `cond["observe"]` substitution in `shear`.
- **Gradients (`jax.test_util.check_grads`, `fwd` and `rev`, `eps = 1e-6`, `rtol = 1e-4`)**: verified `d` and `log_density` with respect to every parameter in `theta` and every latent array in `latents` for both recipes.
- **Adjoint identity (`jax.linear_transpose`)**: verified $\langle A z, y \rangle = \langle z, A^\top y \rangle$ to $10^{-12}$ relative error for `latents["matter"]` to `f_hat` with Gaussian shells in both recipes.
- **Ensemble closure against `cosmology.spectra`**:
  - `cmb_lensing` (64 lognormal simulations, `nside = 32`, `lmax = 48`, 6 shells with high-$z$ tail, apodized mask, `noise_sigma = 0.015`): bandpower ratios `1.0023` to `1.0087` against exact spin-0 MASTER-coupled `CMBLensing` plus pixel noise, $\chi^2 / \text{dof} = 1.02 / 5$ ($\text{PTE} = 0.961$).
  - `shear` (48 lognormal simulations, `nside = 32`, `lmax = 40`, 14 equal-distance shells, 2 bins, `a_ia = 0.8`, `m = [0.03, -0.02]`, `dz = [0.02, -0.015]`, partial-sky footprint, `sigma_e = 0.002`, `sigma_meas = 0.0005`, `response = 0.85`): bandpower ratios `0.990` to `1.035` across pairs `(0, 0)`, `(0, 1)`, and `(1, 1)` against exact spin-2 MASTER-coupled `WeakLensing` plus shape and measurement noise, $\chi^2 / \text{dof} = 23.03 / 12$ ($\text{PTE} = 0.027$).
- **Field-level parameter recovery**: HMC sampling `sigma_8` and `latents["matter"]` directly from `cmb_lensing.log_density` on a masked noisy map (`nside = 16`, `lmax = 16`, 3 lognormal shells, `noise_sigma = 0.003`, prior $\mathcal{N}(0.80, 0.15^2)$, truth $\sigma_8 = 0.86$) recovers $\sigma_8 = 0.8324 \pm 0.0463$ ($z = -0.60$, acceptance rate `0.850`), with posterior-mean convergence correlation $r = 0.8977$ on the mask.
- **Throughput (jitted on this CPU, `OMP_NUM_THREADS=2`, `float64`)**: `cmb_lensing` (`nside = 32`, `lmax = 48`, 6 shells with tail) runs at `6.10` simulations/s (`164.0 ms`) varying `theta` and `6.38` simulations/s (`156.7 ms`) at fixed `theta`; `shear` (`nside = 32`, `lmax = 40`, 8 shells, 2 bins, 17,536 galaxies) runs at `8.40` simulations/s (`119.1 ms`) varying `theta` and `8.41` simulations/s (`118.9 ms`) at fixed `theta`.

## Limitations

- `cmb_lensing` models uncorrelated pixel noise in `f_hat` and `log_density`; for colored reconstruction noise $N_\ell$ or harmonic filtering, pass `f["kappa"]` to `fields.cmb.observe_cmb`.
- `shear` conditions on fixed source positions `(ra, dec)` and models NLA intrinsic alignments; it does not include source clustering or TATT quadratic terms.
- `shear.log_density` evaluates a pixel-space Gaussian likelihood on weighted shear maps `f_hat`, which assumes the weak-shear linear-ellipticity limit for the per-pixel variance.
