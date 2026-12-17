# 3D Redshift-Space Forward Mocks (`narcissus.fullshape.mocks`)

`fullshape.mocks` generates differentiable 3D redshift-space galaxy mocks, in periodic boxes with a fixed line of sight or on lightcones with a radial one.
Matter moves by the Zel'dovich approximation, second-order Lagrangian perturbation theory (2LPT), a FastPM particle mesh, or a lognormal field with Zel'dovich velocities; galaxies follow Lagrangian or Eulerian bias or a smooth five-parameter Zheng et al. (2007) halo occupation distribution (HOD).
Survey effects follow: angular masks, radial selection with FKP weights, photometric-redshift scatter with catastrophic outliers, and fibre collisions.
It shares the units and cosmology of [`nbody`](nbody.md) and [`theory`](theory.md) (Mpc, Mpc$^{-1}$, km/s, degrees).

## Usage

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fullshape import mocks

cosmo = theory.Cosmology(omega_m=0.31, omega_b=0.049, h=0.677, n_s=0.966, sigma_8=0.81, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 10.0, 256)
pk0 = theory.linear_matter_power(cosmo, k, jnp.asarray(0.0))
latents = jax.random.normal(jax.random.key(0), (64, 64, 64))

cat = mocks.sample_box_catalog(cosmo, latents, k, pk0, box_size=1500.0, z=0.8, nbar=4e-4,
                               key=jax.random.key(1), model="2lpt", b1=1.8, sigma_z=0.01, f_cat=0.02)
delta_s = mocks.paint_cic(cat.pos_rsd, box_size=1500.0, n_mesh=128)
k_eff, pk_ells, _ = mocks.measure_pk_multipoles(delta_s, box_size=1500.0, k_edges=np.linspace(0.01, 0.20, 20),
                                                shot_noise=1500.0**3 / cat.pos_rsd.shape[0])
```

`model` is `"za"`, `"2lpt"` or `"pm"`; `los` is an axis, a vector or `"radial"` on a lightcone.
Discrete catalogues are not differentiable; for gradients, paint continuous weights (`lagrangian_bias_weights`, `sample_hod_galaxies`, `apply_fiber_collisions(..., differentiable=True)`).

## Validation

- **Growth-rate closure.** A linear Kaiser fit on $k \in [0.015, 0.065]\,\mathrm{Mpc}^{-1}$ to 12 realisations, averaged over three lines of sight, at $z = 0.8$ with $\sigma_{\rm NMAD} = 0.01$ and 2% outliers, recovers $f\sigma_8 = 0.4414 \pm 0.0059$ from particle-mesh mocks against a true 0.4518 ($-2.3\%$, $-1.75\sigma$), and $b_1\sigma_8$ to $+0.56\%$.
- **Spectroscopic case.** At $z = 0.5$ with exact redshifts the same fit gives $f\sigma_8$ low by 4.00% for particle-mesh mocks, within the shift expected of a linear model at these scales (see Limits).
- **Lightcone.** A lightcone over $0.15 < z < 0.35$ yields 83,384 galaxies with mask, $n(z)$, photometric-redshift scatter and fibre collisions in 5.1 s, with measured $\sigma_{\rm NMAD} = 0.01017$ for an input of 0.01.
- **Gradients.** Reverse-mode gradients through boxes, lightcones and survey effects match finite differences; a forward and gradient pass at $32^3$ takes 13 ms (2LPT) and 205 ms (5-step particle mesh) on 8 CPUs.

Numbers from `scripts/validate_fullshape_mocks.py` and `tests/test_fullshape_mocks.py`.

## Limits

- Linear Kaiser fits to these nonlinear mocks are biased by 3% to 10% in $f\sigma_8$ for $k \gtrsim 0.05\,\mathrm{Mpc}^{-1}$; pair the mocks with [`fullshape.eft`](fullshape_eft.md) for full-shape inference.
- Lightcones with `model="pm"` evolve the box to the middle of the lightcone and drift along linear growth, so for $\Delta z \gtrsim 1$ use [`nbody`](nbody.md) shells instead.
- Poisson sampling and exact fibre collisions (`differentiable=False`) break the gradient.
