# `nbody`: matter shells from particle lightcones

`nbody` builds the same full-sky matter shells as [`lognormal`](lognormal.md), but from particles moved by gravity, so the shells carry the halos, filaments and voids that set higher-order statistics.
From a white-noise field and a linear power spectrum it draws Gaussian initial conditions in a periodic box, displaces particles with second-order Lagrangian perturbation theory (2LPT), and optionally evolves them with a particle-mesh (PM) N-body integrator using the FastPM kick-drift-kick scheme (Feng et al. 2016).
Each particle is painted onto a HEALPix shell where it crosses the observer's past lightcone in the periodically tiled box, and the shells go to [`lensing`](lensing.md) and [`clustering`](clustering.md) unchanged.
Everything is differentiable in the white noise, the linear power spectrum and the cosmology, and reverse-mode gradients cost memory independent of the number of steps, because the adjoint runs the integrator backwards (as in `pmwd`, Li et al. 2022) rather than storing the trajectory.

## Usage

```python
import jax, jax.numpy as jnp, numpy as np
from narcissus.cosmology import theory
from narcissus.fields import nbody

cosmo = theory.Cosmology(omega_m=0.279, omega_b=0.046, h=0.7, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 50.0, 1024)                          # Mpc^-1
pk = theory.linear_matter_power(cosmo, k, 0.0)
box, n = 1000.0 / 0.7, 512                                   # Mpc, particles per side
chi_edges = np.arange(21) * 150.0 / 0.7                      # 20 shells to 3000 Mpc/h

latents = jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float32)
delta = nbody.linear_field(latents, box, k, pk)
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048)
windows = nbody.shell_windows(cosmo, chi_edges)              # the same shells for theory / lognormal
```

`lpt_shells` stops at 2LPT; `pm_shells` takes a few initial steps and then one step per `shells_per_step` shells, with a force mesh of `mesh_factor * n` cells per side (default 2).
Run with `jax_enable_x64` on and particle arrays in `float32`.
For lensing, pass `chi_edges` to [`lensing.born_weights`](lensing.md) so the Born quadrature uses the shells' top-hat edges.

## Validation

The reference is the full-sky Gadget-2 lightcone of Takahashi et al. (2017), compared at `nside` 1024 through the same Born weights, for a source plane at $z_s = 1.03$.
Every model paints 20 shells to $z = 1.42$ from the reference's linear power spectrum; the lognormal model is given the reference shells' spectra.

| Model | $C_\ell^{\kappa\kappa}$ / ref. at $\ell$ = 455, 911 | Skewness / ref. at 2', 5', 10' | Wall time per lightcone |
|---|---|---|---|
| lognormal, shift 1 | 1.01, 0.99 | 0.48, 0.50, 0.54 | 10 to 17 s on 8 CPU cores, after an 18 s solve |
| lognormal, shifts fitted to the reference skewness | 1.01, 0.99 | 0.92, 0.93, 0.96 | same as lognormal |
| 2LPT, $512^3$, $1000\,h^{-1}$Mpc | 0.46, 0.23 | 0.46, 0.48, 0.55 | 9.9 s on one A100 |
| PM, 24 steps, $512^3$, $1000\,h^{-1}$Mpc | 0.95, 0.88 | 0.81, 0.83, 0.87 | 24.4 s on one A100 |

- PM with 24 steps has the reference convergence power to within 2% for $140 \le \ell \le 300$; the shortfall at higher $\ell$ is set by force resolution in the low-redshift shells.
- On a periodic box, `nbody`'s power spectrum matches `pmwd` with the same settings to 0.998, 1.000 and 1.015 at $k = 0.1$, 0.5 and $1\,h$/Mpc.
- On the one lightcone both can run ($256^3$ particles), `nbody` is 22 times faster than `jax-fli` and agrees with it in convergence power to 5% at $\ell \le 450$ and in skewness to 2%.
- On a periodic box `nbody` takes 0.65 to 1.14 times the time of `pmwd`, and its gradient fits $448^3$ particles on one 40 GB A100, more than the other differentiable PM codes tested.

Numbers from `scripts/validate_nbody.py` and `scripts/bench_nbody.py`.

![Shell and convergence statistics of lognormal, 2LPT and PM shells against the N-body lightcone](../figures/nbody_validation.png)

*PM shells recover most of the N-body convergence power and skewness, while lognormal shells with shift 1 and 2LPT carry about half the skewness.*

## Limits

- PM forces are softened at the mesh cell: with $512^3$ particles the shells below $z \approx 0.3$ lose 20% to 45% of their power at $\ell \ge 450$; no sub-grid correction is applied.
- Particle shot noise is not subtracted; it raises the power of distant shells by 4% to 19% at $\ell \ge 1400$ at $512^3$ in $1000\,h^{-1}$Mpc.
- Bilinear painting smooths like a one-pixel tent filter (power down 9% at $\ell = $ `nside`); paint at twice the `nside` you analyse.
- Lognormal shells with fitted shifts match the N-body skewness better than PM, but the shifts must come from an N-body run.
- `pmwd`'s gradient is 1.5 times faster at $256^3$, and DISCO-DJ's BullFrog integrator is more accurate than the FastPM scheme at 10 steps.
- Collisionless matter only, with $\Omega_m$ and $w_0$ in the background; no baryons, massive neutrinos or redshift-space distortions.
- Reverse-mode differentiation only, on a single device.
