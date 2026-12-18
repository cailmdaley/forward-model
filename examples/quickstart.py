"""Tomographic cosmic-shear recipe: build cond, draw latents, simulate, and take a gradient.

Run from the repository root:
    OMP_NUM_THREADS=2 python examples/quickstart.py
"""

import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist

from narcissus.cosmology import theory
from narcissus.observe import analytic
from narcissus.recipes import shear

t0 = time.perf_counter()

rng = np.random.default_rng(0)
n_gal = 4000
ra = rng.uniform(0.0, 360.0, n_gal)
dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_gal)))
z_nz = np.linspace(0.0, 1.8, 181)
nz = np.stack([
    np.exp(-0.5 * ((z_nz - 0.55) / 0.18) ** 2),
    np.exp(-0.5 * ((z_nz - 0.95) / 0.22) ** 2),
])

cond = {
    "shells": theory.linear_windows(np.linspace(0.0, 1.8, 8)),
    "z_nz": z_nz, "nz": nz, "nside": 32, "lmax": 40,
    "ra": ra, "dec": dec, "tomo_bin": rng.integers(0, 2, n_gal), "weight": np.ones(n_gal),
    "ell_edges": np.array([4, 12, 20, 28, 36]),
    "sigma_e": 0.26, "sigma_meas": 0.02, "response": 0.85,
    "observe": analytic.observe, "draw_observe_latents": analytic.draw_latents,
    "cosmo_fixed": {"omega_b": 0.049, "h": 0.674, "n_s": 0.965, "m_nu": 0.06},
    "priors": {"omega_m": dist.Normal(0.315, 0.05), "sigma_8": dist.Normal(0.811, 0.08)},
}
theta = {
    "omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(0.811),
    "a_ia": jnp.asarray(0.5), "m": jnp.zeros(2), "dz": jnp.zeros(2),
}

latents = shear.draw_latents(jax.random.key(0), cond)
trace = jax.jit(lambda th, z: shear.simulate(th, z, cond))(theta, latents)
grads = jax.jit(jax.grad(lambda th: shear.log_density(th, latents, trace["f_hat"], cond)))(theta)
jax.block_until_ready(grads)

print(f"trace keys: {list(trace)}")
print(f"convergence map shape: {trace['f']['kappa'].shape}, rms: {float(trace['f']['kappa'].std()):.5f}")
print(f"measured catalog e shape: {trace['c_hat']['e'].shape}, bandpowers shape: {trace['d'].shape}")
print(f"d(log_density)/d(sigma_8): {float(grads['sigma_8']):.2f}, d(log_density)/d(omega_m): {float(grads['omega_m']):.2f}")
print(f"wall time: {time.perf_counter() - t0:.1f} s")
