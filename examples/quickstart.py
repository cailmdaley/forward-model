"""From a cosmology to shear at galaxy positions, at nside 128.

Run from the repository root (through Slurm on a cluster):
    sbatch --account=<account> --cpus-per-task=4 --mem=8G --time=00:10:00 slurm/run.sh python examples/quickstart.py
"""

import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from narcissus.cosmology import theory
from narcissus.fields import lensing, lognormal, sht
from narcissus.galaxies import catalog

t0 = time.perf_counter()
nside, lmax = 128, 255

# Cosmology -> 11 triangular matter shells to z = 2 -> their angular power spectra (Halofit, total matter)
cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
shells = theory.linear_windows(theory.distance_grid(cosmo, 0.0, 2.0, num=12))
cls = theory.shell_cls(cosmo, shells, lmax)                       # (S, S, lmax + 1)

# Correlated lognormal matter shells from white-noise latents
key_shells, key_gal, key_paint = jax.random.split(jax.random.key(0), 3)
latents = jax.random.normal(key_shells, (len(shells), 2 * sht.nalm(lmax) - lmax - 1))
deltas = lognormal.lognormal_shells(cls, latents, nside, lmax=lmax, ncorr=3)   # (S, npix)

# Born convergence for one source bin, n(z) a Gaussian at z = 0.8
z_eff = jnp.array([s.zeff for s in shells])
w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
nz = jnp.exp(-0.5 * ((z_eff - 0.8) / 0.3) ** 2)
kappa = lensing.born_lensing(deltas, z_eff, w_lens, chi, theory.hubble_e(cosmo, z_eff),
                             cosmo.omega_m, nz_weights=nz, return_shells=False).kappa_sources

# Shear at 5,000 random positions, evaluated off-grid (no pixel window)
kappa_alm = lensing.kappa_to_alm(kappa, lmax=lmax)
shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=lmax)
u = jax.random.uniform(key_gal, (2, 5000))
ra, dec = 360.0 * u[0], jnp.degrees(jnp.arcsin(2.0 * u[1] - 1.0))
gals = catalog.paint_sources(ra, dec, jnp.zeros(5000), kappa_alm=kappa_alm,
                             shear_alm=shear_alm, key=key_paint)

print(f"shells: {len(shells)}, z_eff {float(z_eff[0]):.3f} to {float(z_eff[-1]):.3f}")
print(f"matter shell rms (nearest, farthest): {float(deltas[0].std()):.3f}, {float(deltas[-1].std()):.3f}")
print(f"convergence map: rms {float(kappa.std()):.5f}, mean {float(kappa.mean()):.2e}")
print(f"at 5,000 galaxies: rms kappa {float(gals.kappa_true.std()):.5f}, "
      f"rms g1 {float(gals.g1_true.std()):.5f}, rms g2 {float(gals.g2_true.std()):.5f}")
print(f"wall time: {time.perf_counter() - t0:.1f} s")
