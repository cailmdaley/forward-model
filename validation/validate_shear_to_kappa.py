"""The Kaiser-Squires inverse `lensing.shear_to_kappa` against GLASS and healpy, and on a masked sky.

1. Shear maps made by `glass.from_convergence` from a lensing-like Gaussian convergence, inverted and
   compared with the input convergence and with the same inversion through `healpy.map2alm_spin`.
2. The same shear set to zero outside a survey cap: the error of the recovered convergence and the
   spurious B-mode convergence against the distance to the survey edge.

Writes `validation/results/shear_to_kappa_validation.json` and `docs/figures/shear_to_kappa_validation.png`.
"""

from __future__ import annotations

import json
import os
import time

import jax

jax.config.update("jax_enable_x64", True)

import glass
import healpy as hp
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from narcissus.fields import lensing

LMAX = 1500
NSIDE = 1024
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
CAP_AREA = 5000.0  # deg^2
rng = np.random.default_rng(3)

ell = np.arange(LMAX + 1)
cl = np.where(ell >= 2, 1e-8 * (ell + 50.0) ** -1.2 / 50.0**-1.2, 0.0)  # slope and amplitude like source-plane lensing
ell_lm, m_lm = hp.Alm.getlm(LMAX)
alm = (rng.normal(size=len(ell_lm)) + 1j * rng.normal(size=len(ell_lm))) * np.sqrt(cl[ell_lm] / 2)
alm[m_lm == 0] = alm[m_lm == 0].real * np.sqrt(2)
kappa = hp.alm2map(alm, NSIDE, lmax=LMAX, pol=False)
rms = kappa.std()

(gamma,) = glass.from_convergence(kappa, lmax=LMAX, shear=True, discretized=False)
shear = jnp.asarray(np.stack([gamma.real, gamma.imag]))
invert = jax.jit(lambda s: lensing.shear_to_kappa(s, lmax=LMAX, nthreads=THREADS))
invert(shear).block_until_ready()
t0 = time.perf_counter()
k_e, k_b = np.asarray(invert(shear).block_until_ready())
seconds = time.perf_counter() - t0

# GLASS's shear carries the error of its one-pass analysis; healpy's synthesis does not
factor = np.where(ell >= 2, -np.sqrt(np.maximum((ell + 2.0) * (ell - 1.0), 0) / np.maximum(ell * (ell + 1.0), 1)), 0.0)
exact = np.stack(hp.alm2map_spin([hp.almxfl(alm, factor), np.zeros_like(alm)], NSIDE, 2, LMAX))
k_exact = np.asarray(invert(jnp.asarray(exact)))
e_hp = hp.map2alm_spin(list(exact), 2, lmax=LMAX)[0]
inverse = np.divide(1.0, factor, out=np.zeros_like(factor), where=factor != 0)
k_healpy = hp.alm2map(hp.almxfl(e_hp, inverse), NSIDE, lmax=LMAX, pol=False)
results = dict(
    setup=dict(nside=NSIDE, lmax=LMAX, kappa_rms=float(rms), cap_area_deg2=CAP_AREA),
    full_sky=dict(
        glass_shear_relative_rms_error=float(np.std(k_e - kappa) / rms), glass_shear_b_over_rms=float(k_b.std() / rms),
        exact_shear_relative_rms_error=float(np.std(k_exact[0] - kappa) / rms),
        exact_shear_b_over_rms=float(k_exact[1].std() / rms),
        healpy_one_pass_relative_rms_error=float(np.std(k_healpy - kappa) / rms), seconds=seconds, threads=THREADS))
print(json.dumps(results["full_sky"], indent=1), flush=True)

# --- Survey cap: zero shear outside
theta_cap = np.arccos(1 - CAP_AREA / (2 * np.pi * (180 / np.pi) ** 2))
theta = hp.pix2ang(NSIDE, np.arange(12 * NSIDE**2))[0]
inside = theta < theta_cap
m_e, m_b = np.asarray(invert(jnp.asarray(exact * inside)))
depth = np.degrees(theta_cap - theta)
edges = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0])
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (depth >= lo) & (depth < hi)
    rows.append(dict(depth_deg=[float(lo), float(hi)], error=float(np.sqrt(np.mean((m_e - kappa)[s] ** 2)) / rms),
                     b_mode=float(np.sqrt(np.mean(m_b[s] ** 2)) / rms)))
results["cap"] = rows
cut = {}
for lcut in (0, 30, 100):  # the error is a large-scale field: remove low multipoles from both maps
    keep = (ell >= lcut).astype(float)
    err = hp.alm2map(hp.almxfl(hp.map2alm((m_e - kappa) * inside, lmax=LMAX), keep), NSIDE, lmax=LMAX, pol=False)
    sig = hp.alm2map(hp.almxfl(alm, keep), NSIDE, lmax=LMAX, pol=False)
    deep = depth > 3
    cut[str(lcut)] = float(err[deep].std() / sig[deep].std())
results["cap_error_deeper_than_3deg_above_ell"] = cut
print(json.dumps(rows, indent=1), cut, flush=True)
with open("validation/results/shear_to_kappa_validation.json", "w") as fh:
    json.dump(results, fh, indent=1)

plt.style.use("docs/assets/narcissus.mplstyle")
fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
mid = [0.5 * sum(r["depth_deg"]) for r in rows]
ax.plot(mid, [r["error"] for r in rows], "o-", label=r"error of $\kappa_E$")
ax.plot(mid, [r["b_mode"] for r in rows], "s-", label=r"spurious $\kappa_B$")
ax.set(xscale="log", yscale="log", xlabel="distance inside the survey edge [deg]", ylabel=r"rms over rms of $\kappa$",
       title=f"{CAP_AREA:.0f} deg$^2$ cap, zero shear outside")
ax.legend()
fig.savefig("docs/figures/shear_to_kappa_validation.png", dpi=150)
