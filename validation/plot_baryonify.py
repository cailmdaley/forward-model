"""Figure for `docs/tools/baryonify.md` from the outputs of `validate_baryonify.py` and `baryonify_reference.py`.

    python validation/plot_baryonify.py <workdir>

Writes `docs/figures/baryonify_validation.png`.
"""

from __future__ import annotations

import json
import sys

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from narcissus.cosmology import theory
from narcissus.fields import baryonify as bfy

plt.style.use("docs/assets/narcissus.mplstyle")
work = sys.argv[1]
S, ref, N = np.load(f"{work}/setup.npz"), np.load(f"{work}/reference.npz"), np.load(f"{work}/narcissus_maps.npz")
C = json.loads(str(S["cosmo"]))
cosmo = theory.Cosmology(omega_m=C["Omega_m"], omega_b=C["Omega_b"], h=C["h"], n_s=C["n_s"], sigma_8=C["sigma8"],
                         A_s=None, m_nu=0.0)
table = bfy.halo_table(bfy.S19_PARAMS, cosmo, jnp.asarray(S["z"]), jnp.asarray(S["M"]), jnp.asarray(S["c"]),
                       proj_cutoff=float(S["proj_cutoff"]), r=S["r"])
r = S["r"]
iz, ic = 0, 2
counts = fits.open(f"{work}/shell.fits.fz")[1].data.astype(np.float64)
halos = np.load(f"{work}/halos.npy")

fig, ax = plt.subplots(2, 3, figsize=(15, 9))
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

# (a) displacement and (b) y profiles
for k, im in enumerate((0, 9, 19)):
    R = float(bfy.r200c(cosmo, S["M"][im], S["z"][iz]))
    x = r / R
    lab = rf"$M = 10^{{{np.log10(S['M'][im]):.1f}}}\,M_\odot$"
    ax[0, 0].plot(x, np.asarray(table.displacement[iz, im, ic]) / R, color=colors[k], label=lab)
    ax[0, 0].plot(x[::40], ref["disp_converged"][iz, im, ic, ::40] / R, "o", ms=4, color=colors[k])
    ax[0, 0].plot(x, ref["disp_default"][iz, im, ic] / R, ":", color=colors[k])
    ax[0, 1].loglog(x, np.asarray(table.y[iz, im, ic]), color=colors[k], label=lab)
    ax[0, 1].loglog(x[::40], ref["y_converged"][iz, im, ic, ::40], "o", ms=4, color=colors[k])
ax[0, 0].set(xscale="log", xlim=(1e-2, 20), xlabel=r"$r / R_{200c}$", ylabel=r"displacement $d / R_{200c}$",
             title="Displacement table")
ax[0, 0].axhline(0, color="k", lw=0.5)
ax[0, 0].plot([], [], "k-", label="narcissus")
ax[0, 0].plot([], [], "ko", ms=4, label="BaryonForge, converged")
ax[0, 0].plot([], [], "k:", label="BaryonForge, default")
ax[0, 0].legend(fontsize=8)
ax[0, 1].set(xlim=(1e-2, 20), ylim=(1e-12, 1e-4), xlabel=r"$r / R_{200c}$", ylabel="Compton $y$",
             title=r"$y$ table (hydrostatic, $f_{\rm nt}$)")
ax[0, 1].legend(fontsize=8)

# (c) power-spectrum ratio
ell = np.arange(N["cl0"].size)
L = np.unique(np.geomspace(10, ell[-1], 60).astype(int))


def binned(cl):
    edges = np.append(L, ell[-1] + 1)
    return np.array([cl[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


b0 = binned(N["cl0"])
for key, lab, st in (("cl_narcissus", "narcissus", "-"), ("cl_bf_converged", "BaryonForge, converged", "o"),
                     ("cl_bf_default", "BaryonForge, default", ":")):
    ax[0, 2].plot(L, binned(N[key]) / b0, st, ms=4, label=lab)
ax[0, 2].set(xscale="log", xlabel=r"$\ell$", ylabel=r"$C_\ell^{\rm bary} / C_\ell^{\rm orig}$",
             title="Shell power spectrum")
ax[0, 2].legend(fontsize=8)

# (d, e) cutout around the most massive halo: original and narcissus minus original
j = np.argmax(halos["M"])
rot = (float(halos["ra"][j]), float(halos["dec"][j]))
kw = dict(rot=rot, xsize=200, reso=0.25, return_projected_map=True, no_plot=True)
proj_orig = hp.gnomview(counts, **kw)
proj_diff = hp.gnomview(N["m_nar"] - counts, **kw)
proj_res = hp.gnomview(N["m_nar"] - ref["map_converged"], **kw)
ext = [-25, 25, -25, 25]
ax[1, 0].imshow(np.log10(1 + proj_orig), origin="lower", extent=ext, cmap="magma")
ax[1, 0].set(title=rf"Particle counts, $M = 10^{{{np.log10(halos['M'][j]):.2f}}}\,M_\odot$",
             xlabel="arcmin", ylabel="arcmin")
v = np.max(np.abs(proj_diff))
im = ax[1, 1].imshow(proj_diff, origin="lower", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v)
fig.colorbar(im, ax=ax[1, 1], fraction=0.046)
ax[1, 1].set(title=f"narcissus $-$ original (max |narcissus $-$ BF| = {np.max(np.abs(proj_res)):.1e})",
             xlabel="arcmin")

# (f) peak counts and PDF ratio
nu = N["nu"]
ok = N["bf_converged_peaks"] > 20
ax[1, 2].plot(nu[ok], N["narcissus_peaks"][ok] / N["original_peaks"][ok], "-", label="peaks, narcissus")
ax[1, 2].plot(nu[ok], N["bf_converged_peaks"][ok] / N["original_peaks"][ok], "o", ms=4, label="peaks, BaryonForge")
okp = N["bf_converged_pdf"] > 1e-3
ax[1, 2].plot(nu[okp], N["narcissus_pdf"][okp] / N["original_pdf"][okp], "-", label="PDF, narcissus")
ax[1, 2].plot(nu[okp], N["bf_converged_pdf"][okp] / N["original_pdf"][okp], "s", ms=4, label="PDF, BaryonForge")
ax[1, 2].axhline(1, color="k", lw=0.5)
ax[1, 2].set(xlabel=r"$\nu = \delta_{10'} / \sigma_{\rm orig}$", ylabel="baryonified / original",
             title="Peaks and one-point PDF (10' FWHM)")
ax[1, 2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("docs/figures/baryonify_validation.png", dpi=110)
