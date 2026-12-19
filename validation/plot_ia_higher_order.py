"""Effect of intrinsic-alignment models on the convergence one-point PDF and peak counts.

One lognormal lightcone (`nside = 512`, `lmax = 1024`, shells of 150 Mpc to
z = 1.25) and one halo-occupation galaxy catalogue in a 700 deg^2 disc. Every
IA model is evaluated at the same galaxies (Gatti 2026's matched approach):

- NLA (A1 = 1), the shell field `C1 gamma[delta]` at each galaxy;
- density-weighted NLA (b_TA = 1, 2) and NLA + tidal torquing (A2 = 1), the
  infusion of Harnois-Deraps et al. (`alignments.infusion_intrinsic_shear`);
- the infusion TATT and the Gaussian TATT draw (`tatt_intrinsic_shear_alm`)
  with A1 = 1, b_TA = 1, A2 = 1;
- halo IA (`galaxies.halo_alignments`): centrals with the tidal-field template
  (`tidal_central_unit`, e = 0.25, rho = 0.5), A_c tuned so the central GI at
  30 < l < 200 equals NLA's, plus radial satellites with A_s = 0.025 (Gatti's
  TNG300 fit).

The IA shear map of the bin is the sum of the galaxies' intrinsic shears per
pixel over the mean count per pixel, converted to convergence by Kaiser-Squires
and added to the Born convergence of the catalogue's n(z). The total is
smoothed with a 10 arcmin Gaussian and its PDF and cumulative peak counts are measured
in the disc shrunk by 2 deg, relative to the no-IA map. No shape noise.

Writes `validation/results/ia_higher_order.json` and `docs/figures/ia_higher_order.png`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import alignments, lensing, lognormal, sht
from narcissus.galaxies import clustering
from narcissus.galaxies import halo_alignments as ha

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "validation"))
from validate_galaxies import tinker_tables  # noqa: E402

plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
NT = int(os.environ.get("NTHREADS", "2"))
COSMO = theory.Cosmology(sigma_8=0.811, A_s=None)
NSIDE, LMAX = 512, 1024
AREA_DEG2, CENTRE = 700.0, (0.0, 30.0)
SMOOTH_ARCMIN, EDGE_DEG = 10.0, 2.0
HOD = dict(log10_m_min=12.3, sigma_log10_m=0.3, log10_m0=12.3, log10_m1=13.0, alpha_sat=1.0)
HALO = dict(e=0.25, rho=0.5, a_s=0.025)
t_start = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - t_start:7.1f} s] {msg}", flush=True)


# ----------------------------------------------------------------------------- footprint
npix = hp.nside2npix(NSIDE)
radius = math.acos(1.0 - AREA_DEG2 * (math.pi / 180) ** 2 / (2 * math.pi))
centre = hp.ang2vec(CENTRE[0], CENTRE[1], lonlat=True)
disc = hp.query_disc(NSIDE, centre, radius)
inner = hp.query_disc(NSIDE, centre, radius - math.radians(EDGE_DEG))
vis = np.zeros(npix)
vis[disc] = 1.0


def build():
    """Lognormal shells, the galaxy catalogue, every model's intrinsic shear at the galaxies and the Born kappa."""
    # ----------------------------------------------------------------------------- shells and lognormal sky
    shells = theory.linear_windows(theory.distance_grid(COSMO, 0.0, 1.25, dx=150.0))
    S = len(shells)
    z_eff = np.array([s.zeff for s in shells])
    cls = np.asarray(theory.shell_cls(COSMO, shells, lmax=LMAX), dtype=np.float64)
    n_lat = 2 * sht.nalm(LMAX) - (LMAX + 1)
    latents = jax.random.normal(jax.random.key(7), (S, n_lat))
    maps = lognormal.lognormal_shells(cls, latents, NSIDE, lmax=LMAX, ncorr=3, nthreads=NT)
    delta_alm = jnp.stack([sht.map2alm(m, LMAX, niter=3, nthreads=NT) for m in maps])
    del maps
    d_band = np.stack([np.asarray(sht.alm2map(a, NSIDE, lmax=LMAX, nthreads=NT)) for a in delta_alm])
    log(f"{S} lognormal shells")

    # ----------------------------------------------------------------------------- footprint and galaxies
    log10_mass = np.arange(11.5, 15.01, 0.1)
    z_halo = np.linspace(0.01, 1.26, 126)
    dens, bias = tinker_tables(log10_mass, z_halo)
    cat = clustering.sample_halo_galaxies(
        d_band, shells, COSMO, z_halo, log10_mass, dens, bias, jax.random.key(11),
        visibility=vis, delta_alm=delta_alm, nthreads=NT, **HOD,
    )
    del d_band
    G = cat.size
    f_sat = float(np.mean(~cat.central))
    log(f"{G} galaxies ({G / (AREA_DEG2 * 3600):.2f} arcmin^-2), satellite fraction {f_sat:.2f}")

    # ----------------------------------------------------------------------------- shell fields at the galaxies
    ra, dec, sh = jnp.asarray(cat.ra), jnp.asarray(cat.dec), np.asarray(cat.shell)
    tidal_alm = jax.vmap(lensing.kappa_alm_to_shear_alm)(delta_alm)  # (S, 2, nalm): gamma[delta]
    tid1, tid2 = alignments.intrinsic_shear_at(ra, dec, tidal_alm, index=sh, nthreads=NT)
    delta_g = np.zeros(G)
    for s in np.unique(sh):
        sel = np.flatnonzero(sh == s)
        delta_g[sel] = np.asarray(sht.synthesis_points(delta_alm[s], ra[sel], dec[sel], LMAX, nthreads=NT))
    tidal_g = jnp.stack([tid1, tid2])  # (2, G)
    log("shell density and tidal shear at the galaxies")


    def per_galaxy(coeffs):
        """Per-galaxy (c1, c1delta, c2) from per-shell coefficients."""
        return [jnp.asarray(c)[sh] for c in coeffs]


    def infusion_points(**kw):
        c1, cd, c2 = per_galaxy(alignments.tatt_amplitudes(COSMO, z_eff, **kw))
        # each galaxy as its own "shell": delta (G,), tidal shear (G, 2), coefficients (G,)
        return np.asarray(alignments.infusion_intrinsic_shear(jnp.asarray(delta_g), tidal_g.T, c1, cd, c2).T)


    models = {}
    models["NLA"] = infusion_points(a1=1.0)
    models[r"$\delta$NLA $b_{\rm TA}=1$"] = infusion_points(a1=1.0, bias_ta=1.0)
    models[r"$\delta$NLA $b_{\rm TA}=2$"] = infusion_points(a1=1.0, bias_ta=2.0)
    models[r"NLA + TT $A_2=1$"] = infusion_points(a1=1.0, a2=1.0)
    models["TATT infusion"] = infusion_points(a1=1.0, bias_ta=1.0, a2=1.0)

    # Gaussian TATT draw, conditioned on the same shells
    k_pt = np.logspace(-4, 2, 120)
    basis = alignments.tatt_basis_pk(k_pt, theory.linear_matter_power(COSMO, jnp.asarray(k_pt), jnp.asarray(0.0)))
    basis_cls = alignments.tatt_shell_spectra(COSMO, shells, LMAX, k_pt, basis)
    c1, cd, c2 = alignments.tatt_amplitudes(COSMO, z_eff, a1=1.0, bias_ta=1.0, a2=1.0)
    tatt_lat = jax.random.normal(jax.random.key(3), (2, len(shells), (LMAX + 1) ** 2))
    tatt_alm = alignments.tatt_intrinsic_shear_alm(delta_alm, jnp.asarray(cls), basis_cls, c1, cd, c2, tatt_lat)
    models["TATT Gaussian"] = np.asarray(jnp.stack(alignments.intrinsic_shear_at(ra, dec, tatt_alm, index=sh, nthreads=NT)))
    del tatt_alm
    log("shell models")

    # Halo IA: tidal-template centrals and radial satellites
    u_c = ha.tidal_central_unit(tid1, tid2, HALO["e"], HALO["rho"], jax.random.key(5))
    u_s = ha.satellite_radial_unit(ra, dec, jnp.asarray(cat.host_ra), jnp.asarray(cat.host_dec))
    cen = jnp.asarray(cat.central)
    u1 = np.asarray(jnp.where(cen, u_c[0], u_s[0]))
    u2 = np.asarray(jnp.where(cen, u_c[1], u_s[1]))

    # Born convergence of the catalogue's n(z), sources on the shell planes
    d_h = theory.C_KMS / (100.0 * float(COSMO.h))
    chi = np.asarray(theory.comoving_distance(COSMO, jnp.asarray(z_eff))) / d_h
    e_z = np.asarray(theory.hubble_e(COSMO, jnp.asarray(z_eff)))
    w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])
    w_born = np.asarray(lensing.born_source_weights(
        jnp.asarray(np.bincount(sh, minlength=S), dtype=jnp.float64), z_eff, w_lens, chi, e_z, float(COSMO.omega_m)
    ))
    kappa_alm = jnp.tensordot(jnp.asarray(w_born), delta_alm, axes=1)
    return dict(
        ra=np.asarray(cat.ra), dec=np.asarray(cat.dec), shell=sh, central=np.asarray(cat.central),
        u1=u1, u2=u2, kappa_alm=np.asarray(kappa_alm), z_eff=z_eff,
        **{f"model_{i}": g for i, g in enumerate(models.values())}, names=np.array(list(models)),
    )


CACHE = Path(os.environ.get("IA_HOS_CACHE", "/mnt/cail/tmp/narcissus-builds/halo-ia/ia_higher_order_cache.npz"))
if not CACHE.exists():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **build())
data = np.load(CACHE)
G = data["ra"].size
f_sat = float(np.mean(~data["central"]))
models = {str(n): data[f"model_{i}"] for i, n in enumerate(data["names"])}
u1, u2, cen, kappa_alm = data["u1"], data["u2"], data["central"], jnp.asarray(data["kappa_alm"])
log(f"{G} galaxies, satellite fraction {f_sat:.2f}")

# ----------------------------------------------------------------------------- maps
pix = hp.ang2pix(NSIDE, data["ra"], data["dec"], lonlat=True)
nbar_pix = G / disc.size


def ia_kappa(g):
    """Kaiser-Squires convergence of the pixel-summed intrinsic shear `g` (2, G)."""
    m = np.stack([np.bincount(pix, weights=g[i], minlength=npix) for i in range(2)]) / nbar_pix
    alm = sht.map2alm(jnp.asarray(m), LMAX, spin=2, niter=0, nthreads=NT)
    return np.asarray(sht.alm2map(lensing.shear_alm_to_kappa_alm(alm)[0], NSIDE, lmax=LMAX, nthreads=NT))


kappa = np.asarray(sht.alm2map(kappa_alm, NSIDE, lmax=LMAX, nthreads=NT))

# Round trip: lensing shear masked to the disc, through the same Kaiser-Squires, back to kappa
g_lens = np.array(sht.alm2map(lensing.kappa_alm_to_shear_alm(kappa_alm), NSIDE, lmax=LMAX, spin=2, nthreads=NT))
g_lens[:, np.setdiff1d(np.arange(npix), disc)] = 0.0
k_rt = np.asarray(sht.alm2map(
    lensing.shear_alm_to_kappa_alm(sht.map2alm(jnp.asarray(g_lens), LMAX, spin=2, niter=0, nthreads=NT))[0],
    NSIDE, lmax=LMAX, nthreads=NT,
))
fwhm = math.radians(SMOOTH_ARCMIN / 60.0)
smooth = lambda m: hp.smoothing(m, fwhm=fwhm, lmax=LMAX, nest=False, use_pixel_weights=False)  # noqa: E731
ks, k_rts = smooth(kappa), smooth(k_rt)
roundtrip_rms = float(np.std((k_rts - ks)[inner]) / np.std(ks[inner]))
log(f"Kaiser-Squires round trip in the inner disc: rms residual / rms kappa = {roundtrip_rms:.2e}")

kappa_ia = {name: ia_kappa(g) for name, g in models.items()}
k_cen = ia_kappa(np.where(cen, np.stack([u1, u2]), 0.0))
k_sat = ia_kappa(np.where(cen, 0.0, np.stack([u1, u2])) * HALO["a_s"])

# Tune A_c so the central GI (cross with lensing kappa, 30 <= l < 200) equals NLA's.
mask = np.zeros(npix)
mask[inner] = 1.0
ell = np.arange(3 * NSIDE)
band = (ell >= 30) & (ell < 200)
cross = lambda a: float(np.mean(hp.anafast(a * mask, kappa * mask, lmax=3 * NSIDE - 1)[band]))  # noqa: E731
a_c = (cross(kappa_ia["NLA"]) - cross(k_sat)) / cross(k_cen)
kappa_ia["Halo (tidal centrals + satellites)"] = a_c * k_cen + k_sat
log(f"halo IA: A_c = {a_c:.3f} (e = {HALO['e']}, rho = {HALO['rho']}), A_s = {HALO['a_s']}")
gi = {name: cross(k) / cross(kappa_ia["NLA"]) for name, k in kappa_ia.items()}
band_ii = (ell >= 100) & (ell < 600)
auto = lambda a: float(np.mean(hp.anafast(a * mask, lmax=3 * NSIDE - 1)[band_ii]))  # noqa: E731
ii = {name: auto(k) / auto(kappa_ia["NLA"]) for name, k in kappa_ia.items()}

# ----------------------------------------------------------------------------- statistics
sigma0 = float(np.std(ks[inner]))
nu_edges = np.linspace(-3.0, 5.0, 33)
nu_mid = 0.5 * (nu_edges[1:] + nu_edges[:-1])
neighbours = hp.get_all_neighbours(NSIDE, inner)


def stats(m):
    v = m[inner]
    pdf = np.histogram(v / sigma0, nu_edges)[0].astype(float)
    nb = m[neighbours]
    is_peak = np.all((v[None] > nb) | (neighbours < 0), axis=0)
    peaks = np.array([np.sum(v[is_peak] / sigma0 > nu) for nu in nu_edges[:-1]], dtype=float)  # N(> nu)
    return pdf, peaks


pdf0, peaks0 = stats(ks)
res = {}
for name, k in kappa_ia.items():
    pdf, peaks = stats(smooth(kappa + k))
    res[name] = dict(
        pdf_ratio=(pdf / np.maximum(pdf0, 1) - 1).tolist(),
        cumulative_peak_ratio=(peaks / np.maximum(peaks0, 1) - 1).tolist(),
        n_peaks_total_change=float(peaks[0] / peaks0[0] - 1),
        gi_over_nla=gi[name],
        ii_over_nla=ii[name],
        rms_kappa_ia_over_rms_kappa=float(np.std(smooth(k)[inner]) / sigma0),
    )
    log(f"{name}: GI/NLA {gi[name]:.3f}, II/NLA {ii[name]:.3f}, peaks {res[name]['n_peaks_total_change']:+.4f}")

out = dict(
    config=dict(nside=NSIDE, lmax=LMAX, shells=int(data["z_eff"].size), dx_mpc=150.0, z_max=1.25, area_deg2=AREA_DEG2,
                smoothing_arcmin=SMOOTH_ARCMIN, edge_deg=EDGE_DEG, hod=HOD, halo=HALO,
                galaxies=G, satellite_fraction=f_sat, sigma_kappa=sigma0,
                command="uv run validation/plot_ia_higher_order.py"),
    nu=nu_mid.tolist(), nu_edges=nu_edges.tolist(), pdf_counts_no_ia=pdf0.tolist(), cumulative_peak_counts_no_ia=peaks0.tolist(),
    kaiser_squires_roundtrip_rms=roundtrip_rms, a_c=a_c, models=res,
)
(ROOT / "validation" / "results").mkdir(exist_ok=True)
(ROOT / "validation" / "results" / "ia_higher_order.json").write_text(json.dumps(out, indent=2) + "\n")

# ----------------------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ok_pdf, ok_pk = pdf0 >= 200, peaks0 >= 30
styles = ["-", "--", "--", "-.", ":", ":", "-"]
colors = ["0.15", "#d2691e", "#3f4a9a", "#b0850a", "#9a3466", "#2f9450", "#008c99"]
for (name, r), ls, col in zip(res.items(), styles, colors):
    lw = 2.0 if name.startswith("Halo") or name == "NLA" else 1.2
    axes[0].plot(nu_mid[ok_pdf], np.array(r["pdf_ratio"])[ok_pdf], ls, color=col, lw=lw, label=name)
    axes[1].plot(nu_edges[:-1][ok_pk], np.array(r["cumulative_peak_ratio"])[ok_pk], ls, color=col, lw=lw, label=name)
axes[1].set_xlim(-1, 3.5)
for ax, title in zip(axes, ["one-point PDF", r"peaks above $\nu$, $N(>\nu)$"]):
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel(r"$\nu = \kappa / \sigma_\kappa$ (no IA)")
    ax.set_title(title)
axes[0].set_ylabel("relative change from no IA")
axes[1].legend(fontsize=7, loc="best")
fig.suptitle(f"IA on the convergence, {SMOOTH_ARCMIN:.0f}' smoothing, {AREA_DEG2:.0f} deg$^2$, no shape noise", fontsize=10)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "figures" / "ia_higher_order.png", dpi=150)
log("done")
