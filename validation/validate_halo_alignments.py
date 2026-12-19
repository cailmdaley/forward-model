"""Check `galaxies.halo_alignments` against Gatti's `LSS_forward_model/halo_ia.py` on identical inputs.

Deterministic pieces (shape projection, occupation, satellite geometry, the IA
marks) are compared value by value; the random draws are compared
statistically on one shell of synthetic haloes populated by both codes.
Writes `validation/results/halo_alignments_validation.json` and
`docs/figures/halo_alignments_validation.png`.

    LSS_FORWARD_MODEL=/path/to/LSS_forward_model python validation/validate_halo_alignments.py
"""

from __future__ import annotations

import json
import os
import sys

import jax
import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy import stats

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.environ.get("LSS_FORWARD_MODEL", "/mnt/cail/tmp/narcissus-builds/halo-ia/ref/LSS_forward_model"))
from LSS_forward_model import halo_ia as G  # noqa: E402

from narcissus.galaxies import halo_alignments as H  # noqa: E402

OUT = {}
COSMO = FlatLambdaCDM(H0=68.1, Om0=0.306, Ob0=0.0486)
SIGMA8, NS = 0.807, 0.967


def synthetic_haloes(n, seed):
    """Isotropic positions, log-uniform masses in 1e12-1e15 Msun, random triaxial shape tensors."""
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    z = rng.uniform(0.3, 0.5, n)
    log10_mass = rng.uniform(12, 15, n)
    axes = np.sort(np.exp(rng.normal(0, 0.3, (n, 3))), axis=1)[:, ::-1] ** 2
    rot, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    tensor = np.einsum("nij,nj,nkj->nik", rot, axes, rot)
    packed = np.column_stack([tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2], tensor[:, 0, 1], tensor[:, 0, 2], tensor[:, 1, 2]])
    return ra, dec, z, log10_mass, packed


def max_rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


ra, dec, z, lgm, packed = synthetic_haloes(200_000, 1)

# 1. Projected halo ellipticity.
eps_g, valid = G.project_inertia_tensor(ra, dec, packed)
e1, e2 = H.project_inertia_tensor(ra, dec, packed)
diff = np.abs(np.asarray(e1) + 1j * np.asarray(e2) - eps_g)[valid]
OUT["projected_ellipticity_max_abs_diff"] = float(diff.max())
OUT["projected_ellipticity_valid_fraction"] = float(valid.mean())

# 2. Occupation, with virtual haloes below 1e12 Msun, and in the capped regime.
v_lgm = np.arange(9.01, 12.0, 0.02)
v_n = 2e5 * 10 ** (-0.9 * (v_lgm - 12.0)) * 0.02
occ = {}
for name, target, f_sat, f_c, virtual in [
    ("plain", 6e4, 0.2, 0.85, None),
    ("virtual", 2e6, 0.1, 0.7, (v_lgm, v_n)),
    ("capped", 3e5, 0.3, 0.5, None),
]:
    vg, vn = (None, None) if virtual is None else virtual
    pc_g, ns_g, meta = G.occupation(10**lgm, target, f_sat, 0.2, 1.0, f_c, virtual_log10_mass=vg, virtual_count=vn)
    pc, ns, thr, hosted = H.occupation(lgm, target, f_sat, f_c=f_c, virtual_log10_mass=vg, virtual_count=vn)
    occ[name] = dict(
        p_cen_max_rel=max_rel(np.asarray(pc), pc_g),
        n_sat_max_rel=max_rel(np.asarray(ns), ns_g),
        log10_m_min=[float(thr), meta["log10_Mmin"]],
        hosted_fraction=[float(hosted), meta["hosted_fraction"]],
        capped=bool(meta["capped"]),
    )
OUT["occupation"] = occ

# 3. Projected-NFW radii: exact inverse against Gatti's tabulated inverse CDF.
rng = np.random.default_rng(2)
conc = np.exp(rng.uniform(np.log(0.6), np.log(45.0), 200_000))
uu = rng.uniform(0, 1, conc.size)
r_exact = np.asarray(H.projected_nfw_radius(conc, uu))
r_table = G.sample_radius(conc, uu)
r_fine = G.sample_radius(conc, uu, refined=True)
OUT["projected_nfw_radius"] = dict(
    max_abs_vs_default_table=float(np.max(np.abs(r_exact - r_table))),
    median_abs_vs_default_table=float(np.median(np.abs(r_exact - r_table))),
    max_abs_vs_refined_table=float(np.max(np.abs(r_exact - r_fine))),
)

def clip(e, q_min=0.15):
    """Central template of `draw_halo_sources`: the ellipticity with its modulus clipped at (1 - q_min)/(1 + q_min)."""
    emax = (1 - q_min) / (1 + q_min)
    return np.where(np.abs(e) > emax, e * emax / np.maximum(np.abs(e), 1e-300), e)


# 4. Satellite geometry: same hosts, counts and deviates; Gatti's radius sampler replaced by the exact one.
n_h = 50_000
sel = slice(0, n_h)
e_host = eps_g[sel].copy()
e_host[~valid[sel]] = 0.0
r200 = G.radius_200c(10 ** lgm[sel], z[sel], COSMO)
c200 = G.concentration_200c(10 ** lgm[sel], z[sel], COSMO, sigma8=SIGMA8, ns=NS)
count = np.random.default_rng(3).poisson(2.0, n_h)
central_host = np.flatnonzero(np.random.default_rng(4).random(n_h) < 0.6)
parent = np.repeat(np.arange(n_h), count)
draws = np.random.default_rng(5)
u_rad, u_az = draws.random(parent.size), draws.random(parent.size)
sample_radius = G.sample_radius
G.sample_radius = lambda c, u, refined=False: np.asarray(H.projected_nfw_radius(c, u))
src = G.draw_sources(ra[sel], dec[sel], z[sel], np.full(n_h, 0.6), np.full(n_h, 2.0), r200, c200, e_host.real, e_host.imag,
                     np.random.default_rng(5), COSMO, central_host=central_host, satellite_count=count)
G.sample_radius = sample_radius
zg = np.linspace(z[parent].min(), z[parent].max(), 2048)
chi = np.interp(z[parent], zg, COSMO.comoving_distance(zg).value)  # Gatti's own interpolation of the distance
s_ra, s_dec, s_e1, s_e2 = H.place_satellites(ra[parent], dec[parent], chi, r200[parent], c200[parent],
                                             e_host.real[parent], e_host.imag[parent], u_rad, u_az)
sat = ~src["is_central"]
g_ra, g_dec = src["ra_deg"][sat], src["dec_deg"][sat]
def unit_vector(ra_, dec_):
    r, d = np.radians(np.asarray(ra_)), np.radians(np.asarray(dec_))
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])


sep = np.linalg.norm(unit_vector(g_ra, g_dec) - unit_vector(s_ra, s_dec), axis=0)  # chord in radians
offset = np.linalg.norm(unit_vector(g_ra, g_dec) - unit_vector(ra[parent], dec[parent]), axis=0)
du = np.abs(np.asarray(s_e1) + 1j * np.asarray(s_e2) - src["satellite_unit"][sat])
OUT["satellite_geometry"] = dict(
    n_satellites=int(sat.sum()),
    max_position_diff_arcsec=float(np.degrees(sep.max()) * 3600),
    max_unit_diff=float(du.max()),
    max_unit_diff_offset_above_1em6_rad=float(du[offset > 1e-6].max()),
    max_central_unit_diff=float(np.max(np.abs(src["central_unit"][~sat] - clip(e_host[central_host])))),
)

# 5. IA marks on identical sources and densities (Gatti's build_halo_ia_maps).
nside = 64
dens = np.random.default_rng(6).lognormal(0, 0.5, (1, 12 * nside**2)) - np.exp(0.125)
unit = src["central_unit"] + src["satellite_unit"]
objects = dict(ra_deg=src["ra_deg"], dec_deg=src["dec_deg"], redshift=src["redshift"], is_central=src["is_central"],
               shell_index=np.zeros(unit.size, int), e1=unit.real, e2=unit.imag)
ia = dict(A_c=1.71, eta_c=-1.0, b_c=0.4, A_s=0.025, eta_s=0.5, b_s=-0.3)
maps = G.build_halo_ia_maps(objects, dens, {"ia": ia}, nside)
g1, g2 = H.halo_intrinsic_shear(src["redshift"], src["is_central"], unit.real, unit.imag, maps["delta_source"].astype(np.float64),
                                a_c=ia["A_c"], a_s=ia["A_s"], eta_c=ia["eta_c"], eta_s=ia["eta_s"], b_c=ia["b_c"], b_s=ia["b_s"])
OUT["marks_max_rel_diff"] = max_rel(np.asarray(g1) + 1j * np.asarray(g2), maps["marks"]["total"].astype(np.complex128))

# 6. Full random draw of one shell, both codes from the same occupation: compare distributions.
n_h = 200_000
halos = dict(M=10**lgm[:n_h], z=z[:n_h], ra=ra[:n_h], dec=dec[:n_h], host_e1=eps_g.real[:n_h], host_e2=eps_g.imag[:n_h], shape_valid=valid[:n_h])
pop = dict(f_sat=0.3, sigma_logM=0.2, alpha=1.0, f_c=0.85)
target = 1.2e5
batch = G.populate_IA_halo_shell(halos, target, {"population": pop}, {"cosmo_astropy": COSMO}, {"sigma_8": SIGMA8, "n_s": NS},
                                 np.random.default_rng(7))
keep = valid[:n_h]
h = {k: v[keep] for k, v in halos.items()}
pc, ns, _, _ = H.occupation(np.log10(h["M"]), target, pop["f_sat"], f_c=pop["f_c"])
chi_h = COSMO.comoving_distance(h["z"]).value
mine = H.draw_halo_sources(jax.random.key(8), h["ra"], h["dec"], h["z"], chi_h, h["host_e1"], h["host_e2"], pc, ns,
                           G.radius_200c(h["M"], h["z"], COSMO), G.concentration_200c(h["M"], h["z"], COSMO, sigma8=SIGMA8, ns=NS))


def describe(ra_s, dec_s, central, host, e1h, e2h, ra_h, dec_h, r200_h, chi_h_):
    """Projected offset over R200 and position angle relative to the host major axis, satellites only."""
    s = ~central
    _, east, north = (np.asarray(v) for v in H._east_north(ra_h[host[s]], dec_h[host[s]]))
    pos = np.stack([np.cos(np.radians(dec_s[s])) * np.cos(np.radians(ra_s[s])), np.cos(np.radians(dec_s[s])) * np.sin(np.radians(ra_s[s])), np.sin(np.radians(dec_s[s]))])
    d_e, d_n = np.sum(pos * east, 0), np.sum(pos * north, 0)
    radius = np.arcsin(np.hypot(d_e, d_n)) * chi_h_[host[s]] / r200_h[host[s]]
    rel = 2 * np.arctan2(d_n, d_e) - np.angle(e1h[host[s]] + 1j * e2h[host[s]])
    return radius, np.mod(rel, 2 * np.pi)


def radial_check(src, h):
    """Largest difference between the drawn satellite templates and `satellite_radial_unit` from the final positions."""
    s = ~src.central
    u1, u2 = H.satellite_radial_unit(src.ra[s], src.dec[s], h["ra"][src.host[s]], h["dec"][src.host[s]])
    return float(np.max(np.abs(src.unit_e1[s] + 1j * src.unit_e2[s] - (np.asarray(u1) + 1j * np.asarray(u2)))))


r200_h = G.radius_200c(h["M"], h["z"], COSMO)
host_g = batch["host_catalogue_index"]  # indexes the valid haloes, as `h`
rad_g, ang_g = describe(batch["ra_deg"], batch["dec_deg"], batch["is_central"], host_g, h["host_e1"], h["host_e2"], h["ra"], h["dec"], r200_h, chi_h)
rad_m, ang_m = describe(mine.ra, mine.dec, mine.central, mine.host, h["host_e1"], h["host_e2"], h["ra"], h["dec"], r200_h, chi_h)
exp_c, exp_s = float(np.sum(pc)), float(np.sum(ns))
OUT["random_draw"] = dict(
    expected_centrals=exp_c, expected_satellites=exp_s,
    gatti=dict(centrals=int(batch["is_central"].sum()), satellites=int((~batch["is_central"]).sum())),
    narcissus=dict(centrals=int(mine.central.sum()), satellites=int((~mine.central).sum())),
    ks_radius_pvalue=float(stats.ks_2samp(rad_g, rad_m).pvalue),
    ks_angle_pvalue=float(stats.ks_2samp(ang_g, ang_m).pvalue),
    mean_cos_angle=[float(np.mean(np.cos(ang_g))), float(np.mean(np.cos(ang_m)))],
    satellite_unit_vs_radial_template_max=radial_check(mine, h),
)

os.makedirs("validation/results", exist_ok=True)
with open("validation/results/halo_alignments_validation.json", "w") as f:
    json.dump(OUT, f, indent=2)
print(json.dumps(OUT, indent=2))

# Figure: the radius inverse against Gatti's table, and the satellite distributions of the two draws.
plt.style.use("docs/assets/narcissus.mplstyle")
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
edges = np.linspace(0, 1, 101)
idx = np.digitize(uu, edges) - 1
mid = 0.5 * (edges[1:] + edges[:-1])
for ref, lab, col in [(r_table, "default table", "C0"), (r_fine, "refined table", "C1")]:
    d = np.abs(r_exact - ref)
    ax[0].semilogy(mid, [np.max(d[idx == k]) for k in range(100)], color=col, label=f"{lab}, max")
    ax[0].semilogy(mid, [np.median(d[idx == k]) for k in range(100)], color=col, ls="--", label=f"{lab}, median")
ax[0].set(xlabel="cumulative probability $u$", ylabel=r"$|R_{\rm exact} - R_{\rm Gatti}|/R_{200}$")
ax[0].legend(fontsize=7)
for k, (data_g, data_m, bins, xlabel) in enumerate([
    (rad_g, rad_m, np.linspace(0, 1, 41), r"satellite offset $R/R_{200}$"),
    (ang_g, ang_m, np.linspace(0, 2 * np.pi, 37), r"$2(\phi_{\rm sat} - \phi_{\rm halo})$"),
]):
    for data, lab, col, ls in [(data_g, "Gatti", "C0", "-"), (data_m, "narcissus", "C1", "--")]:
        hist, _ = np.histogram(data, bins, density=True)
        ax[k + 1].stairs(hist, bins, color=col, ls=ls, lw=1.5, label=lab)
    ax[k + 1].set(xlabel=xlabel, ylabel="density")
ax[1].legend()
fig.tight_layout()
fig.savefig("docs/figures/halo_alignments_validation.png", dpi=150)
