"""Validate `narcissus.fields.baryons` against BCemu, CAMB HMcode-2020, hydrodynamical simulations and CCL.

1. The JAX BCemu2025 port against BCemu's own NumPy backend, over random parameters.
2. Suppression S(k, z) of BCemu (fitted by gradient descent), HMcode-2020 (CAMB and
   cloelib's JAX port) and the one-parameter A_mod model against the hydrodynamical
   simulations distributed with BCemu (BAHAMAS, FLAMINGO, IllustrisTNG, EAGLE,
   Illustris, Horizon-AGN, MassiveBlack-II).
3. Feedback carried through shells: suppression of the convergence spectrum of a
   source bin from narcissus shells against CCL with the same P(k) and S(k), for the
   spectrum route (`suppressed_pk`) and the field route (`suppress_shells`).
4. Wall time of each code.

Writes `validation/results/baryons_validation.json` and `docs/figures/baryons_validation.png`.
Needs `pyccl`, `BCemu` (2.0, with the BCemu2025 weights and hydro tables downloaded) and `msgpack`.
"""

from __future__ import annotations

import json
import time

import jax

jax.config.update("jax_enable_x64", True)

import BCemu
import camb
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from BCemu.datasets import HydroSimDataSk
from scipy.optimize import minimize

from narcissus.cosmology import theory
from narcissus.fields import baryons, lensing

BCEMU_DIR = "/scratch/cdaley/narcissus-campaign/ia-baryons/pkgs/BCemu/input_data"
emu = baryons.load_bcemu(BCEMU_DIR)
ref = BCemu.BCemu2025(model_dir=BCEMU_DIR, backend="numpy")
k_emu = np.asarray(emu.k_h)
mean0, scale0 = np.asarray(emu.scaler_mean[0]), np.asarray(emu.scaler_scale[0])
FID = np.array([0.3, 13.1, 1.0, 6.0, 0.10, 0.22, 0.028, 0.0486 / 0.306])
results: dict = {}

# ----------------------------------------------------------------------------- 1. port vs BCemu
rng = np.random.default_rng(0)
s_fn = jax.jit(lambda p, k, z, q2: baryons.bcemu_suppression(emu, p, k, z, h=1.0, q2=q2))
devs = []
for _ in range(200):
    p = mean0 + scale0 * rng.uniform(-1.5, 1.5, 8)
    z = float(rng.uniform(0.0, 3.0))
    q2 = float(rng.uniform(0.5, 1.0))
    k_ref, s_ref = ref.get_boost(dict(zip(baryons.BCEMU_PARAMS, p)), z, q2)
    s = np.asarray(s_fn(jnp.asarray(p), jnp.asarray(k_ref), jnp.array([z]), q2))[0]
    devs.append(np.max(np.abs(s - s_ref)))
results["port_vs_bcemu_numpy"] = dict(n_draws=200, max_abs_dev=float(np.max(devs)),
                                      median_abs_dev=float(np.median(devs)))
print("port vs BCemu numpy:", results["port_vs_bcemu_numpy"], flush=True)

# ----------------------------------------------------------------------------- 2. hydro simulations
SIMS = {  # name: (Omega_b / Omega_m, label)
    "BAHAMAS_AGN7.6": (0.0463 / 0.2793, "BAHAMAS $\\log T_{\\rm AGN}=7.6$"),
    "BAHAMAS_AGN7.8": (0.0463 / 0.2793, "BAHAMAS 7.8"),
    "BAHAMAS_AGN8.0": (0.0463 / 0.2793, "BAHAMAS 8.0"),
    "FLAMINGO_L1_m9": (0.0486 / 0.306, "FLAMINGO L1_m9"),
    "FLAMINGO_fgas+2sigma": (0.0486 / 0.306, "FLAMINGO fgas+2σ"),
    "FLAMINGO_fgas-2sigma": (0.0486 / 0.306, "FLAMINGO fgas−2σ"),
    "FLAMINGO_fgas-4sigma": (0.0486 / 0.306, "FLAMINGO fgas−4σ"),
    "FLAMINGO_fgas-8sigma": (0.0486 / 0.306, "FLAMINGO fgas−8σ"),
    "FLAMINGO_Jet": (0.0486 / 0.306, "FLAMINGO Jet"),
    "TNG100": (0.0486 / 0.3089, "IllustrisTNG-100"),
    "TNG300": (0.0486 / 0.3089, "IllustrisTNG-300"),
    "EAGLE": (0.04825 / 0.307, "EAGLE"),
    "HorizonAGN": (0.045 / 0.272, "Horizon-AGN"),
    "Illustris": (0.0456 / 0.2726, "Illustris"),
    "MB2": (0.046 / 0.275, "MassiveBlack-II"),
}
K_FIT = (0.05, 10.0)  # h/Mpc
lo, hi = mean0 - 1.7 * scale0, mean0 + 1.7 * scale0


def sim_curve(name, z_target):
    d = HydroSimDataSk(name).load()
    z, k, s = np.asarray(d["z"]), np.asarray(d["k"]), np.asarray(d["Sk"])
    i = int(np.argmin(np.abs(z - z_target)))
    sel = (k >= max(K_FIT[0], k_emu[0])) & (k <= K_FIT[1])
    return float(z[i]), k[sel], s[i, sel]


FREE = np.array([i for i in range(8) if baryons.BCEMU_PARAMS[i] != "fb"])
N_PAD = 400


@jax.jit
def _fit_loss(x, k, s, mask, z, fb):
    p = jnp.asarray(FID).at[FREE].set(x).at[7].set(fb)
    model = baryons.bcemu_suppression(emu, p, k, z[None], h=1.0)[0]
    return jnp.sum(mask * (model - s) ** 2) / jnp.sum(mask)


_fit_vg = jax.jit(jax.value_and_grad(_fit_loss))


def fit_bcemu(k, s, z, fb):
    """Least-squares BCemu fit with fb fixed, by L-BFGS-B on JAX gradients (padded to one shape)."""
    n = k.size
    k_p = np.concatenate([k, np.full(N_PAD - n, k[-1])])
    s_p = np.concatenate([s, np.full(N_PAD - n, s[-1])])
    m_p = np.concatenate([np.ones(n), np.zeros(N_PAD - n)])
    args = tuple(jnp.asarray(a) for a in (k_p, s_p, m_p)) + (jnp.asarray(z), jnp.asarray(fb))
    best = None
    for start in range(4):
        x0 = np.clip(FID[FREE] + (0 if start == 0 else 1) * scale0[FREE] * rng.uniform(-1, 1, 7),
                     lo[FREE], hi[FREE])
        r = minimize(lambda x: tuple(np.asarray(v, dtype=float) for v in _fit_vg(jnp.asarray(x), *args)), x0,
                     jac=True, method="L-BFGS-B", bounds=list(zip(lo[FREE], hi[FREE])))
        if best is None or r.fun < best.fun:
            best = r
    p = FID.copy()
    p[FREE] = best.x
    p[7] = fb
    return p, float(np.sqrt(best.fun))


def camb_pk(cosmo_pars, nl, log_t=7.8, zs=(0.0, 1.0)):
    pars = camb.set_params(**cosmo_pars, WantTransfer=True, kmax=50.0, redshifts=list(zs)[::-1])
    pars.NonLinear = camb.model.NonLinear_both
    if nl == "linear":
        pars.NonLinear = camb.model.NonLinear_none
    else:
        pars.NonLinearModel.set_params(halofit_version=nl, HMCode_logT_AGN=log_t)
    res = camb.get_results(pars)
    return res.get_matter_power_interpolator(nonlinear=nl != "linear", hubble_units=True, k_hunit=True)


WMAP9 = dict(H0=70.0, ombh2=0.0463 * 0.49, omch2=(0.2793 - 0.0463) * 0.49, ns=0.972, As=2.39e-9, mnu=0.0)
PLANCK = dict(H0=67.36, ombh2=0.0493 * 0.6736**2, omch2=0.2607 * 0.6736**2, ns=0.9649, As=2.1e-9, mnu=0.06)

hydro = {}
pk_l = {c: camb_pk(p, "linear") for c, p in (("wmap9", WMAP9), ("planck", PLANCK))}
pk_nl = {c: camb_pk(p, "mead2020") for c, p in (("wmap9", WMAP9), ("planck", PLANCK))}
for name, (fb, label) in SIMS.items():
    hydro[name] = {}
    for z_t in (0.0, 1.0):
        z, k, s = sim_curve(name, z_t)
        if abs(z - z_t) > 0.1 or k.size < 5:
            continue
        t0 = time.perf_counter()
        p, rms = fit_bcemu(k, s, z, fb)
        t_fit = time.perf_counter() - t0
        c = "wmap9" if "BAHAMAS" in name or name in ("Illustris", "HorizonAGN", "MB2") else "planck"
        r_lin = pk_l[c].P(z, k) / pk_nl[c].P(z, k)
        a_mod = float(np.sum((s - r_lin) * (1 - r_lin)) / np.sum((1 - r_lin) ** 2))
        rms_amod = float(np.sqrt(np.mean((r_lin + a_mod * (1 - r_lin) - s) ** 2)))
        entry = dict(z=z, bcemu_params=p.tolist(), bcemu_rms=rms, bcemu_fit_s=t_fit,
                     bcemu_max_abs=float(np.max(np.abs(np.asarray(baryons.bcemu_suppression(
                         emu, jnp.asarray(p), jnp.asarray(k), jnp.array([z]), h=1.0))[0] - s))),
                     a_mod=a_mod, a_mod_rms=rms_amod, k=k.tolist(), s=s.tolist())
        if "BAHAMAS" in name:
            log_t = float(name.split("AGN")[1])
            s_hm = camb_pk(WMAP9, "mead2020_feedback", log_t).P(z, k) / pk_nl["wmap9"].P(z, k)
            entry["hmcode_camb_rms"] = float(np.sqrt(np.mean((s_hm - s) ** 2)))
            entry["hmcode_camb_max_abs"] = float(np.max(np.abs(s_hm - s)))
            entry["hmcode_s"] = s_hm.tolist()
        hydro[name][f"z{z_t:.0f}"] = entry
        print(f"{name} z={z:.2f}: BCemu fit rms {rms:.4f} ({t_fit:.1f} s), A_mod={a_mod:.3f} rms {rms_amod:.4f}"
              + (f", HMcode rms {entry['hmcode_camb_rms']:.4f}" if "hmcode_camb_rms" in entry else ""), flush=True)
results["hydro"] = {n: {zz: {k: v for k, v in e.items() if k not in ("k", "s", "hmcode_s")}
                        for zz, e in d.items()} for n, d in hydro.items()}

# cloelib's JAX HMcode-2020 feedback response against CAMB's, Planck cosmology
cosmo = theory.Cosmology(omega_m=0.3114, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=None, A_s=2.1e-9, m_nu=0.06)
k_mpc = np.geomspace(0.01, 10.0, 200)
cl_dev = {}
for log_t in (7.6, 7.8, 8.0):
    pk_fb = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", log10_T_AGN=log_t)
    pk_nf = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020")
    zz = jnp.array([0.0, 1.0])
    s_cl = np.asarray(pk_fb(cosmo, jnp.asarray(k_mpc), zz) / pk_nf(cosmo, jnp.asarray(k_mpc), zz))
    camb_fb = camb_pk(PLANCK, "mead2020_feedback", log_t)
    s_camb = np.array([camb_fb.P(z, k_mpc / 0.6736) / pk_nl["planck"].P(z, k_mpc / 0.6736) for z in (0.0, 1.0)])
    cl_dev[f"logT{log_t}"] = float(np.max(np.abs(s_cl - s_camb)))
results["cloelib_hmcode_vs_camb_max_abs_S"] = cl_dev
print("cloelib HMcode feedback vs CAMB:", cl_dev, flush=True)

# ----------------------------------------------------------------------------- 3. through shells
cosmo_ccl = ccl.Cosmology(Omega_c=0.2607, Omega_b=0.0493, h=0.6736, n_s=0.9649, sigma8=0.811, m_nu=0.06,
                          transfer_function="boltzmann_camb", matter_power_spectrum="camb",
                          extra_parameters={"camb": {"halofit_version": "mead2020"}})
OM = float(cosmo_ccl["Omega_m"])
cosmo = theory.Cosmology(omega_m=OM, omega_b=0.0493, h=0.6736, n_s=0.9649, sigma_8=0.811, A_s=None, m_nu=0.06)
k_tab = np.geomspace(1e-5, 100.0, 600)
z_tab = np.linspace(0.0, 3.6, 121)
dz_tab = z_tab[1] - z_tab[0]
lnk_tab = jnp.log(jnp.asarray(k_tab))
lnpk_tab = jnp.log(jnp.asarray(np.array([ccl.nonlin_matter_power(cosmo_ccl, k_tab, 1 / (1 + z)) for z in z_tab])))


def pk_fn(c, k, z):
    k = jnp.broadcast_to(k, (z.shape[0],) + k.shape[-1:])
    iz = jnp.clip(jnp.floor(z / dz_tab).astype(int), 0, len(z_tab) - 2)
    t = (z - iz * dz_tab) / dz_tab
    rows = (1 - t)[:, None] * lnpk_tab[iz] + t[:, None] * lnpk_tab[iz + 1]
    return jnp.exp(jax.vmap(lambda kk, r: jnp.interp(jnp.log(kk), lnk_tab, r))(k, rows))


p_fit = np.asarray(hydro["FLAMINGO_L1_m9"]["z0"]["bcemu_params"])
supp = lambda c, k, z: baryons.bcemu_suppression(emu, jnp.asarray(p_fit), k, z, h=c.h)
pk_bary = baryons.suppressed_pk(pk_fn, supp)
LMAX = 3000
zb = theory.distance_grid(cosmo, 0.0, 3.0, dx=100.0)
shells = theory.linear_windows(zb)
z_eff = np.array([s.zeff for s in shells])
t0 = time.perf_counter()
cls_dmo = np.asarray(theory.shell_cls_from_pk(cosmo, shells, LMAX, pk_fn))
t_dmo = time.perf_counter() - t0
t0 = time.perf_counter()
cls_bary = np.asarray(theory.shell_cls_from_pk(cosmo, shells, LMAX, pk_bary))
t_bary = time.perf_counter() - t0
d_h = theory.C_KMS / (100.0 * 0.6736)
chi = np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_eff))) / d_h
e_z = np.asarray(theory.hubble_e(cosmo, jnp.asarray(z_eff)))
w_lens = np.array([float(lensing.shell_lensing_weight(s.za, s.wa, s.zeff)) for s in shells])
z_nz = np.linspace(0, 3.0, 1501)
BIN_Z = (0.4, 0.8, 1.2)
nz = np.stack([np.exp(-0.5 * ((z_nz - zc) / (0.1 * (1 + zc))) ** 2) for zc in BIN_Z])
w_born = np.asarray(lensing.born_source_weights(jnp.asarray(nz), z_eff, w_lens, chi, e_z, OM,
                                                chi_sources=jnp.asarray(np.asarray(theory.comoving_distance(cosmo, jnp.asarray(z_nz))) / d_h)))
kk_dmo = np.einsum("bs,stl,bt->bl", w_born, cls_dmo, w_born)
kk_bary = np.einsum("bs,stl,bt->bl", w_born, cls_bary, w_born)
r_diag = np.diagonal(cls_bary, axis1=0, axis2=1).T / np.diagonal(cls_dmo, axis1=0, axis2=1).T
filt = np.sqrt(np.where(np.isfinite(r_diag), r_diag, 1.0))
kk_filter = np.einsum("bs,sl,stl,tl,bt->bl", w_born, filt, cls_dmo, filt, w_born)

a_tab = 1 / (1 + z_tab[::-1])
s_tab = np.array([np.asarray(baryons.bcemu_suppression(emu, jnp.asarray(p_fit), jnp.asarray(k_tab), jnp.array([z]), h=0.6736))[0]
                  for z in z_tab[::-1]])
pk_tab_ccl = np.array([ccl.nonlin_matter_power(cosmo_ccl, k_tab, a) for a in a_tab])
pk2d_bary = ccl.Pk2D(a_arr=a_tab, lk_arr=np.log(k_tab), pk_arr=np.log(pk_tab_ccl * s_tab), is_logp=True)
ell_c = np.unique(np.geomspace(10, LMAX, 80).astype(int)).astype(float)
ells = np.arange(LMAX + 1)
shell_out = {}
for b, zc in enumerate(BIN_Z):
    tr = ccl.WeakLensingTracer(cosmo_ccl, dndz=(z_nz, nz[b]))
    r_ccl = ccl.angular_cl(cosmo_ccl, tr, tr, ell_c, p_of_k_a=pk2d_bary) / ccl.angular_cl(cosmo_ccl, tr, tr, ell_c)
    r_n = np.interp(ell_c, ells, kk_bary[b] / np.where(kk_dmo[b] > 0, kk_dmo[b], 1))
    r_f = np.interp(ell_c, ells, kk_filter[b] / np.where(kk_dmo[b] > 0, kk_dmo[b], 1))
    shell_out[f"bin_z{zc}"] = dict(
        ell=ell_c.tolist(), ccl=r_ccl.tolist(), spectra=r_n.tolist(), filter=r_f.tolist(),
        max_abs_spectra_minus_ccl=float(np.max(np.abs(r_n - r_ccl)[ell_c >= 20])),
        max_abs_filter_minus_spectra=float(np.max(np.abs(r_f - r_n)[ell_c >= 20])),
        suppression_at_ell_2000_ccl=float(np.interp(2000, ell_c, r_ccl)),
    )
    print(f"bin z={zc}: S_ell(2000) CCL {np.interp(2000, ell_c, r_ccl):.4f}, shells {np.interp(2000, ell_c, r_n):.4f},"
          f" max|shells-CCL| {shell_out[f'bin_z{zc}']['max_abs_spectra_minus_ccl']:.2e},"
          f" max|filter-spectra| {shell_out[f'bin_z{zc}']['max_abs_filter_minus_spectra']:.2e}", flush=True)
results["through_shells"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("ell", "ccl", "spectra", "filter")}
                             for k, v in shell_out.items()}
results["through_shells"]["setup"] = dict(n_shells=len(shells), dx_mpc=100.0, lmax=LMAX, bcemu_params="FLAMINGO_L1_m9 z=0 fit",
                                          shell_cls_s_dmo=t_dmo, shell_cls_s_bary=t_bary)

# ----------------------------------------------------------------------------- 4. timing
timing = {}
zs = np.linspace(0.0, 3.0, 50)
k_h = np.geomspace(0.01, 10.0, 200)
grid_fn = jax.jit(lambda p: baryons.bcemu_suppression(emu, p, jnp.asarray(k_h), jnp.asarray(zs), h=1.0))
grad_fn = jax.jit(jax.grad(lambda p: jnp.sum(baryons.bcemu_suppression(emu, p, jnp.asarray(k_h), jnp.asarray(zs), h=1.0))))
pj = jnp.asarray(FID)
for label, fn in (("narcissus_bcemu_jax_50z_200k", grid_fn), ("narcissus_bcemu_jax_grad_50z_200k", grad_fn)):
    jax.block_until_ready(fn(pj))
    t0 = time.perf_counter()
    for _ in range(20):
        jax.block_until_ready(fn(pj))
    timing[label] = (time.perf_counter() - t0) / 20
fid_d = dict(zip(baryons.BCEMU_PARAMS, FID))
t0 = time.perf_counter()
for z in zs:
    kk, sk = ref.get_boost(fid_d, float(z), 0.7)
    np.interp(k_h, kk, sk)
timing["bcemu_numpy_50z_200k"] = time.perf_counter() - t0
t0 = time.perf_counter()
camb_pk(PLANCK, "mead2020_feedback", 7.8, zs=tuple(np.linspace(0, 3, 50)))
timing["camb_hmcode2020_feedback_50z"] = time.perf_counter() - t0
pk_fb = theory.make_cloelib_pk(z_max=3.2, nonlinear_model="mead2020_feedback", log10_T_AGN=7.8)
cl_fn = jax.jit(lambda c: pk_fb(c, jnp.asarray(k_h * 0.6736), jnp.asarray(zs)))
jax.block_until_ready(cl_fn(cosmo))
t0 = time.perf_counter()
for _ in range(20):
    jax.block_until_ready(cl_fn(cosmo))
timing["cloelib_hmcode2020_feedback_jax_50z_200k"] = (time.perf_counter() - t0) / 20
results["timing_s"] = timing
print("timing:", timing, flush=True)

with open("validation/results/baryons_validation.json", "w") as f:
    json.dump(results, f, indent=1)

# ----------------------------------------------------------------------------- figure
plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
ax = axes[0]
for i, name in enumerate(["BAHAMAS_AGN7.8", "FLAMINGO_L1_m9", "FLAMINGO_fgas-8sigma", "TNG300", "EAGLE", "Illustris"]):
    e = hydro[name]["z0"]
    k, s = np.asarray(e["k"]), np.asarray(e["s"])
    c = f"C{i % 6}"
    ax.semilogx(k, s, color=c, lw=2.2, alpha=0.4, label=SIMS[name][1])
    model = np.asarray(baryons.bcemu_suppression(emu, jnp.asarray(e["bcemu_params"]), jnp.asarray(k), jnp.array([0.0]), h=1.0))[0]
    ax.semilogx(k, model, color=c, lw=1, ls="--")
    if "hmcode_s" in e:
        ax.semilogx(k, e["hmcode_s"], color=c, lw=1, ls=":")
ax.set_xlabel(r"$k$ [$h\,$Mpc$^{-1}$]")
ax.set_ylabel(r"$S(k) = P_{\rm hydro}/P_{\rm DMO}$, $z = 0$")
ax.set_title("simulations (thick), BCemu fit (dashed), HMcode (dotted)", fontsize=8)
ax.legend(fontsize=6)
ax = axes[1]
names = list(SIMS)
x = np.arange(len(names))
rms_b = [hydro[n]["z0"]["bcemu_rms"] for n in names]
rms_a = [hydro[n]["z0"]["a_mod_rms"] for n in names]
ax.bar(x - 0.2, rms_b, 0.4, label="BCemu (7 free parameters)")
ax.bar(x + 0.2, rms_a, 0.4, label=r"$A_{\rm mod}$ (1 parameter)")
for j, n in enumerate(names):
    if "hmcode_camb_rms" in hydro[n]["z0"]:
        ax.plot(j, hydro[n]["z0"]["hmcode_camb_rms"], "k*", ms=7, label="HMcode-2020, no fit" if j == 0 else None)
ax.set_xticks(x)
ax.set_xticklabels([n.replace("FLAMINGO_", "FL ").replace("BAHAMAS_AGN", "BAH ") for n in names], rotation=70, fontsize=6)
ax.set_yscale("log")
ax.set_ylabel(r"rms of $S_{\rm model} - S_{\rm sim}$, $0.05 < k < 10\,h\,$Mpc$^{-1}$, $z=0$")
ax.legend(fontsize=7)
ax = axes[2]
for b, zc in enumerate(BIN_Z):
    e = shell_out[f"bin_z{zc}"]
    ax.semilogx(e["ell"], e["ccl"], color=f"C{b}", lw=2.5, alpha=0.4, label=f"CCL, bin $z={zc}$")
    ax.semilogx(e["ell"], e["spectra"], color=f"C{b}", lw=1, ls="--", label="narcissus shells (spectra)")
    ax.semilogx(e["ell"], e["filter"], color=f"C{b}", lw=1, ls=":", label="narcissus shells (filter)")
ax.set_xlabel(r"multipole $\ell$")
ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$ with feedback / without")
ax.set_title("FLAMINGO-fitted BCemu through shells", fontsize=8)
ax.legend(fontsize=6, ncol=1)
fig.tight_layout()
fig.savefig("docs/figures/baryons_validation.png", dpi=150)
print("done", flush=True)
