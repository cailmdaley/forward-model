"""Comprehensive validation of CMB lensing convergence plane, tail, and observation model.

Produces JSON metrics (`results/cmbkappa_validation.json`) and plots under `docs/plots/`:
  1. `tail_fraction_vs_zmax.png`:
       - Fraction of kappa_CMB power in the z > z_max tail across z_max in [1, 20]
       - Audit of dr1_cmbx 56-shell (dx=150 Mpc, z_max=6) closure: hard split at z_max
         vs exact residual kernel vs power-matched tail_power_spectrum (and ncorr=3 effect)
  2. `ensemble_cmb_spectra_nside512.png` and `ensemble_cmb_spectra_nside1024.png`:
       - 56-shell z_max=6 ensemble validation of kappa_CMB auto (shells-only, shells+tail,
         and observed with response/filter/N_ell), kappa_CMB x shell-delta,
         kappa_CMB x source-kappa (3 tomographic bins), and explicit zero-cross null check
         for the Gaussian tail against CAMB and discrete Born theory.
  3. `cmb_x_gal_gradients.png`:
       - End-to-end JAX gradients of a masked kappa_CMB_obs x galaxy bandpower w.r.t.
         amplitude, response amplitude, matter latents, tail latents, and noise latents
         checked against central finite differences at nside=256, lmax=512.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import camb
from cosmology.compat.camb import Cosmology
import glass
import glass.ext.camb
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus import born_lensing, cmb, lensing, lognormal, observe_cmb, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = ROOT / "docs" / "plots"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

Z_CMB = 1090.0


def build_camb_params(lmax: int) -> camb.CAMBparams:
    """Planck-like flat LCDM cosmology matching dr1_cmbx fiducial conventions."""
    pars = camb.set_params(
        H0=67.66,
        ombh2=0.02242,
        omch2=0.11933,
        mnu=0.06,
        num_massive_neutrinos=1,
        omk=0.0,
        ns=0.9665,
        As=2.105e-9,
        tau=0.0561,
        halofit_version="mead2020",
    )
    pars.set_for_lmax(lmax, lens_potential_accuracy=1)
    return pars


def build_source_bins(z_grid: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Three smooth Euclid-like tomographic weak-lensing source n(z) bins on z <= 3.5."""
    specs = [
        ("Bin 0 (z~0.45)", 0.45, 0.14),
        ("Bin 1 (z~0.95)", 0.95, 0.20),
        ("Bin 2 (z~1.65)", 1.65, 0.30),
    ]
    out = []
    for label, z0, sig in specs:
        nz = np.exp(-0.5 * ((z_grid - z0) / sig) ** 2) * (z_grid**1.2)
        nz = np.where((z_grid > 0.02) & (z_grid < 3.5), nz, 0.0)
        nz = nz / np.trapezoid(nz, z_grid)
        out.append((label, z_grid, nz))
    return out


def compute_camb_limber_cmb_cl(
    bg: camb.CAMBdata,
    pk_interp,
    ells: np.ndarray,
    z_min: float,
    z_max: float = Z_CMB,
    *,
    n_chi: int = 800,
    custom_kernel_fn=None,
) -> np.ndarray:
    """Limber integral for CMB lensing C_ell over [z_min, z_max] using CAMB's P(k, z).

    Uses spherical Limber prefactor (l+2)(l+1)l(l-1) / (l+1/2)^4 matching CAMB.
    """
    chi_cmb = float(bg.comoving_radial_distance(Z_CMB))
    chi_lo = float(bg.comoving_radial_distance(z_min))
    chi_hi = float(bg.comoving_radial_distance(z_max))
    if chi_hi <= chi_lo:
        return np.zeros(len(ells), dtype=np.float64)

    # Dense grid in comoving distance (smooth kernel in chi)
    chi_grid = np.linspace(chi_lo, chi_hi, n_chi)
    # Exclude exact chi=0 endpoint to avoid k=(l+1/2)/0
    if chi_grid[0] == 0.0:
        chi_grid[0] = 1e-3 * (chi_grid[1] - chi_grid[0])
    z_grid = np.asarray(bg.redshift_at_comoving_radial_distance(chi_grid), dtype=np.float64)

    h0_c = float(bg.Params.H0) / 299792.458  # Mpc^-1
    omega_m0 = float(bg.Params.omegam)
    w_cmb = 1.5 * omega_m0 * (h0_c**2) * (1.0 + z_grid) * chi_grid * (chi_cmb - chi_grid) / chi_cmb
    if custom_kernel_fn is not None:
        w_cmb = custom_kernel_fn(z_grid, chi_grid, w_cmb)

    # Evaluate P(k, z) on (z_grid, k = (ell + 0.5) / chi_grid)
    cl = np.zeros(len(ells), dtype=np.float64)
    k_max_pk = float(pk_interp.kmax)
    k_min_pk = float(pk_interp.kmin)
    pref = np.zeros(len(ells), dtype=np.float64)
    m_l = ells >= 2
    el_m = ells[m_l].astype(np.float64)
    pref[m_l] = (el_m + 2.0) * (el_m + 1.0) * el_m * (el_m - 1.0) / ((el_m + 0.5) ** 4)

    w2_over_chi2 = (w_cmb**2) / (chi_grid**2)
    for idx in np.where(m_l)[0]:
        ell_val = float(ells[idx])
        k_vals = (ell_val + 0.5) / chi_grid
        valid = (k_vals >= k_min_pk) & (k_vals <= k_max_pk)
        pk_vals = np.zeros_like(k_vals)
        if np.any(valid):
            pk_vals[valid] = pk_interp.P(z_grid[valid], k_vals[valid], grid=False)
        integrand = w2_over_chi2 * pk_vals
        cl[idx] = pref[idx] * np.trapezoid(integrand, chi_grid)
    return cl


def compute_camb_shells_and_theory(lmax: int, zmax: float = 6.0, dx: float = 150.0, ncorr: int = 3):
    """Compute 56-shell matter C_ells, full CMB kappa auto, and exact CAMB cross-spectra."""
    pars = build_camb_params(lmax)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, zmax, dx=dx)
    shells = glass.linear_windows(zb)
    n_shells = len(shells)

    z_src_grid = np.linspace(0.0, 3.6, 500)
    src_bins = build_source_bins(z_src_grid)
    n_bins = len(src_bins)

    # Single CAMB call with all 56 matter shells + 3 source lensing bins + CMB lensing potential P
    pars_src = pars.copy()
    pars_src.WantTransfer = False
    pars_src.WantCls = True
    pars_src.Want_CMB = False
    pars_src.Want_CMB_lensing = True
    pars_src.min_l = 1
    pars_src.set_for_lmax(lmax, lens_potential_accuracy=1)
    pars_src.SourceTerms.limber_windows = True
    pars_src.SourceTerms.limber_phi_lmin = 100
    pars_src.SourceTerms.counts_density = True
    pars_src.SourceTerms.counts_redshift = False
    pars_src.SourceTerms.counts_lensing = False
    pars_src.SourceTerms.counts_velocity = False
    pars_src.SourceTerms.counts_radial = False
    pars_src.SourceTerms.counts_timedelay = False
    pars_src.SourceTerms.counts_ISW = False
    pars_src.SourceTerms.counts_potential = False
    pars_src.SourceTerms.counts_evolve = False

    windows = []
    for w in shells:
        windows.append(camb.sources.SplinedSourceWindow(z=w.za, W=w.wa, source_type="counts"))
    for _, zs, nzs in src_bins:
        windows.append(camb.sources.SplinedSourceWindow(z=zs, W=nzs, source_type="lensing"))
    pars_src.SourceWindows = windows

    res = camb.get_results(pars_src)
    d = res.get_source_cls_dict(lmax=lmax, raw_cl=True)

    ell = np.arange(lmax + 1, dtype=np.float64)
    phi_to_kappa = 0.5 * ell * (ell + 1.0)

    # Full matter shell C_ell matrix (S, S, lmax+1) and ncorr-banded copy
    cls_full = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i in range(n_shells):
        for j in range(i + 1):
            cl_ij = np.asarray(d[f"W{i + 1}xW{j + 1}"], dtype=np.float64)[: lmax + 1]
            cls_full[i, j] = cl_ij
            cls_full[j, i] = cl_ij

    cls_banded = np.zeros_like(cls_full)
    for i in range(n_shells):
        for j in range(max(0, i - ncorr), i + 1):
            cls_banded[i, j] = cls_full[i, j]
            cls_banded[j, i] = cls_full[i, j]

    # Exact CAMB CMB lensing auto, CMB x shell-delta, CMB x source-kappa, and source-kappa auto
    cl_kk_camb_full = (phi_to_kappa**2) * np.asarray(d["PxP"], dtype=np.float64)[: lmax + 1]
    cl_k_delta_camb = np.stack(
        [phi_to_kappa * np.asarray(d[f"PxW{i + 1}"], dtype=np.float64)[: lmax + 1] for i in range(n_shells)],
        axis=0,
    )
    cl_k_src_camb = np.stack(
        [
            phi_to_kappa * np.asarray(d[f"PxW{n_shells + b + 1}"], dtype=np.float64)[: lmax + 1]
            for b in range(n_bins)
        ],
        axis=0,
    )
    cl_src_auto_camb = np.stack(
        [
            np.asarray(d[f"W{n_shells + b + 1}xW{n_shells + b + 1}"], dtype=np.float64)[: lmax + 1]
            for b in range(n_bins)
        ],
        axis=0,
    )

    # Shell geometry & Born weights
    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array(
        [float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells],
        dtype=np.float64,
    )
    chi = np.array(
        [cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff],
        dtype=np.float64,
    )
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff], dtype=np.float64)
    chi_cmb = float(cosmo.transverse_comoving_distance(Z_CMB) / cosmo.hubble_distance)
    omega_m0 = float(cosmo.Omega_m0)

    w_cmb = np.asarray(
        lensing.born_cmb_weights(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            chi_cmb,
            omega_m0,
        )
    )
    w_born_mat = np.asarray(
        lensing.born_weights_matrix(
            jnp.asarray(z_eff),
            jnp.asarray(w_lens),
            jnp.asarray(chi),
            jnp.asarray(h_over_h0),
            omega_m0,
        )
    )

    # Partition source n(z) onto shells (matching GLASS)
    nz_weights = np.stack(
        [np.asarray(glass.partition(zs, nzs, shells), dtype=np.float64) for _, zs, nzs in src_bins],
        axis=0,
    )
    nz_weights = nz_weights / np.sum(nz_weights, axis=-1, keepdims=True)
    w_src_eff = nz_weights @ w_born_mat  # (n_bins, n_shells)

    return {
        "pars": pars,
        "bg": bg,
        "cosmo": cosmo,
        "zb": np.asarray(zb, dtype=np.float64),
        "shells": shells,
        "src_bins": src_bins,
        "nz_weights": nz_weights,
        "z_eff": z_eff,
        "w_lens": w_lens,
        "chi": chi,
        "h_over_h0": h_over_h0,
        "chi_cmb": chi_cmb,
        "omega_m0": omega_m0,
        "w_cmb": w_cmb,
        "w_src_eff": w_src_eff,
        "cls_full": cls_full,
        "cls_banded": cls_banded,
        "cl_kk_camb_full": cl_kk_camb_full,
        "cl_k_delta_camb": cl_k_delta_camb,
        "cl_k_src_camb": cl_k_src_camb,
        "cl_src_auto_camb": cl_src_auto_camb,
        "ncorr": ncorr,
        "lmax": lmax,
    }


def bin_cl(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    centers, vals = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        if np.any(m):
            w = 2 * ell[m] + 1
            centers.append(np.sum(w * ell[m]) / np.sum(w))
            vals.append(np.sum(w * cl[m]) / np.sum(w))
    return np.array(centers), np.array(vals)


def run_tail_fraction_and_dr1_audit(setup: dict) -> dict:
    """Measure f_tail(ell, z_max) and audit dr1_cmbx 56-shell tail splitting."""
    lmax = setup["lmax"]
    ells = np.arange(lmax + 1, dtype=np.float64)
    pars = setup["pars"].copy()
    bg = setup["bg"]
    pk = camb.get_matter_power_interpolator(
        pars, nonlinear=True, hubble_units=False, k_hunit=False, kmax=20.0, zmax=1100.0
    )

    cl_limber_full = compute_camb_limber_cmb_cl(bg, pk, ells, 0.0, Z_CMB, n_chi=1200)
    cl_camb_full = setup["cl_kk_camb_full"]

    # Check Limber vs CAMB full PxP agreement
    m_mid = (ells >= 50) & (ells <= lmax)
    limber_vs_camb_rel = np.abs(cl_limber_full[m_mid] / cl_camb_full[m_mid] - 1.0)

    zmax_values = [1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0]
    tail_fracs = {}
    for zm in zmax_values:
        cl_tail_zm = compute_camb_limber_cmb_cl(bg, pk, ells, zm, Z_CMB, n_chi=900)
        frac = np.zeros_like(ells)
        frac[2:] = cl_tail_zm[2:] / cl_limber_full[2:]
        tail_fracs[zm] = frac

    # Audit dr1_cmbx 56-shell z_max=6.0 setup (dx=150 Mpc)
    w_cmb = setup["w_cmb"]
    cl_shells_full = np.einsum("i,j,ijl->l", w_cmb, w_cmb, setup["cls_full"])
    cl_shells_nc3 = np.einsum("i,j,ijl->l", w_cmb, w_cmb, setup["cls_banded"])

    # (a) Hard kernel split at zb[-1] (= z_max ~ 6.0), replicating dr1_cmbx's CCL split
    z_boundary_outer = float(setup["zb"][-1])
    z_last_peak = float(setup["z_eff"][-1])
    cl_tail_hard_split = compute_camb_limber_cmb_cl(bg, pk, ells, z_boundary_outer, Z_CMB, n_chi=900)

    # (b) Exact residual kernel W_cmb(z) - K_shells(z) above z_last_peak (captures the tapering last half-shell!)
    # On [z_last_peak, z_boundary_outer], K_shells(z) tapers linearly from W_cmb(z_last_peak) to 0.
    w_last_shell_cmb = float(w_cmb[-1] / setup["w_lens"][-1])  # W_cmb(z_last_peak) in dimensionless d/dz units
    chi_peak = float(bg.comoving_radial_distance(z_last_peak))
    chi_outer = float(bg.comoving_radial_distance(z_boundary_outer))

    def residual_tail_kernel(z_grid, chi_grid, w_cmb_grid):
        # For chi in [chi_peak, chi_outer], subtract the linear shell taper (chi_outer - chi)/(chi_outer - chi_peak)
        # Note: in GLASS linear_windows, the triangle is linear in z between z_last_peak and z_boundary_outer.
        taper = np.where(
            z_grid < z_boundary_outer,
            np.clip((z_boundary_outer - z_grid) / (z_boundary_outer - z_last_peak), 0.0, 1.0),
            0.0,
        )
        return w_cmb_grid * (1.0 - taper)

    cl_tail_resid_kernel = compute_camb_limber_cmb_cl(
        bg, pk, ells, z_last_peak, Z_CMB, n_chi=900, custom_kernel_fn=residual_tail_kernel
    )

    # (c) Exact power-matched tail from narcissus.cmb.tail_power_spectrum
    cl_tail_matched_nc3 = np.asarray(
        cmb.tail_power_spectrum(jnp.asarray(cl_camb_full), jnp.asarray(setup["cls_banded"]), jnp.asarray(w_cmb))
    )

    # (d) Check cb-vs-total neutrino scaling: CAMB counts_density computes delta_cb,
    # while Born weights use Omega_m0 = Omega_cb0 + Omega_nu0. Scaling w_cmb by (1 - f_nu)
    # isolates the exact neutrino free-streaming excess (+2 f_nu ~ +0.91% on shell power).
    f_nu = float(bg.get_Omega("nu", 0.0) / setup["omega_m0"])
    w_cmb_cb = w_cmb * (1.0 - f_nu)
    cl_shells_full_cb = np.einsum("i,j,ijl->l", w_cmb_cb, w_cmb_cb, setup["cls_full"])

    # Plot 2-panel diagnostic figure
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.1))

    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(zmax_values)))
    ell_plot = ells[10:]
    for zm, col in zip(zmax_values, colors):
        lw = 2.4 if zm in (3.0, 6.0) else 1.5
        tag = f"$z_{{\\max}} = {zm:g}$" + (" (dr1_cmbx)" if zm == 6.0 else (" (v1)" if zm == 3.0 else ""))
        ax.plot(ell_plot, 100.0 * tail_fracs[zm][10:], lw=lw, color=col, label=tag)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Tail power fraction $C_\ell^{\rm tail} / C_\ell^{\kappa\kappa,\rm full}$ [%]")
    ax.set_title(r"Fraction of $\kappa_{\rm CMB}$ power from $z > z_{\max}$ (CAMB, $z_* = 1090$)")
    ax.set_ylim(0, 82)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, ncol=2, loc="upper right")

    ax = axes[1]
    m_p = ells >= 10
    ep = ells[m_p]
    r_hard_nc3 = (cl_shells_nc3[m_p] + cl_tail_hard_split[m_p]) / cl_camb_full[m_p]
    r_hard_all = (cl_shells_full[m_p] + cl_tail_hard_split[m_p]) / cl_camb_full[m_p]
    r_resid_all = (cl_shells_full[m_p] + cl_tail_resid_kernel[m_p]) / cl_camb_full[m_p]
    r_resid_cb = (cl_shells_full_cb[m_p] + cl_tail_resid_kernel[m_p]) / cl_camb_full[m_p]
    r_hard_cb = (cl_shells_full_cb[m_p] + cl_tail_hard_split[m_p]) / cl_camb_full[m_p]
    r_matched = (cl_shells_nc3[m_p] + cl_tail_matched_nc3[m_p]) / cl_camb_full[m_p]

    ax.plot(ep, r_hard_nc3, lw=2.0, color="C3", label=r"$\Omega_m$ shells ($n_{\rm corr}=3$) + hard split $z_{\max}$ (dr1_cmbx)")
    ax.plot(ep, r_hard_all, lw=1.4, ls="--", color="C1", label=r"$\Omega_m$ shells (all pairs) + hard split $z_{\max}$")
    ax.plot(ep, r_resid_all, lw=1.7, color="C2", label=r"$\Omega_m$ shells + residual-kernel tail ($z > z_N$)")
    ax.plot(ep, r_resid_cb, lw=2.0, color="C4", label=r"$\Omega_{cb}$ shells + residual-kernel tail (no $\nu$ mismatch)")
    ax.plot(ep, r_hard_cb, lw=1.5, ls="-.", color="C5", label=r"$\Omega_{cb}$ shells + hard split $z_{\max}$ (exposes half-shell gap)")
    ax.plot(ep, r_matched, lw=2.0, ls=":", color="C0", label=r"$\Omega_m$ shells ($n_{\rm corr}=3$) + `tail_power_spectrum`")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa,\rm model} / C_\ell^{\kappa\kappa,\rm CAMB}$")
    ax.set_title(f"56-shell ($\\Delta\\chi=150$ Mpc, $z_{{\\max}}={z_boundary_outer:.2f}$) closure audit")
    ax.set_ylim(0.97, 1.03)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "tail_fraction_vs_zmax.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    def _at_ells(arr):
        return {str(el): float(arr[el]) for el in [15, 30, 100, 300, 1000, min(2000, lmax)]}

    return {
        "z_boundary_outer": z_boundary_outer,
        "z_last_peak": z_last_peak,
        "chi_peak_mpc": chi_peak,
        "chi_outer_mpc": chi_outer,
        "f_nu": f_nu,
        "limber_vs_camb_max_rel_err_l50_lmax": float(np.max(limber_vs_camb_rel)),
        "limber_vs_camb_med_rel_err_l50_lmax": float(np.median(limber_vs_camb_rel)),
        "tail_fraction_by_zmax": {
            f"zmax_{zm:g}": _at_ells(tail_fracs[zm]) for zm in zmax_values
        },
        "shells_only_ratio_nc3": _at_ells(cl_shells_nc3 / np.maximum(cl_camb_full, 1e-30)),
        "hard_split_nc3_ratio": _at_ells((cl_shells_nc3 + cl_tail_hard_split) / np.maximum(cl_camb_full, 1e-30)),
        "hard_split_allpairs_ratio": _at_ells((cl_shells_full + cl_tail_hard_split) / np.maximum(cl_camb_full, 1e-30)),
        "resid_kernel_allpairs_ratio": _at_ells((cl_shells_full + cl_tail_resid_kernel) / np.maximum(cl_camb_full, 1e-30)),
        "resid_kernel_cb_ratio": _at_ells((cl_shells_full_cb + cl_tail_resid_kernel) / np.maximum(cl_camb_full, 1e-30)),
        "hard_split_cb_ratio": _at_ells((cl_shells_full_cb + cl_tail_hard_split) / np.maximum(cl_camb_full, 1e-30)),
        "cl_tail_matched_nc3": cl_tail_matched_nc3,
        "cl_tail_hard_split": cl_tail_hard_split,
        "cl_shells_nc3": cl_shells_nc3,
        "cl_shells_full": cl_shells_full,
    }


def run_ensemble_validation(
    setup: dict,
    cl_tail: np.ndarray,
    nside: int,
    lmax: int,
    n_ens: int,
    nthreads: int,
) -> dict:
    """Validate kappa_CMB auto, kappa_CMB x delta_i, kappa_CMB x kappa_src, and observe_cmb."""
    n_shells = len(setup["shells"])
    n_bins = len(setup["src_bins"])
    ncorr = setup["ncorr"]
    cls_banded = setup["cls_banded"][:, :, : lmax + 1]
    cl_kk_full = setup["cl_kk_camb_full"][: lmax + 1]
    cl_tail_use = cl_tail[: lmax + 1]
    w_cmb = setup["w_cmb"]
    w_src_eff = setup["w_src_eff"]

    # Deterministic check vs GLASS MultiPlaneConvergence.add_plane(zeros, 1090) at this nside
    t0 = time.perf_counter()
    gls_fwd = np.asarray(
        lognormal.solve_gaussian_spectra(
            jnp.asarray(cls_banded), ncorr=ncorr, cltol=1e-10, nthreads=nthreads
        )
    )
    t_solve = time.perf_counter() - t0
    min_eig_gls = float(
        np.min([np.linalg.eigvalsh(gls_fwd[:, :, ell])[0] for ell in range(1, lmax + 1)])
    )
    # Check iternorm conditional variance floor (s_sq)
    iternorm_w = lognormal._iternorm_weights(jnp.asarray(gls_fwd), ncorr)
    min_s_diag = float(min(np.min(np.asarray(w)[1:, -1]) for w in iternorm_w))

    # Realistic SPT/ACT-like CMB observation model: smooth R_ell, top-hat filter, and N_ell
    ell = np.arange(lmax + 1, dtype=np.float64)
    resp_ell = np.where(ell >= 2, 0.994 - 0.015 * (ell / lmax), 0.0)
    filt_lo, filt_hi = 30, int(0.85 * lmax)
    filt_ell = ((ell >= filt_lo) & (ell <= filt_hi)).astype(np.float64)
    # Realistic N_L roughly crossing C_kk around ell ~ 300-400 (SPT-3G / ACT-DR6-like)
    noise_cl = np.where(ell >= 2, 1.8e-8 * (1.0 + (ell / 350.0) ** 2.2), 0.0)

    # Selected shells for kappa_CMB x delta_i validation
    target_zs = [0.35, 1.0, 2.5, 5.0]
    probe_shells = [int(np.argmin(np.abs(setup["z_eff"] - tz))) for tz in target_zs]

    # Exact discrete Born theory (banded ncorr=3) for comparison alongside continuous CAMB
    cl_kk_born_shells = np.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_banded)
    cl_kk_born_total = cl_kk_born_shells + cl_tail_use
    cl_kk_obs_theory = (filt_ell**2) * ((resp_ell**2) * cl_kk_born_total + noise_cl)
    cl_kd_born = np.stack(
        [np.einsum("i,il->l", w_cmb, cls_banded[:, s, :]) for s in probe_shells], axis=0
    )
    cl_ks_born = np.stack(
        [np.einsum("i,j,ijl->l", w_cmb, w_src_eff[b], cls_banded) for b in range(n_bins)], axis=0
    )
    cl_kd_obs_theory = (filt_ell * resp_ell)[None, :] * cl_kd_born

    # Deterministic map-for-map check against GLASS add_plane(zeros, 1090) (streaming shells to keep RAM low)
    gls_j = jnp.asarray(gls_fwd)
    variances = np.asarray(lognormal.cl2var(jnp.diagonal(gls_j, axis1=0, axis2=1).T))
    cl_tail_j = jnp.asarray(cl_tail_use)
    resp_j = jnp.asarray(resp_ell)
    filt_j = jnp.asarray(filt_ell)
    noise_j = jnp.asarray(noise_cl)

    ell_idx_j = jnp.asarray(sht.alm_ell_m(lmax)[0])
    npix = sht.nside2npix(nside)
    probe_set = {s: idx for idx, s in enumerate(probe_shells)}

    # Small per-shell JIT kernels (compile in <1s, O(1) maps in RAM instead of 56 maps)
    @jax.jit
    def synth_lognormal_shell(alm_i, var_i):
        g = sht.alm2map(alm_i, nside, lmax=lmax, spin=0, nthreads=nthreads)
        return jnp.expm1(g - 0.5 * var_i)

    @jax.jit
    def analyze_map(m):
        return sht.map2alm(m, lmax, spin=0, niter=3, nthreads=nthreads)

    @jax.jit
    def finish_cmb_and_spectra(kappa_shells_map, k_tail, k_noise, alms_d_stack, k_src_stack):
        tail_map = cmb.gaussian_map(cl_tail_j, nside, key=k_tail, lmax=lmax, nthreads=nthreads)
        kappa_cmb_full = kappa_shells_map + tail_map
        kappa_obs = observe_cmb(
            kappa_cmb_full,
            lmax=lmax,
            response_ell=resp_j,
            filter_ell=filt_j,
            noise_cl=noise_j,
            key=k_noise,
            niter=3,
            nthreads=nthreads,
        )
        alm_k_shells = sht.map2alm(kappa_shells_map, lmax, spin=0, niter=3, nthreads=nthreads)
        alm_k_tail = sht.map2alm(tail_map, lmax, spin=0, niter=3, nthreads=nthreads)
        alm_k_full = alm_k_shells + alm_k_tail
        alm_k_obs = sht.map2alm(kappa_obs, lmax, spin=0, niter=3, nthreads=nthreads)

        cl_kk_s = sht.alm2cl(alm_k_shells, lmax=lmax)
        cl_kk_f = sht.alm2cl(alm_k_full, lmax=lmax)
        cl_kk_o = sht.alm2cl(alm_k_obs, lmax=lmax)
        cl_st = sht.alm2cl(alm_k_shells, alm_k_tail, lmax=lmax)

        alms_src = jnp.stack(
            [sht.map2alm(k_src_stack[b], lmax, spin=0, niter=3, nthreads=nthreads) for b in range(n_bins)],
            axis=0,
        )
        cl_kd = jnp.stack([sht.alm2cl(alm_k_full, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_kd_obs = jnp.stack([sht.alm2cl(alm_k_obs, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_td = jnp.stack([sht.alm2cl(alm_k_tail, alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_dd = jnp.stack([sht.alm2cl(alms_d_stack[i], lmax=lmax) for i in range(len(probe_shells))])
        cl_ks = jnp.stack([sht.alm2cl(alm_k_full, alms_src[b], lmax=lmax) for b in range(n_bins)])
        cl_ts = jnp.stack([sht.alm2cl(alm_k_tail, alms_src[b], lmax=lmax) for b in range(n_bins)])
        cl_ss = jnp.stack([sht.alm2cl(alms_src[b], lmax=lmax) for b in range(n_bins)])
        return cl_kk_s, cl_kk_f, cl_kk_o, cl_st, cl_kd, cl_kd_obs, cl_td, cl_dd, cl_ks, cl_ts, cl_ss

    def stream_one_realization(k_matter, check_glass: bool = False):
        """Stream all 56 correlated shells with a rolling ncorr+1 latent buffer."""
        keys_s = jax.random.split(k_matter, n_shells)
        u_buf: list[jax.Array] = []
        kappa_cmb_acc = np.zeros(npix, dtype=np.float64)
        kappa_src_acc = np.zeros((n_bins, npix), dtype=np.float64)
        probe_alms = [None] * len(probe_shells)
        mpc = glass.MultiPlaneConvergence(setup["cosmo"]) if check_glass else None

        for i in range(n_shells):
            z_i = cmb.white_noise_latents(keys_s[i], lmax)
            u_i = sht.real_to_complex_alm(z_i, lmax)
            u_buf.append(u_i)
            if len(u_buf) > ncorr + 1:
                u_buf.pop(0)
            w_i = iternorm_w[i]
            n_used = w_i.shape[-1]
            alm_i = jnp.zeros_like(u_i)
            for r_lag in range(n_used):
                alm_i = alm_i + u_buf[len(u_buf) - n_used + r_lag] * w_i[ell_idx_j, r_lag]
            delta_i = synth_lognormal_shell(alm_i, float(variances[i]))
            delta_np = np.asarray(delta_i)
            kappa_cmb_acc += w_cmb[i] * delta_np
            for b in range(n_bins):
                if w_src_eff[b, i] != 0.0:
                    kappa_src_acc[b] += w_src_eff[b, i] * delta_np
            if i in probe_set:
                probe_alms[probe_set[i]] = analyze_map(delta_i)
            if mpc is not None:
                mpc.add_window(delta_np.copy(), setup["shells"][i])

        glass_det = None
        if mpc is not None:
            mpc.add_plane(np.zeros(npix, dtype=np.float64), Z_CMB)
            diff = kappa_cmb_acc - mpc.kappa
            glass_det = (
                float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(mpc.kappa**2))),
                float(np.max(np.abs(diff))),
            )
        return kappa_cmb_acc, kappa_src_acc, jnp.stack(probe_alms, axis=0), glass_det

    store = {
        "kk_shells": np.zeros((n_ens, lmax + 1)),
        "kk_full": np.zeros((n_ens, lmax + 1)),
        "kk_obs": np.zeros((n_ens, lmax + 1)),
        "shells_x_tail": np.zeros((n_ens, lmax + 1)),
        "kd": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "kd_obs": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "td": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "dd": np.zeros((n_ens, len(probe_shells), lmax + 1)),
        "ks": np.zeros((n_ens, n_bins, lmax + 1)),
        "ts": np.zeros((n_ens, n_bins, lmax + 1)),
        "ss": np.zeros((n_ens, n_bins, lmax + 1)),
    }

    master = jax.random.PRNGKey(20260 + nside)
    det_rel_rms = 0.0
    det_max_abs = 0.0
    t_ens_start = time.perf_counter()
    for r in range(n_ens):
        master, km, kt, kn = jax.random.split(master, 4)
        k_cmb_s, k_src_s, alms_d_s, glass_det = stream_one_realization(km, check_glass=(r == 0))
        if glass_det is not None:
            det_rel_rms, det_max_abs = glass_det
        out = finish_cmb_and_spectra(
            jnp.asarray(k_cmb_s), kt, kn, alms_d_s, jnp.asarray(k_src_s)
        )
        (
            store["kk_shells"][r],
            store["kk_full"][r],
            store["kk_obs"][r],
            store["shells_x_tail"][r],
            store["kd"][r],
            store["kd_obs"][r],
            store["td"][r],
            store["dd"][r],
            store["ks"][r],
            store["ts"][r],
            store["ss"][r],
        ) = [np.asarray(x) for x in out]
    t_ens = time.perf_counter() - t_ens_start

    # Multipole binning
    edges = np.unique(np.round(np.geomspace(20, lmax + 1, 16)).astype(int))
    edges_obs = np.unique(np.round(np.geomspace(filt_lo, filt_hi + 1, 14)).astype(int))

    def _binned_ratio(ens_arr, theory_arr, edg):
        ba = np.stack([bin_cl(x, edg)[1] for x in ens_arr])
        ells_b, tb = bin_cl(theory_arr, edg)
        ma = np.mean(ba, axis=0)
        sa = np.std(ba, axis=0, ddof=1) / np.sqrt(len(ba))
        return ells_b, ma / tb, sa / np.abs(tb)

    def _binned_corr_null(ens_cross, cl_a_th, cl_b_th, edg):
        # Normalized cross-correlation r_b = <C_ab> / sqrt(C_aa C_bb)
        bc = np.stack([bin_cl(x, edg)[1] for x in ens_cross])
        ells_b, ba = bin_cl(cl_a_th, edg)
        _, bb = bin_cl(cl_b_th, edg)
        denom = np.sqrt(np.maximum(ba * bb, 1e-30))
        mc = np.mean(bc, axis=0) / denom
        sc = (np.std(bc, axis=0, ddof=1) / np.sqrt(len(bc))) / denom
        return ells_b, mc, sc

    # 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # (a) kappa_CMB auto: shells-only, full (shells+tail), and observed
    ax = axes[0, 0]
    e_b, r_s, er_s = _binned_ratio(store["kk_shells"], cl_kk_born_shells, edges)
    _, r_f_camb, er_f_camb = _binned_ratio(store["kk_full"], cl_kk_full, edges)
    e_o, r_o, er_o = _binned_ratio(store["kk_obs"], cl_kk_obs_theory, edges_obs)
    ax.errorbar(e_b * 0.97, r_s, yerr=er_s, fmt="s-", ms=3.8, lw=1.2, color="C2", label="Shells only / Born trunc. theory")
    ax.errorbar(e_b, r_f_camb, yerr=er_f_camb, fmt="o-", ms=4.2, lw=1.4, color="C0", label="Shells + tail / CAMB full theory")
    ax.errorbar(e_o * 1.03, r_o, yerr=er_o, fmt="^-", ms=4.0, lw=1.3, color="C1", label=r"Observed $\hat\kappa$ / $F_\ell^2(R_\ell^2 C_\ell + N_\ell)$")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.99, 1.01, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \kappa_{\rm CMB}$ auto-spectrum")
    ax.set_ylim(0.94, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0)

    # (b) kappa_CMB x shell-delta
    ax = axes[0, 1]
    for idx_p, (s_i, col) in enumerate(zip(probe_shells, ["C0", "C1", "C2", "C3"])):
        eb, r_camb, er_camb = _binned_ratio(
            store["kd"][:, idx_p], setup["cl_k_delta_camb"][s_i, : lmax + 1], edges
        )
        _, r_born, _ = _binned_ratio(store["kd"][:, idx_p], cl_kd_born[idx_p], edges)
        lbl = f"Shell {s_i} ($z={setup['z_eff'][s_i]:.2f}$)"
        ax.errorbar(eb * (1 + 0.018 * (idx_p - 1.5)), r_camb, yerr=er_camb, fmt="o-", ms=3.6, lw=1.2, color=col, label=lbl)
        ax.plot(eb, r_born, "--", lw=1.0, alpha=0.65, color=col)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.98, 1.02, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \delta_i$ (solid: vs CAMB, dashed: vs Born)")
    ax.set_ylim(0.90, 1.10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, ncol=2)

    # (c) kappa_CMB x source-kappa (3 Euclid-like bins)
    ax = axes[1, 0]
    for b, col in zip(range(n_bins), ["C0", "C1", "C2"]):
        eb, r_camb, er_camb = _binned_ratio(
            store["ks"][:, b], setup["cl_k_src_camb"][b, : lmax + 1], edges
        )
        _, r_born, _ = _binned_ratio(store["ks"][:, b], cl_ks_born[b], edges)
        lbl = setup["src_bins"][b][0]
        ax.errorbar(eb * (1 + 0.018 * (b - 1)), r_camb, yerr=er_camb, fmt="o-", ms=4.0, lw=1.3, color=col, label=lbl)
        ax.plot(eb, r_born, "--", lw=1.1, alpha=0.7, color=col)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.axhspan(0.98, 1.02, color="gray", alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\rm mock} / C_\ell^{\rm theory}$")
    ax.set_title(r"$\kappa_{\rm CMB} \times \kappa_{\rm src}$ (solid: vs CAMB, dashed: vs Born)")
    ax.set_ylim(0.92, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    # (d) Zero cross-correlation null check for the z > z_max Gaussian tail
    ax = axes[1, 1]
    eb, r_st, er_st = _binned_corr_null(store["shells_x_tail"], cl_kk_born_shells, cl_tail_use, edges)
    ax.errorbar(eb * 0.97, r_st, yerr=er_st, fmt="o-", ms=3.8, lw=1.2, color="C0", label=r"$\kappa_{\rm tail} \times \kappa_{\rm shells}$")
    eb, r_td1, er_td1 = _binned_corr_null(store["td"][:, 1], cl_tail_use, cls_banded[probe_shells[1], probe_shells[1]], edges)
    ax.errorbar(eb, r_td1, yerr=er_td1, fmt="s-", ms=3.5, lw=1.1, color="C1", label=rf"$\kappa_{{\rm tail}} \times \delta(z={setup['z_eff'][probe_shells[1]]:.2f})$")
    eb, r_ts1, er_ts1 = _binned_corr_null(store["ts"][:, 1], cl_tail_use, setup["cl_src_auto_camb"][1, : lmax + 1], edges)
    ax.errorbar(eb * 1.03, r_ts1, yerr=er_ts1, fmt="^-", ms=3.8, lw=1.1, color="C2", label=r"$\kappa_{\rm tail} \times \kappa_{\rm src}$ (Bin 1)")
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"Cross-correlation $r_\ell = C_\ell^{AB} / \sqrt{C_\ell^{AA} C_\ell^{BB}}$")
    ax.set_title(r"Tail independence null check ($z > z_{\max}$ tail $\times$ shells/sources)")
    ax.set_ylim(-0.04, 0.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    fig.suptitle(
        f"56-shell ($z_{{\\max}}=6$) CMB lensing ensemble validation: nside={nside}, lmax={lmax}, N={n_ens}",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"ensemble_cmb_spectra_nside{nside}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Quantitative summary stats for ell >= 100 (and ell >= 50)
    def _summary(ens_arr, theory_arr, edg, lmin=100):
        eb, rat, err = _binned_ratio(ens_arr, theory_arr, edg)
        m = eb >= lmin
        z_scores = (rat[m] - 1.0) / err[m]
        return {
            "mean_ratio": float(np.mean(rat[m])),
            "max_abs_dev": float(np.max(np.abs(rat[m] - 1.0))),
            "z_rms": float(np.sqrt(np.mean(z_scores**2))),
            "max_abs_z": float(np.max(np.abs(z_scores))),
        }

    # Observed cross summary
    kd_obs_summary = _summary(store["kd_obs"][:, 1], cl_kd_obs_theory[1], edges_obs, lmin=100)

    # Null chi2/dof for tail crosses
    tail_null = {}
    for name, arr, ca, cb in [
        ("shells_x_tail", store["shells_x_tail"], cl_kk_born_shells, cl_tail_use),
        ("tail_x_delta_z1", store["td"][:, 1], cl_tail_use, cls_banded[probe_shells[1], probe_shells[1]]),
        ("tail_x_src_bin1", store["ts"][:, 1], cl_tail_use, setup["cl_src_auto_camb"][1, : lmax + 1]),
    ]:
        _, mc, sc = _binned_corr_null(arr, ca, cb, edges)
        z_n = mc / sc
        tail_null[name] = {
            "mean_r": float(np.mean(mc)),
            "z_rms": float(np.sqrt(np.mean(z_n**2))),
            "max_abs_z": float(np.max(np.abs(z_n))),
        }

    return {
        "nside": nside,
        "lmax": lmax,
        "n_ens": n_ens,
        "n_shells": n_shells,
        "solve_seconds": t_solve,
        "ensemble_seconds": t_ens,
        "seconds_per_realization": t_ens / n_ens,
        "min_eig_gls": min_eig_gls,
        "min_iternorm_s_diag": min_s_diag,
        "det_vs_glass_rel_rms": det_rel_rms,
        "det_vs_glass_max_abs": det_max_abs,
        "kk_shells_vs_born": _summary(store["kk_shells"], cl_kk_born_shells, edges, lmin=50),
        "kk_full_vs_camb": _summary(store["kk_full"], cl_kk_full, edges, lmin=50),
        "kk_obs_vs_theory": _summary(store["kk_obs"], cl_kk_obs_theory, edges_obs, lmin=50),
        "kd_vs_camb": {
            f"shell_{s_i}_z{setup['z_eff'][s_i]:.2f}": _summary(
                store["kd"][:, i], setup["cl_k_delta_camb"][s_i, : lmax + 1], edges, lmin=100
            )
            for i, s_i in enumerate(probe_shells)
        },
        "kd_vs_born": {
            f"shell_{s_i}_z{setup['z_eff'][s_i]:.2f}": _summary(
                store["kd"][:, i], cl_kd_born[i], edges, lmin=50
            )
            for i, s_i in enumerate(probe_shells)
        },
        "kd_obs_shell1_vs_born": kd_obs_summary,
        "ks_vs_camb": {
            setup["src_bins"][b][0]: _summary(
                store["ks"][:, b], setup["cl_k_src_camb"][b, : lmax + 1], edges, lmin=100
            )
            for b in range(n_bins)
        },
        "ks_vs_born": {
            setup["src_bins"][b][0]: _summary(
                store["ks"][:, b], cl_ks_born[b], edges, lmin=50
            )
            for b in range(n_bins)
        },
        "tail_null": tail_null,
    }


def run_gradient_validation(nthreads: int) -> dict:
    """Validate gradients of a masked kappa_CMB_obs x galaxy bandpower at nside=256, lmax=512."""
    nside = 256
    lmax = 512
    n_shells = 6
    ncorr = 3
    npix = sht.nside2npix(nside)

    # Compact 6-shell CAMB setup to z=2.0 so full lognormal solver + SHT + AD runs fast
    pars = build_camb_params(lmax)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 2.0, num=n_shells + 1)
    shells = glass.linear_windows(zb)

    cls_raw = glass.ext.camb.matter_cls(pars, lmax, shells, limber=True)
    cls_glass = glass.discretized_cls(cls_raw, lmax=lmax, ncorr=ncorr)
    cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    for i, j, cl in glass.enumerate_spectra(cls_glass):
        if len(cl) > 0:
            cls_mat[i, j, : len(cl)] = cl
            cls_mat[j, i, : len(cl)] = cl

    # Full CMB lensing C_ell from CAMB
    pars_cmb = pars.copy()
    pars_cmb.Want_CMB_lensing = True
    pars_cmb.set_for_lmax(lmax, lens_potential_accuracy=1)
    res_cmb = camb.get_results(pars_cmb)
    ell = np.arange(lmax + 1, dtype=np.float64)
    cl_kk_full = (0.5 * ell * (ell + 1.0)) ** 2 * res_cmb.get_lens_potential_cls(lmax, raw_cl=True)[:, 0]

    z_eff = np.array([w.zeff for w in shells], dtype=np.float64)
    w_lens = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells])
    chi = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff])
    h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff])
    chi_cmb = float(cosmo.transverse_comoving_distance(Z_CMB) / cosmo.hubble_distance)
    omega_m0 = float(cosmo.Omega_m0)

    w_cmb = lensing.born_cmb_weights(
        jnp.asarray(z_eff), jnp.asarray(w_lens), jnp.asarray(chi), jnp.asarray(h_over_h0), chi_cmb, omega_m0
    )
    cl_tail0 = cmb.tail_power_spectrum(jnp.asarray(cl_kk_full), jnp.asarray(cls_mat), w_cmb)
    cl_noise = jnp.asarray(np.where(ell >= 2, 1.8e-8 * (1.0 + (ell / 350.0) ** 2.2), 0.0))

    resp_base = jnp.asarray(np.where(ell >= 2, 0.994 - 0.015 * (ell / lmax), 0.0))
    filt = jnp.asarray(((ell >= 30) & (ell <= 450)).astype(np.float64))

    # Partially overlapping footprints for CMB kappa and galaxy surveys
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    mask_k = jnp.asarray((theta < np.pi / 2.5).astype(np.float64))
    mask_g = jnp.asarray(((theta < np.pi / 2.2) & (phi < 1.5 * np.pi)).astype(np.float64))
    # Galaxy lens distribution peaking around z ~ 0.8-1.2 with bias b(z)
    gal_w = np.exp(-0.5 * ((z_eff - 0.95) / 0.35) ** 2)
    gal_w = gal_w / np.sum(gal_w)
    gal_bias = 1.0 + 0.6 * z_eff
    gal_eff_w = jnp.asarray(gal_w * gal_bias)

    band_lo, band_hi = 100, 300
    band = jnp.asarray(((ell >= band_lo) & (ell <= band_hi)).astype(np.float64))
    band = band / jnp.sum(band)

    cls_j = jnp.asarray(cls_mat)
    z_eff_j = jnp.asarray(z_eff)
    w_lens_j = jnp.asarray(w_lens)
    chi_j = jnp.asarray(chi)
    h_over_h0_j = jnp.asarray(h_over_h0)

    def kg_bandpower(amp, resp_amp, z_matter, z_tail, z_noise):
        deltas = lognormal.lognormal_shells(
            amp * cls_j, z_matter, nside, lmax=lmax, ncorr=ncorr, cltol=1e-11, nthreads=nthreads
        )
        res = born_lensing(
            deltas,
            z_eff_j,
            w_lens_j,
            chi_j,
            h_over_h0_j,
            omega_m0,
            chi_cmb=chi_cmb,
            cl_tail=amp * cl_tail0,
            tail_latents=z_tail,
            lmax=lmax,
            nthreads=nthreads,
        )
        kappa_obs = observe_cmb(
            res.kappa_cmb,
            lmax=lmax,
            response_ell=resp_amp * resp_base,
            filter_ell=filt,
            mask=mask_k,
            noise_cl=cl_noise,
            noise_latents=z_noise,
            niter=3,
            nthreads=nthreads,
        )
        delta_g = jnp.tensordot(gal_eff_w, deltas, axes=(0, 0)) * mask_g
        alm_k = sht.map2alm(kappa_obs, lmax, spin=0, niter=3, nthreads=nthreads)
        alm_g = sht.map2alm(delta_g, lmax, spin=0, niter=3, nthreads=nthreads)
        cl_kg = sht.alm2cl(alm_k, alm_g, lmax=lmax)
        return jnp.sum(band * cl_kg)

    f_jit = jax.jit(kg_bandpower)
    vg_jit = jax.jit(jax.value_and_grad(kg_bandpower, argnums=(0, 1, 2, 3, 4)))

    rng = np.random.default_rng(2026)
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    z_m0 = jnp.asarray(rng.standard_normal((n_shells, n_real)))
    z_t0 = jnp.asarray(rng.standard_normal(n_real))
    z_n0 = jnp.asarray(rng.standard_normal(n_real))
    amp0 = jnp.asarray(1.0)
    ramp0 = jnp.asarray(1.0)

    # Warmup compile + timed evaluation
    val0, grads = vg_jit(amp0, ramp0, z_m0, z_t0, z_n0)
    grads[2].block_until_ready()
    t0 = time.perf_counter()
    val0, grads = vg_jit(amp0, ramp0, z_m0, z_t0, z_n0)
    grads[2].block_until_ready()
    t_vg = time.perf_counter() - t0
    g_amp, g_ramp, g_zm, g_zt, g_zn = grads

    # Scalar FD checks
    scalar_checks = {}
    for eps in [1e-5, 1e-6]:
        fd_a = float((f_jit(amp0 + eps, ramp0, z_m0, z_t0, z_n0) - f_jit(amp0 - eps, ramp0, z_m0, z_t0, z_n0)) / (2 * eps))
        fd_r = float((f_jit(amp0, ramp0 + eps, z_m0, z_t0, z_n0) - f_jit(amp0, ramp0 - eps, z_m0, z_t0, z_n0)) / (2 * eps))
        scalar_checks[f"amp_eps_{eps:.0e}"] = {
            "autodiff": float(g_amp),
            "fd": fd_a,
            "rel_err": abs(float(g_amp) - fd_a) / abs(fd_a),
        }
        scalar_checks[f"resp_amp_eps_{eps:.0e}"] = {
            "autodiff": float(g_ramp),
            "fd": fd_r,
            "rel_err": abs(float(g_ramp) - fd_r) / abs(fd_r),
        }

    # Random unit-direction FD checks for matter, tail, and noise latents
    eps_z = 1e-4
    dir_checks = {}
    for name, arg_idx, g_arr, z_arr in [
        ("z_matter", 2, g_zm, z_m0),
        ("z_tail", 3, g_zt, z_t0),
        ("z_noise", 4, g_zn, z_n0),
    ]:
        checks = []
        for k in range(5):
            v = rng.standard_normal(z_arr.shape)
            v = jnp.asarray(v / np.linalg.norm(v))
            args_p = [amp0, ramp0, z_m0, z_t0, z_n0]
            args_m = [amp0, ramp0, z_m0, z_t0, z_n0]
            args_p[arg_idx] = z_arr + eps_z * v
            args_m[arg_idx] = z_arr - eps_z * v
            ad_d = float(jnp.sum(g_arr * v))
            fd_d = float((f_jit(*args_p) - f_jit(*args_m)) / (2 * eps_z))
            checks.append(
                {
                    "dir": k,
                    "autodiff": ad_d,
                    "fd": fd_d,
                    "rel_err": abs(ad_d - fd_d) / max(abs(fd_d), 1e-30),
                }
            )
        dir_checks[name] = checks

    # Plot gradient spectra & AD vs FD accuracy
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    ax = axes[0]
    val_abs = float(jnp.abs(val0))
    for i in [0, 2, 4]:
        ga = sht.real_to_complex_alm(g_zm[i] / val_abs, lmax)
        gcl = np.asarray(sht.alm2cl(ga, lmax=lmax))
        ax.semilogy(ell[2:], np.maximum(gcl[2:], 1e-30), lw=1.3, label=f"Matter shell {i} ($z={z_eff[i]:.2f}$)")
    for lbl, g_vec, col, ls in [
        (r"CMB tail ($z > z_{\max}$)", g_zt, "C4", "--"),
        (r"CMB recon noise ($N_\ell$)", g_zn, "C5", ":"),
    ]:
        ga = sht.real_to_complex_alm(g_vec / val_abs, lmax)
        gcl = np.asarray(sht.alm2cl(ga, lmax=lmax))
        ax.semilogy(ell[2:], np.maximum(gcl[2:], 1e-30), lw=1.6, ls=ls, color=col, label=lbl)
    ax.axvspan(band_lo, band_hi, color="gray", alpha=0.15, label=f"Band [{band_lo}, {band_hi}]")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell(\partial \ln |P_{\kappa g}| / \partial z)$")
    ax.set_title(r"Gradient harmonic power of masked $\hat\kappa_{\rm CMB} \times \delta_g$ bandpower")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2)

    ax = axes[1]
    labels = [
        r"$A_{C_\ell}$ ($10^{-5}$)",
        r"$A_{C_\ell}$ ($10^{-6}$)",
        r"$A_R$ ($10^{-5}$)",
        r"$A_R$ ($10^{-6}$)",
        r"$z_{\rm matter}$ (5 dirs)",
        r"$z_{\rm tail}$ (5 dirs)",
        r"$z_{\rm noise}$ (5 dirs)",
    ]
    errs = [
        scalar_checks["amp_eps_1e-05"]["rel_err"],
        scalar_checks["amp_eps_1e-06"]["rel_err"],
        scalar_checks["resp_amp_eps_1e-05"]["rel_err"],
        scalar_checks["resp_amp_eps_1e-06"]["rel_err"],
        max(c["rel_err"] for c in dir_checks["z_matter"]),
        max(c["rel_err"] for c in dir_checks["z_tail"]),
        max(c["rel_err"] for c in dir_checks["z_noise"]),
    ]
    xpos = np.arange(len(labels))
    ax.bar(xpos, errs, color=["C0", "C0", "C1", "C1", "C2", "C4", "C5"], alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Max relative error |AD - FD| / |FD|")
    ax.set_title(f"Autodiff vs central FD (nside={nside}, lmax={lmax}, {t_vg:.2f}s/eval)")
    ax.set_ylim(1e-13, 1e-4)
    ax.axhline(1e-6, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "cmb_x_gal_gradients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "nside": nside,
        "lmax": lmax,
        "n_shells": n_shells,
        "band": [band_lo, band_hi],
        "f_sky_kappa": float(jnp.mean(mask_k)),
        "f_sky_gal": float(jnp.mean(mask_g)),
        "f_sky_overlap": float(jnp.mean(mask_k * mask_g)),
        "value": float(val0),
        "value_and_grad_seconds": t_vg,
        "scalar_checks": scalar_checks,
        "dir_checks": dir_checks,
    }


def main():
    nthreads = 4
    print("Step 1: Computing 56-shell z_max=6.0 CAMB theory (lmax=2048)...", flush=True)
    t0 = time.perf_counter()
    setup = compute_camb_shells_and_theory(lmax=2048, zmax=6.0, dx=150.0, ncorr=3)
    print(f"  Done in {time.perf_counter() - t0:.1f}s ({len(setup['shells'])} shells, z_outer={setup['zb'][-1]:.3f})", flush=True)

    print("Step 2: Tail fraction vs z_max and dr1_cmbx 56-shell closure audit...", flush=True)
    t0 = time.perf_counter()
    tail_audit = run_tail_fraction_and_dr1_audit(setup)
    print(f"  Done in {time.perf_counter() - t0:.1f}s", flush=True)

    cl_tail_matched = tail_audit["cl_tail_matched_nc3"]

    print("Step 3: Ensemble validation at nside=512, lmax=1024 (N=24)...", flush=True)
    t0 = time.perf_counter()
    ens_512 = run_ensemble_validation(setup, cl_tail_matched, nside=512, lmax=1024, n_ens=24, nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | det vs GLASS rel RMS={ens_512['det_vs_glass_rel_rms']:.2e} "
        f"| kk_full/CAMB mean={ens_512['kk_full_vs_camb']['mean_ratio']:.4f}",
        flush=True,
    )

    print("Step 4: Ensemble validation at nside=1024, lmax=2048 (N=12)...", flush=True)
    t0 = time.perf_counter()
    ens_1024 = run_ensemble_validation(setup, cl_tail_matched, nside=1024, lmax=2048, n_ens=12, nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | det vs GLASS rel RMS={ens_1024['det_vs_glass_rel_rms']:.2e} "
        f"| kk_full/CAMB mean={ens_1024['kk_full_vs_camb']['mean_ratio']:.4f}",
        flush=True,
    )

    print("Step 5: End-to-end gradient validation (kappa_CMB_obs x galaxy bandpower, nside=256, lmax=512)...", flush=True)
    t0 = time.perf_counter()
    grad_res = run_gradient_validation(nthreads=nthreads)
    print(
        f"  Done in {time.perf_counter() - t0:.1f}s | amp rel_err={grad_res['scalar_checks']['amp_eps_1e-06']['rel_err']:.2e}",
        flush=True,
    )

    # Save JSON metrics (strip numpy arrays from tail_audit)
    tail_audit_json = {
        k: v for k, v in tail_audit.items() if not isinstance(v, np.ndarray)
    }
    summary = {
        "tail_audit": tail_audit_json,
        "ensemble_512": ens_512,
        "ensemble_1024": ens_1024,
        "gradients": grad_res,
    }
    out_json = RESULTS_DIR / "cmbkappa_validation.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
