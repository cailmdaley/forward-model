"""Validation of Item 6: truncated-support 16-node GL Born quadrature and gen_lmax oversampling.

Produces `results/lensing_accuracy_validation.json` and two diagnostic figures under `docs/plots/`:
  1. `lensing_accuracy_quadrature.png`:
       - Quadrature error vs n_quad against 512-node reference on thick shells (truncated-support GL
         vs naive full-shell GL across the 1 - chi/chi_s kink)
       - Analytic Born C_ell^{kk} and C_ell^{k_CMB x k_src} against CAMB lensing on thick top-hat
         shells (dx = 150, 300, 500 Mpc): GLASS point weights vs truncated-support 16-node GL.
  2. `lensing_accuracy_gen_lmax.png`:
       - Nonlinear low-z matter-shell ensemble C_ell / C_ell^target (auto and adjacent cross) at
         nside=128 (lmax=256, gen_lmax=383, N=128) and nside=256 (lmax=512, gen_lmax=767, N=32)
         comparing GL(1.0x), GL(1.25x), HEALPix(lmax), GL(gen_lmax), and HEALPix(gen_lmax).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import camb
from cosmology.compat.camb import Cosmology
import glass
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fwdmodel import cmb, lensing, lognormal, sht

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = ROOT / "docs" / "plots"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _naive_full_shell_gl(chi_edges, chi_sources, omega_m0, *, omega_r0=0.0, n_quad=16):
    """Naive full-shell GL over [chi_lo, chi_hi] integrating across the clip(1 - chi/chi_s, 0) kink."""
    chi_lo = jnp.asarray(chi_edges[:-1])
    chi_hi = jnp.asarray(chi_edges[1:])
    dtype = chi_lo.dtype
    chi_s = jnp.asarray(chi_sources, dtype=dtype)
    nodes, gl_w = np.polynomial.legendre.leggauss(int(n_quad))
    nodes_j = jnp.asarray(nodes, dtype=dtype)
    gl_w_j = jnp.asarray(gl_w, dtype=dtype)

    half = 0.5 * (chi_hi - chi_lo)
    mid = 0.5 * (chi_hi + chi_lo)
    chi_q = mid[:, None] + half[:, None] * nodes_j[None, :]  # (S, Q)
    z_q = lensing._chi_to_z(chi_q, omega_m0, omega_r0=omega_r0)

    xs = chi_s[:, None, None]  # (M, 1, 1)
    xs_safe = jnp.where(xs > 0.0, xs, 1.0)
    eff = jnp.maximum(1.0 - chi_q[None, :, :] / xs_safe, 0.0)
    integrand = (1.0 + z_q[None, :, :]) * chi_q[None, :, :] * eff
    out = 1.5 * omega_m0 * jnp.sum(gl_w_j[None, None, :] * integrand, axis=-1) * half[None, :]
    return jnp.where(chi_s[:, None] > 0.0, out, 0.0)


def validate_born_quadrature() -> dict:
    """Validate truncated-support 16-node GL Born quadrature against 512-node ref and CAMB lensing."""
    om0 = 0.30966
    or0 = 9.2e-5
    chi_max, _ = lensing.flat_lcdm_background(jnp.asarray(3.0), om0, omega_r0=or0)
    chi_cmb, _ = lensing.flat_lcdm_background(jnp.asarray(1090.0), om0, omega_r0=or0)

    # 1. Quadrature convergence vs 512-node reference across shell counts
    n_quads = [4, 8, 12, 16, 24, 32]
    shell_counts = [4, 8, 16, 40]
    chi_src_dense = jnp.linspace(0.02, float(chi_max) * 0.99, 60)
    z_src_dense = lensing._chi_to_z(chi_src_dense, om0, omega_r0=or0)
    nz_bins = jnp.stack(
        [
            jnp.exp(-0.5 * ((z_src_dense - 0.5) / 0.16) ** 2),
            jnp.exp(-0.5 * ((z_src_dense - 1.2) / 0.25) ** 2),
            jnp.exp(-0.5 * ((z_src_dense - 2.0) / 0.35) ** 2),
        ],
        axis=0,
    )

    conv = {}
    quad_jit = jax.jit(
        lambda e, s, nq: lensing.born_quadrature_weights(e, s, om0, omega_r0=or0, n_quad=nq),
        static_argnums=(2,),
    )
    naive_jit = jax.jit(
        lambda e, s, nq: _naive_full_shell_gl(e, s, om0, omega_r0=or0, n_quad=nq),
        static_argnums=(2,),
    )
    src_jit = jax.jit(
        lambda e, nq: lensing.born_source_weights(
            nz_bins, None, None, None, None, om0, chi_edges=e, chi_sources=chi_src_dense, omega_r0=or0, n_quad=nq
        ),
        static_argnums=(1,),
    )
    cmb_jit = jax.jit(
        lambda e, nq: lensing.born_cmb_weights(
            None, None, None, None, chi_cmb, om0, chi_edges=e, omega_r0=or0, n_quad=nq
        ),
        static_argnums=(1,),
    )
    for n_sh in shell_counts:
        edges = jnp.linspace(0.0, chi_max, n_sh + 1)
        w_ref_mat = np.asarray(quad_jit(edges, chi_src_dense, 512))
        w_ref_src = np.asarray(src_jit(edges, 512))
        w_ref_cmb = np.asarray(cmb_jit(edges, 512))
        trunc_mat_err, naive_mat_err, trunc_src_err, trunc_cmb_err = [], [], [], []
        for nq in n_quads:
            w_t = np.asarray(quad_jit(edges, chi_src_dense, nq))
            w_n = np.asarray(naive_jit(edges, chi_src_dense, nq))
            w_s = np.asarray(src_jit(edges, nq))
            w_c = np.asarray(cmb_jit(edges, nq))
            nz_mask = w_ref_mat > 1e-12
            trunc_mat_err.append(float(np.max(np.abs(w_t[nz_mask] - w_ref_mat[nz_mask]) / w_ref_mat[nz_mask])))
            naive_mat_err.append(float(np.max(np.abs(w_n[nz_mask] - w_ref_mat[nz_mask]) / w_ref_mat[nz_mask])))
            nz_s = w_ref_src > 1e-12
            trunc_src_err.append(float(np.max(np.abs(w_s[nz_s] - w_ref_src[nz_s]) / w_ref_src[nz_s])))
            trunc_cmb_err.append(float(np.max(np.abs(w_c - w_ref_cmb) / w_ref_cmb)))
        conv[f"S{n_sh}"] = {
            "n_shells": n_sh,
            "dchi_mpc_approx": float(float(chi_max) * (299792.458 / 67.66) / n_sh),
            "n_quads": n_quads,
            "trunc_mat_max_rel_err": trunc_mat_err,
            "naive_mat_max_rel_err": naive_mat_err,
            "trunc_src_max_rel_err": trunc_src_err,
            "trunc_cmb_max_rel_err": trunc_cmb_err,
        }

    # 2. Cosmological comparison against CAMB lensing on thick top-hat shells (dx = 150, 300, 500 Mpc)
    lmax_c = 1000
    pars = camb.set_params(
        H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06, num_massive_neutrinos=1,
        omk=0.0, ns=0.9665, As=2.105e-9, tau=0.0561, halofit_version="mead2020",
    )
    pars.set_for_lmax(lmax_c, lens_potential_accuracy=1)
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    chi_cmb_camb = float(cosmo.transverse_comoving_distance(1090.0) / cosmo.hubble_distance)
    om0_camb = float(cosmo.Omega_m0)

    z_src_grid = np.linspace(0.0, 2.8, 400)
    src_specs = [("Bin 0 (z~0.45)", 0.45, 0.14), ("Bin 1 (z~0.95)", 0.95, 0.20), ("Bin 2 (z~1.65)", 1.65, 0.30)]
    src_bins = []
    for lbl, z0, sig in src_specs:
        nz = np.exp(-0.5 * ((z_src_grid - z0) / sig) ** 2) * (z_src_grid**1.2)
        nz = np.where((z_src_grid > 0.02) & (z_src_grid < 2.7), nz, 0.0)
        nz /= np.trapezoid(nz, z_src_grid)
        src_bins.append((lbl, z_src_grid, nz))
    chi_src_grid = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_src_grid])
    # Trapezoidal quadrature weights for continuous n(z) on z_src_grid
    dz_w = np.zeros_like(z_src_grid)
    dz_w[0] = 0.5 * (z_src_grid[1] - z_src_grid[0])
    dz_w[-1] = 0.5 * (z_src_grid[-1] - z_src_grid[-2])
    dz_w[1:-1] = 0.5 * (z_src_grid[2:] - z_src_grid[:-2])
    nz_cont_w = jnp.asarray(np.stack([nz * dz_w for _, _, nz in src_bins], axis=0))

    # Exact CAMB lensing spectra for the 3 source bins + CMB
    p_lens = pars.copy()
    p_lens.WantTransfer = False
    p_lens.WantCls = True
    p_lens.Want_CMB = False
    p_lens.Want_CMB_lensing = True
    p_lens.min_l = 1
    p_lens.set_for_lmax(lmax_c, lens_potential_accuracy=1)
    p_lens.SourceTerms.limber_windows = True
    p_lens.SourceTerms.limber_phi_lmin = 100
    p_lens.SourceWindows = [
        camb.sources.SplinedSourceWindow(z=zs, W=nzs, source_type="lensing") for _, zs, nzs in src_bins
    ]
    d_lens = camb.get_results(p_lens).get_source_cls_dict(lmax=lmax_c, raw_cl=True)
    ell_c = np.arange(lmax_c + 1, dtype=np.float64)
    p2k = 0.5 * ell_c * (ell_c + 1.0)
    cl_ss_camb = np.stack([np.asarray(d_lens[f"W{b+1}xW{b+1}"])[: lmax_c + 1] for b in range(3)], axis=0)
    cl_ks_camb = np.stack([p2k * np.asarray(d_lens[f"PxW{b+1}"])[: lmax_c + 1] for b in range(3)], axis=0)

    # CAMB z(chi) interpolator
    z_tab_np = np.linspace(0.0, 3.5, 4000)
    chi_tab_np = np.asarray(bg.comoving_radial_distance(z_tab_np), dtype=np.float64) / cosmo.hubble_distance
    chi_tab_j = jnp.asarray(chi_tab_np)
    z_tab_j = jnp.asarray(z_tab_np)
    z_of_chi_camb = lambda x: jnp.interp(x, chi_tab_j, z_tab_j)

    dx_results = {}
    m_band = (ell_c >= 100) & (ell_c <= 800)
    w_ell = 2.0 * ell_c[m_band] + 1.0
    for dx in [500.0, 300.0, 150.0]:
        zb = glass.distance_grid(cosmo, 0.0, 3.0, dx=dx)
        shells = glass.tophat_windows(zb)
        cls_sh = lensing.camb_matter_shell_cls(pars, lmax_c, shells, target="delta_tot", limber=True)

        z_eff = np.array([w.zeff for w in shells])
        w_lens = np.array([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in shells])
        chi = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in z_eff])
        h_over_h0 = np.array([cosmo.H_over_H0(z) for z in z_eff])
        chi_edges = np.array([cosmo.transverse_comoving_distance(z) / cosmo.hubble_distance for z in zb])

        nz_pt = np.stack([np.asarray(glass.partition(zs, nzs, shells), dtype=np.float64) for _, zs, nzs in src_bins])
        w_src_pt = np.asarray(
            lensing.born_source_weights(nz_pt, z_eff, w_lens, chi, h_over_h0, om0_camb)
        )
        w_cmb_pt = np.asarray(
            lensing.born_cmb_weights(z_eff, w_lens, chi, h_over_h0, chi_cmb_camb, om0_camb)
        )

        w_src_gl = np.asarray(
            lensing.born_source_weights(
                nz_cont_w,
                None,
                None,
                None,
                None,
                om0_camb,
                chi_edges=jnp.asarray(chi_edges),
                chi_sources=jnp.asarray(chi_src_grid),
                z_of_chi=z_of_chi_camb,
                n_quad=16,
            )
        )
        w_cmb_gl = np.asarray(
            lensing.born_cmb_weights(
                None,
                None,
                None,
                None,
                chi_cmb_camb,
                om0_camb,
                chi_edges=jnp.asarray(chi_edges),
                z_of_chi=z_of_chi_camb,
                n_quad=16,
            )
        )

        ss_pt_r, ss_gl_r, ks_pt_r, ks_gl_r = [], [], [], []
        for b in range(3):
            c_ss_pt = np.einsum("i,j,ijl->l", w_src_pt[b], w_src_pt[b], cls_sh)
            c_ss_gl = np.einsum("i,j,ijl->l", w_src_gl[b], w_src_gl[b], cls_sh)
            c_ks_pt = np.einsum("i,j,ijl->l", w_cmb_pt, w_src_pt[b], cls_sh)
            c_ks_gl = np.einsum("i,j,ijl->l", w_cmb_gl, w_src_gl[b], cls_sh)
            ss_pt_r.append(float(np.sum(w_ell * c_ss_pt[m_band]) / np.sum(w_ell * cl_ss_camb[b, m_band])))
            ss_gl_r.append(float(np.sum(w_ell * c_ss_gl[m_band]) / np.sum(w_ell * cl_ss_camb[b, m_band])))
            ks_pt_r.append(float(np.sum(w_ell * c_ks_pt[m_band]) / np.sum(w_ell * cl_ks_camb[b, m_band])))
            ks_gl_r.append(float(np.sum(w_ell * c_ks_gl[m_band]) / np.sum(w_ell * cl_ks_camb[b, m_band])))

        dx_results[f"dx_{int(dx)}"] = {
            "dx_mpc": dx,
            "n_shells": len(shells),
            "ss_point_vs_camb": ss_pt_r,
            "ss_gl16_vs_camb": ss_gl_r,
            "ks_point_vs_camb": ks_pt_r,
            "ks_gl16_vs_camb": ks_gl_r,
        }

    # Plot Figure 1
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    ax = axes[0]
    for key, col, mk in [("S4", "C0", "o"), ("S8", "C1", "s"), ("S16", "C2", "^")]:
        c = conv[key]
        lbl_dx = f"{c['n_shells']} shells ($\\Delta\\chi\\approx{c['dchi_mpc_approx']:.0f}$ Mpc)"
        ax.semilogy(n_quads, np.maximum(c["naive_mat_max_rel_err"], 1e-16), f"{mk}--", color=col, alpha=0.65, lw=1.4, label=f"Naive full-shell GL: {lbl_dx}")
        ax.semilogy(n_quads, np.maximum(c["trunc_mat_max_rel_err"], 1e-16), f"{mk}-", color=col, lw=2.0, label=f"Truncated-support GL: {lbl_dx}")
    ax.axhline(1e-6, color="k", ls=":", lw=1.0, label="Done-when threshold ($10^{-6}$)")
    ax.axvline(16, color="gray", ls="--", lw=0.9, alpha=0.7)
    ax.set_xlabel("Quadrature nodes $n_{\\rm quad}$")
    ax.set_ylabel("Max relative error vs 512-node reference")
    ax.set_title("Thick-shell Born weights: truncated support vs kink-crossing GL")
    ax.set_ylim(1e-16, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="center left")

    ax = axes[1]
    dxs = [500, 300, 150]
    x = np.arange(len(dxs))
    width = 0.13
    for b, (col, b_lbl) in enumerate(zip(["C0", "C1", "C2"], ["Bin 0 ($z\\sim 0.45$)", "Bin 1 ($z\\sim 0.95$)", "Bin 2 ($z\\sim 1.65$)"])):
        pt_vals = [100.0 * (dx_results[f"dx_{d}"]["ss_point_vs_camb"][b] - 1.0) for d in dxs]
        gl_vals = [100.0 * (dx_results[f"dx_{d}"]["ss_gl16_vs_camb"][b] - 1.0) for d in dxs]
        ax.bar(x + (2 * b - 2.5) * width, pt_vals, width=width, color=col, alpha=0.38, edgecolor=col, hatch="//", label=f"{b_lbl} GLASS point")
        ax.bar(x + (2 * b - 1.5) * width, gl_vals, width=width, color=col, alpha=0.90, label=f"{b_lbl} GL-16 truncated")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\Delta\\chi={d}$ Mpc\n({dx_results[f'dx_{d}']['n_shells']} shells)" for d in dxs])
    ax.set_ylabel(r"$(C_\ell^{\kappa\kappa,\rm Born} / C_\ell^{\kappa\kappa,\rm CAMB} - 1)$ [%] ($\ell \in [100, 800]$)")
    ax.set_title(r"Top-hat shell cosmic shear $C_\ell^{\kappa\kappa}$ vs CAMB lensing")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lensing_accuracy_quadrature.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"convergence": conv, "camb_tophat_comparison": dx_results}


def _run_gen_lmax_ensemble(nside: int, n_ens: int, nthreads: int) -> dict:
    """Compare baseline vs gen_lmax oversampling on 3 nonlinear low-z CAMB shells."""
    lmax = 2 * nside
    gen_lmax = 3 * nside - 1
    pars = camb.set_params(
        H0=67.66, ombh2=0.02242, omch2=0.11933, mnu=0.06, num_massive_neutrinos=1,
        omk=0.0, ns=0.9665, As=2.105e-9, tau=0.0561, halofit_version="mead2020",
    )
    bg = camb.get_background(pars)
    cosmo = Cosmology(bg)
    zb = glass.distance_grid(cosmo, 0.0, 1.0, dx=100.0)
    shells = glass.linear_windows(zb)[2:5]  # 3 adjacent low-z shells (z ~ 0.07, 0.10, 0.12)
    print(f"  [nside={nside}] Computing CAMB delta_tot spectra (gen_lmax={gen_lmax})...", flush=True)
    t_step = time.perf_counter()
    cls_gen = lensing.camb_matter_shell_cls(pars, gen_lmax, shells, target="delta_tot", limber=True)
    cls_lo = cls_gen[:, :, : lmax + 1]
    print(f"    CAMB done in {time.perf_counter() - t_step:.1f}s (zeffs={[round(float(w.zeff), 3) for w in shells]})", flush=True)

    t_step = time.perf_counter()
    gls_lo = lognormal.solve_gaussian_spectra(jnp.asarray(cls_lo), ncorr=2, cltol=1e-11, nthreads=nthreads)
    gls_gen = lognormal.solve_gaussian_spectra(jnp.asarray(cls_gen), ncorr=2, cltol=1e-11, nthreads=nthreads)
    var_lo = lognormal.cl2var(jnp.diagonal(gls_lo, axis1=0, axis2=1).T)
    var_gen = lognormal.cl2var(jnp.diagonal(gls_gen, axis1=0, axis2=1).T)
    print(f"    solve_gaussian_spectra done in {time.perf_counter() - t_step:.1f}s (var_gen={[round(float(x), 3) for x in var_gen]})", flush=True)
    w_pix = sht.load_pixel_weights(nside)
    n_shells = len(shells)

    # Use single-threaded ducc0 per call inside JIT to avoid oversubscribing CPU cgroup cores
    # when XLA schedules independent shell SHTs concurrently.
    sht_threads = 1

    def _eval_gl(alms, variances, gl_oversample, gen_lmax_arg):
        d = lognormal.gaussian_alms_to_lognormal_shells(
            alms,
            variances,
            lmax=lmax,
            gen_lmax=gen_lmax_arg,
            grid="GL",
            gl_oversample=gl_oversample,
            nthreads=sht_threads,
        )
        a0 = sht.map2alm_gl(d[0], lmax, spin=0, nthreads=sht_threads)
        a1 = sht.map2alm_gl(d[1], lmax, spin=0, nthreads=sht_threads)
        return sht.alm2cl(a0, lmax=lmax), sht.alm2cl(a0, a1, lmax=lmax)

    def _eval_hp(alms, variances, gen_lmax_arg):
        d = lognormal.gaussian_alms_to_lognormal_shells(
            alms,
            variances,
            nside,
            lmax=lmax,
            gen_lmax=gen_lmax_arg,
            grid="healpix",
            nthreads=sht_threads,
        )
        a0 = sht.map2alm(d[0], lmax, spin=0, niter=1, weights=w_pix, nthreads=sht_threads)
        a1 = sht.map2alm(d[1], lmax, spin=0, niter=1, weights=w_pix, nthreads=sht_threads)
        return sht.alm2cl(a0, lmax=lmax), sht.alm2cl(a0, a1, lmax=lmax)

    @jax.jit
    def _draw_alms(key):
        k_lo, k_gen = jax.random.split(key)
        z_lo = cmb.white_noise_latents(k_lo, lmax, shape=(n_shells,))
        z_gen = cmb.white_noise_latents(k_gen, gen_lmax, shape=(n_shells,))
        return (
            lognormal.correlate_latents(gls_lo, z_lo, lmax=lmax, ncorr=2),
            lognormal.correlate_latents(gls_gen, z_gen, lmax=gen_lmax, ncorr=2),
        )

    _eval_gl_10 = jax.jit(lambda a: _eval_gl(a, var_lo, 1.0, lmax))
    _eval_gl_125 = jax.jit(lambda a: _eval_gl(a, var_lo, 1.25, lmax))
    _eval_hp_lo = jax.jit(lambda a: _eval_hp(a, var_lo, lmax))
    _eval_gl_gen = jax.jit(lambda a: _eval_gl(a, var_gen, 1.0, gen_lmax))
    _eval_hp_gen = jax.jit(lambda a: _eval_hp(a, var_gen, gen_lmax))

    def one_draw(key):
        alms_lo, alms_gen = _draw_alms(key)
        return (
            _eval_gl_10(alms_lo),
            _eval_gl_125(alms_lo),
            _eval_hp_lo(alms_lo),
            _eval_gl_gen(alms_gen),
            _eval_hp_gen(alms_gen),
        )

    methods = ["gl_1p0", "gl_1p25", "hpx_lmax", "gl_gen_lmax", "hpx_gen_lmax"]
    auto_store = {m: np.zeros((n_ens, lmax + 1)) for m in methods}
    cross_store = {m: np.zeros((n_ens, lmax + 1)) for m in methods}

    # Warmup JIT (block until ready)
    t_step = time.perf_counter()
    warm = one_draw(jax.random.PRNGKey(0))
    warm[-1][0].block_until_ready()
    print(f"    JIT warmup done in {time.perf_counter() - t_step:.1f}s; running N={n_ens}...", flush=True)
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(700 + nside)
    for r in range(n_ens):
        key, k = jax.random.split(key)
        outs = one_draw(k)
        for m, (c00, c01) in zip(methods, outs, strict=True):
            auto_store[m][r] = np.asarray(c00)
            cross_store[m][r] = np.asarray(c01)
    elapsed = time.perf_counter() - t0
    print(f"    Ensemble N={n_ens} done in {elapsed:.1f}s", flush=True)

    ell = np.arange(lmax + 1, dtype=np.float64)
    edges = np.unique(np.round(np.linspace(16, lmax + 1, 16)).astype(int))

    def _bin(arr, target):
        centers, means, ses = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ell >= lo) & (ell < hi)
            w = 2.0 * ell[m] + 1.0
            centers.append(float(np.sum(w * ell[m]) / np.sum(w)))
            rats = np.sum(w[None, :] * arr[:, m], axis=-1) / np.sum(w * target[m])
            means.append(float(np.mean(rats)))
            ses.append(float(np.std(rats, ddof=1) / np.sqrt(len(rats))))
        return centers, means, ses

    def _band_stat(arr, target, lo, hi):
        m = (ell >= lo) & (ell <= hi)
        w = 2.0 * ell[m] + 1.0
        rats = np.sum(w[None, :] * arr[:, m], axis=-1) / np.sum(w * target[m])
        mean_r = float(np.mean(rats))
        se_r = float(np.std(rats, ddof=1) / np.sqrt(len(rats)))
        return {"mean": mean_r, "se": se_r, "z": (mean_r - 1.0) / se_r}

    summary = {
        "nside": nside,
        "lmax": lmax,
        "gen_lmax": gen_lmax,
        "n_ens": n_ens,
        "shell_zeffs": [float(w.zeff) for w in shells],
        "var_lo": [float(x) for x in var_lo],
        "var_gen": [float(x) for x in var_gen],
        "elapsed_s": elapsed,
        "methods": {},
    }
    lo_hi_band = int(0.85 * lmax)
    for m in methods:
        ec, am, ase = _bin(auto_store[m], cls_lo[0, 0])
        _, cm, cse = _bin(cross_store[m], cls_lo[0, 1])
        summary["methods"][m] = {
            "auto_full": _band_stat(auto_store[m], cls_lo[0, 0], 16, lmax),
            "auto_top15pct": _band_stat(auto_store[m], cls_lo[0, 0], lo_hi_band, lmax),
            "cross_full": _band_stat(cross_store[m], cls_lo[0, 1], 16, lmax),
            "cross_top15pct": _band_stat(cross_store[m], cls_lo[0, 1], lo_hi_band, lmax),
            "binned_ell": ec,
            "binned_auto_mean": am,
            "binned_auto_se": ase,
            "binned_cross_mean": cm,
            "binned_cross_se": cse,
        }
    return summary


def validate_gen_lmax(nthreads: int) -> dict:
    """Run gen_lmax oversampling ensembles at nside=128 and nside=256 and plot."""
    res_128 = _run_gen_lmax_ensemble(nside=128, n_ens=128, nthreads=nthreads)
    res_256 = _run_gen_lmax_ensemble(nside=256, n_ens=32, nthreads=nthreads)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    style = [
        ("gl_1p0", "GL $1.0\\times$ (`lmax=2*nside`)", "C3", "s-"),
        ("gl_1p25", "GL $1.25\\times$ (`lmax=2*nside`)", "C1", "^--"),
        ("hpx_lmax", "HEALPix (`lmax=2*nside`)", "C2", "d:"),
        ("gl_gen_lmax", "GL (`gen_lmax=3*nside-1`)", "C0", "o-"),
        ("hpx_gen_lmax", "HEALPix (`gen_lmax=3*nside-1`)", "C4", "v-."),
    ]
    for row, res in enumerate([res_128, res_256]):
        lmax = res["lmax"]
        for col_idx, (kind, ylabel, title_suffix) in enumerate([
            ("auto", r"$C_\ell^{00,\rm mock} / C_\ell^{00,\rm target}$", f"Auto shell 0 ($z={res['shell_zeffs'][0]:.2f}$, $\\sigma_g^2={res['var_gen'][0]:.2f}$)"),
            ("cross", r"$C_\ell^{01,\rm mock} / C_\ell^{01,\rm target}$", "Adjacent cross $0 \\times 1$"),
        ]):
            ax = axes[row, col_idx]
            for idx_m, (m, lbl, col, fmt) in enumerate(style):
                md = res["methods"][m]
                eb = np.asarray(md["binned_ell"]) / lmax
                ym = np.asarray(md[f"binned_{kind}_mean"])
                ye = np.asarray(md[f"binned_{kind}_se"])
                ax.errorbar(eb + 0.004 * (idx_m - 2), ym, yerr=ye, fmt=fmt, ms=4.0, lw=1.4, color=col, label=lbl)
            ax.axhline(1.0, color="k", lw=0.8, ls=":")
            ax.axhspan(0.995, 1.005, color="gray", alpha=0.18)
            ax.set_xlabel(r"$\ell / \ell_{\max}$")
            ax.set_ylabel(ylabel)
            ax.set_title(f"nside={res['nside']} (N={res['n_ens']}) — {title_suffix}", fontsize=10.5)
            ax.set_ylim(0.97, 1.05)
            ax.grid(alpha=0.25)
            if row == 0 and col_idx == 0:
                ax.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "lensing_accuracy_gen_lmax.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {"nside_128": res_128, "nside_256": res_256}


def main():
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "8"))
    print("Step 1: Validating truncated-support 16-node GL Born quadrature...", flush=True)
    t0 = time.perf_counter()
    quad_res = validate_born_quadrature()
    print(f"  Done in {time.perf_counter() - t0:.1f}s", flush=True)
    for k, v in quad_res["convergence"].items():
        i16 = v["n_quads"].index(16)
        print(
            f"  {k} (dx~{v['dchi_mpc_approx']:.0f} Mpc) n_quad=16: "
            f"trunc_mat={v['trunc_mat_max_rel_err'][i16]:.2e} vs naive={v['naive_mat_max_rel_err'][i16]:.2e} | "
            f"src={v['trunc_src_max_rel_err'][i16]:.2e} | cmb={v['trunc_cmb_max_rel_err'][i16]:.2e}",
            flush=True,
        )

    print("Step 2: Validating gen_lmax lognormal oversampling...", flush=True)
    t0 = time.perf_counter()
    gen_res = validate_gen_lmax(nthreads=nthreads)
    print(f"  Done in {time.perf_counter() - t0:.1f}s", flush=True)
    for tag, r in gen_res.items():
        print(f"  {tag} (lmax={r['lmax']}, gen_lmax={r['gen_lmax']}, N={r['n_ens']}):", flush=True)
        for m, md in r["methods"].items():
            a15 = md["auto_top15pct"]
            c15 = md["cross_top15pct"]
            print(
                f"    {m:14s}: auto_top15={a15['mean']:.4f}+-{a15['se']:.4f} ({a15['z']:+.1f}s) | "
                f"cross_top15={c15['mean']:.4f}+-{c15['se']:.4f} ({c15['z']:+.1f}s)",
                flush=True,
            )

    out = {"born_quadrature": quad_res, "gen_lmax": gen_res}
    out_path = RESULTS_DIR / "lensing_accuracy_validation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
