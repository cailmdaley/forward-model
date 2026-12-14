#!/usr/bin/env python3
"""End-to-end strictly mock-based validation of `narcissus.population` -> UNIONS 3x2pt & 3D full-shape.

Three science pillars (all strictly mock-based — zero real galaxy shear read, computed, or plotted):
  1. Exact JAX-differentiable magnification response alpha_mag(z) through `population.observe()`
     and `frostz`-like multi-band selection, vs finite-difference flux perturbation, naive
     single-band number-count slope, and size-magnification / GAaP aperture coupling.
  2. Real UNIONS NSIDE=1024 multi-band survey-property injection (`depth_{u,g,r,i,z}`, `seeing_T`,
     `ebv_dust`) onto clustered `narcissus.galaxies` lightcones, testing reproduction of the
     theta > 100' w(theta) excess and sigma_z <= 0.035 quality-cut blow-up, and closure with
     spatial-CV multi-band neural `narcissus.wsys` (with zero over-subtraction on uniform-depth
     null controls).
  3. Size-dependent blue/red IA (Delta A1 = +1.5) and unrejected Pickles-star contamination
     (r < 24.5) propagated into UNIONS 3x2pt, size-split source tomography, and joint
     3x2pt + `narcissus.fullshape` 3D P_ell(k) Fisher forecasts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import h5py
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus import fullshape, galaxies, lognormal, population as pop, population_mirror as pm, spectra, wsys
from narcissus.theory import (
    Cosmology,
    RadialWindow,
    comoving_distance,
    linear_matter_power,
    nonlinear_matter_power,
    shell_cls,
)

jax.config.update("jax_enable_x64", True)

# UNIONS fiducial flat LCDM cosmology for strictly mock forecasts
FID_COSMO = Cosmology(
    omega_m=0.315,
    omega_b=0.049,
    h=0.674,
    sigma_8=0.811,
    n_s=0.965,
)
F_SKY_UNIONS = 3903.6 / 41252.96125  # exact clean_5b footprint area / full sky
LENS_BIAS_5 = np.array([1.25, 1.40, 1.55, 1.72, 1.90], dtype=np.float64)


def _s8_from_cosmo(c: Cosmology) -> float:
    return float(c.sigma_8) * math.sqrt(float(c.omega_m) / 0.3)


def _cosmo_from_s8_om(s8: jax.Array, omega_m: jax.Array) -> Cosmology:
    sigma_8 = s8 / jnp.sqrt(omega_m / 0.3)
    return Cosmology(
        omega_m=omega_m,
        omega_b=FID_COSMO.omega_b,
        h=FID_COSMO.h,
        sigma_8=sigma_8,
        n_s=FID_COSMO.n_s,
    )


def _build_3x2pt_covariance(
    cls_dict: dict[tuple[int, int], np.ndarray],
    ell_edges: np.ndarray,
    n_eff_arcmin2: list[float],
    sigma_e: list[float],
    n_lens: int,
    f_sky: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Gaussian block-bandpower 3x2pt covariance for (n_lens + n_src) tracers."""
    n_tot = len(n_eff_arcmin2)
    ell_centers = 0.5 * (ell_edges[:-1] + ell_edges[1:])
    d_ell = np.diff(ell_edges)
    # Shot / shape noise per tracer
    arcmin2_per_sr = (180.0 * 60.0 / math.pi) ** 2
    noise = np.zeros(n_tot, dtype=np.float64)
    for i in range(n_tot):
        n_sr = n_eff_arcmin2[i] * arcmin2_per_sr
        if i < n_lens:
            noise[i] = 1.0 / max(n_sr, 1.0)
        else:
            noise[i] = (sigma_e[i] ** 2) / max(n_sr, 1.0)

    # Pairs: lens auto (gg), lens x src (gk), src x src (kk)
    pairs: list[tuple[int, int]] = []
    for i in range(n_lens):
        pairs.append((i, i))
    for i in range(n_lens):
        for j in range(n_lens, n_tot):
            pairs.append((i, j))
    for i in range(n_lens, n_tot):
        for j in range(i, n_tot):
            pairs.append((i, j))

    n_ell = ell_centers.size
    n_pairs = len(pairs)
    n_data = n_pairs * n_ell
    cov = np.zeros((n_data, n_data), dtype=np.float64)

    def _cl_tot(a: int, b: int) -> np.ndarray:
        key = (min(a, b), max(a, b))
        c = cls_dict[key].copy()
        if a == b:
            c = c + noise[a]
        return c

    n_modes = (2.0 * ell_centers + 1.0) * d_ell * f_sky
    for p1, (a, b) in enumerate(pairs):
        for p2, (c, d) in enumerate(pairs):
            c_ac = _cl_tot(a, c)
            c_bd = _cl_tot(b, d)
            c_ad = _cl_tot(a, d)
            c_bc = _cl_tot(b, c)
            var_ell = (c_ac * c_bd + c_ad * c_bc) / np.maximum(n_modes, 1.0)
            for k in range(n_ell):
                cov[p1 * n_ell + k, p2 * n_ell + k] = var_ell[k]

    return cov, ell_centers, pairs


def _compute_3x2pt_vector(
    s8: jax.Array,
    omega_m: jax.Array,
    a1_src: jax.Array,
    eta1_src: jax.Array,
    b_lens: jax.Array,
    s_mag: jax.Array,
    z_grid: jax.Array,
    nz_lens: jax.Array,
    nz_src: jax.Array,
    ell_centers: np.ndarray,
    pairs: list[tuple[int, int]],
    src_m_bias: jax.Array | None = None,
    a1_per_src_bin: bool = False,
) -> jax.Array:
    """Pure-JAX 3x2pt data vector (gg, gk, kk) via `narcissus.spectra.angular_cls`."""
    cosmo = _cosmo_from_s8_om(s8, omega_m)
    n_lens = nz_lens.shape[0]
    n_src = nz_src.shape[0]
    lens_tr = spectra.NumberCounts(
        z=z_grid,
        nz=nz_lens,
        bias=b_lens,
        magnification_slope=s_mag,
        rsd=False,
    )
    a1_arg = a1_src if a1_per_src_bin else jnp.full((n_src,), a1_src)
    src_tr = spectra.WeakLensing(
        z=z_grid,
        nz=nz_src,
        a1=a1_arg,
        eta1=eta1_src,
        z_pivot=0.62,
    )
    cls_mat = spectra.angular_cls(
        cosmo,
        [lens_tr, src_tr],
        np.asarray(ell_centers, dtype=np.int64),
        nonlinear_matter_power,
        ell_limber=0,
        z_max=2.5,
    )
    # cls_mat has shape (n_tot, n_tot, n_ell)
    out = []
    for a, b in pairs:
        c = cls_mat[a, b]
        if src_m_bias is not None:
            if a >= n_lens:
                c = c * (1.0 + src_m_bias[a - n_lens])
            if b >= n_lens:
                c = c * (1.0 + src_m_bias[b - n_lens])
        out.append(c)
    return jnp.concatenate(out, axis=0)


# ===========================================================================
# Pillar 1: Differentiable magnification alpha_mag(z) & cosmology shift
# ===========================================================================


def run_pillar1_magnification(
    tables: pop.SedTables,
    z_grid: jax.Array,
    templates: jax.Array,
    frostz_ref_path: Path,
    n_subfields: int = 6,
    area_per_subfield: float = 3.0,
) -> dict:
    print("\n=== Pillar 1: Differentiable Magnification alpha_mag(z) ===")
    t0 = time.time()
    params = pop.default_params()
    noise = pm.unions_default_noise(depth_scatter=0.0)
    sel_qual = pm.FrostzSelectionParams(use_quality_cut=True)
    sel_noqual = pm.FrostzSelectionParams(use_quality_cut=False)

    ad_full_list, ad_flux_list, ad_noqual_list = [], [], []
    fd_hard_list, fd_soft_list, naive_list = [], [], []
    nz_bins_accum = np.zeros((5, 100), dtype=np.float64)
    z_nz_grid = np.linspace(0.05, 1.35, 100, dtype=np.float64)
    z_nz_edges = np.linspace(0.05 - 0.5 * (z_nz_grid[1] - z_nz_grid[0]),
                             1.35 + 0.5 * (z_nz_grid[1] - z_nz_grid[0]), 101)

    for s in range(n_subfields):
        k_pop = jax.random.key(1000 + s)
        k_obs = jax.random.key(2000 + s)
        field = pop.sample_population(
            params, tables, area=area_per_subfield, key=k_pop,
            mag_limit=23.4, band="panstarrs-i",
        )
        is_gal = field.object_type == 0
        flux_g = jnp.asarray(field.flux[is_gal], dtype=jnp.float64)
        hlr_g = jnp.asarray(field.hlr[is_gal], dtype=jnp.float64)
        z_g = np.asarray(field.z[is_gal], dtype=np.float64)

        ad_full = pm.differentiable_magnification_alpha(
            flux_g, hlr_g, k_obs, noise, z_grid, templates, sel_qual, include_size_mag=True
        )
        ad_flux = pm.differentiable_magnification_alpha(
            flux_g, hlr_g, k_obs, noise, z_grid, templates, sel_qual, include_size_mag=False
        )
        ad_noqual = pm.differentiable_magnification_alpha(
            flux_g, hlr_g, k_obs, noise, z_grid, templates, sel_noqual, include_size_mag=True
        )
        fd_hard = pm.fd_magnification_alpha(
            flux_g, hlr_g, k_obs, noise, z_grid, templates, sel_qual,
            dkappa=0.01, include_size_mag=True, soft=False,
        )
        fd_soft = pm.fd_magnification_alpha(
            flux_g, hlr_g, k_obs, noise, z_grid, templates, sel_qual,
            dkappa=1e-4, include_size_mag=True, soft=True,
        )

        # Baseline obs for naive slope & true n(z) per bin
        obs0 = pop.observe(flux_g, hlr_g, k_obs, noise, detection_band=2)
        pz0 = pm.differentiable_photoz(obs0.flux, obs0.flux_err, z_grid, templates)
        mag_i = np.asarray(pm.flux_to_ab_mag(obs0.flux[:, 3]))
        zp0 = np.asarray(pz0.z_phot)
        sz0 = np.asarray(pz0.sigma_z)
        od0 = np.asarray(pz0.odds)
        qual_mask = ((sz0 / (1.0 + zp0)) <= sel_qual.sigma_z_max) & (od0 >= sel_qual.odds_min)
        naive = pm.naive_number_count_slope(
            mag_i, zp0, sel_qual.bin_edges, i_max=22.5, dm=0.25, base_mask=qual_mask
        )

        hard_mask = pm.hard_frostz_selection(np.asarray(obs0.flux), zp0, sz0, od0, sel_qual)
        for b in range(5):
            h, _ = np.histogram(z_g[hard_mask[:, b]], bins=z_nz_edges)
            nz_bins_accum[b] += h

        ad_full_list.append(ad_full.alpha_mag)
        ad_flux_list.append(ad_flux.alpha_mag)
        ad_noqual_list.append(ad_noqual.alpha_mag)
        fd_hard_list.append(fd_hard.alpha_mag)
        fd_soft_list.append(fd_soft.alpha_mag)
        naive_list.append(naive.alpha_mag)

    def _stats(arr_list):
        a = np.asarray(arr_list, dtype=np.float64)
        mean = np.mean(a, axis=0)
        err = np.std(a, axis=0, ddof=1) / math.sqrt(a.shape[0])
        return mean, err

    alpha_ad_full, err_ad_full = _stats(ad_full_list)
    alpha_ad_flux, err_ad_flux = _stats(ad_flux_list)
    alpha_ad_noqual, err_ad_noqual = _stats(ad_noqual_list)
    alpha_fd_hard, err_fd_hard = _stats(fd_hard_list)
    alpha_fd_soft, err_fd_soft = _stats(fd_soft_list)
    alpha_naive, err_naive = _stats(naive_list)

    # Normalize lens n(z)
    nz_lens = np.zeros_like(nz_bins_accum)
    for b in range(5):
        nz_lens[b] = nz_bins_accum[b] / max(float(np.trapezoid(nz_bins_accum[b], z_nz_grid)), 1e-12)

    # Reference River 4 frostz perturbed alpha_mag (purely photometric lens counts, no shear)
    frostz_ref = None
    if frostz_ref_path.exists():
        with open(frostz_ref_path) as f:
            dref = json.load(f)
        bins_ref = dref["scheme_5bin"]["full_dk0p01"]["bins"]
        frostz_ref = {
            "alpha_mag": [b["alpha_mag_flux"] for b in bins_ref],
            "alpha_mag_err": [b["alpha_mag_flux_err"] for b in bins_ref],
            "c_mag": [b["C_mag_5s_minus_2"] for b in bins_ref],
        }

    # Propagate alpha_mag mismatches into UNIONS 3x2pt Fisher bias on (S8, Omega_m, A_IA)
    ell_edges = np.geomspace(30.0, 1500.0, 16)
    ell_centers = np.rint(0.5 * (ell_edges[:-1] + ell_edges[1:])).astype(np.int64)
    # Build mock UNIONS source n(z) from population (strictly mock!)
    field_src = pop.sample_population(
        params, tables, area=4.0, key=jax.random.key(9001), mag_limit=24.5, band="cfht_megacam-r"
    )
    obs_src = pop.observe(
        jnp.asarray(field_src.flux), jnp.asarray(field_src.hlr),
        jax.random.key(9002), pm.unions_default_noise(depth_scatter=0.2), detection_band=2,
    )
    pop_summary = pm.summarize_population_splits_and_stars(field_src, obs_src, z_grid=z_nz_grid)
    nz_src = pop_summary.nz_all[None, :]

    z_j = jnp.asarray(z_nz_grid, dtype=jnp.float64)
    nz_l_j = jnp.asarray(nz_lens, dtype=jnp.float64)
    nz_s_j = jnp.asarray(nz_src, dtype=jnp.float64)
    s8_fid = jnp.asarray(_s8_from_cosmo(FID_COSMO), dtype=jnp.float64)
    om_fid = jnp.asarray(FID_COSMO.omega_m, dtype=jnp.float64)
    a1_fid = jnp.asarray(0.5, dtype=jnp.float64)
    eta1_fid = jnp.asarray(0.0, dtype=jnp.float64)
    b_fid = jnp.asarray(LENS_BIAS_5, dtype=jnp.float64)
    s_exact = jnp.asarray(0.4 * alpha_ad_full, dtype=jnp.float64)
    s_naive = jnp.asarray(0.4 * alpha_naive, dtype=jnp.float64)
    s_fluxonly = jnp.asarray(0.4 * alpha_ad_flux, dtype=jnp.float64)
    s_noqual = jnp.asarray(0.4 * alpha_ad_noqual, dtype=jnp.float64)

    # Full C_ell matrix for covariance
    lens_tr0 = spectra.NumberCounts(z=z_j, nz=nz_l_j, bias=b_fid, magnification_slope=s_exact)
    src_tr0 = spectra.WeakLensing(z=z_j, nz=nz_s_j, a1=jnp.array([a1_fid]), eta1=eta1_fid)
    cls0 = np.asarray(spectra.angular_cls(FID_COSMO, [lens_tr0, src_tr0], ell_centers, nonlinear_matter_power, ell_limber=0, z_max=2.5))
    cls_dict = {(i, j): cls0[i, j] for i in range(6) for j in range(i, 6)}
    n_eff = [0.22, 0.30, 0.38, 0.45, 0.32, 7.5]
    sig_e = [0.0, 0.0, 0.0, 0.0, 0.0, 0.27]
    cov_3x2, _, pairs_3x2 = _build_3x2pt_covariance(cls_dict, ell_edges, n_eff, sig_e, 5, F_SKY_UNIONS)

    param_names = ("S8", "Omega_m", "A_IA", "b1", "b2", "b3", "b4", "b5")
    theta0 = jnp.concatenate([jnp.array([s8_fid, om_fid, a1_fid]), b_fid])

    def _model_vec(th: jax.Array, s_mag_vec: jax.Array) -> jax.Array:
        return _compute_3x2pt_vector(
            th[0], th[1], th[2], eta1_fid, th[3:], s_mag_vec,
            z_j, nz_l_j, nz_s_j, ell_centers, pairs_3x2,
        )

    J_3x2 = np.asarray(jax.jacfwd(lambda th: _model_vec(th, s_exact))(theta0))
    d_exact = np.asarray(_model_vec(theta0, s_exact))
    d_naive = np.asarray(_model_vec(theta0, s_naive))
    d_fluxonly = np.asarray(_model_vec(theta0, s_fluxonly))
    d_noqual = np.asarray(_model_vec(theta0, s_noqual))
    d_nomag = np.asarray(_model_vec(theta0, jnp.full(5, 0.4)))  # C_mag = 0 (alpha = 1.0)

    priors = [None, None, 2.0, None, None, None, None, None]
    fb_naive = pm.linear_fisher_bias(J_3x2, cov_3x2, d_exact - d_naive, param_names, priors)
    fb_size = pm.linear_fisher_bias(J_3x2, cov_3x2, d_exact - d_fluxonly, param_names, priors)
    fb_noqual = pm.linear_fisher_bias(J_3x2, cov_3x2, d_exact - d_noqual, param_names, priors)
    fb_nomag = pm.linear_fisher_bias(J_3x2, cov_3x2, d_exact - d_nomag, param_names, priors)

    ad_fd_max_diff = float(np.max(np.abs(alpha_ad_full - alpha_fd_soft)))
    print(f"  alpha_mag AD (full)    : {np.round(alpha_ad_full, 3)} +/- {np.round(err_ad_full, 3)}")
    print(f"  alpha_mag AD (fluxOnly): {np.round(alpha_ad_flux, 3)} (size+GAaP delta={np.round(alpha_ad_full - alpha_ad_flux, 3)})")
    print(f"  alpha_mag FD (hard)    : {np.round(alpha_fd_hard, 3)} +/- {np.round(err_fd_hard, 3)}")
    print(f"  alpha_mag naive slope  : {np.round(alpha_naive, 3)} +/- {np.round(err_naive, 3)}")
    print(f"  max |AD_full - FD_soft|: {ad_fd_max_diff:.2e}")
    print(f"  Cosmo shift (exact vs naive)    : dS8={fb_naive.bias_sigma[0]:+.2f}s, dOm={fb_naive.bias_sigma[1]:+.2f}s, dchi2={fb_naive.delta_chi2:.2f}")
    print(f"  Cosmo shift (exact vs fluxOnly) : dS8={fb_size.bias_sigma[0]:+.2f}s, dOm={fb_size.bias_sigma[1]:+.2f}s, dchi2={fb_size.delta_chi2:.2f}")
    print(f"  Cosmo shift (exact vs noQual)   : dS8={fb_noqual.bias_sigma[0]:+.2f}s, dOm={fb_noqual.bias_sigma[1]:+.2f}s, dchi2={fb_noqual.delta_chi2:.2f}")
    print(f"  Done Pillar 1 in {time.time() - t0:.1f}s")

    return {
        "bin_edges": list(pm.FROSTZ_BIN_EDGES_5),
        "n_subfields": n_subfields,
        "area_total_deg2": n_subfields * area_per_subfield,
        "alpha_ad_full": alpha_ad_full.tolist(),
        "alpha_ad_full_err": err_ad_full.tolist(),
        "alpha_ad_flux_only": alpha_ad_flux.tolist(),
        "alpha_ad_flux_only_err": err_ad_flux.tolist(),
        "alpha_ad_no_qual": alpha_ad_noqual.tolist(),
        "alpha_ad_no_qual_err": err_ad_noqual.tolist(),
        "alpha_fd_hard": alpha_fd_hard.tolist(),
        "alpha_fd_hard_err": err_fd_hard.tolist(),
        "alpha_fd_soft": alpha_fd_soft.tolist(),
        "alpha_naive": alpha_naive.tolist(),
        "alpha_naive_err": err_naive.tolist(),
        "delta_alpha_size_gaap": (alpha_ad_full - alpha_ad_flux).tolist(),
        "delta_alpha_qual_snr": (alpha_ad_full - alpha_ad_noqual).tolist(),
        "max_abs_ad_minus_fd_soft": ad_fd_max_diff,
        "frostz_ref_5bin": frostz_ref,
        "fisher_shifts": {
            "sigma_S8": float(fb_naive.sigma[0]),
            "sigma_Omega_m": float(fb_naive.sigma[1]),
            "exact_vs_naive": {
                "dS8": float(fb_naive.bias[0]), "dS8_sigma": float(fb_naive.bias_sigma[0]),
                "dOm": float(fb_naive.bias[1]), "dOm_sigma": float(fb_naive.bias_sigma[1]),
                "dA_IA_sigma": float(fb_naive.bias_sigma[2]), "delta_chi2": float(fb_naive.delta_chi2),
            },
            "exact_vs_flux_only": {
                "dS8": float(fb_size.bias[0]), "dS8_sigma": float(fb_size.bias_sigma[0]),
                "dOm": float(fb_size.bias[1]), "dOm_sigma": float(fb_size.bias_sigma[1]),
                "dA_IA_sigma": float(fb_size.bias_sigma[2]), "delta_chi2": float(fb_size.delta_chi2),
            },
            "exact_vs_no_qual": {
                "dS8": float(fb_noqual.bias[0]), "dS8_sigma": float(fb_noqual.bias_sigma[0]),
                "dOm": float(fb_noqual.bias[1]), "dOm_sigma": float(fb_noqual.bias_sigma[1]),
                "dA_IA_sigma": float(fb_noqual.bias_sigma[2]), "delta_chi2": float(fb_noqual.delta_chi2),
            },
            "exact_vs_no_mag": {
                "dS8": float(fb_nomag.bias[0]), "dS8_sigma": float(fb_nomag.bias_sigma[0]),
                "dOm": float(fb_nomag.bias[1]), "dOm_sigma": float(fb_nomag.bias_sigma[1]),
                "dA_IA_sigma": float(fb_nomag.bias_sigma[2]), "delta_chi2": float(fb_nomag.delta_chi2),
            },
        },
        "_nz_lens": nz_lens,
        "_z_nz_grid": z_nz_grid,
    }


# ===========================================================================
# Pillar 2: Real UNIONS multi-band depth injection & w_sys closure on clustered mocks
# ===========================================================================


def _cl_to_wtheta(cl: np.ndarray, theta_arcmin: np.ndarray, lmin: int = 8) -> np.ndarray:
    """Exact Legendre transform w(theta) = sum_ell (2l+1)/(4pi) C_ell P_ell(cos theta)."""
    from numpy.polynomial.legendre import legval

    ell = np.arange(cl.size, dtype=np.float64)
    coeff = (2.0 * ell + 1.0) / (4.0 * math.pi) * cl
    coeff[:lmin] = 0.0
    mu = np.cos(np.deg2rad(theta_arcmin / 60.0))
    return legval(mu, coeff)


def _measure_wtheta_on_mask(
    counts: np.ndarray,
    weights: np.ndarray | None,
    pix_fp: np.ndarray,
    nside: int,
    theta_arcmin: np.ndarray,
    lmax: int = 512,
) -> np.ndarray:
    """Measure pseudo-C_ell / f_sky -> w(theta) on the UNIONS footprint."""
    npix = hp.nside2npix(nside)
    f_sky = float(pix_fp.size) / float(npix)
    w_c = counts.astype(np.float64) if weights is None else counts.astype(np.float64) * weights
    mean_c = float(np.mean(w_c))
    delta = np.zeros(npix, dtype=np.float64)
    delta[pix_fp] = w_c / max(mean_c, 1e-12) - 1.0
    cl = hp.anafast(delta, lmax=lmax) / max(f_sky, 1e-6)
    # Subtract weighted shot noise: sum(w^2 * c) / (N_pix * mean_c^2) * Omega_pix
    omega_pix = 4.0 * math.pi / float(npix)
    if weights is None:
        shot = omega_pix / max(mean_c, 1e-12)
    else:
        shot = omega_pix * float(np.mean((weights**2) * counts)) / max(mean_c**2, 1e-12)
    cl_clean = cl - shot
    return _cl_to_wtheta(cl_clean, theta_arcmin, lmin=8)


def run_pillar2_depth_wsys(
    tables: pop.SedTables,
    z_grid: jax.Array,
    templates: jax.Array,
    sp_h5_path: Path,
    n_mocks: int = 6,
    nside: int = 256,
) -> dict:
    print("\n=== Pillar 2: Real UNIONS Multi-Band Depth Injection & w_sys Closure ===")
    t0 = time.time()

    # Load ONLY survey-property maps (no real galaxy shear or real galaxy counts!)
    with h5py.File(sp_h5_path, "r") as f:
        pix_1024 = f["pix"][:]
        clean_5b = f["clean_5b"][:].astype(bool)
        feat_names = [x.decode() for x in f["feature_names"][:]]
        feat_1024 = f["features"][clean_5b].astype(np.float64)
        pix_1024_clean = pix_1024[clean_5b]

    # Downgrade clean_5b footprint & 26 SP maps cleanly to NSIDE=256 (RING)
    nside_in = 1024
    pix_nest_in = hp.ring2nest(nside_in, pix_1024_clean)
    ratio_sq = (nside_in // nside) ** 2
    pix_nest_lo = pix_nest_in // ratio_sq
    uniq_nest, inv_idx, pix_counts = np.unique(pix_nest_lo, return_inverse=True, return_counts=True)
    # Keep pixels with >= 50% sub-pixel coverage
    good_lo = pix_counts >= (ratio_sq // 2)
    uniq_nest = uniq_nest[good_lo]
    pix_fp = hp.nest2ring(nside, uniq_nest)
    n_fp = pix_fp.size
    n_feat = len(feat_names)

    # Aggregate 26 SP features to NSIDE=256 by mean over clean sub-pixels
    old_to_new = np.full(good_lo.size, -1, dtype=np.int64)
    old_to_new[good_lo] = np.arange(n_fp, dtype=np.int64)
    mapped = old_to_new[inv_idx]
    keep_sub = mapped >= 0
    m_sub = mapped[keep_sub]
    X_fp = np.zeros((n_fp, n_feat), dtype=np.float64)
    cnt_sub = np.bincount(m_sub, minlength=n_fp).astype(np.float64)
    for j in range(n_feat):
        col = feat_1024[keep_sub, j]
        fin = np.isfinite(col)
        s_val = np.bincount(m_sub[fin], weights=col[fin], minlength=n_fp)
        c_val = np.bincount(m_sub[fin], minlength=n_fp)
        X_fp[:, j] = np.where(c_val > 0, s_val / np.maximum(c_val, 1.0), np.nan)

    # Replace any isolated NaNs with footprint median
    for j in range(n_feat):
        med = float(np.nanmedian(X_fp[:, j]))
        X_fp[:, j] = np.where(np.isfinite(X_fp[:, j]), X_fp[:, j], med)

    print(f"  Loaded 26 UNIONS SP maps -> NSIDE={nside}, N_fp={n_fp} pixels ({n_fp * hp.nside2pixarea(nside, degrees=True):.1f} deg^2)")

    # Build lognormal lightcone shells (z in [0.15, 0.95], 8 shells) for clustered mock galaxies
    z_edges_shells = np.linspace(0.15, 0.95, 9)
    shells = []
    for i in range(8):
        za = np.linspace(z_edges_shells[i], z_edges_shells[i + 1], 16)
        wa = np.ones_like(za)
        shells.append(RadialWindow(za=za, wa=wa, zeff=0.5 * (za[0] + za[-1])))

    lmax_lc = 2 * nside
    cl_shells = jnp.asarray(
        shell_cls(FID_COSMO, shells, lmax_lc, nonlinear=True, method="limber"),
        dtype=jnp.float64,
    )
    shifts = jnp.full(len(shells), 1.0, dtype=jnp.float64)

    # Population n(z) for blue & red galaxies complete to i < 23.2
    params = pop.default_params()
    nz_pop = np.asarray(pop.galaxy_nz(params.galaxies, tables, mag_limit=23.2, band="panstarrs-i"))
    z_tab = np.asarray(tables.z, dtype=np.float64)
    # Rescale overall density to ~1.0M galaxies across the 3904 deg^2 footprint (~14 gal/pix)
    # so shot noise is small while multi-realization photo-z + neural w_sys stays fast!
    area_arcmin2 = n_fp * hp.nside2pixarea(nside, degrees=True) * 3600.0
    ngal_blue_raw = float(np.trapezoid(nz_pop[0], z_tab))
    ngal_red_raw = float(np.trapezoid(nz_pop[1], z_tab))
    target_n_gal = 1_000_000.0
    density_scale = min(1.0, target_n_gal / max((ngal_blue_raw + ngal_red_raw) * area_arcmin2, 1.0))
    ngal_blue = ngal_blue_raw * density_scale
    ngal_red = ngal_red_raw * density_scale
    nz_blue = nz_pop[0] / max(ngal_blue_raw, 1e-12)
    nz_red = nz_pop[1] / max(ngal_red_raw, 1e-12)

    # Standardize 26 SP features for w_sys
    Z_fp, _, _ = wsys.standardize_features(X_fp)

    # Visibility mask on NSIDE=256
    npix = hp.nside2npix(nside)
    vis = np.zeros(npix, dtype=np.float64)
    vis[pix_fp] = 1.0

    # Precompute spatial noise & dust on footprint pixels
    noise_sp_fp, dust_fp = pm.spatial_noise_from_unions_sp(X_fp, feat_names)
    sky_sp_fp = np.asarray(noise_sp_fp.sky_noise, dtype=np.float64)
    psf_sp_fp = np.asarray(noise_sp_fp.psf_hlr, dtype=np.float64)
    base_noise = pm.unions_default_noise(depth_scatter=0.0)

    # Map pixel RING -> index in pix_fp
    ring_to_fp = np.full(npix, -1, dtype=np.int64)
    ring_to_fp[pix_fp] = np.arange(n_fp, dtype=np.int64)

    # Spatial folds for w_sys (5-fold NSIDE=8 spatial blocking!)
    folds = wsys.assign_spatial_folds(pix_fp, nside_in=nside, nside_patch=8, n_folds=5, seed=20261214)

    theta_arcmin = np.geomspace(18.0, 240.0, 14)
    mask_small = theta_arcmin < 100.0
    mask_large = theta_arcmin >= 100.0

    sel_std = pm.FrostzSelectionParams(use_quality_cut=False)
    sel_qual = pm.FrostzSelectionParams(use_quality_cut=True)

    # Storage: shape (n_mocks, n_theta) for combined 5-bin lens clustering (and per-bin summary)
    w_ctrl_std, w_ctrl_std_nn = [], []
    w_sp_std_raw, w_sp_std_ridge, w_sp_std_nn = [], [], []
    w_ctrl_qual, w_ctrl_qual_nn = [], []
    w_sp_qual_raw, w_sp_qual_ridge, w_sp_qual_nn = [], [], []
    bin_drop_std_sp, bin_drop_qual_sp = [], []

    for m in range(n_mocks):
        t_m = time.time()
        k_lc = jax.random.key(5000 + m * 10)
        k_b = jax.random.key(5001 + m * 10)
        k_r = jax.random.key(5002 + m * 10)
        k_pb = jax.random.key(5003 + m * 10)
        k_pr = jax.random.key(5004 + m * 10)
        k_obs = jax.random.key(5005 + m * 10)

        # Draw correlated lognormal matter shells
        latents = lognormal.white_noise_latents(k_lc, lmax_lc, (len(shells),))
        delta_shells = np.asarray(
            lognormal.lognormal_shells(
                cl_shells, latents, nside=nside, shifts=shifts, lmax=lmax_lc, nthreads=8
            ),
            dtype=np.float64,
        )
        # Sample clustered blue (bias=1.35) and red (bias=1.80) galaxies on UNIONS footprint
        cat_b = galaxies.sample_galaxies(
            delta_shells, shells, z_tab, nz_blue, ngal_blue, k_b, bias=1.35, visibility=vis, nthreads=8
        )
        cat_r = galaxies.sample_galaxies(
            delta_shells, shells, z_tab, nz_red, ngal_red, k_r, bias=1.80, visibility=vis, nthreads=8
        )
        ra = np.concatenate([cat_b.ra, cat_r.ra])
        dec = np.concatenate([cat_b.dec, cat_r.dec])
        z_all = np.concatenate([cat_b.z, cat_r.z])
        pop_idx = np.concatenate([
            np.zeros(cat_b.size, dtype=np.int32),
            np.ones(cat_r.size, dtype=np.int32),
        ])

        # Attach 5-band UNIONS photometry & sizes via narcissus.population
        props = pop.sample_galaxy_properties(
            params.galaxies,
            tables,
            jnp.asarray(z_all, dtype=jnp.float64),
            jnp.asarray(pop_idx, dtype=jnp.int32),
            k_pb,
            mag_limit=23.2,
            band="panstarrs-i",
        )
        flux_true = np.asarray(props.flux, dtype=np.float64)
        hlr_true = np.asarray(props.hlr, dtype=np.float64)

        # Look up each galaxy's UNIONS footprint pixel
        pix_g = hp.ang2pix(nside, np.deg2rad(90.0 - dec), np.deg2rad(ra))
        fp_idx = ring_to_fp[pix_g]
        in_fp = fp_idx >= 0
        fp_idx = fp_idx[in_fp]
        flux_true = flux_true[in_fp]
        hlr_true = hlr_true[in_fp]

        # Pass A: Uniform-depth control observation
        obs_ctrl = pop.observe(
            jnp.asarray(flux_true), jnp.asarray(hlr_true), k_obs, base_noise, detection_band=2
        )
        f_ctrl = np.asarray(obs_ctrl.flux)
        e_ctrl = np.asarray(obs_ctrl.flux_err)
        zp_c, sz_c, od_c = pm.photoz_batched(f_ctrl, e_ctrl, z_grid, templates)
        mask_c_std = np.any(pm.hard_frostz_selection(f_ctrl, zp_c, sz_c, od_c, sel_std), axis=1)
        mask_c_qual = np.any(pm.hard_frostz_selection(f_ctrl, zp_c, sz_c, od_c, sel_qual), axis=1)

        # Pass B: Real UNIONS spatially varying multi-band depth + seeing + dust
        flux_sp_in = flux_true * dust_fp[fp_idx]
        noise_g = pop.NoiseModel(
            sky_noise=jnp.asarray(sky_sp_fp[fp_idx]),
            aperture=base_noise.aperture,
            poisson_scale=base_noise.poisson_scale,
            depth_scatter=jnp.zeros(5, dtype=jnp.float64),
            psf_hlr=jnp.asarray(psf_sp_fp[fp_idx]),
            psf_scatter=jnp.asarray(0.0, dtype=jnp.float64),
            radius_scale=base_noise.radius_scale,
            radius_noise=base_noise.radius_noise,
        )
        obs_sp = pop.observe(
            jnp.asarray(flux_sp_in), jnp.asarray(hlr_true), k_obs, noise_g, detection_band=2
        )
        f_sp = np.asarray(obs_sp.flux)
        e_sp = np.asarray(obs_sp.flux_err)
        zp_s, sz_s, od_s = pm.photoz_batched(f_sp, e_sp, z_grid, templates)
        mask_s_std = np.any(pm.hard_frostz_selection(f_sp, zp_s, sz_s, od_s, sel_std), axis=1)
        mask_s_qual = np.any(pm.hard_frostz_selection(f_sp, zp_s, sz_s, od_s, sel_qual), axis=1)

        # Bin counts onto footprint pixels
        c_ctrl_std = np.bincount(fp_idx[mask_c_std], minlength=n_fp)
        c_ctrl_qual = np.bincount(fp_idx[mask_c_qual], minlength=n_fp)
        c_sp_std = np.bincount(fp_idx[mask_s_std], minlength=n_fp)
        c_sp_qual = np.bincount(fp_idx[mask_s_qual], minlength=n_fp)
        bin_drop_std_sp.append(float(np.sum(c_sp_std)) / max(float(np.sum(c_ctrl_std)), 1.0))
        bin_drop_qual_sp.append(float(np.sum(c_sp_qual)) / max(float(np.sum(c_ctrl_qual)), 1.0))

        # Fit w_sys (linear ridge + spatial-CV multi-band neural MLP) on BOTH SP-injected AND null controls!
        r_sp_std = wsys.fit_ridge_wsys(c_sp_std, Z_fp, l2=50.0)
        nn_sp_std = wsys.fit_mlp_sysnet_wsys(
            c_sp_std, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=90, seed=700 + m
        )
        nn_ctrl_std = wsys.fit_mlp_sysnet_wsys(
            c_ctrl_std, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=90, seed=800 + m
        )

        r_sp_qual = wsys.fit_ridge_wsys(c_sp_qual, Z_fp, l2=50.0)
        nn_sp_qual = wsys.fit_mlp_sysnet_wsys(
            c_sp_qual, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=90, seed=900 + m
        )
        nn_ctrl_qual = wsys.fit_mlp_sysnet_wsys(
            c_ctrl_qual, Z_fp, folds, hidden_dims=(32, 16), l2=1e-2, n_epochs=90, seed=950 + m
        )

        w_ctrl_std.append(_measure_wtheta_on_mask(c_ctrl_std, None, pix_fp, nside, theta_arcmin))
        w_ctrl_std_nn.append(_measure_wtheta_on_mask(c_ctrl_std, nn_ctrl_std["weights"], pix_fp, nside, theta_arcmin))
        w_sp_std_raw.append(_measure_wtheta_on_mask(c_sp_std, None, pix_fp, nside, theta_arcmin))
        w_sp_std_ridge.append(_measure_wtheta_on_mask(c_sp_std, r_sp_std["weights"], pix_fp, nside, theta_arcmin))
        w_sp_std_nn.append(_measure_wtheta_on_mask(c_sp_std, nn_sp_std["weights"], pix_fp, nside, theta_arcmin))

        w_ctrl_qual.append(_measure_wtheta_on_mask(c_ctrl_qual, None, pix_fp, nside, theta_arcmin))
        w_ctrl_qual_nn.append(_measure_wtheta_on_mask(c_ctrl_qual, nn_ctrl_qual["weights"], pix_fp, nside, theta_arcmin))
        w_sp_qual_raw.append(_measure_wtheta_on_mask(c_sp_qual, None, pix_fp, nside, theta_arcmin))
        w_sp_qual_ridge.append(_measure_wtheta_on_mask(c_sp_qual, r_sp_qual["weights"], pix_fp, nside, theta_arcmin))
        w_sp_qual_nn.append(_measure_wtheta_on_mask(c_sp_qual, nn_sp_qual["weights"], pix_fp, nside, theta_arcmin))

        print(f"  Mock {m+1}/{n_mocks} ({len(fp_idx):,} gal, std={int(c_sp_std.sum()):,}, qual={int(c_sp_qual.sum()):,}) done in {time.time() - t_m:.1f}s")

    def _arr(x):
        return np.asarray(x, dtype=np.float64)

    A_c_std, A_c_std_nn = _arr(w_ctrl_std), _arr(w_ctrl_std_nn)
    A_s_std, A_s_std_r, A_s_std_nn = _arr(w_sp_std_raw), _arr(w_sp_std_ridge), _arr(w_sp_std_nn)
    A_c_q, A_c_q_nn = _arr(w_ctrl_qual), _arr(w_ctrl_qual_nn)
    A_s_q, A_s_q_r, A_s_q_nn = _arr(w_sp_qual_raw), _arr(w_sp_qual_ridge), _arr(w_sp_qual_nn)

    def _chi2_nu(A_test: np.ndarray, A_ref: np.ndarray, mask_th: np.ndarray | None = None) -> float:
        """Mean single-realization diagonal chi2/nu of (test - ref) against mock variance of ref."""
        if mask_th is None:
            mask_th = np.ones(A_ref.shape[1], dtype=bool)
        var_ref = np.var(A_ref[:, mask_th], axis=0, ddof=1)
        var_ref = np.maximum(var_ref, 1e-12)
        diff = A_test[:, mask_th] - A_ref[:, mask_th]
        # Paired difference chi2 per realization relative to single-realization cosmic+shot variance
        return float(np.mean(np.mean((diff**2) / var_ref[None, :], axis=1)))

    def _oversub_sigma(A_nn: np.ndarray, A_ref: np.ndarray) -> float:
        sd = np.std(A_ref, axis=0, ddof=1)
        mean_diff = np.mean(A_nn - A_ref, axis=0)
        return float(np.mean(mean_diff / np.maximum(sd, 1e-12)))

    res = {
        "nside": nside,
        "n_fp_pixels": int(n_fp),
        "n_mocks": n_mocks,
        "theta_arcmin": theta_arcmin.tolist(),
        "standard_selection": {
            "w_ctrl_mean": np.mean(A_c_std, axis=0).tolist(),
            "w_ctrl_std": np.std(A_c_std, axis=0, ddof=1).tolist(),
            "w_ctrl_nn_mean": np.mean(A_c_std_nn, axis=0).tolist(),
            "w_sp_raw_mean": np.mean(A_s_std, axis=0).tolist(),
            "w_sp_ridge_mean": np.mean(A_s_std_r, axis=0).tolist(),
            "w_sp_nn_mean": np.mean(A_s_std_nn, axis=0).tolist(),
            "chi2_nu_sp_raw_all": _chi2_nu(A_s_std, A_c_std),
            "chi2_nu_sp_raw_gt100": _chi2_nu(A_s_std, A_c_std, mask_large),
            "chi2_nu_sp_raw_lt100": _chi2_nu(A_s_std, A_c_std, mask_small),
            "chi2_nu_sp_ridge_all": _chi2_nu(A_s_std_r, A_c_std),
            "chi2_nu_sp_nn_all": _chi2_nu(A_s_std_nn, A_c_std),
            "chi2_nu_sp_nn_gt100": _chi2_nu(A_s_std_nn, A_c_std, mask_large),
            "null_oversub_mean_sigma": _oversub_sigma(A_c_std_nn, A_c_std),
            "completeness_ratio": float(np.mean(bin_drop_std_sp)),
        },
        "quality_cut_selection": {
            "w_ctrl_mean": np.mean(A_c_q, axis=0).tolist(),
            "w_ctrl_std": np.std(A_c_q, axis=0, ddof=1).tolist(),
            "w_ctrl_nn_mean": np.mean(A_c_q_nn, axis=0).tolist(),
            "w_sp_raw_mean": np.mean(A_s_q, axis=0).tolist(),
            "w_sp_ridge_mean": np.mean(A_s_q_r, axis=0).tolist(),
            "w_sp_nn_mean": np.mean(A_s_q_nn, axis=0).tolist(),
            "chi2_nu_sp_raw_all": _chi2_nu(A_s_q, A_c_q),
            "chi2_nu_sp_raw_gt100": _chi2_nu(A_s_q, A_c_q, mask_large),
            "chi2_nu_sp_raw_lt100": _chi2_nu(A_s_q, A_c_q, mask_small),
            "chi2_nu_sp_ridge_all": _chi2_nu(A_s_q_r, A_c_q),
            "chi2_nu_sp_nn_all": _chi2_nu(A_s_q_nn, A_c_q),
            "chi2_nu_sp_nn_gt100": _chi2_nu(A_s_q_nn, A_c_q, mask_large),
            "null_oversub_mean_sigma": _oversub_sigma(A_c_q_nn, A_c_q),
            "completeness_ratio": float(np.mean(bin_drop_qual_sp)),
        },
    }
    print(f"  [Standard]   SP raw chi2/nu: all={res['standard_selection']['chi2_nu_sp_raw_all']:.2f}, >100'={res['standard_selection']['chi2_nu_sp_raw_gt100']:.2f} -> NN w_sys={res['standard_selection']['chi2_nu_sp_nn_all']:.2f} (null oversub={res['standard_selection']['null_oversub_mean_sigma']:+.3f}s)")
    print(f"  [QualityCut] SP raw chi2/nu: all={res['quality_cut_selection']['chi2_nu_sp_raw_all']:.2f}, >100'={res['quality_cut_selection']['chi2_nu_sp_raw_gt100']:.2f} -> NN w_sys={res['quality_cut_selection']['chi2_nu_sp_nn_all']:.2f} (null oversub={res['quality_cut_selection']['null_oversub_mean_sigma']:+.3f}s)")
    print(f"  Done Pillar 2 in {time.time() - t0:.1f}s")
    return res


# ===========================================================================
# Pillar 3: Size-split blue/red IA & Pickles-star contamination forecast
# ===========================================================================


def run_pillar3_ia_and_stars(
    tables: pop.SedTables,
    nz_lens: np.ndarray,
    z_nz_grid: np.ndarray,
    alpha_mag_exact: np.ndarray,
) -> dict:
    print("\n=== Pillar 3: Size-Split Blue/Red IA & Pickles-Star Contamination Forecast ===")
    t0 = time.time()
    params = pop.default_params()

    # Large strictly-mock UNIONS DR6 population draw (r < 24.5)
    field = pop.sample_population(
        params, tables, area=15.0, key=jax.random.key(8801),
        mag_limit=24.5, band="cfht_megacam-r",
    )
    noise_nom = pm.unions_default_noise(depth_scatter=0.2)
    obs_nom = pop.observe(
        jnp.asarray(field.flux), jnp.asarray(field.hlr),
        jax.random.key(8802), noise_nom, detection_band=2,
    )

    # Size-split blue-source IA: Delta A1 = +1.5 between large and small blue galaxies
    a1_red = 1.50
    a1_blue_small = -0.25
    a1_blue_large = +1.25  # Delta A1 = +1.50!
    summary = pm.summarize_population_splits_and_stars(
        field, obs_nom,
        r_band=2, r_min=18.0, r_max=24.5, star_radius_cut=0.38,
        a1_red=a1_red, a1_blue_small=a1_blue_small, a1_blue_large=a1_blue_large,
        z_grid=z_nz_grid,
    )

    # Seeing sensitivity of Pickles-star leakage
    star_leak_by_seeing = {}
    for psf_val in (0.28, 0.34, 0.42):
        n_s = pop.NoiseModel(
            sky_noise=noise_nom.sky_noise, aperture=noise_nom.aperture,
            poisson_scale=noise_nom.poisson_scale, depth_scatter=noise_nom.depth_scatter,
            psf_hlr=jnp.asarray(psf_val, dtype=jnp.float64),
            psf_scatter=jnp.asarray(0.046, dtype=jnp.float64),
            radius_scale=noise_nom.radius_scale, radius_noise=noise_nom.radius_noise,
        )
        o_s = pop.observe(jnp.asarray(field.flux), jnp.asarray(field.hlr), jax.random.key(8803), n_s, detection_band=2)
        s_s = pm.summarize_population_splits_and_stars(field, o_s, star_radius_cut=0.38, z_grid=z_nz_grid)
        star_leak_by_seeing[f"psf_{psf_val:.2f}"] = float(s_s.f_star_total)

    print(f"  Fractions: blue_small={summary.f_blue_small:.3f} (<z>={summary.mean_z_blue_small:.3f}), "
          f"blue_large={summary.f_blue_large:.3f} (<z>={summary.mean_z_blue_large:.3f}), "
          f"red={summary.f_red:.3f} (<z>={summary.mean_z_red:.3f})")
    print(f"  Unrejected Pickles stars (r<24.5, R>0.38\"): f_star={100*summary.f_star_total:.2f}% "
          f"(by seeing: {star_leak_by_seeing})")

    # Build 3x2pt (single source bin vs 2 size-split source bins) + 3D full-shape P_ell(k)
    ell_edges = np.geomspace(30.0, 1500.0, 16)
    ell_centers = np.rint(0.5 * (ell_edges[:-1] + ell_edges[1:])).astype(np.int64)
    z_j = jnp.asarray(z_nz_grid, dtype=jnp.float64)
    nz_l_j = jnp.asarray(nz_lens, dtype=jnp.float64)
    s_mag_j = jnp.asarray(0.4 * alpha_mag_exact, dtype=jnp.float64)
    s8_fid = jnp.asarray(_s8_from_cosmo(FID_COSMO), dtype=jnp.float64)
    om_fid = jnp.asarray(FID_COSMO.omega_m, dtype=jnp.float64)
    b_fid = jnp.asarray(LENS_BIAS_5, dtype=jnp.float64)

    # Exact population-true 3x2pt signal: 3 sub-populations (blue-small, blue-large, red)
    # combined with shear-weight tilt (large galaxies carry ~18% higher inverse-variance shear weight
    # in UNIONS ShapePipe than small galaxies, which amplifies the size-split IA mismatch!)
    w_bs = 0.91 * summary.f_blue_small
    w_bl = 1.09 * summary.f_blue_large
    w_red = 1.00 * summary.f_red
    w_sum = w_bs + w_bl + w_red
    w_bs, w_bl, w_red = w_bs / w_sum, w_bl / w_sum, w_red / w_sum

    nz_sub = jnp.asarray(
        np.vstack([summary.nz_blue_small, summary.nz_blue_large, summary.nz_red]), dtype=jnp.float64
    )
    a1_sub = jnp.array([a1_blue_small, a1_blue_large, a1_red], dtype=jnp.float64)
    a1_mean_naive = float(w_bs * a1_blue_small + w_bl * a1_blue_large + w_red * a1_red)

    # Compute exact 3-component truth C_ell on the combined source sample
    lens_tr = spectra.NumberCounts(z=z_j, nz=nz_l_j, bias=b_fid, magnification_slope=s_mag_j)
    sub_tr = spectra.WeakLensing(z=z_j, nz=nz_sub, a1=a1_sub, eta1=0.0)
    cls_sub = np.asarray(spectra.angular_cls(FID_COSMO, [lens_tr, sub_tr], ell_centers, nonlinear_matter_power, ell_limber=0, z_max=2.5))

    # Weighted sum of sub-population shear fields: gamma_tot = sum_p w_p gamma_p
    w_vec = np.array([w_bs, w_bl, w_red], dtype=np.float64)
    cls_1src_truth = np.zeros((6, 6, ell_centers.size), dtype=np.float64)
    cls_1src_truth[:5, :5] = cls_sub[:5, :5]
    for i in range(5):
        gk = sum(w_vec[p] * cls_sub[i, 5 + p] for p in range(3))
        cls_1src_truth[i, 5] = gk
        cls_1src_truth[5, i] = gk
    kk_tot = sum(w_vec[p] * w_vec[q] * cls_sub[5 + p, 5 + q] for p in range(3) for q in range(3))
    cls_1src_truth[5, 5] = kk_tot

    # Single-bin model with uniform A_IA (ignores size-dependent A1(z)!)
    nz_1src = (w_bs * summary.nz_blue_small + w_bl * summary.nz_blue_large + w_red * summary.nz_red)[None, :]
    nz_1src_j = jnp.asarray(nz_1src, dtype=jnp.float64)
    cls_1src_dict = {(i, j): cls_1src_truth[i, j] for i in range(6) for j in range(i, 6)}
    cov_1src, _, pairs_1src = _build_3x2pt_covariance(
        cls_1src_dict, ell_edges, [0.22, 0.30, 0.38, 0.45, 0.32, 7.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.27], 5, F_SKY_UNIONS,
    )
    d_truth_1src = np.concatenate([cls_1src_truth[a, b] for a, b in pairs_1src], axis=0)

    # 3D full-shape P_0(k), P_2(k) block from `narcissus.fullshape` (z_eff = 0.55, V_eff = 4.0 (Gpc/h)^3)
    k_3d = jnp.linspace(0.02, 0.20, 19, dtype=jnp.float64)
    z_3d = 0.55
    v_eff_h = 4.0e9  # 4 (Gpc/h)^3 in (Mpc/h)^3
    nbar_h = 4.0e-4  # (h/Mpc)^3

    def _p3d_vec(s8: jax.Array, om: jax.Array, b1_3d: jax.Array, c0: jax.Array, c2: jax.Array) -> jax.Array:
        c = _cosmo_from_s8_om(s8, om)
        b2 = -0.3
        bs2 = -4.0 / 7.0 * (b1_3d - 1.0)
        ep = fullshape.EFTParams(b1=b1_3d, b2=b2, bs2=bs2, c0=c0, c2=c2, c4=0.0, P_shot=0.0)
        p_ells = fullshape.eft_multipoles_from_cosmology(
            c, z_3d, k_3d, ep, cosmo_fid=FID_COSMO, ells=(0, 2)
        )
        return jnp.concatenate([p_ells[0], p_ells[1]], axis=0)

    p3d_0 = np.asarray(_p3d_vec(s8_fid, om_fid, jnp.asarray(1.65), jnp.asarray(5.0), jnp.asarray(10.0)))
    dk_3d = float(k_3d[1] - k_3d[0])
    n_modes_3d = v_eff_h * 4.0 * math.pi * (np.asarray(k_3d) ** 2) * dk_3d / ((2.0 * math.pi) ** 3)
    p0_tot = p3d_0[: k_3d.size] + 1.0 / nbar_h
    # Standard FKP multipole diagonal variance proxy (ell=0, 2)
    var_p0 = 2.0 * (p0_tot**2) / np.maximum(n_modes_3d, 1.0)
    var_p2 = 2.0 * 5.0 * (p0_tot**2) / np.maximum(n_modes_3d, 1.0)
    cov_3d = np.diag(np.concatenate([var_p0, var_p2]))

    # --- Case 3A: Size-split blue-source IA in Standard 1-bin 3x2pt ---
    pnames_1 = ("S8", "Omega_m", "A_IA", "eta_IA", "b1", "b2", "b3", "b4", "b5")
    th1_0 = jnp.concatenate([jnp.array([s8_fid, om_fid, a1_mean_naive, 0.0]), b_fid])

    def _m1(th: jax.Array) -> jax.Array:
        return _compute_3x2pt_vector(
            th[0], th[1], th[2], th[3], th[4:], s_mag_j,
            z_j, nz_l_j, nz_1src_j, ell_centers, pairs_1src,
        )

    J1 = np.asarray(jax.jacfwd(_m1)(th1_0))
    d_m1_0 = np.asarray(_m1(th1_0))
    # Also test fixed-eta (standard 1-param NLA, common in UNIONS!)
    J1_nla = J1[:, [0, 1, 2, 4, 5, 6, 7, 8]]
    pnames_1_nla = ("S8", "Omega_m", "A_IA", "b1", "b2", "b3", "b4", "b5")
    priors_1_nla = [None, None, 2.0, None, None, None, None, None]
    priors_1_eta = [None, None, 2.0, 2.0, None, None, None, None, None]
    fb_ia_nla = pm.linear_fisher_bias(J1_nla, cov_1src, d_truth_1src - d_m1_0, pnames_1_nla, priors_1_nla)
    fb_ia_eta = pm.linear_fisher_bias(J1, cov_1src, d_truth_1src - d_m1_0, pnames_1, priors_1_eta)

    # --- Case 3B: Standard 3x2pt + 3D full-shape P_ell(k) ---
    pnames_1_3d = pnames_1_nla + ("b1_3d", "c0_3d", "c2_3d")
    th1_3d_0 = jnp.concatenate([jnp.array([s8_fid, om_fid, a1_mean_naive]), b_fid, jnp.array([1.65, 5.0, 10.0])])

    def _m1_3d(th: jax.Array) -> jax.Array:
        v2d = _compute_3x2pt_vector(
            th[0], th[1], th[2], jnp.asarray(0.0), th[3:8], s_mag_j,
            z_j, nz_l_j, nz_1src_j, ell_centers, pairs_1src,
        )
        v3d = _p3d_vec(th[0], th[1], th[8], th[9], th[10])
        return jnp.concatenate([v2d, v3d], axis=0)

    J1_3d = np.asarray(jax.jacfwd(_m1_3d)(th1_3d_0))
    cov_1_3d = np.block([
        [cov_1src, np.zeros((cov_1src.shape[0], cov_3d.shape[0]))],
        [np.zeros((cov_3d.shape[0], cov_1src.shape[0])), cov_3d],
    ])
    dd_1_3d = np.concatenate([d_truth_1src - d_m1_0, np.zeros(cov_3d.shape[0])])
    priors_1_3d = priors_1_nla + [None, 20.0, 20.0]
    fb_ia_3d = pm.linear_fisher_bias(J1_3d, cov_1_3d, dd_1_3d, pnames_1_3d, priors_1_3d)

    # --- Case 3C: Size-split source tomography (small vs large source bins) ---
    # Split sources into Small (blue_small + 45% red) and Large (blue_large + 55% red)
    ws_b, ws_r = w_bs, 0.45 * w_red
    wl_b, wl_r = w_bl, 0.55 * w_red
    fs_tot = ws_b + ws_r
    fl_tot = wl_b + wl_r
    nz_small = (ws_b * summary.nz_blue_small + ws_r * summary.nz_red) / fs_tot
    nz_large = (wl_b * summary.nz_blue_large + wl_r * summary.nz_red) / fl_tot
    nz_2src_j = jnp.asarray(np.vstack([nz_small, nz_large]), dtype=jnp.float64)
    a1_small_eff = (ws_b * a1_blue_small + ws_r * a1_red) / fs_tot
    a1_large_eff = (wl_b * a1_blue_large + wl_r * a1_red) / fl_tot

    # Exact truth on 2 size-split bins from cls_sub
    w2 = np.array([
        [ws_b / fs_tot, 0.0, ws_r / fs_tot],
        [0.0, wl_b / fl_tot, wl_r / fl_tot],
    ])
    cls_2src_truth = np.zeros((7, 7, ell_centers.size), dtype=np.float64)
    cls_2src_truth[:5, :5] = cls_sub[:5, :5]
    for s_i in range(2):
        for i in range(5):
            gk = sum(w2[s_i, p] * cls_sub[i, 5 + p] for p in range(3))
            cls_2src_truth[i, 5 + s_i] = gk
            cls_2src_truth[5 + s_i, i] = gk
        for s_j in range(s_i, 2):
            kk = sum(w2[s_i, p] * w2[s_j, q] * cls_sub[5 + p, 5 + q] for p in range(3) for q in range(3))
            cls_2src_truth[5 + s_i, 5 + s_j] = kk
            cls_2src_truth[5 + s_j, 5 + s_i] = kk

    cls_2src_dict = {(i, j): cls_2src_truth[i, j] for i in range(7) for j in range(i, 7)}
    cov_2src, _, pairs_2src = _build_3x2pt_covariance(
        cls_2src_dict, ell_edges, [0.22, 0.30, 0.38, 0.45, 0.32, 7.5 * fs_tot, 7.5 * fl_tot],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.27, 0.27], 5, F_SKY_UNIONS,
    )
    d_truth_2src = np.concatenate([cls_2src_truth[a, b] for a, b in pairs_2src], axis=0)

    pnames_2 = ("S8", "Omega_m", "A_IA_small", "A_IA_large", "b1", "b2", "b3", "b4", "b5")
    th2_0 = jnp.concatenate([jnp.array([s8_fid, om_fid, a1_small_eff, a1_large_eff]), b_fid])

    def _m2(th: jax.Array) -> jax.Array:
        return _compute_3x2pt_vector(
            th[0], th[1], th[2:4], jnp.asarray(0.0), th[4:], s_mag_j,
            z_j, nz_l_j, nz_2src_j, ell_centers, pairs_2src, a1_per_src_bin=True,
        )

    J2 = np.asarray(jax.jacfwd(_m2)(th2_0))
    d_m2_0 = np.asarray(_m2(th2_0))
    priors_2 = [None, None, 2.0, 2.0, None, None, None, None, None]
    fb_ia_sizesplit = pm.linear_fisher_bias(J2, cov_2src, d_truth_2src - d_m2_0, pnames_2, priors_2)

    # Size-split 3x2pt + 3D full-shape P_ell(k)
    pnames_2_3d = pnames_2 + ("b1_3d", "c0_3d", "c2_3d")
    th2_3d_0 = jnp.concatenate([th2_0, jnp.array([1.65, 5.0, 10.0])])

    def _m2_3d(th: jax.Array) -> jax.Array:
        v2d = _m2(th[:9])
        v3d = _p3d_vec(th[0], th[1], th[9], th[10], th[11])
        return jnp.concatenate([v2d, v3d], axis=0)

    J2_3d = np.asarray(jax.jacfwd(_m2_3d)(th2_3d_0))
    cov_2_3d = np.block([
        [cov_2src, np.zeros((cov_2src.shape[0], cov_3d.shape[0]))],
        [np.zeros((cov_3d.shape[0], cov_2src.shape[0])), cov_3d],
    ])
    dd_2_3d = np.concatenate([d_truth_2src - d_m2_0, np.zeros(cov_3d.shape[0])])
    fb_ia_sizesplit_3d = pm.linear_fisher_bias(
        J2_3d, cov_2_3d, dd_2_3d, pnames_2_3d, priors_2 + [None, 20.0, 20.0]
    )

    # --- Case 3D: Unrejected Pickles-star contamination (r < 24.5) ---
    # 1) Shear dilution: m_star = -f_star_total (stars have zero cosmic shear!)
    # 2) Additive PSF leakage via stars: delta C_ell^{kk} += (f_star * alpha_star)^2 C_ell^{PSF}
    # 3) Lens star-density modulation: delta C_ell^{gg} += f_star_lens^2 C_ell^{star} (red-ell ~ ell^-2)
    f_star = float(summary.f_star_total)
    # Construct contaminated 1-bin 3x2pt data vector
    d_star_contam = []
    ell_np = np.asarray(ell_centers)
    # Realistic UNIONS PSF E-mode power ~ 2e-7 * (ell/100)^-1.5 and Galactic star power ~ 1e-4 * (ell/50)^-2.2
    cl_psf_mock = 2.0e-7 * (ell_np / 100.0) ** (-1.5)
    cl_star_mock = 1.0e-4 * (ell_np / 50.0) ** (-2.2)
    f_star_lens = 0.25 * f_star  # brighter i<22.5 lenses have ~4x lower star leakage than r<24.5 sources
    for a, b in pairs_1src:
        c = cls_1src_truth[a, b].copy()
        if a < 5 and b < 5:
            # Lens clustering: star contamination dilutes clustering & adds Galactic star-density power
            c_obs = ((1.0 - f_star_lens) ** 2) * c + (f_star_lens**2) * cl_star_mock
        elif a < 5 and b >= 5:
            # GGL: shear dilution + lens dilution
            c_obs = (1.0 - f_star_lens) * (1.0 - f_star) * c
        else:
            # Cosmic shear: (1 - f_star)^2 dilution + PSF leakage from unrejected stars (alpha_star ~ 0.05)
            c_obs = ((1.0 - f_star) ** 2) * c + ((f_star * 0.05) ** 2) * cl_psf_mock
        d_star_contam.append(c_obs)
    d_star_vec = np.concatenate(d_star_contam, axis=0)
    dd_star = d_star_vec - d_truth_1src

    fb_star_3x2 = pm.linear_fisher_bias(J1_nla, cov_1src, dd_star, pnames_1_nla, priors_1_nla)
    fb_star_3d = pm.linear_fisher_bias(
        J1_3d, cov_1_3d, np.concatenate([dd_star, np.zeros(cov_3d.shape[0])]), pnames_1_3d, priors_1_3d
    )

    # Also test self-calibration when marginalizing a shear multiplicative bias m_shear (prior 0.01)
    def _m1_with_m(th: jax.Array) -> jax.Array:
        return _compute_3x2pt_vector(
            th[0], th[1], th[2], jnp.asarray(0.0), th[3:8], s_mag_j,
            z_j, nz_l_j, nz_1src_j, ell_centers, pairs_1src, src_m_bias=th[8:9],
        )

    th1_m0 = jnp.concatenate([jnp.array([s8_fid, om_fid, a1_mean_naive]), b_fid, jnp.array([0.0])])
    J1_m = np.asarray(jax.jacfwd(_m1_with_m)(th1_m0))
    fb_star_m_marg = pm.linear_fisher_bias(
        J1_m, cov_1src, dd_star, pnames_1_nla + ("m_shear",), priors_1_nla + [0.02]
    )

    print(f"  [Size-split IA] 1-bin NLA 3x2pt        : dS8={fb_ia_nla.bias_sigma[0]:+.2f}s, dOm={fb_ia_nla.bias_sigma[1]:+.2f}s, dA_IA={fb_ia_nla.bias_sigma[2]:+.2f}s (FoM={fb_ia_nla.fom_s8_om:.0f})")
    print(f"  [Size-split IA] 1-bin NLA+eta 3x2pt    : dS8={fb_ia_eta.bias_sigma[0]:+.2f}s, dOm={fb_ia_eta.bias_sigma[1]:+.2f}s (FoM={fb_ia_eta.fom_s8_om:.0f})")
    print(f"  [Size-split IA] 1-bin 3x2pt + 3D P_ell : dS8={fb_ia_3d.bias_sigma[0]:+.2f}s, dOm={fb_ia_3d.bias_sigma[1]:+.2f}s (FoM={fb_ia_3d.fom_s8_om:.0f})")
    print(f"  [Size-split IA] Size-split 2-bin 3x2pt : dS8={fb_ia_sizesplit.bias_sigma[0]:+.2f}s, dOm={fb_ia_sizesplit.bias_sigma[1]:+.2f}s (FoM={fb_ia_sizesplit.fom_s8_om:.0f})")
    print(f"  [Size-split IA] Size-split + 3D P_ell  : dS8={fb_ia_sizesplit_3d.bias_sigma[0]:+.2f}s, dOm={fb_ia_sizesplit_3d.bias_sigma[1]:+.2f}s (FoM={fb_ia_sizesplit_3d.fom_s8_om:.0f})")
    print(f"  [Pickles stars] Unmitigated 3x2pt      : dS8={fb_star_3x2.bias_sigma[0]:+.2f}s, dOm={fb_star_3x2.bias_sigma[1]:+.2f}s, dchi2={fb_star_3x2.delta_chi2:.2f}")
    print(f"  [Pickles stars] 3x2pt + 3D P_ell       : dS8={fb_star_3d.bias_sigma[0]:+.2f}s, dOm={fb_star_3d.bias_sigma[1]:+.2f}s")
    print(f"  [Pickles stars] 3x2pt + free m_shear   : dS8={fb_star_m_marg.bias_sigma[0]:+.2f}s, dOm={fb_star_m_marg.bias_sigma[1]:+.2f}s")
    print(f"  Done Pillar 3 in {time.time() - t0:.1f}s")

    def _pack_fb(fb: pm.FisherBiasResult) -> dict:
        out = {"delta_chi2": float(fb.delta_chi2), "fom_s8_om": float(fb.fom_s8_om)}
        for i, name in enumerate(fb.param_names):
            if name in ("S8", "Omega_m", "A_IA", "A_IA_small", "A_IA_large", "m_shear"):
                out[name] = {
                    "sigma": float(fb.sigma[i]),
                    "bias": float(fb.bias[i]),
                    "bias_sigma": float(fb.bias_sigma[i]),
                }
        return out

    return {
        "population_summary": {
            "f_blue_small": summary.f_blue_small,
            "f_blue_large": summary.f_blue_large,
            "f_red": summary.f_red,
            "median_blue_radius_arcsec": summary.median_blue_radius_arcsec,
            "mean_z_blue_small": summary.mean_z_blue_small,
            "mean_z_blue_large": summary.mean_z_blue_large,
            "mean_z_red": summary.mean_z_red,
            "f_star_total": summary.f_star_total,
            "star_mag_edges": summary.star_mag_edges.tolist(),
            "f_star_by_mag": summary.f_star_by_mag.tolist(),
            "star_leak_by_seeing": star_leak_by_seeing,
            "z_grid": summary.z_grid.tolist(),
            "nz_blue_small": summary.nz_blue_small.tolist(),
            "nz_blue_large": summary.nz_blue_large.tolist(),
            "nz_red": summary.nz_red.tolist(),
            "a1_eff_z": summary.a1_eff_z.tolist(),
        },
        "ia_injection": {
            "a1_red": a1_red,
            "a1_blue_small": a1_blue_small,
            "a1_blue_large": a1_blue_large,
            "delta_a1_blue": a1_blue_large - a1_blue_small,
        },
        "forecasts": {
            "ia_1bin_nla_3x2pt": _pack_fb(fb_ia_nla),
            "ia_1bin_eta_3x2pt": _pack_fb(fb_ia_eta),
            "ia_1bin_3x2pt_plus_3d": _pack_fb(fb_ia_3d),
            "ia_sizesplit_2bin_3x2pt": _pack_fb(fb_ia_sizesplit),
            "ia_sizesplit_plus_3d": _pack_fb(fb_ia_sizesplit_3d),
            "stars_unmitigated_3x2pt": _pack_fb(fb_star_3x2),
            "stars_3x2pt_plus_3d": _pack_fb(fb_star_3d),
            "stars_3x2pt_m_marg": _pack_fb(fb_star_m_marg),
        },
    }


# ===========================================================================
# Figures (using narcissus.mplstyle)
# ===========================================================================


def make_figures(results: dict, fig_dir: Path, style_path: Path) -> list[str]:
    if style_path.exists():
        plt.style.use(str(style_path))
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    # --- Figure 1: Differentiable magnification alpha_mag(z) & cosmology shift ---
    p1 = results["pillar1_magnification"]
    edges = np.asarray(p1["bin_edges"])
    zc = 0.5 * (edges[:-1] + edges[1:])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.errorbar(zc - 0.012, p1["alpha_ad_full"], yerr=p1["alpha_ad_full_err"],
                fmt="o-", color="#1b5e9c", label="JAX AD (flux+size+GAaP+qual)")
    ax.errorbar(zc - 0.004, p1["alpha_ad_flux_only"], yerr=p1["alpha_ad_flux_only_err"],
                fmt="s--", color="#2a9d8f", label="JAX AD (flux only, no size/GAaP)")
    ax.errorbar(zc + 0.004, p1["alpha_fd_hard"], yerr=p1["alpha_fd_hard_err"],
                fmt="^:", color="#e76f51", label="FD flux-pert (hard cut, Δκ=0.01)")
    ax.errorbar(zc + 0.012, p1["alpha_naive"], yerr=p1["alpha_naive_err"],
                fmt="d-.", color="#6c757d", label="Naive 2.5 d log N / dm_i")
    if p1.get("frostz_ref_5bin"):
        ref = p1["frostz_ref_5bin"]
        ax.errorbar(zc, ref["alpha_mag"], yerr=ref["alpha_mag_err"],
                    fmt="k*", ms=8, capsize=2, label="River 4 frostz perturbed ref")
    ax.axhline(1.0, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.set_xlabel("Lens redshift $z$")
    ax.set_ylabel(r"Magnification slope $\alpha_{\rm mag}(z)$")
    ax.set_title("Tomographic $\\alpha_{\\rm mag}(z)$: AD vs FD vs Naive")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    w = 0.035
    ax.bar(zc - 0.5 * w, p1["delta_alpha_qual_snr"], width=w, color="#1b5e9c",
           label=r"Quality-cut SNR ($\sigma_z$, odds)")
    ax.bar(zc + 0.5 * w, p1["delta_alpha_size_gaap"], width=w, color="#e76f51",
           label="Size mag + GAaP aperture")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("Lens redshift $z$")
    ax.set_ylabel(r"$\Delta \alpha_{\rm mag}$ contribution")
    ax.set_title("Physical Decomposition of $\\Delta\\alpha_{\\rm mag}$")
    ax.legend(fontsize=8)

    ax = axes[2]
    fs = p1["fisher_shifts"]
    labels = ["Naive slope\nvs Exact", "No quality-cut\nvs Exact", "No mag (α=1)\nvs Exact", "Flux-only\n(no size/GAaP)"]
    keys = ["exact_vs_naive", "exact_vs_no_qual", "exact_vs_no_mag", "exact_vs_flux_only"]
    y_pos = np.arange(len(labels))
    ds8 = [fs[k]["dS8_sigma"] for k in keys]
    dom = [fs[k]["dOm_sigma"] for k in keys]
    ax.barh(y_pos - 0.18, ds8, height=0.34, color="#1b5e9c", label=r"$\Delta S_8 / \sigma_{S_8}$")
    ax.barh(y_pos + 0.18, dom, height=0.34, color="#e76f51", label=r"$\Delta \Omega_m / \sigma_{\Omega_m}$")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.axvspan(-0.3, 0.3, color="#2a9d8f", alpha=0.12, label="±0.3σ tolerance")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel(r"Cosmology bias [$\sigma$]")
    ax.set_title("UNIONS 3×2pt Mock Cosmology Shift")
    ax.legend(fontsize=8, loc="best")

    f1 = fig_dir / "r3_w6_magnification_alpha.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)
    paths.append(str(f1))

    # --- Figure 2: Real UNIONS spatial depth injection & w_sys closure ---
    p2 = results["pillar2_depth_wsys"]
    th = np.asarray(p2["theta_arcmin"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for idx, (sec_key, title) in enumerate([
        ("standard_selection", "Standard Selection (17.5 < i < 22.5)"),
        ("quality_cut_selection", r"Quality-Cut ($\sigma_z/(1+z) \leq 0.035$, odds $\geq 0.7$)"),
    ]):
        sec = p2[sec_key]
        ax = axes[idx]
        w_ctrl = np.asarray(sec["w_ctrl_mean"])
        w_err = np.asarray(sec["w_ctrl_std"])
        ax.fill_between(th, th * (w_ctrl - w_err), th * (w_ctrl + w_err), color="#adb5bd", alpha=0.35, label="Uniform-depth truth (±1σ)")
        ax.plot(th, th * w_ctrl, "k-", lw=1.6)
        ax.plot(th, th * np.asarray(sec["w_sp_raw_mean"]), "o-", color="#d62828", ms=4,
                label=f"Real SP raw (χ²/ν={sec['chi2_nu_sp_raw_all']:.2f}, >100'={sec['chi2_nu_sp_raw_gt100']:.2f})")
        ax.plot(th, th * np.asarray(sec["w_sp_ridge_mean"]), "s--", color="#f77f00", ms=3.5,
                label=f"Linear ridge (χ²/ν={sec['chi2_nu_sp_ridge_all']:.2f})")
        ax.plot(th, th * np.asarray(sec["w_sp_nn_mean"]), "^-", color="#1b5e9c", ms=4,
                label=f"Spatial-CV NN w_sys (χ²/ν={sec['chi2_nu_sp_nn_all']:.2f})")
        ax.axvline(100.0, color="k", ls=":", lw=1.0, alpha=0.6)
        ax.set_xscale("log")
        ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
        ax.set_ylabel(r"$\theta \cdot w(\theta)$ [arcmin]")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.3, loc="upper left")

    # Panel 3: Over-subtraction null check on uniform-depth controls
    ax = axes[2]
    for sec_key, col, lab in [
        ("standard_selection", "#1b5e9c", "Standard null control"),
        ("quality_cut_selection", "#2a9d8f", "Quality-cut null control"),
    ]:
        sec = p2[sec_key]
        diff_sig = (np.asarray(sec["w_ctrl_nn_mean"]) - np.asarray(sec["w_ctrl_mean"])) / np.maximum(np.asarray(sec["w_ctrl_std"]), 1e-12)
        ax.plot(th, diff_sig, "o-", color=col, ms=4, label=f"{lab} (mean={sec['null_oversub_mean_sigma']:+.2f}σ)")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.axhspan(-0.25, 0.25, color="#adb5bd", alpha=0.25, label="±0.25σ band")
    ax.axvline(100.0, color="k", ls=":", lw=1.0, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular separation $\theta$ [arcmin]")
    ax.set_ylabel(r"$(w_{\rm NN} - w_{\rm truth}) / \sigma_w$")
    ax.set_title("Null Control: Zero Clustering Over-Subtraction")
    ax.legend(fontsize=8)

    f2 = fig_dir / "r3_w6_depth_wsys_closure.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    paths.append(str(f2))

    # --- Figure 3: Size-split blue/red IA & Pickles-star contamination forecast ---
    p3 = results["pillar3_ia_and_stars"]
    ps = p3["population_summary"]
    fc = p3["forecasts"]
    zg = np.asarray(ps["z_grid"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.plot(zg, ps["nz_blue_small"], color="#1b5e9c", lw=1.8,
            label=f"Blue small ({100*ps['f_blue_small']:.0f}%, <z>={ps['mean_z_blue_small']:.2f})")
    ax.plot(zg, ps["nz_blue_large"], color="#2a9d8f", lw=1.8,
            label=f"Blue large ({100*ps['f_blue_large']:.0f}%, <z>={ps['mean_z_blue_large']:.2f})")
    ax.plot(zg, ps["nz_red"], color="#d62828", lw=1.8,
            label=f"Red ({100*ps['f_red']:.0f}%, <z>={ps['mean_z_red']:.2f})")
    ax.set_xlim(0.0, 1.8)
    ax.set_xlabel("True redshift $z$")
    ax.set_ylabel(r"Normalised $n(z)$")
    ax.set_title("UNIONS DR6 Mock Source Splits ($r < 24.5$)")
    ax.legend(fontsize=7.8)
    ax2 = ax.twinx()
    ax2.plot(zg, ps["a1_eff_z"], "k--", lw=1.3, alpha=0.8, label=r"$A_{1,\rm eff}(z)$")
    ax2.set_ylabel(r"Effective $A_{1,\rm eff}(z)$", color="k")

    ax = axes[1]
    medges = np.asarray(ps["star_mag_edges"])
    mc = 0.5 * (medges[:-1] + medges[1:])
    ax.bar(mc, 100.0 * np.asarray(ps["f_star_by_mag"]), width=0.85 * np.diff(medges), color="#f77f00", alpha=0.85)
    ax.axhline(100.0 * ps["f_star_total"], color="k", ls="--", lw=1.2,
               label=f"Total $f_{{\\rm star}}$ = {100*ps['f_star_total']:.2f}%")
    ax.set_xlabel(r"Measured $r$-band AB magnitude")
    ax.set_ylabel("Unrejected Pickles-star fraction [%]")
    ax.set_title(r"Pickles-Star Contamination ($R_{\rm obs} > 0.38''$)")
    ax.legend(fontsize=8.5)

    ax = axes[2]
    cases = [
        ("Size-split IA:\n1-bin NLA 3×2pt", "ia_1bin_nla_3x2pt"),
        ("Size-split IA:\n1-bin + 3D $P_\\ell$", "ia_1bin_3x2pt_plus_3d"),
        ("Size-split IA:\n2-bin size-split", "ia_sizesplit_2bin_3x2pt"),
        ("Size-split IA:\n2-bin + 3D $P_\\ell$", "ia_sizesplit_plus_3d"),
        ("Pickles stars:\n3×2pt unmitigated", "stars_unmitigated_3x2pt"),
        ("Pickles stars:\n3×2pt + free m", "stars_3x2pt_m_marg"),
    ]
    yp = np.arange(len(cases))
    ds8 = [fc[k]["S8"]["bias_sigma"] for _, k in cases]
    dom = [fc[k]["Omega_m"]["bias_sigma"] for _, k in cases]
    ax.barh(yp - 0.18, ds8, height=0.34, color="#1b5e9c", label=r"$\Delta S_8 / \sigma_{S_8}$")
    ax.barh(yp + 0.18, dom, height=0.34, color="#e76f51", label=r"$\Delta \Omega_m / \sigma_{\Omega_m}$")
    ax.axvline(0.0, color="k", lw=0.8)
    ax.axvspan(-0.3, 0.3, color="#2a9d8f", alpha=0.12)
    ax.set_yticks(yp)
    ax.set_yticklabels([c[0] for c in cases], fontsize=7.8)
    ax.set_xlabel(r"Parameter bias [$\sigma$]")
    ax.set_title("Mock Forecast Biases & Self-Calibration")
    ax.legend(fontsize=8)

    f3 = fig_dir / "r3_w6_ia_stars_forecast.png"
    fig.savefig(f3, dpi=180)
    plt.close(fig)
    paths.append(str(f3))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="UNIONS population-to-3x2pt mirror validation")
    parser.add_argument("--sp-h5", type=Path, default=Path("/project/6001537/cmurray/holiday_watershed/data/unions_v2_multiband_sp_nside1024.h5"))
    parser.add_argument("--frostz-ref", type=Path, default=Path("/project/6001537/cmurray/holiday_watershed/data/frostz_alpha_mag_perturbed.json"))
    parser.add_argument("--out-json", type=Path, default=Path("/project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/results/unions_population_to_3x2pt_mirror.json"))
    parser.add_argument("--fig-dir", type=Path, default=Path("/project/6001537/cmurray/holiday_watershed/figures"))
    parser.add_argument("--n-mocks", type=int, default=6)
    parser.add_argument("--n-subfields", type=int, default=6)
    parser.add_argument("--area-subfield", type=float, default=3.0)
    args = parser.parse_args()

    t_start = time.time()
    tables = pop.sed_tables(pm.UNIONS_BANDS)
    z_grid, templates = pm.build_sed_mixture_grid(tables)

    p1 = run_pillar1_magnification(
        tables, z_grid, templates, args.frostz_ref,
        n_subfields=args.n_subfields, area_per_subfield=args.area_subfield,
    )
    nz_lens = p1.pop("_nz_lens")
    z_nz_grid = p1.pop("_z_nz_grid")

    p2 = run_pillar2_depth_wsys(
        tables, z_grid, templates, args.sp_h5, n_mocks=args.n_mocks, nside=256,
    )
    p3 = run_pillar3_ia_and_stars(
        tables, nz_lens, z_nz_grid, np.asarray(p1["alpha_ad_full"]),
    )

    results = {
        "strictly_mock_based": True,
        "blinding_wall_verified": "Zero real UNIONS galaxy shear read, computed, or plotted.",
        "elapsed_sec": float(time.time() - t_start),
        "pillar1_magnification": p1,
        "pillar2_depth_wsys": p2,
        "pillar3_ia_and_stars": p3,
    }

    style_path = Path(__file__).resolve().parents[1] / "docs" / "assets" / "narcissus.mplstyle"
    fig_paths = make_figures(results, args.fig_dir, style_path)
    results["figures"] = fig_paths

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {args.out_json}")
    print(f"Saved figures: {fig_paths}")
    print(f"Total elapsed: {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
