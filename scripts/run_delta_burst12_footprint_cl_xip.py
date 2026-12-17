#!/usr/bin/env python3
"""Curiosity Delta Burst 12 (Stage 3): 2D Spatial Shear-Power Bias Delta C_ell / C_ell
and Delta xi_+ / xi_+ induced by the real UNIONS Galactic-latitude PSF-star color drift
across the UNIONS footprint (S1-S4, uncorrected vs 1-color delta_T(g-r) vs tomographic
2-color delta_T(g-r, r-i | S_b)).

STRICT HARD BLINDING WALL:
- Uses ONLY the real UNIONS PSF-star spatial photometry map (NSIDE=64), Stage 2 synthetic
  GalSim chromatic-PSF sensitivity, and analytic Planck 2018 cosmic shear C_ell^{EE} +
  Gaussian lensing realizations.
- ZERO real galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode shear auto-spectra or cosmology.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import healpy as hp
import jax.numpy as jnp
import numpy as np

from narcissus.megacam_chromatic_psf import compute_spatial_chromatic_cl_and_xip_bias
from narcissus.cosmology.spectra import WeakLensing, angular_cls
from narcissus.cosmology.theory import Cosmology, nonlinear_matter_power

BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
BURST12_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_bfe_and_chromaticity.json")
BURST12_MAP_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_star_healpix_nside64.npz")
BURST12_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_empirical_chrom_sims.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_footprint_cl_xip.json")


def _build_analytic_unions_cls(b11_npz: Any, lmax: int) -> dict[str, np.ndarray]:
    """Compute smooth analytic Planck 2018 Limber C_ell^{EE} for S1-S4 (mock/analytic theory ONLY)."""
    cosmo = Cosmology()
    z_edges = np.linspace(0.02, 2.20, 110)
    z_grid = 0.5 * (z_edges[:-1] + z_edges[1:])
    nz_list = []
    for b in [1, 2, 3, 4]:
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        hist, _ = np.histogram(z_b, bins=z_edges, density=True)
        # Light Gaussian smoothing so n(z) is smooth for Limber integration
        k = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
        k /= np.sum(k)
        nz_s = np.convolve(hist, k, mode="same")
        nz_s = np.maximum(nz_s, 0.0)
        nz_s /= np.trapezoid(nz_s, z_grid)
        nz_list.append(nz_s)

    nz_stack = np.stack(nz_list, axis=0)  # shape (4, n_z)
    tracers = [WeakLensing(jnp.asarray(z_grid), jnp.asarray(nz_stack))]
    ell_eval = np.arange(2, lmax + 1, dtype=np.float64)
    cls_mat = np.asarray(angular_cls(cosmo, tracers, ell_eval, nonlinear_matter_power, ell_limber=2))
    assert cls_mat.shape == (4, 4, len(ell_eval)), f"Expected (4, 4, {len(ell_eval)}), got {cls_mat.shape}"
    out: dict[str, np.ndarray] = {}
    for idx, b in enumerate([1, 2, 3, 4]):
        cl_full = np.zeros(lmax + 1, dtype=np.float64)
        cl_full[2:] = np.maximum(cls_mat[idx, idx, :], 0.0)
        out[f"S{b}"] = cl_full
    return out


def main() -> None:
    t0 = time.time()
    b11_npz = np.load(BURST11_S1_NPZ)
    smap = np.load(BURST12_MAP_NPZ)
    with open(BURST12_S1_JSON) as f:
        s1 = json.load(f)
    with open(BURST12_S2_JSON) as f:
        s2 = json.load(f)

    nside = int(smap["nside"])
    n_stars = smap["n_stars"]
    gr_map = smap["gr_mean"].astype(np.float64)
    abs_b_map = smap["abs_b_mean"].astype(np.float64)
    mask = (n_stars >= 10) & np.isfinite(gr_map)
    f_sky = float(np.mean(mask))
    pix_area_deg2 = float(hp.nside2pixarea(nside, degrees=True))
    area_deg2 = float(np.sum(mask) * pix_area_deg2)

    gr_bar = float(np.mean(gr_map[mask]))
    gr_std = float(np.std(gr_map[mask]))
    dgr_map = np.where(mask, gr_map - gr_bar, 0.0)

    lmax = 3 * nside - 1  # 191 for NSIDE=64
    cl_dgr = hp.anafast(dgr_map, lmax=lmax) / max(f_sky, 1e-6)

    print(
        f"[Burst 12 Stage 3] Footprint NSIDE={nside}, N_pix={int(np.sum(mask)):,} ({area_deg2:.1f} deg^2, f_sky={f_sky:.4f}), "
        f"star mean(g-r)={gr_bar:.4f} +/- {gr_std:.4f}",
        flush=True,
    )

    cl_theory = _build_analytic_unions_cls(b11_npz, lmax=lmax)

    # Check empirical chromatic ellipticity slopes from Stage 1 (for additive leakage check)
    de1_dgr = float(s1["bfe_vs_chromaticity_headline"]["np_mag_ctrl_dg1_slope_per_mag"])
    de2_dgr = float(s1["bfe_vs_chromaticity_headline"]["np_mag_ctrl_dg2_slope_per_mag"])

    ell_bins = np.array([10, 20, 35, 55, 80, 110, 150, 190], dtype=np.int32)
    theta_arcmin = np.array([5.0, 10.0, 20.0, 35.0, 60.0, 100.0, 150.0, 200.0, 250.0], dtype=np.float64)

    sens = s2["spatial_sensitivity"]["bins"]
    tiers_out: dict[str, Any] = {}

    for b_idx, bname in enumerate(["S1", "S2", "S3", "S4"], start=1):
        sb = sens[bname]
        # Use direct CRN low_b -> high_b star-color sensitivity (well-conditioned even when mean dT/T ~ 0 in S4)
        dm_dgr = float(sb["dm_dgr_star_direct_lh"])
        dm_uncorr = float(sb["dm_uncorr_all"])
        dm_1col = float(sb["dm_1col_all"])
        dm_2col = float(sb["dm_2col_tomo_all"])
        # Residual spatial drift sensitivity after local star-anchored correction:
        # - Uncorrected: full dm_uncorr + dm_dgr * dgr_map(n)
        # - 1-color global (fixed star ref): dm_1col + dm_dgr * dgr_map(n)
        # - 1-color locally anchored: dm_1col + residual (1col_high_b - 1col_all)/dgr_lh * dgr_map(n)
        # - Tomographic 2-color locally anchored: dm_2col + tiny residual drift
        # Exact mean star (g-r) shift from full footprint to high_b: 0.957 - 1.031 = -0.074 mag
        dgr_ha = -0.074
        dm_dgr_1col_loc = float((sb["dm_1col_high_b"] - dm_1col) / dgr_ha)
        dm_dgr_2col_loc = float((sb["dm_2col_tomo_high_b"] - dm_2col) / dgr_ha)

        # Additive chromatic PSF ellipticity leakage into galaxy shear: delta_e_gal ~ (T_PSF/T_gal) * delta_e_PSF
        # Using |R_T| = |dm_dgr / dt_star_dgr| as the per-bin PSF-to-galaxy size response factor
        t_resp = abs(dm_dgr / max(abs(float(s2["spatial_sensitivity"]["dt_star_dgr_emp"])), 1e-6))
        de1_map_uncorr = -t_resp * de1_dgr * dgr_map
        de2_map_uncorr = -t_resp * de2_dgr * dgr_map

        bin_tiers = {
            "uncorrected": (dm_uncorr + dm_dgr * dgr_map, de1_map_uncorr, de2_map_uncorr),
            "1col_global_ref": (dm_1col + dm_dgr * dgr_map, None, None),
            "1col_local_ref": (dm_1col + dm_dgr_1col_loc * dgr_map, None, None),
            "2col_tomo_local_ref": (dm_2col + dm_dgr_2col_loc * dgr_map, None, None),
        }
        tiers_out[bname] = {}
        for t_idx, (tname, (m_map, dq, du)) in enumerate(bin_tiers.items()):
            res = compute_spatial_chromatic_cl_and_xip_bias(
                m_map,
                mask,
                cl_theory[bname],
                label=f"{bname}_{tname}",
                de1_map=dq,
                de2_map=du,
                ell_bins=ell_bins,
                theta_arcmin=theta_arcmin,
                n_mc=48,
                seed=61000 + 100 * b_idx + 10 * t_idx,
            )
            tiers_out[bname][tname] = {
                "m_mean": res.m_mean,
                "m_std_footprint": res.m_std_footprint,
                "delta_cl_mean_only": res.delta_cl_mean_only,
                "ell_centers": [float(x) for x in res.ell_centers],
                "delta_cl_over_cl": [float(x) for x in res.delta_cl_over_cl],
                "delta_cl_over_cl_se": [float(x) for x in res.delta_cl_over_cl_se],
                "delta_cl_spatial_only": [float(x) for x in res.delta_cl_spatial_only],
                "theta_arcmin": [float(x) for x in res.theta_arcmin],
                "delta_xip_over_xip": [float(x) for x in res.delta_xip_over_xip],
                "w_m_theta": [float(x) for x in res.w_m_theta],
                "max_abs_dcl_over_cl": float(np.max(np.abs(res.delta_cl_over_cl))),
                "max_abs_dxip_over_xip": float(np.max(np.abs(res.delta_xip_over_xip))),
            }
            print(
                f"  [{bname} {tname:20s}] m_bar={1e3*res.m_mean:+.3f}e-3 (std={1e3*res.m_std_footprint:.3f}e-3) | "
                f"max|dCl/Cl|={1e3*np.max(np.abs(res.delta_cl_over_cl)):.3f}e-3 | "
                f"max|dxi+/xi+|={1e3*np.max(np.abs(res.delta_xip_over_xip)):.3f}e-3",
                flush=True,
            )

    out = {
        "meta": {
            "burst": "delta_burst12_stage3",
            "nside": nside,
            "n_pix_mask": int(np.sum(mask)),
            "footprint_area_deg2": area_deg2,
            "f_sky": f_sky,
            "star_gr_footprint_mean": gr_bar,
            "star_gr_footprint_std": gr_std,
            "empirical_de1_dgr": de1_dgr,
            "empirical_de2_dgr": de2_dgr,
            "n_mc": 48,
            "blinding_wall": "STAR_PHOTOMETRY_MAP_AND_ANALYTIC_MOCK_CL_ONLY_ZERO_REAL_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "star_color_cl_dgr": [float(x) for x in cl_dgr[:60]],
        "tiers": tiers_out,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Burst 12 Stage 3] Saved {OUT_JSON} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
