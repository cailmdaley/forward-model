#!/usr/bin/env python3
"""Curiosity Delta Burst 14 (Stage 3): Focal-Plane-Dependent vs Uniform 2-Color Chromatic
PSF Correction Impact on Mock S1-S4 Shear Bias and 2D Footprint Delta C_ell / C_ell.

Propagates Stage 1's measured 40-CCD MegaCam chromatic PSF slope map (and radial tangential
chromatic ellipticity d(dg_t)/d(g-r)) through Burst 12's strictly mock 2-color tomographic
shear-bias simulator (S1-S4 + 2D footprint Delta C_ell/C_ell on analytic Planck 2018 C_ell^EE)
to determine whether uniform 2-color delta_T_PSF(g-r, r-i | S_b) stays < 0.15% across all 40
CCDs, or whether ShapePipe v2.1+ requires a 40-CCD / radial chromatic PSF template.

STRICT HARD BLINDING WALL:
- Uses ONLY Stage 1 star-derived 40-CCD chromatic slopes, Burst 12 mock GalSim chromatic
  sensitivities, the real UNIONS star-color HEALPix map, and analytic Planck 2018 C_ell^{EE}.
- ZERO real galaxy shear (e1, e2), ZERO real galaxy-galaxy E-mode spectra or cosmology.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import healpy as hp
import jax.numpy as jnp
import numpy as np

from narcissus.megacam_chromatic_psf import (
    compute_spatial_chromatic_cl_and_xip_bias,
    evaluate_focal_plane_chromatic_shear_impact,
    megacam_ccd_grid_position,
)
from narcissus.cosmology.spectra import WeakLensing, angular_cls
from narcissus.cosmology.theory import Cosmology, nonlinear_matter_power

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_40ccd_chromatic_optics.json")
BURST11_S1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst11_star_gal_samples.npz")
BURST12_MAP_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_star_healpix_nside64.npz")
BURST12_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_empirical_chrom_sims.json")
BURST12_S3_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst12_footprint_cl_xip.json")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst14_focalplane_shear_impact.json")


def _build_analytic_unions_cls(b11_npz: Any, lmax: int) -> dict[str, np.ndarray]:
    """Compute smooth analytic Planck 2018 Limber C_ell^{EE} for S1-S4 (mock/analytic theory ONLY)."""
    cosmo = Cosmology()
    z_edges = np.linspace(0.02, 2.20, 110)
    z_grid = 0.5 * (z_edges[:-1] + z_edges[1:])
    nz_list = []
    for b in [1, 2, 3, 4]:
        z_b = b11_npz[f"S{b}_dr1_z"].astype(np.float64)
        hist, _ = np.histogram(z_b, bins=z_edges, density=True)
        k = np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2)
        k /= np.sum(k)
        nz_s = np.maximum(np.convolve(hist, k, mode="same"), 0.0)
        nz_s /= np.trapezoid(nz_s, z_grid)
        nz_list.append(nz_s)
    nz_stack = np.stack(nz_list, axis=0)
    tracers = [WeakLensing(jnp.asarray(z_grid), jnp.asarray(nz_stack))]
    ell_eval = np.arange(2, lmax + 1, dtype=np.float64)
    cls_mat = np.asarray(angular_cls(cosmo, tracers, ell_eval, nonlinear_matter_power, ell_limber=2))
    out: dict[str, np.ndarray] = {}
    for idx, b in enumerate([1, 2, 3, 4]):
        cl_full = np.zeros(lmax + 1, dtype=np.float64)
        cl_full[2:] = np.maximum(cls_mat[idx, idx, :], 0.0)
        out[f"S{b}"] = cl_full
    return out


def main() -> None:
    t0 = time.time()
    with open(STAGE1_JSON) as f:
        s1 = json.load(f)
    with open(BURST12_S2_JSON) as f:
        b12_s2 = json.load(f)
    with open(BURST12_S3_JSON) as f:
        b12_s3 = json.load(f)
    b11_npz = np.load(BURST11_S1_NPZ)
    smap = np.load(BURST12_MAP_NPZ)

    per_ccd = s1["per_ccd"]
    ccd_nb = np.array([c["ccd_nb"] for c in per_ccd], dtype=np.int32)
    ccd_slopes = np.array([c["fwl_slopes"]["dt_rel"]["slope"] for c in per_ccd], dtype=np.float64)
    ccd_se = np.array([c["fwl_slopes"]["dt_rel"]["se"] for c in per_ccd], dtype=np.float64)
    ccd_dgt = np.array([c["fwl_slopes"]["dg_t"]["slope"] for c in per_ccd], dtype=np.float64)
    ccd_nobs = np.array([c["n_obs"] for c in per_ccd], dtype=np.float64)
    mean_slope = float(s1["region_summary"]["all_40"]["fwl_slopes"]["dt_rel"]["slope"])

    # Fractional slope deviation across all 40 CCDs: eps_c = (s_c - s_bar) / s_bar
    eps_ccd = (ccd_slopes - mean_slope) / mean_slope
    _, _, regs = megacam_ccd_grid_position(ccd_nb)
    eps_inner = float(np.average(eps_ccd[regs == 0], weights=ccd_nobs[regs == 0]))
    eps_outer = float(np.average(eps_ccd[regs == 1], weights=ccd_nobs[regs == 1]))
    eps_ears = float(np.average(eps_ccd[regs == 2], weights=ccd_nobs[regs == 2]))
    eps_rms = float(np.sqrt(np.average(eps_ccd**2, weights=ccd_nobs)))
    eps_max_abs = float(np.max(np.abs(eps_ccd)))
    worst_ccd = int(ccd_nb[np.argmax(np.abs(eps_ccd))])

    # Footprint setup for 2D Delta C_ell / C_ell propagation (strictly mock Planck 2018 C_ell^EE)
    nside = int(smap["nside"])
    n_stars = smap["n_stars"]
    gr_map = smap["gr_mean"].astype(np.float64)
    mask = (n_stars >= 10) & np.isfinite(gr_map)
    gr_bar = float(np.mean(gr_map[mask]))
    dgr_map = np.where(mask, gr_map - gr_bar, 0.0)
    lmax = 3 * nside - 1
    cl_theory = _build_analytic_unions_cls(b11_npz, lmax=lmax)
    ell_bins = np.array([10, 20, 35, 55, 80, 110, 150, 190], dtype=np.int32)
    theta_arcmin = np.array([5.0, 10.0, 20.0, 35.0, 60.0, 100.0, 150.0, 200.0, 250.0], dtype=np.float64)

    sens = b12_s2["spatial_sensitivity"]["bins"]
    dt_star_dgr = abs(float(b12_s2["spatial_sensitivity"]["dt_star_dgr_emp"]))
    star_gr_mean = float(np.mean(b11_npz["stars_all_gr"]))

    bins_out: dict[str, Any] = {}
    all_uniform_sufficient = True
    for b_idx, bname in enumerate(["S1", "S2", "S3", "S4"], start=1):
        sb = sens[bname]
        dm_uncorr_all = float(sb["dm_uncorr_all"])
        dm_2col_all = float(sb["dm_2col_tomo_all"])
        dm_2col_high_b = float(sb["dm_2col_tomo_high_b"])
        dm_dgr = float(sb["dm_dgr_star_direct_lh"])
        dgr_ha = -0.074
        dm_uncorr_high_b = float(dm_uncorr_all + dm_dgr * dgr_ha)
        dm_dgr_2col_loc = float((dm_2col_high_b - dm_2col_all) / dgr_ha)

        # Uniform 2-color max |Delta C_ell / C_ell| from Burst 12 Stage 3
        u_cl = np.array(b12_s3["tiers"][bname]["2col_tomo_local_ref"]["delta_cl_over_cl"], dtype=np.float64)
        u_cl_max = float(np.max(np.abs(u_cl)))

        imp_all = evaluate_focal_plane_chromatic_shear_impact(
            bname,
            ccd_slopes=ccd_slopes,
            ccd_nb=ccd_nb,
            mean_star_slope=mean_slope,
            dm_uncorr_all=dm_uncorr_all,
            dm_2col_uniform_all=dm_2col_all,
            uniform_delta_cl_max_abs=u_cl_max,
            ccd_weights=ccd_nobs,
            budget_limit=1.5e-3,
        )
        imp_high_b = evaluate_focal_plane_chromatic_shear_impact(
            f"{bname}_high_b",
            ccd_slopes=ccd_slopes,
            ccd_nb=ccd_nb,
            mean_star_slope=mean_slope,
            dm_uncorr_all=dm_uncorr_high_b,
            dm_2col_uniform_all=dm_2col_high_b,
            uniform_delta_cl_max_abs=u_cl_max,
            ccd_weights=ccd_nobs,
            budget_limit=1.5e-3,
        )
        if not (imp_all.uniform_2col_sufficient and imp_high_b.uniform_2col_sufficient):
            all_uniform_sufficient = False

        # Per-CCD residual dm array under uniform 2-color vs 40-CCD template
        dm_ccd_uniform = dm_2col_all + eps_ccd * dm_uncorr_all
        dm_ccd_high_b = dm_2col_high_b + eps_ccd * dm_uncorr_high_b

        # Propagate worst-case outer-row / worst-CCD offset into 2D footprint Delta C_ell / C_ell
        m_map_uniform = dm_2col_all + dm_dgr_2col_loc * dgr_map
        m_map_outer_row = (dm_2col_all + eps_outer * dm_uncorr_all) + dm_dgr_2col_loc * dgr_map
        m_map_worst_ccd = (dm_2col_all + eps_ccd[worst_ccd] * dm_uncorr_all) + dm_dgr_2col_loc * dgr_map
        # 5-exposure dithered coadd random-CCD exposure average (reduces single-chip offset by 1/sqrt(5))
        m_map_coadd_5exp = (dm_2col_all + (eps_rms / np.sqrt(5.0)) * dm_uncorr_all) + dm_dgr_2col_loc * dgr_map

        cl_res: dict[str, Any] = {}
        for t_idx, (tname, mmap) in enumerate([
            ("uniform_2col", m_map_uniform),
            ("uniform_2col_outer_row", m_map_outer_row),
            ("uniform_2col_worst_ccd", m_map_worst_ccd),
            ("uniform_2col_5exp_coadd_rms", m_map_coadd_5exp),
        ]):
            r = compute_spatial_chromatic_cl_and_xip_bias(
                mmap,
                mask,
                cl_theory[bname],
                label=f"{bname}_{tname}",
                ell_bins=ell_bins,
                theta_arcmin=theta_arcmin,
                n_mc=48,
                seed=74000 + 100 * b_idx + 10 * t_idx,
            )
            cl_res[tname] = {
                "m_mean": r.m_mean,
                "max_abs_delta_cl_over_cl": float(np.max(np.abs(r.delta_cl_over_cl))),
                "max_abs_delta_xip_over_xip": float(np.max(np.abs(r.delta_xip_over_xip))),
                "delta_cl_over_cl": [float(x) for x in r.delta_cl_over_cl],
                "ell_centers": [float(x) for x in r.ell_centers],
            }

        # Additive tangential chromatic ellipticity bound: delta_e_t ~ t_resp * d(dg_t)/d(g-r) * (gr_gal - gr_star)
        t_resp = abs(dm_dgr / max(dt_star_dgr, 1e-6))
        gal_gr_mean = float(np.mean(b11_npz[f"{bname}_dr1_gr"]))
        dgr_gal_star = gal_gr_mean - star_gr_mean
        de_t_outer = float(t_resp * s1["region_summary"]["outer_rows_0_3"]["fwl_slopes"]["dg_t"]["slope"] * dgr_gal_star)
        de_t_ears = float(t_resp * s1["region_summary"]["ears_36_39"]["fwl_slopes"]["dg_t"]["slope"] * dgr_gal_star)

        bins_out[bname] = {
            "impact_all_b": asdict(imp_all),
            "impact_high_b": asdict(imp_high_b),
            "per_ccd_dm_uniform_all": [float(x) for x in dm_ccd_uniform],
            "per_ccd_dm_uniform_high_b": [float(x) for x in dm_ccd_high_b],
            "footprint_cl_comparison": cl_res,
            "additive_tangential_chromatic_de_t": {
                "t_resp": float(t_resp),
                "gal_minus_star_gr": float(dgr_gal_star),
                "outer_rows_de_t": de_t_outer,
                "ears_de_t": de_t_ears,
            },
        }

    out = {
        "meta": {
            "burst": "delta_burst14_stage3_focalplane_shear_impact",
            "euclid_dr1_only": True,
            "blinding_wall": "MOCK_GALSIM_AND_ANALYTIC_PLANCK_CL_ONLY_ZERO_REAL_GALAXY_SHEAR",
            "elapsed_sec": float(time.time() - t0),
        },
        "focal_plane_slope_variation": {
            "mean_slope_per_mag": mean_slope,
            "eps_inner_rows": eps_inner,
            "eps_outer_rows": eps_outer,
            "eps_ears": eps_ears,
            "eps_rms_40ccd": eps_rms,
            "eps_max_abs_40ccd": eps_max_abs,
            "worst_ccd": worst_ccd,
        },
        "all_bins_uniform_2col_sufficient_below_0p15pct": all_uniform_sufficient,
        "bins": bins_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(
        f"[Burst 14 Stage 3] DONE in {time.time()-t0:.1f}s | "
        f"40-CCD slope RMS={100*eps_rms:.2f}%, max|eps|={100*eps_max_abs:.2f}% (CCD {worst_ccd}) | "
        f"Uniform 2-color sufficient (<0.15% all 40 CCDs, S1-S4)? {all_uniform_sufficient}",
        flush=True,
    )
    for bname in ["S1", "S2", "S3", "S4"]:
        bi = bins_out[bname]["impact_all_b"]
        bh = bins_out[bname]["impact_high_b"]
        print(
            f"  {bname}: uniform_dm={1e3*bi['uniform_2col_dm']:+.3f}e-3 | "
            f"CCD std={1e3*bi['focalplane_2col_dm_ccd_std']:.3f}e-3, max|dm|={1e3*bi['focalplane_2col_dm_ccd_max_abs']:.3f}e-3 "
            f"(high-|b| max={1e3*bh['focalplane_2col_dm_ccd_max_abs']:.3f}e-3) | "
            f"outer-inner={1e3*bi['focalplane_2col_dm_outer_minus_inner']:+.3f}e-3",
            flush=True,
        )


if __name__ == "__main__":
    main()
