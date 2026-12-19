#!/usr/bin/env python3
"""River 1 Wave 3 Pillar 2: Multi-exposure (60 real UNIONS MegaCam exposures) dome-seeing &
exposure-conditioned GriddedPsfField calibration with Delta Burst 4/5 static focal-plane template.

HARD BLINDING WALL: Strictly star/PSF diagnostics + strictly mock cosmic-shear theory/covariance.
Zero real galaxy shear auto-spectra or real cosmology.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import healpy as hp
import numpy as np
import treecorr
from astropy.wcs import WCS

from narcissus.contracts import RenderMode
from narcissus.images.psf import (
    AtmosphereConfig,
    DomeSeeingModel,
    GriddedPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    anisotropic_zenith_stretch,
    apply_size_only_template,
    build_conditioned_physical_psf_config,
    cn2_from_seeing,
    eval_static_ccd_template,
    fisher_s8_bias_from_xi,
    fit_dome_seeing_model,
    fit_static_ccd_template,
    predict_dome_seeing_fwhm,
    render_physical_psf_grid,
    rowe_to_xi_plus_bias,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w3_megacam_dome_psf_60exp.json")

N_EXPOSURES = 60
N_PHOTONS_PROBE = 80_000
N_PHOTONS_GRID = 50_000
STAMP_SIZE = 33
NX_GRID = 3
NY_GRID = 5


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def hsm_moments_pix(stamp: np.ndarray, pixel_scale: float = 0.187) -> tuple[float, float, float] | None:
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        return None
    return float(res.observed_shape.g1), float(res.observed_shape.g2), float(2.0 * (res.moments_sigma * pixel_scale) ** 2)


def select_stratified_exposures(meta: dict[str, np.ndarray], n_target: int = N_EXPOSURES) -> np.ndarray:
    """Select 60 real MegaCam exposures stratified across DIMM seeing, airmass, and rotator/azimuth angle."""
    dimm = meta["dimm"]
    mass = meta["mass"]
    am = meta["AIRMASS"]
    alt = meta["alt"]
    az = meta["az"]
    domeaz = meta["DOMEAZ"]
    tmed = meta["T_med"]
    nstar = meta["nstar"]
    night = meta["night"]

    valid = (
        np.isfinite(dimm) & np.isfinite(mass) & np.isfinite(am)
        & np.isfinite(alt) & np.isfinite(az) & np.isfinite(domeaz)
        & np.isfinite(tmed) & np.isfinite(night)
        & (dimm >= 0.38) & (dimm <= 1.05)
        & (mass >= 0.12) & (mass < dimm - 0.04)
        & (am >= 1.01) & (am <= 1.72)
        & (nstar >= 500)
    )
    cand = np.flatnonzero(valid)

    # 4 DIMM quantiles x 3 airmass quantiles x 5 azimuth/rotator strata = 60 exposures
    d_edges = np.quantile(dimm[cand], np.linspace(0.0, 1.0, 5))
    a_edges = np.quantile(am[cand], np.linspace(0.0, 1.0, 4))
    z_edges = np.linspace(0.0, 360.0, 6)

    rng = np.random.default_rng(20261215)
    picks: list[int] = []
    used: set[int] = set()
    used_nights: dict[int, int] = {}

    for id_ in range(4):
        d_m = (dimm[cand] >= d_edges[id_]) & (dimm[cand] <= d_edges[id_ + 1] + 1e-9)
        for ia in range(3):
            a_m = (am[cand] >= a_edges[ia]) & (am[cand] <= a_edges[ia + 1] + 1e-9)
            for iz in range(5):
                az_w = np.mod(domeaz[cand], 360.0)
                z_m = (az_w >= z_edges[iz]) & (az_w <= z_edges[iz + 1] + 1e-9)
                pool = [int(c) for c in cand[d_m & a_m & z_m] if int(c) not in used]
                if not pool:
                    pool = [int(c) for c in cand[d_m & a_m] if int(c) not in used]
                if not pool:
                    pool = [int(c) for c in cand if int(c) not in used]
                # Prefer distinct nights to maximize CV independence
                pool.sort(key=lambda c: (used_nights.get(int(night[c]), 0), float(rng.random())))
                choice = pool[0]
                picks.append(choice)
                used.add(choice)
                nid = int(night[choice])
                used_nights[nid] = used_nights.get(nid, 0) + 1
                if len(picks) >= n_target:
                    return np.asarray(picks, dtype=np.int64)
    return np.asarray(picks, dtype=np.int64)


def fit_ccd_tan_wcs_header(x: np.ndarray, y: np.ndarray, ra: np.ndarray, dec: np.ndarray):
    """Fit an exact linear TAN WCS FITS header for one MegaCam CCD from its reserve stars."""
    ra0 = float(np.median(ra))
    dec0 = float(np.median(dec))
    cosd = np.cos(np.radians(dec0))
    # Gnomonic tangent-plane offsets [deg]
    dra = ((ra - ra0 + 180.0) % 360.0 - 180.0) * cosd
    ddec = dec - dec0
    xc = float(np.median(x))
    yc = float(np.median(y))
    A = np.column_stack([x - xc, y - yc, np.ones_like(x)])
    c_ra, *_ = np.linalg.lstsq(A, dra, rcond=None)
    c_dec, *_ = np.linalg.lstsq(A, ddec, rcond=None)

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [xc, yc]
    w.wcs.crval = [ra0 + float(c_ra[2]) / max(cosd, 1e-6), dec0 + float(c_dec[2])]
    w.wcs.cd = np.array([[float(c_ra[0]), float(c_ra[1])], [float(c_dec[0]), float(c_dec[1])]], dtype=np.float64)
    return w.to_header()


def _eval_atm_only_exposure(args: tuple) -> tuple[int, float, float]:
    """Evaluate atmosphere-only PhysicalPsfField (j_dome=0, atm_scale=1.0) at 5 focal-plane points."""
    ei, ra0, dec0, dimm, mass, am, alt, az, wspd, wdir = args
    atm = AtmosphereConfig(
        airmass=am,
        alt_deg=alt,
        az_deg=az,
        dimm_seeing_arcsec=dimm,
        mass_seeing_arcsec=mass,
        wind_speed_mps=wspd,
        wind_dir_deg=wdir,
        exptime_s=60.0,
    )
    cfg = PhysicalPsfConfig(
        ra0_deg=ra0,
        dec0_deg=dec0,
        atmosphere=atm,
        optics=OpticsConfig(night_state=(0.0, 0.0, 0.0)),
        j_dome=0.0,
        n_photons=N_PHOTONS_PROBE,
        stamp_size=STAMP_SIZE,
        seed=int(ei) + 11,
    )
    pf = PhysicalPsfField(cfg)
    offsets = [(0.0, 0.0), (0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)]
    ts, es = [], []
    cosd = max(np.cos(np.radians(dec0)), 0.1)
    for k, (du, dv) in enumerate(offsets):
        st = pf.eval(
            ra0 + du / cosd, dec0 + dv,
            exp_id=int(ei), ccd_id=k, band="cfis_megacam_r", color=1.0,
            render_mode=RenderMode.CENTRED,
        )
        m = hsm_moments_pix(st.image, cfg.site.pixel_scale_arcsec)
        if m is not None:
            ts.append(m[2])
            es.append(np.hypot(m[0], m[1]))
    return int(ei), float(np.median(ts)), float(np.sqrt(np.mean(np.square(es))))


def _eval_gridded_exposure(args: tuple) -> dict[str, object]:
    """Build out-of-sample calibrated GriddedPsfField for one exposure and evaluate on all its stars."""
    (
        ei,
        exp_name,
        ra0,
        dec0,
        dimm,
        mass,
        am,
        alt,
        az,
        domeaz,
        wspd,
        wdir,
        fold_model_dict,
        const_fwhm_dome,
        star_ccd,
        star_x,
        star_y,
        star_ra,
        star_dec,
        star_T,
        star_e1,
        star_e2,
        star_Tp,
        star_p1,
        star_p2,
        star_q1,
        star_q2,
        star_dT,
        tpl_dT_pred,
        tpl_e1_pred,
        tpl_e2_pred,
    ) = args

    dome_model = DomeSeeingModel.from_dict(fold_model_dict)

    # First evaluate constant-dome baseline (atm_scale=1.0, fixed fwhm_dome) at 5 points, then free screens
    cfg_const = PhysicalPsfConfig(
        ra0_deg=ra0,
        dec0_deg=dec0,
        atmosphere=AtmosphereConfig(
            airmass=am, alt_deg=alt, az_deg=az,
            dimm_seeing_arcsec=dimm, mass_seeing_arcsec=mass,
            wind_speed_mps=wspd, wind_dir_deg=wdir, exptime_s=60.0,
        ),
        optics=OpticsConfig(night_state=dome_model.night_state),
        j_dome=cn2_from_seeing(float(const_fwhm_dome)),
        n_photons=N_PHOTONS_PROBE,
        stamp_size=STAMP_SIZE,
        seed=int(ei) + 101,
    )
    pf_const = PhysicalPsfField(cfg_const)
    cosd = max(np.cos(np.radians(dec0)), 0.1)
    const_Ts = []
    for k, (du, dv) in enumerate([(0.0, 0.0), (0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)]):
        st = pf_const.eval(ra0 + du / cosd, dec0 + dv, exp_id=int(ei), ccd_id=k, band="cfis_megacam_r", color=1.0, render_mode=RenderMode.CENTRED)
        m = hsm_moments_pix(st.image, cfg_const.site.pixel_scale_arcsec)
        if m is not None:
            const_Ts.append(m[2])
    sim_T_const_dome = float(np.median(const_Ts))
    del pf_const

    cfg_cond = build_conditioned_physical_psf_config(
        ra0,
        dec0,
        dimm_arcsec=dimm,
        mass_arcsec=mass,
        airmass=am,
        alt_deg=alt,
        az_deg=az,
        dome_model=dome_model,
        wind_speed_mps=wspd,
        wind_dir_deg=wdir,
        exptime_s=60.0,
        n_photons=N_PHOTONS_GRID,
        stamp_size=STAMP_SIZE,
        seed=int(ei) + 101,
    )
    pf_cond = PhysicalPsfField(cfg_cond)

    # Fit per-CCD linear TAN WCS from the exposure's reserve stars (need >= 6 stars per CCD)
    ccd_headers = {}
    uniq_ccds = np.unique(star_ccd)
    for c in uniq_ccds:
        m_c = star_ccd == c
        if int(m_c.sum()) >= 6:
            ccd_headers[int(c)] = fit_ccd_tan_wcs_header(star_x[m_c], star_y[m_c], star_ra[m_c], star_dec[m_c])

    # Render GriddedPsfField across all CCDs in this exposure
    grids_ccd = render_physical_psf_grid(
        pf_cond, ccd_headers, exp_id=int(ei), nx_grid=NX_GRID, ny_grid=NY_GRID, color=1.0
    )
    gfield = GriddedPsfField(
        {(int(ei), cid): g for cid, g in grids_ccd.items()},
        pixel_scale=cfg_cond.site.pixel_scale_arcsec,
    )

    # Stream GriddedPsfField on every reserve star in this exposure
    n_s = len(star_ccd)
    sim_T = np.full(n_s, np.nan, dtype=np.float64)
    sim_e1 = np.full(n_s, np.nan, dtype=np.float64)
    sim_e2 = np.full(n_s, np.nan, dtype=np.float64)
    for cid in ccd_headers:
        idx = np.flatnonzero(star_ccd == cid)
        stamps = gfield.eval_at_pixels(star_x[idx], star_y[idx], exp_id=int(ei), ccd_id=cid)
        for k, ii in enumerate(idx):
            mom = hsm_moments_pix(stamps[k], cfg_cond.site.pixel_scale_arcsec)
            if mom is not None:
                sim_e1[ii], sim_e2[ii], sim_T[ii] = mom

    ok = np.isfinite(sim_T) & np.isfinite(sim_e1) & np.isfinite(sim_e2) & (sim_T > 0.0)
    # Apply Delta Burst 4/5 static focal-plane template on top of GriddedPsfField size & ellipticity
    sim_T_tpl = apply_size_only_template(sim_T, tpl_dT_pred)
    sim_e1_tpl = sim_e1 + tpl_e1_pred
    sim_e2_tpl = sim_e2 + tpl_e2_pred

    # Exposure-level summaries
    real_T_med = float(np.median(star_T[ok]))
    sim_T_med = float(np.median(sim_T[ok]))
    sim_T_tpl_med = float(np.median(sim_T_tpl[ok]))

    de1_grid = star_e1[ok] - sim_e1[ok]
    de2_grid = star_e2[ok] - sim_e2[ok]
    de1_tpl = star_e1[ok] - sim_e1_tpl[ok]
    de2_tpl = star_e2[ok] - sim_e2_tpl[ok]

    # Also evaluate PSFEx + Delta Burst 4 size-only static template on the exact same stars
    Tp_corr = apply_size_only_template(star_Tp[ok], tpl_dT_pred[ok])
    dT_psfex_corr = (star_T[ok] - Tp_corr) / star_T[ok]

    return {
        "exp_idx": int(ei),
        "exp_name": str(exp_name),
        "dimm_arcsec": float(dimm),
        "mass_arcsec": float(mass),
        "airmass": float(am),
        "zenith_deg": float(90.0 - alt),
        "domeaz_deg": float(np.mod(domeaz, 360.0)),
        "n_stars_eval": int(ok.sum()),
        "n_ccds_eval": int(len(ccd_headers)),
        "fwhm_dome_pred_arcsec": float(predict_dome_seeing_fwhm(dimm, am, dome_model)),
        "real_T_med": real_T_med,
        "sim_T_const_dome": sim_T_const_dome,
        "sim_T_cond_grid": sim_T_med,
        "sim_T_cond_grid_tpl": sim_T_tpl_med,
        "ratio_T_const_dome": float(sim_T_const_dome / real_T_med),
        "ratio_T_cond_grid": float(sim_T_med / real_T_med),
        "ratio_T_cond_grid_tpl": float(sim_T_tpl_med / real_T_med),
        "real_e_rms": float(np.sqrt(np.mean(star_e1[ok] ** 2 + star_e2[ok] ** 2))),
        "sim_e_rms": float(np.sqrt(np.mean(sim_e1[ok] ** 2 + sim_e2[ok] ** 2))),
        "resid_e_rms_grid": float(np.sqrt(np.mean(de1_grid**2 + de2_grid**2))),
        "resid_e_rms_grid_tpl": float(np.sqrt(np.mean(de1_tpl**2 + de2_tpl**2))),
        "resid_e_rms_psfex": float(np.sqrt(np.mean(star_q1[ok] ** 2 + star_q2[ok] ** 2))),
        # Per-star arrays for multi-exposure Rowe rho_1..rho_5
        "ra": star_ra[ok].astype(np.float64),
        "dec": star_dec[ok].astype(np.float64),
        "p1_psfex": star_p1[ok].astype(np.float64),
        "p2_psfex": star_p2[ok].astype(np.float64),
        "q1_psfex": star_q1[ok].astype(np.float64),
        "q2_psfex": star_q2[ok].astype(np.float64),
        "dT_psfex": star_dT[ok].astype(np.float64),
        "dT_psfex_corr": dT_psfex_corr.astype(np.float64),
        "p1_grid": sim_e1[ok].astype(np.float64),
        "p2_grid": sim_e2[ok].astype(np.float64),
        "r1_grid": de1_grid.astype(np.float64),
        "r2_grid": de2_grid.astype(np.float64),
        "dT_grid": ((star_T[ok] - sim_T[ok]) / star_T[ok]).astype(np.float64),
        "p1_grid_tpl": sim_e1_tpl[ok].astype(np.float64),
        "p2_grid_tpl": sim_e2_tpl[ok].astype(np.float64),
        "r1_grid_tpl": de1_tpl.astype(np.float64),
        "r2_grid_tpl": de2_tpl.astype(np.float64),
        "dT_grid_tpl": ((star_T[ok] - sim_T_tpl[ok]) / star_T[ok]).astype(np.float64),
    }


def compute_rowe_stats(
    ra: np.ndarray,
    dec: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    dT: np.ndarray,
    *,
    nbins: int = 8,
    min_sep: float = 1.0,
    max_sep: float = 60.0,
    npatch: int = 20,
) -> dict[str, object]:
    """Compute Rowe rho_1..rho_5 on 1'-60' scales across the 60-exposure star sample."""
    q1 = p1 * dT
    q2 = p2 * dT
    cat_p = treecorr.Catalog(ra=ra, dec=dec, g1=p1, g2=p2, ra_units="deg", dec_units="deg", npatch=npatch)
    centers = cat_p.patch_centers
    cat_r = treecorr.Catalog(ra=ra, dec=dec, g1=r1, g2=r2, ra_units="deg", dec_units="deg", patch_centers=centers)
    cat_q = treecorr.Catalog(ra=ra, dec=dec, g1=q1, g2=q2, ra_units="deg", dec_units="deg", patch_centers=centers)

    kw = dict(min_sep=min_sep, max_sep=max_sep, nbins=nbins, sep_units="arcmin", bin_slop=0.1, var_method="jackknife")
    out: dict[str, object] = {"n_stars": int(len(ra))}
    for name, c1, c2 in [
        ("rho1", cat_r, cat_r),
        ("rho2", cat_p, cat_r),
        ("rho3", cat_q, cat_q),
        ("rho4", cat_r, cat_q),
        ("rho5", cat_p, cat_q),
    ]:
        gg = treecorr.GGCorrelation(**kw)
        if c1 is c2:
            gg.process(c1)
        else:
            gg.process(c1, c2)
        if "theta_arcmin" not in out:
            out["theta_arcmin"] = gg.meanr.tolist()
        out[name] = gg.xip.tolist()
        out[f"{name}_err"] = np.sqrt(np.maximum(gg.varxip, 0.0)).tolist()
    return out


def build_mock_unions_cosmic_shear_forecast(theta_arcmin: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly mock UNIONS 5,000 deg^2 cosmic-shear xi_+(theta), dxi_+/dS8, and covariance."""
    th = np.asarray(theta_arcmin, dtype=np.float64)
    s8_fid = 0.81
    xi_plus = 1.4e-4 * (th / 1.0) ** (-0.78) * np.exp(-th / 180.0)
    dxi_dS8 = 2.0 * xi_plus / s8_fid
    area_arcmin2 = 5000.0 * 3600.0
    n_eff = 6.5
    sigma_e = 0.27
    dln_th = np.log(float(np.max(th)) / float(np.min(th))) / max(len(th) - 1, 1)
    th_lo = th * np.exp(-0.5 * dln_th)
    th_hi = th * np.exp(+0.5 * dln_th)
    annulus_area = np.pi * (th_hi**2 - th_lo**2)
    n_pairs = 0.5 * area_arcmin2 * (n_eff**2) * annulus_area
    var_shape = (2.0 * sigma_e**4) / np.maximum(n_pairs, 1.0)
    f_sky = 5000.0 / 41252.96
    ell_eff = 180.0 * 60.0 / th
    d_ell = ell_eff * dln_th
    n_modes = np.maximum(2.0 * f_sky * ell_eff * d_ell, 10.0)
    var_cv = (2.0 / n_modes) * (xi_plus**2)
    idx = np.arange(len(th))
    corr = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 1.2)
    cov = np.diag(var_shape) + np.outer(np.sqrt(var_cv), np.sqrt(var_cv)) * corr
    return xi_plus, dxi_dS8, cov


def main() -> None:
    t0 = time.perf_counter()
    log("Loading real MegaCam reserve stars and CFHT telemetry...")
    stars = np.load(STARS_PATH)
    meta_npz = np.load(META_PATH)
    meta = {k: meta_npz[k] for k in meta_npz.files}

    picks = select_stratified_exposures(meta, N_EXPOSURES)
    pick_nights = meta["night"][picks].astype(np.int64)
    log(
        f"Selected {len(picks)} stratified real exposures across {len(np.unique(pick_nights))} distinct nights: "
        f"DIMM=[{meta['dimm'][picks].min():.2f}, {meta['dimm'][picks].max():.2f}]\", "
        f"airmass=[{meta['AIRMASS'][picks].min():.2f}, {meta['AIRMASS'][picks].max():.2f}], "
        f"DOMEAZ=[{np.mod(meta['DOMEAZ'][picks], 360).min():.0f}, {np.mod(meta['DOMEAZ'][picks], 360).max():.0f}] deg"
    )

    # Fit Delta Burst 4/5 static focal-plane template strictly OUT-OF-SAMPLE (excluding all nights in our 60 exposures!)
    exp_all = stars["exp"].astype(np.int64)
    ccd_all = stars["ccd"].astype(np.int64)
    x_all = stars["x"].astype(np.float64)
    y_all = stars["y"].astype(np.float64)
    ra_all = stars["ra"].astype(np.float64)
    dec_all = stars["dec"].astype(np.float64)
    p1_all = stars["p1"].astype(np.float64)
    p2_all = stars["p2"].astype(np.float64)
    q1_all = stars["q1"].astype(np.float64)
    q2_all = stars["q2"].astype(np.float64)
    dT_all = stars["dT"].astype(np.float64)
    Tp_all = stars["Tp"].astype(np.float64)
    night_all = meta["night"].astype(np.int64)[exp_all]

    good_all = (
        np.isfinite(x_all) & np.isfinite(y_all) & np.isfinite(dT_all) & np.isfinite(Tp_all)
        & np.isfinite(p1_all) & np.isfinite(p2_all) & np.isfinite(q1_all) & np.isfinite(q2_all)
        & (ccd_all >= 0) & (ccd_all < 40) & (np.abs(dT_all) < 0.25)
        & (np.abs(q1_all) < 0.2) & (np.abs(q2_all) < 0.2) & (Tp_all > 0.02)
    )
    train_tpl_mask = good_all & (~np.isin(night_all, np.unique(pick_nights)))
    log(f"Fitting out-of-sample 40x8x16 static focal-plane template on {int(train_tpl_mask.sum()):,} stars (excluding 60-exp nights)...")
    Y_tpl = np.column_stack([q1_all[train_tpl_mask], q2_all[train_tpl_mask], dT_all[train_tpl_mask]])
    static_tpl = fit_static_ccd_template(
        ccd_all[train_tpl_mask], x_all[train_tpl_mask], y_all[train_tpl_mask], Y_tpl,
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0,
    )

    # Step 1: Evaluate atmosphere-only PhysicalPsfField across all 60 exposures in parallel
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 32)
    atm_tasks = []
    real_T_arr = np.empty(len(picks), dtype=np.float64)
    dimm_arr = np.empty(len(picks), dtype=np.float64)
    am_arr = np.empty(len(picks), dtype=np.float64)
    for k, ei in enumerate(picks):
        sel = good_all & (exp_all == ei)
        real_T_arr[k] = float(np.median(Tp_all[sel] / (1.0 - dT_all[sel])))
        dimm_arr[k] = float(meta["dimm"][ei])
        am_arr[k] = float(meta["AIRMASS"][ei])
        ws = float(meta["WINDSPED"][ei]) if np.isfinite(meta["WINDSPED"][ei]) and meta["WINDSPED"][ei] > 0 else 6.0
        wd = float(meta["WINDDIR"][ei]) if np.isfinite(meta["WINDDIR"][ei]) else 90.0
        atm_tasks.append((
            int(ei), float(meta["ra0"][ei]), float(meta["dec0"][ei]),
            float(meta["dimm"][ei]), float(meta["mass"][ei]), float(meta["AIRMASS"][ei]),
            float(meta["alt"][ei]), float(meta["az"][ei]), ws, wd,
        ))

    log(f"Step 1: Running atmosphere-only PhysicalPsfField across {len(picks)} exposures on {n_workers} workers...")
    ctx = multiprocessing.get_context("spawn")
    t_atm_map: dict[int, float] = {}
    e_atm_map: dict[int, float] = {}
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for ei, t_atm, e_atm in ex.map(_eval_atm_only_exposure, atm_tasks):
            t_atm_map[ei] = t_atm
            e_atm_map[ei] = e_atm
    t_atm_arr = np.array([t_atm_map[int(ei)] for ei in picks], dtype=np.float64)
    log(
        f"  Atmosphere-only T/T_real: median={np.median(t_atm_arr / real_T_arr):.3f}, "
        f"IQR={np.percentile(t_atm_arr / real_T_arr, 75) - np.percentile(t_atm_arr / real_T_arr, 25):.3f}, "
        f"RMS(T/T_real - 1)={np.sqrt(np.mean((t_atm_arr / real_T_arr - 1.0)**2)):.3f}"
    )

    # Step 2: Fit exposure-conditioned (DIMM, airmass, FWHM_dome) model via strict 5-fold CV grouped by night
    dome_model_full, cv_diag = fit_dome_seeing_model(
        dimm_arr, am_arr, real_T_arr, t_atm_arr, night_id=pick_nights, n_folds=5, fit_dimm2=False
    )
    log(
        f"Step 2: Fitted DomeSeeingModel (5-fold night-grouped CV): "
        f"atm_scale={dome_model_full.atm_scale:.3f}, FWHM_dome0={dome_model_full.fwhm_dome0_arcsec:.3f}\", "
        f"c_airmass={dome_model_full.coeff_airmass_arcsec2:+.4f} arcsec^2 | "
        f"OOF T/T_real med={cv_diag['median_ratio_oof']:.3f}, IQR={cv_diag['iqr_ratio_oof']:.3f}, "
        f"RMS={cv_diag['rms_frac_err_oof']:.3f}"
    )

    # Map each exposure to its strictly out-of-sample fold model
    uniq_nights = np.unique(pick_nights)
    fold_groups = np.array_split(uniq_nights, int(cv_diag["n_folds"]))
    exp_fold_model: list[dict[str, object]] = [{} for _ in range(len(picks))]
    exp_const_fwhm: list[float] = [0.31] * len(picks)
    for fi, fg in enumerate(fold_groups):
        test_m = np.isin(pick_nights, fg)
        train_m = ~test_m
        # Constant-dome baseline fitted strictly on train_m (no per-exposure tuning)
        t_ex_train = np.maximum(real_T_arr[train_m] - t_atm_arr[train_m], 0.005)
        fwhm_const = float(2.35482 * np.sqrt(0.5 * np.median(t_ex_train)))
        for idx in np.flatnonzero(test_m):
            exp_fold_model[idx] = cv_diag["fold_models"][fi]
            exp_const_fwhm[idx] = fwhm_const

    # Step 3: Render out-of-sample calibrated GriddedPsfField across all 60 exposures & evaluate on all stars
    log(f"Step 3: Rendering out-of-sample GriddedPsfField ({NX_GRID}x{NY_GRID}/CCD) across {len(picks)} exposures...")
    grid_tasks = []
    for k, ei in enumerate(picks):
        sel = good_all & (exp_all == ei)
        s_ccd = ccd_all[sel]
        s_x = x_all[sel]
        s_y = y_all[sel]
        s_ra = ra_all[sel]
        s_dec = dec_all[sel]
        s_Tp = Tp_all[sel]
        s_dT = dT_all[sel]
        s_T = s_Tp / (1.0 - s_dT)
        s_p1 = p1_all[sel]
        s_p2 = p2_all[sel]
        s_q1 = q1_all[sel]
        s_q2 = q2_all[sel]
        s_e1 = s_p1 + s_q1
        s_e2 = s_p2 + s_q2

        tpl_pred = eval_static_ccd_template(static_tpl, s_ccd, s_x, s_y)
        ws = float(meta["WINDSPED"][ei]) if np.isfinite(meta["WINDSPED"][ei]) and meta["WINDSPED"][ei] > 0 else 6.0
        wd = float(meta["WINDDIR"][ei]) if np.isfinite(meta["WINDDIR"][ei]) else 90.0
        grid_tasks.append((
            int(ei), str(meta["names"][ei]), float(meta["ra0"][ei]), float(meta["dec0"][ei]),
            float(meta["dimm"][ei]), float(meta["mass"][ei]), float(meta["AIRMASS"][ei]),
            float(meta["alt"][ei]), float(meta["az"][ei]), float(meta["DOMEAZ"][ei]),
            ws, wd, exp_fold_model[k], exp_const_fwhm[k],
            s_ccd, s_x, s_y, s_ra, s_dec, s_T, s_e1, s_e2,
            s_Tp, s_p1, s_p2, s_q1, s_q2, s_dT,
            tpl_pred[:, 2], tpl_pred[:, 0], tpl_pred[:, 1],
        ))

    exp_rows = []
    cat_buf: dict[str, list[np.ndarray]] = {
        k: [] for k in (
            "ra", "dec", "p1_psfex", "p2_psfex", "q1_psfex", "q2_psfex", "dT_psfex", "dT_psfex_corr",
            "p1_grid", "p2_grid", "r1_grid", "r2_grid", "dT_grid",
            "p1_grid_tpl", "p2_grid_tpl", "r1_grid_tpl", "r2_grid_tpl", "dT_grid_tpl",
        )
    }
    with ProcessPoolExecutor(max_workers=min(n_workers, 12), mp_context=ctx) as ex:
        for res in ex.map(_eval_gridded_exposure, grid_tasks):
            ei = res["exp_idx"]
            row = {k: v for k, v in res.items() if k not in cat_buf}
            row["sim_T_atm_only"] = float(t_atm_map[ei])
            row["ratio_T_atm_only"] = float(t_atm_map[ei] / row["real_T_med"])
            row["sim_e_atm_only_rms"] = float(e_atm_map[ei])
            exp_rows.append(row)
            for k in cat_buf:
                cat_buf[k].append(res[k])

    cats = {k: np.concatenate(v) for k, v in cat_buf.items()}
    log(f"Step 3 complete: evaluated GriddedPsfField on {len(cats['ra']):,} real reserve stars across {len(exp_rows)} exposures.")

    # Aggregate exposure-level distributions (strictly out-of-sample!)
    r_atm = np.array([r["ratio_T_atm_only"] for r in exp_rows])
    r_const = np.array([r["ratio_T_const_dome"] for r in exp_rows])
    r_cond = np.array([r["ratio_T_cond_grid"] for r in exp_rows])
    r_cond_tpl = np.array([r["ratio_T_cond_grid_tpl"] for r in exp_rows])
    e_real = np.array([r["real_e_rms"] for r in exp_rows])
    e_sim = np.array([r["sim_e_rms"] for r in exp_rows])
    e_res_grid = np.array([r["resid_e_rms_grid"] for r in exp_rows])
    e_res_tpl = np.array([r["resid_e_rms_grid_tpl"] for r in exp_rows])

    def _ratio_stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
            "rms_frac_err": float(np.sqrt(np.mean((arr - 1.0) ** 2))),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    # Check residual trends vs DIMM, airmass, zenith, rotator/azimuth angle
    dimm_v = np.array([r["dimm_arcsec"] for r in exp_rows])
    am_v = np.array([r["airmass"] for r in exp_rows])
    zen_v = np.array([r["zenith_deg"] for r in exp_rows])
    az_v = np.array([r["domeaz_deg"] for r in exp_rows])
    trend_corrs = {
        "atm_only_vs_dimm": float(np.corrcoef(r_atm, dimm_v)[0, 1]),
        "cond_grid_vs_dimm": float(np.corrcoef(r_cond, dimm_v)[0, 1]),
        "atm_only_vs_airmass": float(np.corrcoef(r_atm, am_v)[0, 1]),
        "cond_grid_vs_airmass": float(np.corrcoef(r_cond, am_v)[0, 1]),
        "cond_grid_vs_zenith": float(np.corrcoef(r_cond, zen_v)[0, 1]),
        "cond_grid_vs_cos_domeaz": float(np.corrcoef(r_cond, np.cos(np.radians(az_v)))[0, 1]),
        "cond_grid_vs_sin_domeaz": float(np.corrcoef(r_cond, np.sin(np.radians(az_v)))[0, 1]),
    }

    log(
        f"  T/T_real (60 exp OOF): atm_only={_ratio_stats(r_atm)['median']:.3f} (RMS={_ratio_stats(r_atm)['rms_frac_err']:.3f}) -> "
        f"const_dome={_ratio_stats(r_const)['median']:.3f} (RMS={_ratio_stats(r_const)['rms_frac_err']:.3f}) -> "
        f"cond_grid={_ratio_stats(r_cond)['median']:.3f} (RMS={_ratio_stats(r_cond)['rms_frac_err']:.3f}) -> "
        f"cond_grid+static={_ratio_stats(r_cond_tpl)['median']:.3f} (RMS={_ratio_stats(r_cond_tpl)['rms_frac_err']:.3f})"
    )
    log(
        f"  e_rms (60 exp): real={np.median(e_real):.4f}, sim_grid={np.median(e_sim):.4f}, "
        f"resid_grid={np.median(e_res_grid):.4f}, resid_grid+tpl={np.median(e_res_tpl):.4f}"
    )

    # Step 4: Multi-exposure Rowe rho_1..rho_5 + strictly mock cosmic-shear Delta S8 propagation
    log("Step 4: Computing 60-exposure Rowe rho_1..rho_5 and propagating to strictly mock Delta S8...")
    rowe_variants = {
        "raw_psfex": (cats["p1_psfex"], cats["p2_psfex"], cats["q1_psfex"], cats["q2_psfex"], cats["dT_psfex"]),
        "psfex_size_static": (cats["p1_psfex"], cats["p2_psfex"], cats["q1_psfex"], cats["q2_psfex"], cats["dT_psfex_corr"]),
        "cond_gridded_psf": (cats["p1_grid"], cats["p2_grid"], cats["r1_grid"], cats["r2_grid"], cats["dT_grid"]),
        "cond_gridded_psf_plus_static": (cats["p1_grid_tpl"], cats["p2_grid_tpl"], cats["r1_grid_tpl"], cats["r2_grid_tpl"], cats["dT_grid_tpl"]),
    }
    rowe_out = {}
    for vname, (p1, p2, r1, r2, dT) in rowe_variants.items():
        rowe_out[vname] = compute_rowe_stats(cats["ra"], cats["dec"], p1, p2, r1, r2, dT)

    th = np.asarray(rowe_out["raw_psfex"]["theta_arcmin"], dtype=np.float64)
    xi_mock, dxi_dS8, cov_xi = build_mock_unions_cosmic_shear_forecast(th)
    sig_xi = np.sqrt(np.diag(cov_xi))

    mock_s8 = {}
    for vname, rdict in rowe_out.items():
        mock_s8[vname] = {}
        for alpha in (0.01, 0.02, 0.05):
            terms = rowe_to_xi_plus_bias(
                np.asarray(rdict["rho1"]),
                np.asarray(rdict["rho2"]),
                np.asarray(rdict["rho3"]),
                np.asarray(rdict["rho4"]),
                np.asarray(rdict["rho5"]),
                alpha=alpha,
                beta=1.0,
                eta=1.0,
            )
            fish = fisher_s8_bias_from_xi(terms["total"], dxi_dS8, cov_xi)
            dxi_size = terms["rho3_term"] + terms["rho4_term"] + terms["rho5_term"]
            fish_sz = fisher_s8_bias_from_xi(dxi_size, dxi_dS8, cov_xi)
            fish["delta_S8_size"] = fish_sz["delta_S8"]
            fish["delta_S8_size_sigma"] = fish_sz["delta_S8_size_sigma"] if "delta_S8_size_sigma" in fish_sz else fish_sz["delta_S8_sigma"]
            fish["dxi_over_sigma"] = (terms["total"] / sig_xi).tolist()
            fish["dxi_size_over_sigma"] = (dxi_size / sig_xi).tolist()
            mock_s8[vname][f"alpha_{alpha:.2f}"] = fish
        f02 = mock_s8[vname]["alpha_0.02"]
        log(
            f"  Mock S8 (alpha=0.02) {vname:28s}: dS8_tot={f02['delta_S8']:+.5f} ({f02['delta_S8_sigma']:+.3f} sigma), "
            f"dS8_size={f02['delta_S8_size']:+.5f} ({f02['delta_S8_size_sigma']:+.3f} sigma)"
        )

    out = {
        "blinding_statement": "STRICTLY BLIND: 60 real UNIONS MegaCam reserve-star exposures + CFHT telemetry + strictly mock cosmic-shear covariance. Zero real galaxy data.",
        "config": {
            "n_exposures": len(exp_rows),
            "n_nights": int(len(uniq_nights)),
            "n_stars_total": int(len(cats["ra"])),
            "nx_grid": NX_GRID,
            "ny_grid": NY_GRID,
            "n_photons_grid": N_PHOTONS_GRID,
            "cv_folds": int(cv_diag["n_folds"]),
        },
        "fitted_dome_model": dome_model_full.to_dict(),
        "cv_summary": {
            "median_ratio_oof_analytic": float(cv_diag["median_ratio_oof"]),
            "iqr_ratio_oof_analytic": float(cv_diag["iqr_ratio_oof"]),
            "rms_frac_err_oof_analytic": float(cv_diag["rms_frac_err_oof"]),
            "fold_models": cv_diag["fold_models"],
        },
        "exposure_T_ratio_summary": {
            "atm_only": _ratio_stats(r_atm),
            "const_dome_oof": _ratio_stats(r_const),
            "cond_gridded_psf_oof": _ratio_stats(r_cond),
            "cond_gridded_psf_plus_static_oof": _ratio_stats(r_cond_tpl),
        },
        "exposure_e_rms_summary": {
            "real_e_rms_median": float(np.median(e_real)),
            "sim_grid_e_rms_median": float(np.median(e_sim)),
            "resid_e_rms_grid_median": float(np.median(e_res_grid)),
            "resid_e_rms_grid_plus_static_median": float(np.median(e_res_tpl)),
            "resid_e_rms_psfex_median": float(np.median([r["resid_e_rms_psfex"] for r in exp_rows])),
        },
        "telemetry_trend_correlations": trend_corrs,
        "rowe_60exp": rowe_out,
        "mock_cosmic_shear": {
            "theta_arcmin": th.tolist(),
            "xi_plus_mock": xi_mock.tolist(),
            "sigma_xi_plus_mock": sig_xi.tolist(),
            "s8_bias": mock_s8,
        },
        "exposures": exp_rows,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved Pillar 2 60-exposure dome-seeing calibration to {OUT_JSON} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
