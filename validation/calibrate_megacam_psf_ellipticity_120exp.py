#!/usr/bin/env python3
"""River 1 Wave 4 Pillar 1a: 120-Exposure MegaCam PSF Ellipticity Closure & 5-Fold Night-Grouped CV.

Decomposes the missing MegaCam PSF ellipticity variance (Wave 3 sim e_rms = 0.0308 vs real 0.0449)
into physical components — static 40-CCD focal-plane aberrations (astigmatism/coma/trefoil),
Delta Burst 5 zenith/DCR anisotropy, telemetry-conditioned wind-shake/dome flexure, and coherent
per-exposure stochastic tracking ellipticity — and validates out-of-sample GriddedPsfField closure
across 120 stratified real UNIONS MegaCam exposures (~110k reserve stars, >100 nights) with strict
5-fold night-grouped CV and ZERO per-exposure ad-hoc rescaling.

HARD BLINDING WALL: Strictly star/PSF diagnostics + mock PhysicalPsfField simulations.
Zero real galaxy data or cosmology.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import galsim
import numpy as np
from astropy.wcs import WCS

from narcissus.contracts import RenderMode
from narcissus.images.psf import (
    AtmosphereConfig,
    DomeSeeingModel,
    GriddedPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    PsfEllipticityModel,
    apply_ellipticity_shear_to_stamp,
    build_conditioned_physical_psf_config,
    decompose_megacam_psf_ellipticity,
    eval_static_ccd_template,
    fit_dome_seeing_model,
    fit_psf_ellipticity_model,
    predict_psf_ellipticity,
    render_physical_psf_grid,
    sample_tracking_ellipticity,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w4_megacam_psf_ellipticity_120exp.json")

N_EXPOSURES = 120
N_PHOTONS_PROBE = 60_000
N_PHOTONS_GRID = 40_000
STAMP_SIZE = 33
NX_GRID = 3
NY_GRID = 5
PIXEL_SCALE = 0.187


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def hsm_moments_pix(stamp: np.ndarray, pixel_scale: float = PIXEL_SCALE) -> tuple[float, float, float] | None:
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        return None
    return (
        float(res.observed_shape.g1),
        float(res.observed_shape.g2),
        float(2.0 * (res.moments_sigma * pixel_scale) ** 2),
    )


def select_stratified_exposures(meta: dict[str, np.ndarray], n_target: int = N_EXPOSURES) -> np.ndarray:
    """Select 120 real MegaCam exposures stratified across DIMM, airmass, wind speed, and azimuth."""
    dimm = meta["dimm"]
    mass = meta["mass"]
    am = meta["AIRMASS"]
    alt = meta["alt"]
    az = meta["az"]
    domeaz = meta["DOMEAZ"]
    wspd = meta["WINDSPED"]
    tmed = meta["T_med"]
    nstar = meta["nstar"]
    night = meta["night"]

    valid = (
        np.isfinite(dimm) & np.isfinite(mass) & np.isfinite(am)
        & np.isfinite(alt) & np.isfinite(az) & np.isfinite(domeaz)
        & np.isfinite(wspd) & np.isfinite(tmed) & np.isfinite(night)
        & (dimm >= 0.38) & (dimm <= 1.05)
        & (mass >= 0.12) & (mass < dimm - 0.04)
        & (am >= 1.01) & (am <= 1.72)
        & (nstar >= 500)
    )
    cand = np.flatnonzero(valid)

    # 4 DIMM x 3 airmass x 2 wind speed x 5 dome azimuth = 120 strata
    d_edges = np.quantile(dimm[cand], np.linspace(0.0, 1.0, 5))
    a_edges = np.quantile(am[cand], np.linspace(0.0, 1.0, 4))
    w_edges = np.quantile(wspd[cand], [0.0, 0.5, 1.0])
    z_edges = np.linspace(0.0, 360.0, 6)

    rng = np.random.default_rng(202612154)
    picks: list[int] = []
    used: set[int] = set()
    used_nights: dict[int, int] = {}

    for id_ in range(4):
        d_m = (dimm[cand] >= d_edges[id_]) & (dimm[cand] <= d_edges[id_ + 1] + 1e-9)
        for ia in range(3):
            a_m = (am[cand] >= a_edges[ia]) & (am[cand] <= a_edges[ia + 1] + 1e-9)
            for iw in range(2):
                w_m = (wspd[cand] >= w_edges[iw]) & (wspd[cand] <= w_edges[iw + 1] + 1e-9)
                for iz in range(5):
                    az_w = np.mod(domeaz[cand], 360.0)
                    z_m = (az_w >= z_edges[iz]) & (az_w <= z_edges[iz + 1] + 1e-9)
                    pool = [int(c) for c in cand[d_m & a_m & w_m & z_m] if int(c) not in used]
                    if not pool:
                        pool = [int(c) for c in cand[d_m & a_m] if int(c) not in used]
                    if not pool:
                        pool = [int(c) for c in cand if int(c) not in used]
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
    ra0 = float(np.median(ra))
    dec0 = float(np.median(dec))
    cosd = np.cos(np.radians(dec0))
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
        airmass=am, alt_deg=alt, az_deg=az,
        dimm_seeing_arcsec=dimm, mass_seeing_arcsec=mass,
        wind_speed_mps=wspd, wind_dir_deg=wdir, exptime_s=60.0,
    )
    cfg = PhysicalPsfConfig(
        ra0_deg=ra0, dec0_deg=dec0,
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


def _eval_closed_gridded_exposure(args: tuple) -> dict[str, object]:
    """Forward-model one held-out exposure with OOF DomeSeeingModel + OOF PsfEllipticityModel."""
    (
        ei, exp_name, ra0, dec0, dimm, mass, am, alt, az, domeaz, wspd, wdir,
        phi_zen, phi_wind, dome_model_dict,
        # OOF ellipticity model arrays & scalars for this exposure's fold
        static_grid, static_counts, n_ccds, nx_tpl, ny_tpl,
        beta_e1, beta_e2, sig_tr_1, sig_tr_2, rho_tr_12,
        # Stars in this exposure
        star_ccd, star_x, star_y, star_ra, star_dec, star_T, star_e1, star_e2,
    ) = args

    dome_model = DomeSeeingModel.from_dict(dome_model_dict)
    ell_model = PsfEllipticityModel(
        static_grid=static_grid,
        static_counts=static_counts,
        n_ccds=int(n_ccds),
        nx=int(nx_tpl),
        ny=int(ny_tpl),
        ccd_nx=2048.0,
        ccd_ny=4612.0,
        beta_e1=tuple(beta_e1),
        beta_e2=tuple(beta_e2),
        sigma_track_e1=float(sig_tr_1),
        sigma_track_e2=float(sig_tr_2),
        corr_track_e12=float(rho_tr_12),
    )

    cfg = build_conditioned_physical_psf_config(
        ra0, dec0,
        dimm_arcsec=dimm, mass_arcsec=mass, airmass=am,
        alt_deg=alt, az_deg=az, dome_model=dome_model,
        wind_speed_mps=wspd, wind_dir_deg=wdir,
        exptime_s=60.0, n_photons=N_PHOTONS_GRID, stamp_size=STAMP_SIZE,
        seed=int(ei) + 404,
    )
    pf = PhysicalPsfField(cfg)

    # Fit exact TAN WCS per CCD with >= 6 stars
    uniq_ccds = np.unique(star_ccd)
    ccd_headers: dict[int, object] = {}
    for c in uniq_ccds:
        m = star_ccd == c
        if int(np.sum(m)) >= 6:
            ccd_headers[int(c)] = fit_ccd_tan_wcs_header(star_x[m], star_y[m], star_ra[m], star_dec[m])

    # Render Wave 3 baseline GriddedPsfField (DomeSeeingModel with generic synthetic optics)
    raw_grids = render_physical_psf_grid(
        pf, ccd_headers, exp_id=int(ei), band="cfis_megacam_r",
        nx_grid=NX_GRID, ny_grid=NY_GRID, color=1.0,
    )
    gfield_w3 = GriddedPsfField({(int(ei), c): g for c, g in raw_grids.items()}, pixel_scale=PIXEL_SCALE)

    # For Wave 4 closed GriddedPsfField, zero out generic synthetic astigmatism/night_state
    # in PhysicalPsfField so we do NOT double-count static optics when applying the empirical
    # OOF 40-CCD PsfEllipticityModel (atmosphere + dome + defocus come from PhysicalPsfField;
    # real 40-CCD static optics + zenith/DCR + wind/tracking come from PsfEllipticityModel).
    dome_no_syn_opt = DomeSeeingModel(
        atm_scale=dome_model.atm_scale,
        t_dome0_arcsec2=dome_model.t_dome0_arcsec2,
        coeff_airmass_arcsec2=dome_model.coeff_airmass_arcsec2,
        coeff_dimm2_arcsec2=dome_model.coeff_dimm2_arcsec2,
        dimm_ref_arcsec=dome_model.dimm_ref_arcsec,
        fwhm_dome_min_arcsec=dome_model.fwhm_dome_min_arcsec,
        astig_field=0.0,
        astig_const=(0.0, 0.0),
        defocus_curv=dome_model.defocus_curv,
        night_state=(0.0, 0.0, 0.0),
    )
    cfg_atm_dome = build_conditioned_physical_psf_config(
        ra0, dec0,
        dimm_arcsec=dimm, mass_arcsec=mass, airmass=am,
        alt_deg=alt, az_deg=az, dome_model=dome_no_syn_opt,
        wind_speed_mps=wspd, wind_dir_deg=wdir,
        exptime_s=60.0, n_photons=N_PHOTONS_GRID, stamp_size=STAMP_SIZE,
        seed=int(ei) + 404,
    )
    pf_atm_dome = PhysicalPsfField(cfg_atm_dome)
    base_grids_w4 = render_physical_psf_grid(
        pf_atm_dome, ccd_headers, exp_id=int(ei), band="cfis_megacam_r",
        nx_grid=NX_GRID, ny_grid=NY_GRID, color=1.0,
    )

    # Apply OOF deterministic (static 40-CCD FP + zenith/DCR + wind/dome)
    # + ONE calibrated coherent stochastic tracking draw per exposure (zero per-exposure tuning!)
    rng_tr = np.random.default_rng(int(ei) * 1009 + 777)
    tr_e1_arr, tr_e2_arr = sample_tracking_ellipticity(ell_model, 1, rng_tr)
    tr_e1, tr_e2 = float(tr_e1_arr[0]), float(tr_e2_arr[0])

    xg = np.linspace(1.0, 2048.0, NX_GRID)
    yg = np.linspace(1.0, 4612.0, NY_GRID)
    closed_grids: dict[tuple[int, int], np.ndarray] = {}
    det_only_grids: dict[tuple[int, int], np.ndarray] = {}
    for c, g in base_grids_w4.items():
        g_closed = np.empty_like(g)
        g_det = np.empty_like(g)
        for iy, y1 in enumerate(yg):
            for ix, x1 in enumerate(xg):
                p1, p2 = predict_psf_ellipticity(
                    np.array([c], dtype=np.int64),
                    np.array([x1], dtype=np.float64),
                    np.array([y1], dtype=np.float64),
                    airmass=np.array([am]),
                    phi_zen_rad=np.array([phi_zen]),
                    wind_speed_mps=np.array([wspd]),
                    phi_wind_rad=np.array([phi_wind]),
                    dome_az_deg=np.array([domeaz]),
                    model=ell_model,
                )
                de1_det, de2_det = float(p1[0]), float(p2[0])
                g_det[iy, ix] = apply_ellipticity_shear_to_stamp(
                    g[iy, ix], de1_det, de2_det, pixel_scale=PIXEL_SCALE
                ).astype(np.float32)
                g_closed[iy, ix] = apply_ellipticity_shear_to_stamp(
                    g[iy, ix], de1_det + tr_e1, de2_det + tr_e2, pixel_scale=PIXEL_SCALE
                ).astype(np.float32)
        det_only_grids[(int(ei), c)] = g_det
        closed_grids[(int(ei), c)] = g_closed

    gfield_det = GriddedPsfField(det_only_grids, pixel_scale=PIXEL_SCALE)
    gfield_w4 = GriddedPsfField(closed_grids, pixel_scale=PIXEL_SCALE)

    # Evaluate HSM moments at every reserve star
    t_w3, e1_w3, e2_w3 = [], [], []
    t_det, e1_det, e2_det = [], [], []
    t_w4, e1_w4, e2_w4 = [], [], []
    real_T_ok, real_e1_ok, real_e2_ok = [], [], []

    for c in ccd_headers:
        m = star_ccd == c
        xs, ys = star_x[m], star_y[m]
        st_w3 = gfield_w3.eval_at_pixels(xs, ys, exp_id=int(ei), ccd_id=c)
        st_det = gfield_det.eval_at_pixels(xs, ys, exp_id=int(ei), ccd_id=c)
        st_w4 = gfield_w4.eval_at_pixels(xs, ys, exp_id=int(ei), ccd_id=c)
        rt, re1, re2 = star_T[m], star_e1[m], star_e2[m]
        for j in range(len(xs)):
            mw3 = hsm_moments_pix(st_w3[j], PIXEL_SCALE)
            mdet = hsm_moments_pix(st_det[j], PIXEL_SCALE)
            mw4 = hsm_moments_pix(st_w4[j], PIXEL_SCALE)
            if mw3 is not None and mdet is not None and mw4 is not None:
                e1_w3.append(mw3[0]); e2_w3.append(mw3[1]); t_w3.append(mw3[2])
                e1_det.append(mdet[0]); e2_det.append(mdet[1]); t_det.append(mdet[2])
                e1_w4.append(mw4[0]); e2_w4.append(mw4[1]); t_w4.append(mw4[2])
                real_T_ok.append(float(rt[j])); real_e1_ok.append(float(re1[j])); real_e2_ok.append(float(re2[j]))

    t_w3a = np.asarray(t_w3); e1_w3a = np.asarray(e1_w3); e2_w3a = np.asarray(e2_w3)
    t_deta = np.asarray(t_det); e1_deta = np.asarray(e1_det); e2_deta = np.asarray(e2_det)
    t_w4a = np.asarray(t_w4); e1_w4a = np.asarray(e1_w4); e2_w4a = np.asarray(e2_w4)
    rTa = np.asarray(real_T_ok); re1a = np.asarray(real_e1_ok); re2a = np.asarray(real_e2_ok)

    return {
        "exp_idx": int(ei),
        "exp_name": str(exp_name),
        "n_stars": int(len(rTa)),
        "dimm": float(dimm),
        "airmass": float(am),
        "wind_speed": float(wspd),
        "real_T_med": float(np.median(rTa)),
        "w3_T_med": float(np.median(t_w3a)),
        "w4_T_med": float(np.median(t_w4a)),
        "real_e_rms": float(np.sqrt(np.mean(re1a**2 + re2a**2))),
        "w3_e_rms": float(np.sqrt(np.mean(e1_w3a**2 + e2_w3a**2))),
        "det_e_rms": float(np.sqrt(np.mean(e1_deta**2 + e2_deta**2))),
        "w4_e_rms": float(np.sqrt(np.mean(e1_w4a**2 + e2_w4a**2))),
        "real_e1_mean": float(np.mean(re1a)),
        "real_e2_mean": float(np.mean(re2a)),
        "w4_e1_mean": float(np.mean(e1_w4a)),
        "w4_e2_mean": float(np.mean(e2_w4a)),
        "sum_re1_sq": float(np.sum(re1a**2)),
        "sum_re2_sq": float(np.sum(re2a**2)),
        "sum_w3_e1_sq": float(np.sum(e1_w3a**2)),
        "sum_w3_e2_sq": float(np.sum(e2_w3a**2)),
        "sum_det_e1_sq": float(np.sum(e1_deta**2)),
        "sum_det_e2_sq": float(np.sum(e2_deta**2)),
        "sum_w4_e1_sq": float(np.sum(e1_w4a**2)),
        "sum_w4_e2_sq": float(np.sum(e2_w4a**2)),
        "sum_re1_det1": float(np.sum(re1a * e1_deta)),
        "sum_re2_det2": float(np.sum(re2a * e2_deta)),
        "sum_re1_w3e1": float(np.sum(re1a * e1_w3a)),
        "sum_re2_w3e2": float(np.sum(re2a * e2_w3a)),
    }


def main() -> None:
    t0 = time.time()
    n_workers = min(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")), 32)
    log(f"Starting River 1 Wave 4 Pillar 1a (120-exp PSF ellipticity closure, {n_workers} workers)")

    meta_npz = np.load(META_PATH)
    meta = {k: meta_npz[k] for k in meta_npz.files}
    stars_npz = np.load(STARS_PATH)

    picks = select_stratified_exposures(meta, N_EXPOSURES)
    uniq_nights = np.unique(meta["night"][picks])
    log(f"Selected {len(picks)} stratified exposures across {len(uniq_nights)} distinct nights")

    # Load stars for selected 120 exposures (and compute full-survey 16,872-exp variance decomposition!)
    all_exp = stars_npz["exp"].astype(np.int64)
    all_ccd = stars_npz["ccd"].astype(np.int64)
    all_x = stars_npz["x"].astype(np.float64)
    all_y = stars_npz["y"].astype(np.float64)
    all_p1 = stars_npz["p1"].astype(np.float64)
    all_p2 = stars_npz["p2"].astype(np.float64)
    all_q1 = stars_npz["q1"].astype(np.float64)
    all_q2 = stars_npz["q2"].astype(np.float64)
    all_Tp = stars_npz["Tp"].astype(np.float64)
    all_dT = stars_npz["dT"].astype(np.float64)
    all_ra = stars_npz["ra"].astype(np.float64)
    all_dec = stars_npz["dec"].astype(np.float64)

    # True star ellipticity = p + q; true star size T = Tp / (1 - dT)
    all_e1 = all_p1 + all_q1
    all_e2 = all_p2 + all_q2
    all_T = all_Tp / np.maximum(1.0 - all_dT, 0.2)

    good_all = (
        np.isfinite(all_e1) & np.isfinite(all_e2) & np.isfinite(all_T)
        & np.isfinite(all_x) & np.isfinite(all_y)
        & (all_ccd >= 0) & (all_ccd < 40)
        & (np.abs(all_e1) < 0.25) & (np.abs(all_e2) < 0.25)
        & (all_T > 0.02) & (all_T < 2.0)
    )

    # Full 16,872-exposure survey empirical variance decomposition (strictly 5-fold night-grouped CV)
    log("Fitting 5-fold night-grouped PsfEllipticityModel on full 16,872-exp survey for benchmark...")
    all_night = meta["night"].astype(np.int64)[all_exp[good_all]]
    full_survey_model, full_survey_cv, _, _ = fit_psf_ellipticity_model(
        all_exp[good_all], all_night, all_ccd[good_all], all_x[good_all], all_y[good_all],
        all_e1[good_all], all_e2[good_all],
        exp_airmass=meta["AIRMASS"],
        exp_phi_zen=meta["phi_zen"],
        exp_wind_speed=meta["WINDSPED"],
        exp_phi_wind=meta["phi_wind"],
        exp_dome_az=meta["DOMEAZ"],
        n_folds=5, n_ccds=40, nx=4, ny=8, shrink_n0=20.0, ridge=1.0,
    )
    full_decomp = decompose_megacam_psf_ellipticity(
        all_exp[good_all], all_ccd[good_all], all_x[good_all], all_y[good_all],
        all_e1[good_all], all_e2[good_all],
        exp_airmass=meta["AIRMASS"], exp_phi_zen=meta["phi_zen"],
        exp_wind_speed=meta["WINDSPED"], exp_phi_wind=meta["phi_wind"], exp_dome_az=meta["DOMEAZ"],
        model=full_survey_model,
    )
    log(
        f"Full-survey ({full_decomp['n_exposures']} exp, {full_decomp['n_stars']} stars): "
        f"e_rms={full_decomp['e_rms_total']:.4f}, static_fp={full_decomp['e_rms_static_fp']:.4f} "
        f"({100*full_decomp['frac_var_static_fp']:.1f}%), zen_dcr={full_decomp['e_rms_zenith_dcr']:.4f} "
        f"({100*full_decomp['frac_var_zenith_dcr']:.2f}%), wind_tel={full_decomp['e_rms_wind_telemetry']:.4f} "
        f"({100*full_decomp['frac_var_wind_telemetry']:.2f}%), coh_track={full_decomp['e_rms_coherent_tracking_resid']:.4f} "
        f"({100*full_decomp['frac_var_coherent_tracking_resid']:.1f}%), intra={full_decomp['e_rms_intra_exposure_atm_opt']:.4f} "
        f"({100*full_decomp['frac_var_intra_exposure_atm_opt']:.1f}%)"
    )

    # Subset to our 120 stratified exposures
    sel120 = good_all & np.isin(all_exp, picks)
    s_exp = all_exp[sel120]
    s_ccd = all_ccd[sel120]
    s_x = all_x[sel120]
    s_y = all_y[sel120]
    s_ra = all_ra[sel120]
    s_dec = all_dec[sel120]
    s_T = all_T[sel120]
    s_e1 = all_e1[sel120]
    s_e2 = all_e2[sel120]
    s_night = meta["night"].astype(np.int64)[s_exp]
    log(f"120-exposure subset: {len(s_exp)} reserve stars across {len(uniq_nights)} nights")

    # Step 1: Fit 5-fold night-grouped PsfEllipticityModel strictly on the 120 exposures
    ell120_model, ell120_cv, ell120_fold_models, star_fold_id = fit_psf_ellipticity_model(
        s_exp, s_night, s_ccd, s_x, s_y, s_e1, s_e2,
        exp_airmass=meta["AIRMASS"], exp_phi_zen=meta["phi_zen"],
        exp_wind_speed=meta["WINDSPED"], exp_phi_wind=meta["phi_wind"], exp_dome_az=meta["DOMEAZ"],
        n_folds=5, n_ccds=40, nx=4, ny=8, shrink_n0=15.0, ridge=1.0,
    )
    decomp120 = decompose_megacam_psf_ellipticity(
        s_exp, s_ccd, s_x, s_y, s_e1, s_e2,
        exp_airmass=meta["AIRMASS"], exp_phi_zen=meta["phi_zen"],
        exp_wind_speed=meta["WINDSPED"], exp_phi_wind=meta["phi_wind"], exp_dome_az=meta["DOMEAZ"],
        model=ell120_model,
    )
    log(
        f"120-exp OOF CV: e_rms_real={ell120_cv['e_rms_real']:.4f}, "
        f"oof_R2_static={ell120_cv['oof_r2_static_only']:.3f}, "
        f"oof_R2_full={ell120_cv['oof_r2_full_deterministic']:.3f}, "
        f"oof_corr=(e1:{ell120_cv['oof_corr_e1']:.3f}, e2:{ell120_cv['oof_corr_e2']:.3f}), "
        f"sigma_track=({ell120_model.sigma_track_e1:.4f}, {ell120_model.sigma_track_e2:.4f})"
    )

    # Step 2: Atmosphere-only probe on 120 exposures for DomeSeeingModel 5-fold night-grouped CV
    log("Running atmosphere-only PhysicalPsfField probes on 120 exposures...")
    atm_tasks = []
    real_T_exp = np.empty(len(picks), dtype=np.float64)
    for k, ei in enumerate(picks):
        m = s_exp == ei
        real_T_exp[k] = float(np.median(s_T[m]))
        wspd = float(meta["WINDSPED"][ei]) if np.isfinite(meta["WINDSPED"][ei]) else 6.0
        wdir = float(meta["WINDDIR"][ei]) if np.isfinite(meta["WINDDIR"][ei]) else 90.0
        atm_tasks.append((
            int(ei), float(meta["ra0"][ei]), float(meta["dec0"][ei]),
            float(meta["dimm"][ei]), float(meta["mass"][ei]),
            float(meta["AIRMASS"][ei]), float(meta["alt"][ei]), float(meta["az"][ei]),
            wspd, wdir,
        ))

    ctx = multiprocessing.get_context("spawn")
    t_atm_map: dict[int, float] = {}
    e_atm_list = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for ei, t_atm, e_atm in ex.map(_eval_atm_only_exposure, atm_tasks):
            t_atm_map[ei] = t_atm
            e_atm_list.append(e_atm)

    t_atm_exp = np.array([t_atm_map[int(ei)] for ei in picks], dtype=np.float64)
    dome_model, dome_diag = fit_dome_seeing_model(
        meta["dimm"][picks], meta["AIRMASS"][picks], real_T_exp, t_atm_exp,
        night_id=meta["night"][picks], n_folds=5, fit_dimm2=False,
    )
    log(
        f"120-exp DomeSeeingModel OOF: T_atm/T_real={dome_diag['median_ratio_atm']:.3f} -> "
        f"T_pred/T_real={dome_diag['median_ratio_oof']:.3f} (RMS={dome_diag['rms_frac_err_oof']:.3f}, "
        f"atm_scale={dome_model.atm_scale:.3f}, FWHM_dome0={dome_model.fwhm_dome0_arcsec:.3f}\")"
    )

    # Map each exposure to its exact night-grouped fold (identical fold split!)
    exp_nights = meta["night"][picks].astype(np.int64)
    uniq_n = np.unique(exp_nights)
    fold_nights = np.array_split(uniq_n, min(5, len(uniq_n)))
    exp_fold_map: dict[int, int] = {}
    for fi, fn in enumerate(fold_nights):
        for ei in picks:
            if int(meta["night"][ei]) in fn:
                exp_fold_map[int(ei)] = fi

    # Step 3: Forward-model all 120 exposures with strictly OOF DomeSeeingModel + OOF PsfEllipticityModel
    log("Forward-modeling 120 exposures with OOF GriddedPsfField (Wave 3 baseline vs Wave 4 closed)...")
    grid_tasks = []
    for k, ei in enumerate(picks):
        fi = exp_fold_map[int(ei)]
        m = s_exp == ei
        fm_ell = ell120_fold_models[fi]
        fm_dome = dome_diag["fold_models"][fi]
        wspd = float(meta["WINDSPED"][ei]) if np.isfinite(meta["WINDSPED"][ei]) else 6.0
        wdir = float(meta["WINDDIR"][ei]) if np.isfinite(meta["WINDDIR"][ei]) else 90.0
        grid_tasks.append((
            int(ei), str(meta["names"][ei]),
            float(meta["ra0"][ei]), float(meta["dec0"][ei]),
            float(meta["dimm"][ei]), float(meta["mass"][ei]),
            float(meta["AIRMASS"][ei]), float(meta["alt"][ei]), float(meta["az"][ei]),
            float(meta["DOMEAZ"][ei]), wspd, wdir,
            float(meta["phi_zen"][ei]), float(meta["phi_wind"][ei]),
            fm_dome,
            fm_ell.static_grid, fm_ell.static_counts, fm_ell.n_ccds, fm_ell.nx, fm_ell.ny,
            fm_ell.beta_e1, fm_ell.beta_e2,
            fm_ell.sigma_track_e1, fm_ell.sigma_track_e2, fm_ell.corr_track_e12,
            s_ccd[m], s_x[m], s_y[m], s_ra[m], s_dec[m], s_T[m], s_e1[m], s_e2[m],
        ))

    exp_results = []
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        for i, res in enumerate(ex.map(_eval_closed_gridded_exposure, grid_tasks)):
            exp_results.append(res)
            if (i + 1) % 20 == 0 or (i + 1) == len(grid_tasks):
                log(f"  completed {i+1}/{len(grid_tasks)} exposures")

    # Aggregate global star-level OOF metrics across all 120 exposures
    n_tot = sum(r["n_stars"] for r in exp_results)
    real_e_rms = float(np.sqrt(sum(r["sum_re1_sq"] + r["sum_re2_sq"] for r in exp_results) / n_tot))
    w3_e_rms = float(np.sqrt(sum(r["sum_w3_e1_sq"] + r["sum_w3_e2_sq"] for r in exp_results) / n_tot))
    det_e_rms = float(np.sqrt(sum(r["sum_det_e1_sq"] + r["sum_det_e2_sq"] for r in exp_results) / n_tot))
    w4_e_rms = float(np.sqrt(sum(r["sum_w4_e1_sq"] + r["sum_w4_e2_sq"] for r in exp_results) / n_tot))

    real_e1_rms = float(np.sqrt(sum(r["sum_re1_sq"] for r in exp_results) / n_tot))
    real_e2_rms = float(np.sqrt(sum(r["sum_re2_sq"] for r in exp_results) / n_tot))
    w4_e1_rms = float(np.sqrt(sum(r["sum_w4_e1_sq"] for r in exp_results) / n_tot))
    w4_e2_rms = float(np.sqrt(sum(r["sum_w4_e2_sq"] for r in exp_results) / n_tot))

    # Star-level cosine alignment between real and OOF deterministic forward-model PSF ellipticity
    r_det_e1 = float(sum(r["sum_re1_det1"] for r in exp_results) / np.sqrt(
        sum(r["sum_re1_sq"] for r in exp_results) * sum(r["sum_det_e1_sq"] for r in exp_results)
    ))
    r_det_e2 = float(sum(r["sum_re2_det2"] for r in exp_results) / np.sqrt(
        sum(r["sum_re2_sq"] for r in exp_results) * sum(r["sum_det_e2_sq"] for r in exp_results)
    ))
    r_w3_e1 = float(sum(r["sum_re1_w3e1"] for r in exp_results) / np.sqrt(
        sum(r["sum_re1_sq"] for r in exp_results) * sum(r["sum_w3_e1_sq"] for r in exp_results)
    ))
    r_w3_e2 = float(sum(r["sum_re2_w3e2"] for r in exp_results) / np.sqrt(
        sum(r["sum_re2_sq"] for r in exp_results) * sum(r["sum_w3_e2_sq"] for r in exp_results)
    ))

    t_ratios_w3 = np.array([r["w3_T_med"] / r["real_T_med"] for r in exp_results])
    t_ratios_w4 = np.array([r["w4_T_med"] / r["real_T_med"] for r in exp_results])

    out = {
        "n_exposures": int(len(exp_results)),
        "n_nights": int(len(uniq_nights)),
        "n_stars_evaluated": int(n_tot),
        "runtime_s": float(time.time() - t0),
        "dome_seeing_model": dome_model.to_dict(),
        "dome_seeing_cv": {
            "median_ratio_atm": float(dome_diag["median_ratio_atm"]),
            "rms_frac_err_atm": float(dome_diag["rms_frac_err_atm"]),
            "median_ratio_oof": float(dome_diag["median_ratio_oof"]),
            "rms_frac_err_oof": float(dome_diag["rms_frac_err_oof"]),
            "iqr_ratio_oof": float(dome_diag["iqr_ratio_oof"]),
        },
        "ellipticity_model_120exp": ell120_model.to_summary_dict(),
        "ellipticity_cv_120exp": ell120_cv,
        "variance_decomposition_120exp": decomp120,
        "variance_decomposition_full_survey": full_decomp,
        "ellipticity_cv_full_survey": {
            k: v for k, v in full_survey_cv.items()
            if not isinstance(v, np.ndarray)
        },
        "forward_model_oof_closure": {
            "real_e_rms": real_e_rms,
            "w3_baseline_e_rms": w3_e_rms,
            "w4_det_only_e_rms": det_e_rms,
            "w4_closed_e_rms": w4_e_rms,
            "e_rms_ratio_w3_to_real": float(w3_e_rms / real_e_rms),
            "e_rms_ratio_w4_to_real": float(w4_e_rms / real_e_rms),
            "real_e1_rms": real_e1_rms,
            "real_e2_rms": real_e2_rms,
            "w4_e1_rms": w4_e1_rms,
            "w4_e2_rms": w4_e2_rms,
            "cosine_align_w3_e1": r_w3_e1,
            "cosine_align_w3_e2": r_w3_e2,
            "cosine_align_w4_det_e1": r_det_e1,
            "cosine_align_w4_det_e2": r_det_e2,
            "w3_T_over_Treal_median": float(np.median(t_ratios_w3)),
            "w4_T_over_Treal_median": float(np.median(t_ratios_w4)),
        },
        "per_exposure": exp_results,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(
        f"DONE in {time.time()-t0:.1f}s: real e_rms={real_e_rms:.4f}, "
        f"W3={w3_e_rms:.4f} ({w3_e_rms/real_e_rms:.3f}x), "
        f"W4_det={det_e_rms:.4f}, W4_closed={w4_e_rms:.4f} ({w4_e_rms/real_e_rms:.3f}x), "
        f"T/T_real={np.median(t_ratios_w4):.3f}, align_det=({r_det_e1:.3f}, {r_det_e2:.3f})"
    )


if __name__ == "__main__":
    main()
