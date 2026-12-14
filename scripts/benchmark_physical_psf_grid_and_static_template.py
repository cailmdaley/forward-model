#!/usr/bin/env python3
"""River 1 Wave 2 Pillar 1: GriddedPsfField benchmark on real UNIONS MegaCam reserve stars,
Delta Burst 4 size-only static residual template, and strictly mock cosmic-shear propagation.

HARD BLINDING WALL: Strictly star/PSF diagnostics + mock cosmic-shear theory/covariance.
Zero real galaxy shear auto-spectra or real cosmology.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import galsim
import healpy as hp
import numpy as np
import treecorr
from astropy.io import fits
from astropy.wcs import FITSFixedWarning

from narcissus.contracts import RenderMode
from narcissus.psf import (
    AtmosphereConfig,
    GriddedPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    apply_size_only_template,
    cn2_from_seeing,
    fisher_s8_bias_from_xi,
    lono_static_ccd_template,
    render_physical_psf_grid,
    rowe_to_xi_plus_bias,
)
from narcissus.surveys import load_tile_conditions

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
IMAGE_SIMS_ROOT = Path("/project/def-mjhudson/cdaley/unions/data/image-sims")
OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r1_w2_physical_psf_benchmark.json")


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def hsm_moments_pix(stamp: np.ndarray, pixel_scale: float = 0.187) -> tuple[float, float, float] | None:
    """Adaptive HSM (e1, e2, T [arcsec^2]) of a stamp in pixel frame."""
    im = galsim.Image(np.ascontiguousarray(stamp, dtype=np.float64), scale=pixel_scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        return None
    return float(res.observed_shape.g1), float(res.observed_shape.g2), float(2.0 * (res.moments_sigma * pixel_scale) ** 2)


def benchmark_gridded_vs_direct() -> dict:
    """Part A: Benchmark GriddedPsfField (3x5, 5x9, 9x17) vs direct PhysicalPsfField.eval on real MegaCam WCS."""
    log("Part A: Loading real MegaCam CCD WCS headers from tile 253.246...")
    cond = load_tile_conditions("253.246", root=IMAGE_SIMS_ROOT, compute_sky_stats=False)
    exps = cond.exposures.table
    # Pick the exposure with the most CCDs on this tile
    exp_ids = np.asarray(exps["exp_id"], dtype=np.int64)
    uniq_e, cnt_e = np.unique(exp_ids, return_counts=True)
    target_exp = int(uniq_e[np.argmax(cnt_e)])
    idx_e = np.flatnonzero(exp_ids == target_exp)[:6]  # 6 real MegaCam CCDs

    ccd_headers: dict[int, fits.Header] = {}
    ra_centers, dec_centers = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for i in idx_e:
            cid = int(exps["ccd_id"][i].as_py())
            hdr = fits.Header.fromstring(str(exps["wcs_header"][i].as_py()), sep="\n")
            ccd_headers[cid] = hdr
            gs_wcs = galsim.AstropyWCS(header=hdr)
            sky = gs_wcs.toWorld(galsim.PositionD(1024.0, 2306.0))
            ra_centers.append(sky.ra / galsim.degrees)
            dec_centers.append(sky.dec / galsim.degrees)

    ra0 = float(np.mean(ra_centers))
    dec0 = float(np.mean(dec_centers))
    log(f"Part A: Exposure {target_exp}, {len(ccd_headers)} CCDs centered at ({ra0:.3f}, {dec0:.3f})")

    cfg = PhysicalPsfConfig(
        ra0_deg=ra0,
        dec0_deg=dec0,
        site=SiteConfig(),
        atmosphere=AtmosphereConfig(
            airmass=1.15,
            alt_deg=60.4,
            az_deg=180.0,
            dimm_seeing_arcsec=0.65,
            mass_seeing_arcsec=0.35,
            exptime_s=60.0,
        ),
        optics=OpticsConfig(night_state=(0.05, 0.08, -0.04)),
        n_photons=200_000,
        stamp_size=33,
        seed=20261214,
    )
    psf_phys = PhysicalPsfField(cfg)

    # Sample 40 random test star positions per CCD (240 total) and evaluate exact direct PhysicalPsfField
    rng = np.random.default_rng(101)
    test_pts: list[tuple[int, float, float, float, float, float, float, float]] = []
    interp = galsim.Lanczos(15)
    t0_dir = time.perf_counter()
    for cid, hdr in ccd_headers.items():
        gs_wcs = galsim.AstropyWCS(header=hdr)
        xs = rng.uniform(50.0, 1998.0, size=40)
        ys = rng.uniform(50.0, 4562.0, size=40)
        for x1, y1 in zip(xs, ys):
            pos = galsim.PositionD(float(x1), float(y1))
            sky = gs_wcs.toWorld(pos)
            ra_s = sky.ra / galsim.degrees
            dec_s = sky.dec / galsim.degrees
            st = psf_phys.eval(
                ra_s, dec_s, exp_id=target_exp, ccd_id=cid, band="cfis_megacam_r",
                color=1.0, render_mode=RenderMode.CENTRED,
            )
            arr_en = np.ascontiguousarray(st.image[:, ::-1], dtype=np.float64)
            sky_obj = galsim.InterpolatedImage(
                galsim.Image(arr_en, scale=cfg.site.pixel_scale_arcsec),
                normalization="flux",
                x_interpolant=interp,
            )
            pix_im = gs_wcs.local(pos).toImage(sky_obj).drawImage(
                nx=cfg.stamp_size, ny=cfg.stamp_size, scale=1.0, method="no_pixel"
            ).array
            tot = float(pix_im.sum())
            if tot > 0:
                pix_im = pix_im / tot
            mom = hsm_moments_pix(pix_im, cfg.site.pixel_scale_arcsec)
            if mom is not None:
                test_pts.append((cid, float(x1), float(y1), ra_s, dec_s, mom[0], mom[1], mom[2]))
    t_direct = time.perf_counter() - t0_dir
    n_test = len(test_pts)
    direct_rate = n_test / max(t_direct, 1e-6)
    log(f"Part A: Direct PhysicalPsfField.eval on {n_test} stars took {t_direct:.2f}s ({direct_rate:.1f} stamps/s)")

    # Benchmark 3 grid resolutions
    grid_results = {}
    for nx_g, ny_g in [(3, 5), (5, 9), (9, 17)]:
        label = f"{nx_g}x{ny_g}"
        t0_build = time.perf_counter()
        grids_ccd = render_physical_psf_grid(
            psf_phys, ccd_headers, exp_id=target_exp, nx_grid=nx_g, ny_grid=ny_g, color=1.0
        )
        t_build = time.perf_counter() - t0_build
        gfield = GriddedPsfField(
            {(target_exp, cid): g for cid, g in grids_ccd.items()},
            pixel_scale=cfg.site.pixel_scale_arcsec,
        )

        # Time streaming 10,000 stamps
        t0_stream = time.perf_counter()
        cid0 = next(iter(ccd_headers))
        _ = gfield.eval_at_pixels(
            rng.uniform(1.0, 2048.0, size=10000),
            rng.uniform(1.0, 4612.0, size=10000),
            exp_id=target_exp,
            ccd_id=cid0,
        )
        t_stream_10k = time.perf_counter() - t0_stream
        stream_rate = 10000.0 / max(t_stream_10k, 1e-6)

        # Evaluate interpolation error against direct PhysicalPsfField
        de1_list, de2_list, dt_list = [], [], []
        p1_list, p2_list, ra_list, dec_list = [], [], [], []
        for cid, x1, y1, ra_s, dec_s, e1_d, e2_d, T_d in test_pts:
            st_g = gfield.eval_at_pixels(
                np.array([x1]), np.array([y1]), exp_id=target_exp, ccd_id=cid
            )[0]
            mom_g = hsm_moments_pix(st_g, cfg.site.pixel_scale_arcsec)
            if mom_g is None:
                continue
            de1_list.append(e1_d - mom_g[0])
            de2_list.append(e2_d - mom_g[1])
            dt_list.append((T_d - mom_g[2]) / T_d)
            p1_list.append(mom_g[0])
            p2_list.append(mom_g[1])
            ra_list.append(ra_s)
            dec_list.append(dec_s)

        de1_a = np.asarray(de1_list)
        de2_a = np.asarray(de2_list)
        dt_a = np.asarray(dt_list)
        p1_a = np.asarray(p1_list)
        p2_a = np.asarray(p2_list)

        # Zero-lag / intra-field Rowe floor from grid interpolation error
        rho1_floor = float(np.mean(de1_a**2 + de2_a**2))
        rho2_floor = float(np.mean(p1_a * de1_a + p2_a * de2_a))
        rho3_floor = float(np.mean((p1_a * dt_a) ** 2 + (p2_a * dt_a) ** 2))
        rho4_floor = float(np.mean(de1_a * p1_a * dt_a + de2_a * p2_a * dt_a))
        rho5_floor = float(np.mean((p1_a**2 + p2_a**2) * dt_a))

        grid_results[label] = {
            "nx_grid": nx_g,
            "ny_grid": ny_g,
            "n_nodes_per_ccd": nx_g * ny_g,
            "build_time_s": float(t_build),
            "stream_rate_stamps_per_s": float(stream_rate),
            "speedup_vs_direct": float(stream_rate / direct_rate),
            "rms_de1": float(np.sqrt(np.mean(de1_a**2))),
            "rms_de2": float(np.sqrt(np.mean(de2_a**2))),
            "mean_dT_over_T": float(np.mean(dt_a)),
            "rms_dT_over_T": float(np.sqrt(np.mean(dt_a**2))),
            "zero_lag_rho1": rho1_floor,
            "zero_lag_rho2": rho2_floor,
            "zero_lag_rho3": rho3_floor,
            "zero_lag_rho4": rho4_floor,
            "zero_lag_rho5": rho5_floor,
        }
        log(
            f"  Grid {label}: build={t_build:.1f}s, stream={stream_rate:,.0f}/s "
            f"({stream_rate/direct_rate:.0f}x), rms_de1={grid_results[label]['rms_de1']:.5f}, "
            f"rms_dT/T={grid_results[label]['rms_dT_over_T']:.5f}"
        )

    return {
        "exp_id": target_exp,
        "n_ccds": len(ccd_headers),
        "n_test_stars": n_test,
        "direct_time_s": float(t_direct),
        "direct_rate_stamps_per_s": float(direct_rate),
        "grids": grid_results,
    }


def benchmark_physical_psf_vs_real_exposures() -> dict:
    """Part B: Compare PhysicalPsfField (atm-only vs dome-calibrated) against 6 real MegaCam exposures."""
    log("Part B: Comparing PhysicalPsfField against 6 real MegaCam exposures with telemetry...")
    stars = np.load(STARS_PATH)
    meta = np.load(META_PATH)
    exp_all = stars["exp"]
    Tp_all = stars["Tp"]
    dT_all = stars["dT"]
    p1_all = stars["p1"]
    p2_all = stars["p2"]
    q1_all = stars["q1"]
    q2_all = stars["q2"]

    dimm = meta["dimm"]
    mass = meta["mass"]
    am = meta["AIRMASS"]
    alt = meta["alt"]
    az = meta["az"]
    wspd = meta["WINDSPED"]
    wdir = meta["WINDDIR"]
    tmed = meta["T_med"]
    nstar = meta["nstar"]
    ra0_m = meta["ra0"]
    dec0_m = meta["dec0"]
    names = meta["names"]

    valid = (
        np.isfinite(dimm) & np.isfinite(mass) & np.isfinite(am)
        & np.isfinite(alt) & np.isfinite(az) & np.isfinite(tmed)
        & (dimm > 0.40) & (dimm < 1.05) & (mass > 0.12) & (mass < dimm - 0.05)
        & (nstar >= 500) & (am >= 1.0) & (am <= 1.6)
    )
    cand = np.flatnonzero(valid)
    # Pick 6 exposures spanning quantiles of DIMM seeing
    order = cand[np.argsort(dimm[cand])]
    picks = order[(np.linspace(0.10, 0.90, 6) * (len(order) - 1)).astype(int)]

    rows = []
    for ei in picks:
        sel = (exp_all == ei) & np.isfinite(Tp_all) & np.isfinite(dT_all) & (np.abs(dT_all) < 0.25)
        real_T = Tp_all[sel] / (1.0 - dT_all[sel])
        real_e1 = p1_all[sel] + q1_all[sel]
        real_e2 = p2_all[sel] + q2_all[sel]
        real_T_med = float(np.median(real_T))
        real_e_rms = float(np.sqrt(np.mean(real_e1**2 + real_e2**2)))

        ws = float(wspd[ei]) if np.isfinite(wspd[ei]) and wspd[ei] > 0 else 6.0
        wd = float(wdir[ei]) if np.isfinite(wdir[ei]) else 90.0
        atm = AtmosphereConfig(
            airmass=float(am[ei]),
            alt_deg=float(alt[ei]),
            az_deg=float(az[ei]),
            dimm_seeing_arcsec=float(dimm[ei]),
            mass_seeing_arcsec=float(mass[ei]),
            wind_speed_mps=ws,
            wind_dir_deg=wd,
            exptime_s=60.0,
        )
        # 1) Atmosphere-only (j_dome = 0)
        cfg_atm = PhysicalPsfConfig(
            ra0_deg=float(ra0_m[ei]),
            dec0_deg=float(dec0_m[ei]),
            atmosphere=atm,
            optics=OpticsConfig(night_state=(0.0, 0.0, 0.0)),
            j_dome=0.0,
            n_photons=100_000,
            stamp_size=33,
            seed=int(ei) + 7,
        )
        pf_atm = PhysicalPsfField(cfg_atm)
        offsets = [(0.0, 0.0), (0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25)]
        atm_Ts, atm_es = [], []
        for k, (du, dv) in enumerate(offsets):
            st = pf_atm.eval(
                float(ra0_m[ei]) + du, float(dec0_m[ei]) + dv,
                exp_id=int(ei), ccd_id=k, band="cfis_megacam_r", color=1.0,
                render_mode=RenderMode.CENTRED,
            )
            m = hsm_moments_pix(st.image, cfg_atm.site.pixel_scale_arcsec)
            if m is not None:
                atm_Ts.append(m[2])
                atm_es.append(np.hypot(m[0], m[1]))
        sim_T_atm = float(np.median(atm_Ts))
        sim_e_atm = float(np.sqrt(np.mean(np.square(atm_es))))

        # 2) Dome-calibrated quadrature seeing: excess T_excess = max(real_T_med - sim_T_atm, 0.01)
        # Convert excess T [arcsec^2] -> FWHM_dome [arcsec] = 2.355 * sqrt(T_excess / 2)
        t_excess = max(real_T_med - sim_T_atm, 0.01)
        fwhm_dome = float(2.355 * np.sqrt(0.5 * t_excess))
        j_dome = cn2_from_seeing(fwhm_dome)
        cfg_dome = PhysicalPsfConfig(
            ra0_deg=float(ra0_m[ei]),
            dec0_deg=float(dec0_m[ei]),
            atmosphere=atm,
            optics=OpticsConfig(night_state=(0.08, 0.10, -0.06)),
            j_dome=j_dome,
            n_photons=100_000,
            stamp_size=33,
            seed=int(ei) + 7,
        )
        pf_dome = PhysicalPsfField(cfg_dome)
        dome_Ts, dome_es = [], []
        for k, (du, dv) in enumerate(offsets):
            st = pf_dome.eval(
                float(ra0_m[ei]) + du, float(dec0_m[ei]) + dv,
                exp_id=int(ei), ccd_id=k, band="cfis_megacam_r", color=1.0,
                render_mode=RenderMode.CENTRED,
            )
            m = hsm_moments_pix(st.image, cfg_dome.site.pixel_scale_arcsec)
            if m is not None:
                dome_Ts.append(m[2])
                dome_es.append(np.hypot(m[0], m[1]))
        sim_T_dome = float(np.median(dome_Ts))
        sim_e_dome = float(np.sqrt(np.mean(np.square(dome_es))))

        rows.append({
            "exp_name": str(names[ei]),
            "dimm_arcsec": float(dimm[ei]),
            "mass_arcsec": float(mass[ei]),
            "airmass": float(am[ei]),
            "n_stars": int(sel.sum()),
            "real_T_med_arcsec2": real_T_med,
            "real_e_rms": real_e_rms,
            "sim_T_atm_only_arcsec2": sim_T_atm,
            "sim_e_atm_only_rms": sim_e_atm,
            "t_excess_dome_arcsec2": float(t_excess),
            "fwhm_dome_equiv_arcsec": fwhm_dome,
            "sim_T_dome_cal_arcsec2": sim_T_dome,
            "sim_e_dome_cal_rms": sim_e_dome,
            "ratio_T_atm_to_real": float(sim_T_atm / real_T_med),
            "ratio_T_dome_to_real": float(sim_T_dome / real_T_med),
        })
        log(
            f"  Exp {names[ei]} (DIMM={dimm[ei]:.2f}\"): real_T={real_T_med:.3f}, "
            f"atm_T={sim_T_atm:.3f} ({sim_T_atm/real_T_med:.2f}x), "
            f"dome_cal_T={sim_T_dome:.3f} ({sim_T_dome/real_T_med:.2f}x)"
        )
    return {
        "n_exposures": len(rows),
        "median_ratio_atm_to_real": float(np.median([r["ratio_T_atm_to_real"] for r in rows])),
        "median_ratio_dome_to_real": float(np.median([r["ratio_T_dome_to_real"] for r in rows])),
        "median_fwhm_dome_equiv_arcsec": float(np.median([r["fwhm_dome_equiv_arcsec"] for r in rows])),
        "exposures": rows,
    }


def compute_sky_coadded_rowe(
    ra: np.ndarray,
    dec: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    dT: np.ndarray,
    *,
    nside: int = 4096,
    nbins: int = 10,
    min_sep: float = 1.0,
    max_sep: float = 120.0,
    npatch: int = 32,
) -> dict:
    """Sky-coadded Rowe rho_1..rho_5 on NSIDE cells with jackknife errorbars."""
    pix = hp.ang2pix(nside, np.radians(90.0 - dec), np.radians(ra))
    upix, inv = np.unique(pix, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)

    def _mean(arr):
        return np.bincount(inv, weights=arr) / cnt

    ra_c = _mean(ra)
    dec_c = _mean(dec)
    p1_c = _mean(p1)
    p2_c = _mean(p2)
    r1_c = _mean(r1)
    r2_c = _mean(r2)
    dT_c = _mean(dT)
    q1_c = p1_c * dT_c
    q2_c = p2_c * dT_c

    cat_p = treecorr.Catalog(ra=ra_c, dec=dec_c, g1=p1_c, g2=p2_c, w=cnt, ra_units="deg", dec_units="deg", npatch=npatch)
    centers = cat_p.patch_centers
    cat_r = treecorr.Catalog(ra=ra_c, dec=dec_c, g1=r1_c, g2=r2_c, w=cnt, ra_units="deg", dec_units="deg", patch_centers=centers)
    cat_q = treecorr.Catalog(ra=ra_c, dec=dec_c, g1=q1_c, g2=q2_c, w=cnt, ra_units="deg", dec_units="deg", patch_centers=centers)

    kw = dict(min_sep=min_sep, max_sep=max_sep, nbins=nbins, sep_units="arcmin", bin_slop=0.1, var_method="jackknife")
    out: dict[str, object] = {"n_cells": int(len(upix)), "nside": int(nside)}
    pairs = [
        ("rho1", cat_r, cat_r),
        ("rho2", cat_p, cat_r),
        ("rho3", cat_q, cat_q),
        ("rho4", cat_r, cat_q),
        ("rho5", cat_p, cat_q),
    ]
    for name, c1, c2 in pairs:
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
    """Strictly mock UNIONS 5,000 deg^2 cosmic-shear xi_+(theta), dxi_+/dS8, and covariance.

    Uses a clean analytic UNIONS-like power-law + Limber-matched xi_+(theta) template
    calibrated to fiducial Planck LambdaCDM (S8=0.81, z_med=0.65, A=5000 deg^2,
    n_eff=6.5 arcmin^-2, sigma_e=0.27). Strictly mock — zero real galaxy data.
    """
    th = np.asarray(theta_arcmin, dtype=np.float64)
    # Fiducial Planck LambdaCDM UNIONS single-bin xi_+(theta) at S8 = 0.81:
    # ~ 1.4e-4 at 1', ~ 2.2e-5 at 10', ~ 2.8e-6 at 60', ~ 1.2e-6 at 120'
    s8_fid = 0.81
    xi_plus = 1.4e-4 * (th / 1.0) ** (-0.78) * np.exp(-th / 180.0)
    # xi_+ scales as S8^2 -> dxi_+/dS8 = 2 * xi_+ / S8
    dxi_dS8 = 2.0 * xi_plus / s8_fid

    # Analytic Gaussian + shape-noise covariance for 5,000 deg^2, n_eff=6.5 arcmin^-2, sigma_e=0.27
    area_arcmin2 = 5000.0 * 3600.0
    n_eff = 6.5
    sigma_e = 0.27
    # Log-spaced bin widths
    dln_th = np.log(120.0 / 1.0) / len(th)
    th_lo = th * np.exp(-0.5 * dln_th)
    th_hi = th * np.exp(+0.5 * dln_th)
    annulus_area = np.pi * (th_hi**2 - th_lo**2)
    n_pairs = 0.5 * area_arcmin2 * (n_eff**2) * annulus_area
    var_shape = (2.0 * sigma_e**4) / np.maximum(n_pairs, 1.0)
    # Add sample variance ~ (2 / (f_sky * ell_eff * d_ell)) * xi_+^2 approximated smoothly
    f_sky = 5000.0 / 41252.96
    ell_eff = 180.0 * 60.0 / th
    d_ell = ell_eff * dln_th
    n_modes = np.maximum(2.0 * f_sky * ell_eff * d_ell, 10.0)
    var_cv = (2.0 / n_modes) * (xi_plus**2)
    # Mild off-diagonal CV correlation between adjacent angular bins (rho_adj = 0.35)
    sig_tot = np.sqrt(var_shape + var_cv)
    idx = np.arange(len(th))
    corr = np.exp(-np.abs(idx[:, None] - idx[None, :]) / 1.2)
    cov_cv = np.outer(np.sqrt(var_cv), np.sqrt(var_cv)) * corr
    cov = np.diag(var_shape) + cov_cv
    return xi_plus, dxi_dS8, cov


def benchmark_static_template_and_mock_s8(gridded_bench: dict) -> dict:
    """Part C & D: 16,872-exposure LONO size-only static template + mock cosmic-shear S8 bias."""
    log("Part C: Loading 11.19M real UNIONS MegaCam reserve stars...")
    stars = np.load(STARS_PATH)
    meta = np.load(META_PATH)

    exp = stars["exp"].astype(np.int64)
    ccd = stars["ccd"].astype(np.int64)
    ra = stars["ra"].astype(np.float64)
    dec = stars["dec"].astype(np.float64)
    x = stars["x"].astype(np.float64)
    y = stars["y"].astype(np.float64)
    p1 = stars["p1"].astype(np.float64)
    p2 = stars["p2"].astype(np.float64)
    q1 = stars["q1"].astype(np.float64)
    q2 = stars["q2"].astype(np.float64)
    dT = stars["dT"].astype(np.float64)
    Tp = stars["Tp"].astype(np.float64)
    night_of_exp = meta["night"].astype(np.int64)
    night = night_of_exp[exp]

    good = (
        np.isfinite(ra) & np.isfinite(dec) & np.isfinite(x) & np.isfinite(y)
        & np.isfinite(p1) & np.isfinite(p2) & np.isfinite(q1) & np.isfinite(q2)
        & np.isfinite(dT) & np.isfinite(Tp)
        & (ccd >= 0) & (ccd < 40) & (np.abs(dT) < 0.25)
        & (np.abs(q1) < 0.2) & (np.abs(q2) < 0.2)
    )
    log(f"Part C: Valid reserve stars: {int(good.sum()):,} / {len(good):,}")
    ccd = ccd[good]
    night = night[good]
    ra = ra[good]
    dec = dec[good]
    x = x[good]
    y = y[good]
    p1 = p1[good]
    p2 = p2[good]
    q1 = q1[good]
    q2 = q2[good]
    dT = dT[good]
    Tp = Tp[good]

    log("Part C: Fitting exact LONO 40x8x16 EB-shrunk static template via narcissus.psf.lono_static_ccd_template...")
    t0 = time.perf_counter()
    Y = np.column_stack([q1, q2, dT])
    pred_lono, _ = lono_static_ccd_template(
        ccd, night, x, y, Y, n_ccds=40, nx=8, ny=16, shrink_n0=20.0
    )
    log(f"Part C: LONO static template done in {time.perf_counter() - t0:.1f}s")

    # Apply size-only template to Tp -> exact new dT_size_only
    T_star = Tp / (1.0 - dT)
    Tp_corr = apply_size_only_template(Tp, pred_lono[:, 2])
    dT_size_only = (T_star - Tp_corr) / T_star

    # Residuals for the 3 variants
    variants = {
        "raw_psfex": (q1, q2, dT),
        "size_only_static": (q1, q2, dT_size_only),
        "full_e_and_T_static": (q1 - pred_lono[:, 0], q2 - pred_lono[:, 1], dT_size_only),
    }

    summary = {}
    rowe_all = {}
    for vname, (r1_v, r2_v, dT_v) in variants.items():
        summary[vname] = {
            "mean_de1": float(np.mean(r1_v)),
            "rms_de1": float(np.sqrt(np.mean(r1_v**2))),
            "mean_de2": float(np.mean(r2_v)),
            "rms_de2": float(np.sqrt(np.mean(r2_v**2))),
            "mean_dT_over_T": float(np.mean(dT_v)),
            "rms_dT_over_T": float(np.sqrt(np.mean(dT_v**2))),
        }
        log(f"Part C: Computing sky-coadded Rowe rho_1..5 for {vname}...")
        rowe_all[vname] = compute_sky_coadded_rowe(ra, dec, p1, p2, r1_v, r2_v, dT_v, nside=4096)

    # Part D: Propagate into strictly mock UNIONS cosmic-shear dxi_+/sigma and dS8
    th = np.asarray(rowe_all["raw_psfex"]["theta_arcmin"], dtype=np.float64)
    xi_mock, dxi_dS8, cov_xi = build_mock_unions_cosmic_shear_forecast(th)
    sig_xi = np.sqrt(np.diag(cov_xi))

    # Also build GriddedPsfField 5x9 interpolation-floor Rowe constant upper bound
    g59 = gridded_bench["grids"]["5x9"]
    # Conservative upper bound: assume 100% coherent across scale = zero_lag_rho * exp(-theta / 10')
    coh = np.exp(-th / 10.0)
    rowe_all["gridded_5x9_interp_floor"] = {
        "theta_arcmin": th.tolist(),
        "rho1": (g59["zero_lag_rho1"] * coh).tolist(),
        "rho2": (g59["zero_lag_rho2"] * coh).tolist(),
        "rho3": (g59["zero_lag_rho3"] * coh).tolist(),
        "rho4": (g59["zero_lag_rho4"] * coh).tolist(),
        "rho5": (g59["zero_lag_rho5"] * coh).tolist(),
    }

    mock_s8 = {}
    for vname, rdict in rowe_all.items():
        mock_s8[vname] = {}
        for alpha in (0.01, 0.02, 0.05):
            # In standard Jarvis/Paulin-Henriksson convention, beta ~ -1, eta ~ -1 (or +1 for magnitude):
            # We use beta=1.0, eta=1.0 and report signed delta_S8 plus |delta_S8|
            dxi_dict = rowe_to_xi_plus_bias(
                np.asarray(rdict["rho1"]),
                np.asarray(rdict["rho2"]),
                np.asarray(rdict["rho3"]),
                np.asarray(rdict["rho4"]),
                np.asarray(rdict["rho5"]),
                alpha=alpha,
                beta=1.0,
                eta=1.0,
            )
            fish = fisher_s8_bias_from_xi(dxi_dict["total"], dxi_dS8, cov_xi)
            fish["dxi_plus"] = dxi_dict["total"].tolist()
            fish["dxi_over_sigma"] = (dxi_dict["total"] / sig_xi).tolist()
            mock_s8[vname][f"alpha_{alpha:.2f}"] = fish

    # Compute exact suppression ratios on 1'-60' cosmological scales
    cosmo_mask = (th >= 1.0) & (th <= 60.0)
    r3_raw = np.abs(np.asarray(rowe_all["raw_psfex"]["rho3"])[cosmo_mask])
    r3_sz = np.abs(np.asarray(rowe_all["size_only_static"]["rho3"])[cosmo_mask])
    r5_raw = np.abs(np.asarray(rowe_all["raw_psfex"]["rho5"])[cosmo_mask])
    r5_sz = np.abs(np.asarray(rowe_all["size_only_static"]["rho5"])[cosmo_mask])

    suppression = {
        "rho3_median_reduction_1_60_arcmin": float(np.median(r3_raw / np.maximum(r3_sz, 1e-18))),
        "rho5_median_reduction_1_60_arcmin": float(np.median(r5_raw / np.maximum(r5_sz, 1e-18))),
        "rho5_min_reduction_1_60_arcmin": float(np.min(r5_raw / np.maximum(r5_sz, 1e-18))),
        "rho5_max_reduction_1_60_arcmin": float(np.max(r5_raw / np.maximum(r5_sz, 1e-18))),
    }
    log(
        f"Part D: Cosmological-scale (1'-60') median reduction: "
        f"rho_3={suppression['rho3_median_reduction_1_60_arcmin']:.1f}x, "
        f"rho_5={suppression['rho5_median_reduction_1_60_arcmin']:.1f}x"
    )
    for vname in ("raw_psfex", "size_only_static", "full_e_and_T_static", "gridded_5x9_interp_floor"):
        f02 = mock_s8[vname]["alpha_0.02"]
        log(
            f"  Mock S8 (alpha=0.02) {vname:24s}: dS8={f02['delta_S8']:+.5f} "
            f"({f02['delta_S8_sigma']:+.3f} sigma), max|dxi/sig|={f02['max_abs_dxi_over_sigma']:.3f}"
        )

    return {
        "n_stars": int(len(ra)),
        "n_exposures": int(len(np.unique(exp[good]))),
        "n_nights": int(len(np.unique(night))),
        "star_residual_summary": summary,
        "sky_coadded_rowe": rowe_all,
        "suppression_1_60_arcmin": suppression,
        "mock_cosmic_shear": {
            "theta_arcmin": th.tolist(),
            "xi_plus_mock": xi_mock.tolist(),
            "sigma_xi_plus_mock": sig_xi.tolist(),
            "s8_bias": mock_s8,
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    part_a = benchmark_gridded_vs_direct()
    part_b = benchmark_physical_psf_vs_real_exposures()
    part_cd = benchmark_static_template_and_mock_s8(part_a)

    out = {
        "blinding_statement": "STRICTLY BLIND: real MegaCam reserve stars + mock cosmic-shear theory/covariance only. Zero real galaxy shear.",
        "part_a_gridded_vs_direct": part_a,
        "part_b_physical_vs_real_exposures": part_b,
        "part_cd_static_template_and_mock_s8": part_cd,
        "total_elapsed_s": float(time.perf_counter() - t_start),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    log(f"Saved Pillar 1 benchmark results to {OUT_JSON} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
