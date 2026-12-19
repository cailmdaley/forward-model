#!/usr/bin/env python3
"""Curiosity Delta Burst 21 — Stage 3: 5-Bin `frostz` (`L1–L4` `opt_4bin_strat_q70`
+ `L5_unwise_bright`) Galactic Cirrus Cross-Correlation, `E(B-V)`-Decile Trend,
`w_sys` Residual Audit, and Mock 5-Bin 3x2pt Fisher Bias Propagation.

Audits all 5 production 3x2pt lens bins (before `raw` and after `w_sys` weighting):
  - `L1–L4`: `opt_4bin_strat_q70` on `clean_5b + tier2_recommended`, with OOF neural
    `w_sys` from `narcissus/wsys.py` (exact River 2 Wave 2/3 production setup).
  - `L5_unwise_bright`: loaded from `l5_unwise_bright_clean_lens_cat.npz` (`mref <= 22.7`,
    `W1 SNR >= 8`, `dopt >= 15%`, 35-feature expanded OOF neural `w_sys`).

Cross-correlates every lens bin against:
  1. Chiang (2023) CSFD `E(B-V)` (`csfd_ebv.fits`, LSS-decontaminated primary tracer!)
  2. Planck PR2 GNILC dust opacity `E(B-V)_GNILC = 1.49e4 * tau_353`
  3. Original SFD98 `E(B-V)` (`sfd_ebv.fits`, to quantify LSS-leakage difference vs CSFD)
  4. Cirrus filament gradient magnitude `|grad I_dust|` (10'-smoothed Planck GNILC)

Computes:
  - Real-space cross-correlation `w_{g x d}(theta)` on the exact 20 UNIONS 3x2pt theta bins
    (`2.5'-250'`) and implied additive auto-clustering residual `Delta w_gg = w_{g x d}^2 / w_{dd}`.
  - Harmonic-space cross-power `C_ell^{g x d}` and fractional `Delta C_ell^{gg} / C_ell^{gg}`
    across `ell in [20, 1000]`.
  - `E(B-V)`-decile and `|grad I_dust|`-decile fractional lens overdensity trends `delta_g`
    with 20-region spatial jackknife error bars.
  - Strictly mock/Fisher 5-bin 3x2pt cosmology bias propagation `(Delta S_8, Delta Omega_m)`
    using the frozen hybrid-cov covariance (`cov_total`) and `ThreeByTwoEngine` mock
    derivatives on EFT `(8, 6)` Mpc/h scale cuts.

HARD BLINDING WALL: Strictly 3x2pt lens density systematics & mock Fisher derivatives ONLY.
ZERO real galaxy shear (`e1`, `e2`) is ever loaded, and ZERO unblinded cosmology is computed.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import healpy as hp
import numpy as np
import pyarrow.parquet as pq
import treecorr
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

from narcissus.images.psf.cirrus_forensics import (
    compute_ebv_decile_density_trend,
    project_cirrus_clustering_fisher_bias,
)

BV_DIR = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w11/papers/tomographic/3x2pt/blinded_validation")
R4_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/river4/data")
HW_DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
DUST_DIR = Path("/project/6001537/cmurray/dust_in_our_universe_data/mw_dust")
FROSTZ_DIR = Path("/project/6001537/cmurray/zsed_unions/catalogue/p3_deep_akl")
SHAPE_FITS = Path("/project/6001537/cdaley/cosmo-val-v2-tomo-alltiles/catalogue/shape_catalog_tomo.fits")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")

if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

_wsys_spec = importlib.util.spec_from_file_location(
    "narcissus_wsys",
    "/project/6001537/cmurray/holiday_watershed/narcissus-river4/src/narcissus/wsys.py",
)
wsys = importlib.util.module_from_spec(_wsys_spec)
_wsys_spec.loader.exec_module(wsys)

from bright_star_mask import (  # noqa: E402
    BIT_TIER2_RECOMMENDED,
    apply_burst5b_healpix_mask,
    load_burst5b_healpix_bitmask,
)
import narcissus
from narcissus.cosmology import theory as _narcissus_theory
if not hasattr(narcissus, "theory"):
    narcissus.theory = _narcissus_theory  # type: ignore[attr-defined]

from theory_3x2pt import ThreeByTwoEngine, build_scale_cut_mask, load_analysis_config  # noqa: E402

THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
FROSTZ_EDGES_4BIN = np.array([0.20, 0.36, 0.52, 0.68, 0.85], dtype=np.float64)


def log(msg: str, t0: float) -> None:
    print(f"[Burst 21 Stage 3 | {time.time() - t0:6.1f}s] {msg}", flush=True)


def _icrs_to_gal_lonlat(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    g = sc.galactic
    return np.asarray(g.l.deg, dtype=np.float64), np.asarray(g.b.deg, dtype=np.float64)


def _select_depth_stratified_quality(
    z50: np.ndarray,
    sig_rel: np.ndarray,
    odds: np.ndarray,
    depth: np.ndarray,
    seeing: np.ndarray,
    edges: np.ndarray,
    keep_frac: float = 0.70,
    n_depth_bins: int = 10,
    n_seeing_bins: int = 3,
) -> np.ndarray:
    """Reproduce exact River 2 Wave 2 `opt_4bin_strat_q70` depth-stratified quality cut."""
    n = z50.size
    n_bins = edges.size - 1
    out = np.zeros((n, n_bins), dtype=bool)
    d_edges = np.quantile(depth, np.linspace(0.0, 1.0, n_depth_bins + 1))
    s_edges = np.quantile(seeing, np.linspace(0.0, 1.0, n_seeing_bins + 1))
    d_edges[0] -= 1e-9
    d_edges[-1] += 1e-9
    s_edges[0] -= 1e-9
    s_edges[-1] += 1e-9
    d_bin = np.clip(np.searchsorted(d_edges[1:-1], depth, side="right"), 0, n_depth_bins - 1)
    s_bin = np.clip(np.searchsorted(s_edges[1:-1], seeing, side="right"), 0, n_seeing_bins - 1)
    stratum = d_bin * n_seeing_bins + s_bin

    # Quality rank score: lower sig_rel and higher odds is better (matches depth_invariant_selection)
    score = sig_rel - 0.05 * odds
    for b in range(n_bins):
        in_z = (z50 >= edges[b]) & (z50 < edges[b + 1])
        for st in range(n_depth_bins * n_seeing_bins):
            idx = np.flatnonzero(in_z & (stratum == st))
            if idx.size == 0:
                continue
            k_keep = max(1, int(np.floor(keep_frac * idx.size)))
            order = np.argsort(score[idx])
            out[idx[order[:k_keep]], b] = True
    return out


def _sample_external_dust_on_pixels(pix_1024: np.ndarray) -> dict[str, np.ndarray]:
    """Sample CSFD, Planck GNILC, SFD98, and |grad I_dust| on ICRS NSIDE=1024 pixels."""
    ra, dec = hp.pix2ang(1024, pix_1024, lonlat=True)
    gl, gb = _icrs_to_gal_lonlat(ra, dec)

    csfd_map = np.asarray(hp.read_map(str(DUST_DIR / "csfd_ebv.fits"), verbose=False), dtype=np.float64)
    sfd_map = np.asarray(hp.read_map(str(DUST_DIR / "sfd_ebv.fits"), verbose=False), dtype=np.float64)
    gnilc_tau = np.asarray(
        hp.read_map(str(DUST_DIR / "COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits"), verbose=False),
        dtype=np.float64,
    )
    gnilc_ebv = gnilc_tau * 1.49e4

    # Cirrus filament gradient magnitude |grad I_dust| from 10'-smoothed Planck GNILC at NSIDE=1024
    gnilc_1024 = hp.ud_grade(gnilc_ebv, nside_out=1024)
    gnilc_sm = hp.smoothing(gnilc_1024, fwhm=np.deg2rad(10.0 / 60.0), verbose=False)
    alm = hp.map2alm(gnilc_sm, lmax=2048)
    _, dth, dph = hp.alm2map_der1(alm, 1024)
    # Gradient magnitude in mag / deg (1 rad = 57.2958 deg)
    grad_mag_map = np.hypot(dth, dph) / (180.0 / np.pi)

    return {
        "csfd_ebv": hp.get_interp_val(csfd_map, gl, gb, lonlat=True),
        "gnilc_ebv": hp.get_interp_val(gnilc_ebv, gl, gb, lonlat=True),
        "sfd_ebv": hp.get_interp_val(sfd_map, gl, gb, lonlat=True),
        "grad_dust": hp.get_interp_val(grad_mag_map, gl, gb, lonlat=True),
    }


def _build_l1_l4_maps_and_wsys(t0: float) -> dict[str, Any]:
    """Load real frostz L1-L4 (opt_4bin_strat_q70) on clean_5b+tier2_recommended and fit OOF w_sys."""
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_pix = hf["pix"][:]
        clean_5b = hf["clean_5b"][:].astype(bool)
        all_sp_mat = hf["features"][:].astype(np.float64)
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]

    pix_5b = fp_pix[clean_5b]
    sp_5b = all_sp_mat[clean_5b]
    n_5b = len(pix_5b)
    X_5b, _, _ = wsys.standardize_features(sp_5b)
    fold_5b = wsys.assign_spatial_folds(pix_5b, nside_in=1024, nside_patch=8, n_folds=5, seed=20261214)
    f5b_col = sp_5b[:, feat_names.index("f_5b")]

    # Composite depth and seeing matching depth_invariant_selection.py
    d_cols = [feat_names.index(c) for c in ("depth_u", "depth_g", "depth_r", "depth_i", "depth_z")]
    depth_5b = np.mean(sp_5b[:, d_cols], axis=1)
    seeing_5b = sp_5b[:, feat_names.index("seeing_T")]

    # Read frostz p3_deep_akl shards
    shards = sorted(FROSTZ_DIR.glob("phot_full_learnt_*.parquet"))
    log(f"Reading {len(shards)} frostz p3_deep_akl parquet shards (ZERO shear columns)...", t0)
    row_l, z50_l, sig_l, odds_l = [], [], [], []
    for sp in shards:
        tbl = pq.read_table(sp, columns=["row", "z16", "z50", "z84", "odds", "fail", "mref"])
        fail_a = tbl["fail"].to_numpy(zero_copy_only=False)
        mref_a = tbl["mref"].to_numpy(zero_copy_only=False)
        z50_a = tbl["z50"].to_numpy(zero_copy_only=False)
        sel = (
            (fail_a == 0)
            & (mref_a >= 17.5)
            & (mref_a <= 22.5)
            & (z50_a >= 0.20)
            & (z50_a < 0.85)
        )
        z50 = z50_a[sel].astype(np.float32)
        z16 = tbl["z16"].to_numpy(zero_copy_only=False)[sel].astype(np.float32)
        z84 = tbl["z84"].to_numpy(zero_copy_only=False)[sel].astype(np.float32)
        sig_rel = (0.5 * (z84 - z16) / (1.0 + z50)).astype(np.float32)
        row_l.append(tbl["row"].to_numpy(zero_copy_only=False)[sel].astype(np.int64))
        z50_l.append(z50)
        sig_l.append(sig_rel)
        odds_l.append(tbl["odds"].to_numpy(zero_copy_only=False)[sel].astype(np.float32))

    fr_rows = np.concatenate(row_l)
    z50_all = np.concatenate(z50_l).astype(np.float64)
    sig_all = np.concatenate(sig_l).astype(np.float64)
    odds_all = np.concatenate(odds_l).astype(np.float64)
    del row_l, z50_l, sig_l, odds_l

    # Map ONLY RA and Dec from SHAPE_FITS (HARD BLINDING WALL: NEVER read e1/e2!)
    with fits.open(SHAPE_FITS, memmap=True) as hdul:
        d = hdul[1].data
        ra_full = np.asarray(d["RA"], dtype=np.float32)
        dec_full = np.asarray(d["Dec"], dtype=np.float32)
        fr_ra = ra_full[fr_rows]
        fr_dec = dec_full[fr_rows]
        del ra_full, dec_full
    gc.collect()

    fr_pix = hp.ang2pix(1024, fr_ra.astype(np.float64), fr_dec.astype(np.float64), lonlat=True)
    idx_raw = np.searchsorted(pix_5b, fr_pix)
    in_5b = (idx_raw < n_5b) & (pix_5b[np.minimum(idx_raw, n_5b - 1)] == fr_pix)
    ra_5b = fr_ra[in_5b]
    dec_5b = fr_dec[in_5b]
    idx_5b = idx_raw[in_5b].astype(np.int32)
    z50_5b = z50_all[in_5b]
    sig_5b = sig_all[in_5b]
    odds_5b = odds_all[in_5b]
    del fr_ra, fr_dec, fr_pix, idx_raw, in_5b, z50_all, sig_all, odds_all
    gc.collect()

    nside_b5, b5_pix, b5_bits = load_burst5b_healpix_bitmask()
    keep_rec = apply_burst5b_healpix_mask(ra_5b, dec_5b, nside_b5, b5_pix, b5_bits, bits=BIT_TIER2_RECOMMENDED)
    idx_l = idx_5b[keep_rec]
    z50_l = z50_5b[keep_rec]
    sig_l = sig_5b[keep_rec]
    odds_l = odds_5b[keep_rec]
    del ra_5b, dec_5b, idx_5b, z50_5b, sig_5b, odds_5b, keep_rec
    gc.collect()

    mask_4bin = _select_depth_stratified_quality(
        z50_l, sig_l, odds_l, depth_5b[idx_l], seeing_5b[idx_l], FROSTZ_EDGES_4BIN,
        keep_frac=0.70, n_depth_bins=10, n_seeing_bins=3,
    )
    log(f"Selected opt_4bin_strat_q70 L1-L4: {[int(mask_4bin[:, k].sum()) for k in range(4)]} lenses.", t0)

    counts = np.zeros((4, n_5b), dtype=np.float64)
    w_mlp = np.ones((4, n_5b), dtype=np.float64)
    wsys_diag = []
    for k in range(4):
        cnt_k = np.bincount(idx_l[mask_4bin[:, k]], minlength=n_5b).astype(np.float64)
        counts[k] = cnt_k
        res = wsys.fit_mlp_sysnet_wsys(
            cnt_k, X_5b, fold_5b, completeness=f5b_col,
            hidden_dims=(32, 16), l2=2e-4, lr=5e-3, n_epochs=25, batch_size=65536, n_ensemble=2, seed=9700 + k,
        )
        w_mlp[k] = res["weights"]
        wsys_diag.append({"bin": f"L{k+1}", "n_lens": int(cnt_k.sum()), "r2_oof": float(res["r2_oof"]), "w_std": float(res["w_std"])})
        log(f"  L{k+1} OOF neural w_sys: N={int(cnt_k.sum()):,}, R^2_OOF={res['r2_oof']:.5f}, w_std={res['w_std']:.4f}", t0)

    return {
        "pix": pix_5b,
        "completeness": f5b_col,
        "counts": counts,
        "w_sys": w_mlp,
        "wsys_diag": wsys_diag,
    }


def _load_l5_unwise_bright(t0: float) -> dict[str, Any]:
    """Load exact production L5_unwise_bright catalog and aggregate onto its NSIDE=1024 footprint."""
    z = np.load(R4_DATA_DIR / "l5_unwise_bright_clean_lens_cat.npz", allow_pickle=True)
    ra = z["ra"].astype(np.float64)
    dec = z["dec"].astype(np.float64)
    w_gal = z["w_sys"].astype(np.float64)
    pix_fp = np.sort(z["pix_5b_wise"].astype(np.int64))
    n_fp = pix_fp.size

    # Match completeness f_5b from multiband SP file
    with h5py.File(HW_DATA_DIR / "unions_v2_multiband_sp_nside1024.h5", "r") as hf:
        fp_all = hf["pix"][:]
        feat_names = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["feature_names"][:]]
        f5b_all = hf["features"][:, feat_names.index("f_5b")].astype(np.float64)
    pos_fp = np.searchsorted(fp_all, pix_fp)
    comp_fp = np.where((pos_fp < fp_all.size) & (fp_all[np.minimum(pos_fp, fp_all.size - 1)] == pix_fp), f5b_all[np.minimum(pos_fp, fp_all.size - 1)], 1.0)

    g_pix = hp.ang2pix(1024, ra, dec, lonlat=True)
    pos_g = np.searchsorted(pix_fp, g_pix)
    in_fp = (pos_g < n_fp) & (pix_fp[np.minimum(pos_g, n_fp - 1)] == g_pix)
    idx_g = pos_g[in_fp]
    cnt_raw = np.bincount(idx_g, minlength=n_fp).astype(np.float64)
    wcnt = np.bincount(idx_g, weights=w_gal[in_fp], minlength=n_fp).astype(np.float64)
    # Effective per-pixel weight w_eff = wcnt / cnt_raw (1.0 where cnt_raw == 0)
    w_pix = np.where(cnt_raw > 0.0, wcnt / np.maximum(cnt_raw, 1.0), 1.0)
    log(f"Loaded L5_unwise_bright: N={int(cnt_raw.sum()):,} lenses on {n_fp:,} NSIDE=1024 pixels (w_std={float(np.std(w_gal)):.4f}).", t0)
    return {
        "pix": pix_fp,
        "completeness": comp_fp,
        "counts": cnt_raw,
        "w_sys": w_pix,
        "n_lens": int(cnt_raw.sum()),
        "w_std": float(np.std(w_gal)),
    }


def _compute_cross_correlations_for_bin(
    pix: np.ndarray,
    counts: np.ndarray,
    w_sys: np.ndarray,
    comp: np.ndarray,
    dust_dict: dict[str, np.ndarray],
    theta_min: float = 2.5,
    theta_max: float = 250.0,
    nbins: int = 20,
) -> dict[str, Any]:
    """Compute w_{g x d}(theta), C_ell^{g x d}, and E(B-V)/|grad I_dust| decile trends (raw & w_sys)."""
    ra, dec = hp.pix2ang(1024, pix, lonlat=True)
    # 20 spatial jackknife regions via NSIDE=4 superpixels grouped into 20 chunks
    theta_ang, phi_ang = hp.pix2ang(1024, pix)
    spix = hp.ang2pix(4, theta_ang, phi_ang)
    uniq_sp = np.unique(spix)
    sp_to_jk = {int(s): int(i % 20) for i, s in enumerate(uniq_sp)}
    jk_reg = np.array([sp_to_jk[int(s)] for s in spix], dtype=np.int32)

    nside = 1024
    npix_full = hp.nside2npix(nside)
    f_sky = float(np.sum(comp) / float(npix_full))
    ell_edges = np.geomspace(20.0, 1000.0, 13)

    # Pre-build dust overdensity fields & dust auto-correlations
    dust_delta: dict[str, np.ndarray] = {}
    dust_cl_binned: dict[str, np.ndarray] = {}
    dust_wdd: dict[str, np.ndarray] = {}
    dust_cats: dict[str, treecorr.Catalog] = {}
    theta_out: np.ndarray | None = None

    for dname, dval in dust_dict.items():
        d_mean = float(np.sum(comp * dval) / np.sum(comp))
        dd = (dval - d_mean) / max(abs(d_mean), 1e-12)
        dust_delta[dname] = dd
        cat_d = treecorr.Catalog(ra=ra, dec=dec, k=dd, w=comp, ra_units="deg", dec_units="deg")
        dust_cats[dname] = cat_d
        kk_dd = treecorr.KKCorrelation(
            min_sep=theta_min, max_sep=theta_max, nbins=nbins, sep_units="arcmin", bin_slop=0.15, num_threads=THREADS
        )
        kk_dd.process(cat_d)
        dust_wdd[dname] = np.asarray(kk_dd.xi, dtype=np.float64)
        if theta_out is None:
            theta_out = np.asarray(kk_dd.meanr, dtype=np.float64)

        m_d = np.zeros(npix_full, dtype=np.float64)
        m_d[pix] = dd * comp
        cl_d = hp.anafast(m_d, lmax=1024) / max(f_sky, 1e-6)
        ells = np.arange(cl_d.size)
        dust_cl_binned[dname] = np.array(
            [float(np.mean(cl_d[(ells >= ell_edges[i]) & (ells < ell_edges[i + 1])])) for i in range(len(ell_edges) - 1)]
        )

    out_modes: dict[str, Any] = {}
    for mode, w_use in (("raw", np.ones_like(w_sys)), ("w_sys", w_sys)):
        wcnt = counts * w_use
        nbar = float(np.sum(wcnt) / np.sum(comp))
        delta_g = (wcnt / np.maximum(comp, 1e-12)) / max(nbar, 1e-12) - 1.0
        cat_g = treecorr.Catalog(ra=ra, dec=dec, k=delta_g, w=comp, ra_units="deg", dec_units="deg")

        # Galaxy auto-spectrum for fractional Delta C_ell / C_ell
        m_g = np.zeros(npix_full, dtype=np.float64)
        m_g[pix] = delta_g * comp
        cl_gg = hp.anafast(m_g, lmax=1024) / max(f_sky, 1e-6)
        # Subtract approximate shot noise 1 / n_bar_sr
        n_bar_sr = float(np.sum(counts) / (4.0 * np.pi * f_sky))
        cl_gg_sub = np.maximum(cl_gg - 1.0 / max(n_bar_sr, 1.0), 1e-10)
        ells = np.arange(cl_gg.size)
        cl_gg_b = np.array(
            [float(np.mean(cl_gg_sub[(ells >= ell_edges[i]) & (ells < ell_edges[i + 1])])) for i in range(len(ell_edges) - 1)]
        )

        tracers_out: dict[str, Any] = {}
        for dname, dval in dust_dict.items():
            # 1. Real-space cross-correlation w_{g x d}(theta)
            kk_gd = treecorr.KKCorrelation(
                min_sep=theta_min, max_sep=theta_max, nbins=nbins, sep_units="arcmin", bin_slop=0.15, num_threads=THREADS
            )
            kk_gd.process(cat_g, dust_cats[dname])
            w_gd = np.asarray(kk_gd.xi, dtype=np.float64)
            w_gd_err = np.asarray(np.sqrt(np.maximum(kk_gd.varxi, 0.0)), dtype=np.float64)
            w_dd = dust_wdd[dname]
            dw_gg = np.where(w_dd > 1e-10, (w_gd**2) / np.maximum(w_dd, 1e-10), 0.0)

            # 2. Harmonic-space C_ell^{g x d}
            m_d = np.zeros(npix_full, dtype=np.float64)
            m_d[pix] = dust_delta[dname] * comp
            cl_gd = hp.anafast(m_g, m_d, lmax=1024) / max(f_sky, 1e-6)
            cl_gd_b = np.array(
                [float(np.mean(cl_gd[(ells >= ell_edges[i]) & (ells < ell_edges[i + 1])])) for i in range(len(ell_edges) - 1)]
            )
            dcl_gg_b = np.where(dust_cl_binned[dname] > 1e-12, (cl_gd_b**2) / np.maximum(dust_cl_binned[dname], 1e-12), 0.0)
            frac_dcl = dcl_gg_b / np.maximum(cl_gg_b, 1e-10)

            # 3. Decile density trend with 20-region spatial jackknife
            trend = compute_ebv_decile_density_trend(
                counts, w_use, dval, comp, n_bins=10, jackknife_regions=jk_reg
            )

            # Summary on 3x2pt clustering scales (theta in [10', 100'])
            sc_mask = (theta_out >= 10.0) & (theta_out <= 100.0)
            tracers_out[dname] = {
                "w_gd": w_gd.tolist(),
                "w_gd_err": w_gd_err.tolist(),
                "w_dd": w_dd.tolist(),
                "dw_gg_cirrus": dw_gg.tolist(),
                "max_abs_dw_gg_10_100": float(np.max(np.abs(dw_gg[sc_mask]))),
                "med_abs_dw_gg_10_100": float(np.median(np.abs(dw_gg[sc_mask]))),
                "cl_gd_binned": cl_gd_b.tolist(),
                "dcl_gg_binned": dcl_gg_b.tolist(),
                "frac_dcl_gg_binned": frac_dcl.tolist(),
                "med_frac_dcl_100_500": float(np.median(frac_dcl[3:9])),
                "decile_trend": trend,
            }
        out_modes[mode] = tracers_out

    return {
        "theta_arcmin": theta_out.tolist() if theta_out is not None else [],
        "ell_centers": [float(np.sqrt(ell_edges[i] * ell_edges[i + 1])) for i in range(len(ell_edges) - 1)],
        "modes": out_modes,
    }


def _run_mock_5bin_fisher_bias(
    dw_gg_by_mode: dict[str, np.ndarray],
    t0: float,
) -> dict[str, Any]:
    """Propagate measured 5-bin cirrus Delta w_gg(theta) through mock 5-bin 3x2pt Fisher matrix.

    Strictly mock theory derivatives + frozen 5-bin hybrid covariance (ZERO unblinding!).
    """
    bundle = np.load(R4_DATA_DIR / "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz")
    cov_tot = np.asarray(bundle["cov_total"], dtype=np.float64)
    theta = np.asarray(bundle["theta_arcmin"], dtype=np.float64)
    z_l = np.asarray(bundle["z_l"], dtype=np.float64)
    nz_l = np.asarray(bundle["nz_l"], dtype=np.float64)
    alpha_mag = np.asarray(bundle["alpha_mag"], dtype=np.float64)
    n_bar = np.asarray(bundle["n_bar_arcmin2"], dtype=np.float64)

    cfg = load_analysis_config()
    eng = ThreeByTwoEngine.create("frostz", cfg)
    eng.z_l = z_l
    eng.nz_l = nz_l
    z_means = [float(np.trapezoid(z_l * nz_l[:, k], z_l) / max(float(np.trapezoid(nz_l[:, k], z_l)), 1e-12)) for k in range(5)]
    eng.lens_meta = dict(eng.lens_meta)
    eng.lens_meta["n_bins"] = 5
    eng.lens_meta["z_means"] = z_means
    eng.lens_meta["n_bar_arcmin2"] = n_bar.tolist()
    eng.lens_meta["alpha_mag"] = alpha_mag.tolist()
    eng.lens_meta["b1_fid"] = [1.25 + 0.65 * zm for zm in z_means]

    masks = build_scale_cut_mask(theta, z_means, cfg, "eft_1loop")
    # Also enforce theta <= 100' for w(theta) matching production baseline
    masks["w"] = masks["w"] & (theta[None, :] <= 100.0)
    flat_mask = np.concatenate([
        masks["xi_p"].reshape(-1),
        masks["xi_m"].reshape(-1),
        masks["gt"].reshape(-1),
        masks["w"].reshape(-1),
    ])
    idx = np.flatnonzero(flat_mask)
    cov_cut = cov_tot[np.ix_(idx, idx)]

    fid = cfg["fiducial_cosmology"]
    p0 = {
        "S_8": float(fid["S_8"]),
        "omega_m": float(fid["omega_m"]),
        "b1": list(eng.lens_meta["b1_fid"]),
        "A_IA": 0.5,
        "eta_IA": 0.0,
    }

    def _pred_flat(p: dict[str, Any]) -> np.ndarray:
        pr = eng.predict_real_space(
            omega_m=p["omega_m"],
            S_8=p["S_8"],
            b1=np.asarray(p["b1"], dtype=np.float64),
            A_IA=p["A_IA"],
            eta_IA=p["eta_IA"],
        )
        return np.concatenate([
            np.asarray(pr["xi_p"], dtype=np.float64).reshape(-1),
            np.asarray(pr["xi_m"], dtype=np.float64).reshape(-1),
            np.asarray(pr["gt"], dtype=np.float64).reshape(-1),
            np.asarray(pr["w"], dtype=np.float64).reshape(-1),
        ])[idx]

    # Central finite-difference Jacobian for [S_8, omega_m, b1..b5, A_IA, eta_IA]
    param_names = ["S_8", "omega_m", "b1_1", "b1_2", "b1_3", "b1_4", "b1_5", "A_IA", "eta_IA"]
    steps = [0.005, 0.005, 0.02, 0.02, 0.02, 0.02, 0.02, 0.05, 0.1]
    J_cols = []
    for pi, (pname, h) in enumerate(zip(param_names, steps)):
        pp = dict(p0, b1=list(p0["b1"]))
        pm = dict(p0, b1=list(p0["b1"]))
        if pname.startswith("b1_"):
            bi = int(pname.split("_")[1]) - 1
            pp["b1"][bi] += h
            pm["b1"][bi] -= h
        else:
            pp[pname] += h
            pm[pname] -= h
        J_cols.append((_pred_flat(pp) - _pred_flat(pm)) / (2.0 * h))
    J = np.column_stack(J_cols)

    # Weak Gaussian priors on IA & galaxy bias (none on S8/Omega_m)
    prior_prec = np.diag([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 9.0, 1.0 / 9.0])

    n_cs = 2 * 10 * len(theta)
    n_gt = 5 * 4 * len(theta)
    n_w = 5 * len(theta)
    results: dict[str, Any] = {"param_names": param_names, "n_dv_cut": int(idx.size)}

    for label, dw_5x20 in dw_gg_by_mode.items():
        dd_full = np.zeros(n_cs + n_gt + n_w, dtype=np.float64)
        dd_full[n_cs + n_gt :] = dw_5x20.reshape(-1)
        dd_cut = dd_full[idx]
        fb = project_cirrus_clustering_fisher_bias(dd_cut, J, cov_cut, prior_prec=prior_prec)
        results[label] = {
            "delta_S8": float(fb["delta_theta"][0]),
            "sigma_S8": float(fb["sigma_theta"][0]),
            "delta_S8_sigma": float(fb["delta_theta_sigma"][0]),
            "delta_Omega_m": float(fb["delta_theta"][1]),
            "sigma_Omega_m": float(fb["sigma_theta"][1]),
            "delta_Omega_m_sigma": float(fb["delta_theta_sigma"][1]),
            "delta_chi2_dv": float(fb["delta_chi2_dv"]),
        }
        log(
            f"  Mock 5-bin 3x2pt Fisher [{label:18s}]: "
            f"dS8={fb['delta_theta_sigma'][0]:+.4f}s (sig={fb['sigma_theta'][0]:.4f}), "
            f"dOm={fb['delta_theta_sigma'][1]:+.4f}s (sig={fb['sigma_theta'][1]:.4f}), "
            f"dchi2={fb['delta_chi2_dv']:.4f}",
            t0,
        )

    # Also save fiducial cosmic-shear xi_+(theta) for Stage 2 budget projection!
    pr0 = eng.predict_real_space(
        omega_m=p0["omega_m"], S_8=p0["S_8"],
        b1=np.asarray(p0["b1"], dtype=np.float64), A_IA=p0["A_IA"], eta_IA=p0["eta_IA"],
    )
    results["theta_arcmin"] = theta.tolist()
    results["xi_plus_fid_s4s4"] = np.asarray(pr0["xi_p"], dtype=np.float64)[-1].tolist()
    results["xi_plus_fid_mean"] = np.mean(np.asarray(pr0["xi_p"], dtype=np.float64), axis=0).tolist()
    return results


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    l1_4 = _build_l1_l4_maps_and_wsys(t0)
    l5 = _load_l5_unwise_bright(t0)

    log("Sampling external Galactic dust maps (CSFD, Planck GNILC, SFD98, |grad I_dust|) on L1-L4 footprint...", t0)
    dust_5b = _sample_external_dust_on_pixels(l1_4["pix"])
    log("Sampling external Galactic dust maps on L5_unwise_bright footprint...", t0)
    dust_l5 = _sample_external_dust_on_pixels(l5["pix"])

    bin_results: dict[str, Any] = {}
    dw_raw_csfd = np.zeros((5, 20), dtype=np.float64)
    dw_wsys_csfd = np.zeros((5, 20), dtype=np.float64)
    dw_raw_gnilc = np.zeros((5, 20), dtype=np.float64)
    dw_wsys_gnilc = np.zeros((5, 20), dtype=np.float64)
    dw_wsys_grad = np.zeros((5, 20), dtype=np.float64)

    for k in range(4):
        bname = f"L{k+1}"
        log(f"Running cirrus cross-correlation & decile audit for {bname}...", t0)
        res_k = _compute_cross_correlations_for_bin(
            l1_4["pix"], l1_4["counts"][k], l1_4["w_sys"][k], l1_4["completeness"], dust_5b
        )
        bin_results[bname] = res_k
        dw_raw_csfd[k] = np.asarray(res_k["modes"]["raw"]["csfd_ebv"]["dw_gg_cirrus"])
        dw_wsys_csfd[k] = np.asarray(res_k["modes"]["w_sys"]["csfd_ebv"]["dw_gg_cirrus"])
        dw_raw_gnilc[k] = np.asarray(res_k["modes"]["raw"]["gnilc_ebv"]["dw_gg_cirrus"])
        dw_wsys_gnilc[k] = np.asarray(res_k["modes"]["w_sys"]["gnilc_ebv"]["dw_gg_cirrus"])
        dw_wsys_grad[k] = np.asarray(res_k["modes"]["w_sys"]["grad_dust"]["dw_gg_cirrus"])
        tr_r = res_k["modes"]["raw"]["csfd_ebv"]["decile_trend"]
        tr_w = res_k["modes"]["w_sys"]["csfd_ebv"]["decile_trend"]
        log(
            f"  {bname} CSFD E(B-V) trend: raw slope={tr_r['slope_per_mag']:+.3f}±{tr_r['slope_err_per_mag']:.3f} "
            f"(chi2/dof={tr_r['rchi2_null']:.2f}) -> w_sys slope={tr_w['slope_per_mag']:+.3f}±{tr_w['slope_err_per_mag']:.3f} "
            f"(chi2/dof={tr_w['rchi2_null']:.2f}), max dw_gg(10-100')={res_k['modes']['w_sys']['csfd_ebv']['max_abs_dw_gg_10_100']:.2e}",
            t0,
        )

    log("Running cirrus cross-correlation & decile audit for L5_unwise_bright...", t0)
    res_l5 = _compute_cross_correlations_for_bin(
        l5["pix"], l5["counts"], l5["w_sys"], l5["completeness"], dust_l5
    )
    bin_results["L5_unwise_bright"] = res_l5
    dw_raw_csfd[4] = np.asarray(res_l5["modes"]["raw"]["csfd_ebv"]["dw_gg_cirrus"])
    dw_wsys_csfd[4] = np.asarray(res_l5["modes"]["w_sys"]["csfd_ebv"]["dw_gg_cirrus"])
    dw_raw_gnilc[4] = np.asarray(res_l5["modes"]["raw"]["gnilc_ebv"]["dw_gg_cirrus"])
    dw_wsys_gnilc[4] = np.asarray(res_l5["modes"]["w_sys"]["gnilc_ebv"]["dw_gg_cirrus"])
    dw_wsys_grad[4] = np.asarray(res_l5["modes"]["w_sys"]["grad_dust"]["dw_gg_cirrus"])
    tr_r = res_l5["modes"]["raw"]["csfd_ebv"]["decile_trend"]
    tr_w = res_l5["modes"]["w_sys"]["csfd_ebv"]["decile_trend"]
    log(
        f"  L5_unwise_bright CSFD E(B-V) trend: raw slope={tr_r['slope_per_mag']:+.3f}±{tr_r['slope_err_per_mag']:.3f} "
        f"(chi2/dof={tr_r['rchi2_null']:.2f}) -> w_sys slope={tr_w['slope_per_mag']:+.3f}±{tr_w['slope_err_per_mag']:.3f} "
        f"(chi2/dof={tr_w['rchi2_null']:.2f}), max dw_gg(10-100')={res_l5['modes']['w_sys']['csfd_ebv']['max_abs_dw_gg_10_100']:.2e}",
        t0,
    )

    log("Propagating measured cirrus Delta w_gg(theta) through mock 5-bin 3x2pt Fisher matrix...", t0)
    fisher_res = _run_mock_5bin_fisher_bias(
        {
            "raw_csfd": dw_raw_csfd,
            "wsys_csfd": dw_wsys_csfd,
            "raw_gnilc": dw_raw_gnilc,
            "wsys_gnilc": dw_wsys_gnilc,
            "wsys_grad_dust": dw_wsys_grad,
            "wsys_l5_only_csfd": np.vstack([np.zeros((4, 20)), dw_wsys_csfd[4:5]]),
        },
        t0,
    )

    out_json = OUT_DIR / "burst21_frostz_5bin_cirrus_audit.json"
    payload = {
        "wsys_diag_l1_l4": l1_4["wsys_diag"],
        "l5_meta": {"n_lens": l5["n_lens"], "w_std": l5["w_std"], "n_pix_1024": int(l5["pix"].size)},
        "bins": bin_results,
        "mock_5bin_3x2pt_fisher_bias": fisher_res,
        "elapsed_s": time.time() - t0,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    log(f"Saved {out_json} in {time.time() - t0:.1f}s", t0)


if __name__ == "__main__":
    main()
