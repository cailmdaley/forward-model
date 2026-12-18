#!/usr/bin/env python3
"""Curiosity Delta Burst 21 — Stage 2: Paired-CRN Real-Sky & Synthetic Galactic Cirrus
Injection Stress Test (`gs_0.4_smooth` vs `mcal_0.707`, Strictly Euclid DR1 Morphology).

Injects 90-degree rotated CRN Euclid DR1-morphology mock galaxies (`S1–S4` from
`burst9_dr1_empirical_samples.npz` — strictly Euclid DR1-only, ZERO Euclid Q1,
ZERO real UNIONS galaxy shear) with DES Y3/Y6 noise-replacement uberseg (Pruned #10):
  - Matched Real High-Cirrus (14 tiles) vs Low-Cirrus (14 tiles) UNIONS empty-sky
    stamps from Stage 1, tested in BOTH pixel frame and external dust-filament frame
    (rotated by `-phi_cirrus`) to detect any coherent `(Delta c_parallel, Delta c_perp)`.
  - Controlled synthetic cirrus ladder: linear gradient `|grad B|`, anisotropic
    quadrupole curvature `(q1, q2)`, isotropic Laplacian curvature `nabla^2 B`, and
    anisotropic power-law filamentary cirrus `P(k) ~ k^-2.9`.

Evaluates both `gs_0.4_smooth` and `mcal_0.707` against UNIONS's `|Delta m| < 3e-3`,
`|Delta c| < 3e-4`, and `Delta xi_+ / xi_+ < 0.30%` budgets, and propagates measured
filament-aligned additive bias into spin-2 E/B-mode shear correlations `Delta xi_+/-, Delta xi_B`.

HARD BLINDING WALL: Strictly injected Euclid DR1 mocks + source-free empty-sky stamps.
ZERO real UNIONS galaxy shear (`e1`, `e2`) is ever loaded, computed, or logged.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import galsim
import ngmix
import ngmix.metacal
import numpy as np
from genshear.api import Config as GsConfig, measure as gs_measure
from genshear.interface import StampBatch
from genshear.selection import Selection as GsSelection
from scipy import ndimage

import importlib.util

# Load cirrus_forensics directly so genshear's Python 3.11 venv (without jaxtyping)
# does not trigger eager jaxtyping imports from narcissus.images.psf.__init__.
_CF_PATH = Path(__file__).resolve().parents[1] / "src/narcissus/images/psf/cirrus_forensics.py"
_CBF_PATH = Path(__file__).resolve().parents[1] / "src/narcissus/images/psf/coadd_boundary_forensics.py"
import sys, types
for _pkg in ("narcissus", "narcissus.images", "narcissus.images.psf"):
    if _pkg not in sys.modules:
        sys.modules[_pkg] = types.ModuleType(_pkg)
_cbf_spec = importlib.util.spec_from_file_location("narcissus.images.psf.coadd_boundary_forensics", _CBF_PATH)
_cbf_mod = importlib.util.module_from_spec(_cbf_spec)  # type: ignore[arg-type]
sys.modules["narcissus.images.psf.coadd_boundary_forensics"] = _cbf_mod
_cbf_spec.loader.exec_module(_cbf_mod)  # type: ignore[union-attr]

_cf_spec = importlib.util.spec_from_file_location("narcissus.images.psf.cirrus_forensics", _CF_PATH)
_cf_mod = importlib.util.module_from_spec(_cf_spec)  # type: ignore[arg-type]
sys.modules["narcissus.images.psf.cirrus_forensics"] = _cf_mod
_cf_spec.loader.exec_module(_cf_mod)  # type: ignore[union-attr]

CirrusBudgetThresholds = _cf_mod.CirrusBudgetThresholds
compute_cirrus_additive_xi_impact = _cf_mod.compute_cirrus_additive_xi_impact
make_cirrus_background_stamp = _cf_mod.make_cirrus_background_stamp
MEGAMCAM_PIXEL_SCALE_ARCSEC = _cbf_mod.MEGAMCAM_PIXEL_SCALE_ARCSEC

DELTA_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta")
BURST9_NPZ = DELTA_DIR / "burst9_dr1_empirical_samples.npz"
STAGE1_JSON = DELTA_DIR / "burst21_cirrus_sky_census.json"
STAGE1_NPZ = DELTA_DIR / "burst21_cirrus_empty_sky_stamps.npz"
STAGE3_JSON = DELTA_DIR / "burst21_frostz_5bin_cirrus_audit.json"

STAMP_SIZE = 63
MCAL_STAMP_SIZE = 51
PSF_SIZE = 51
PX_SCALE = MEGAMCAM_PIXEL_SCALE_ARCSEC
G_TRUE = 0.02
N_PAIRS = 2000  # 2,000 90-deg CRN pairs = 4,000 galaxies per (+g/-g) arm


def log(msg: str) -> None:
    print(f"[Burst 21 Stage 2] {msg}", flush=True)


def _uberseg_noise_replace(
    img: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """DES Y3/Y6 noise-replacement uberseg (Pruned #10: never hard-mask genshear)."""
    ny, nx = img.shape
    border = np.concatenate([
        img[:3, :].ravel(), img[-3:, :].ravel(), img[3:-3, :3].ravel(), img[3:-3, -3:].ravel()
    ])
    sub = img - float(np.median(border))
    sm = ndimage.gaussian_filter(sub, sigma=1.5)
    sm_sig = sigma_sky / (2.0 * np.sqrt(np.pi) * 1.5)
    det = sm > (3.5 * sm_sig)
    labeled, n_seg = ndimage.label(det, structure=np.ones((3, 3), dtype=int))
    if n_seg <= 1:
        return sub
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    c_lab = 0
    best_d2 = 1e9
    for lab in range(1, n_seg + 1):
        ys, xs = np.where(labeled == lab)
        if len(ys) < 5:
            labeled[labeled == lab] = 0
            continue
        d2 = float(np.min((ys - cy) ** 2 + (xs - cx) ** 2))
        if d2 < best_d2 and d2 <= 16.0:
            best_d2 = d2
            c_lab = lab
    if c_lab == 0:
        return sub
    other = (labeled > 0) & (labeled != c_lab)
    if not np.any(other):
        return sub
    d_cen = ndimage.distance_transform_edt(labeled != c_lab)
    d_oth = ndimage.distance_transform_edt(~other)
    nbr_mask = other | (d_oth < d_cen)
    yy, xx = np.mgrid[0:ny, 0:nx]
    nbr_mask &= ((yy - cy) ** 2 + (xx - cx) ** 2) > 9.0
    if not np.any(nbr_mask):
        return sub
    out = sub.copy()
    out[nbr_mask] = rng.normal(0.0, sigma_sky, size=int(np.sum(nbr_mask)))
    return out


def sample_dr1_population(n_pairs: int, seed: int = 20261221) -> dict[str, np.ndarray]:
    """Sample strictly Euclid DR1 S1-S4 galaxy morphologies (ZERO Q1!) as 90-deg CRN pairs."""
    rng = np.random.default_rng(seed)
    d = np.load(BURST9_NPZ)
    hlrs, ns, es, snrs, bins = [], [], [], [], []
    per_bin = n_pairs // 4
    for bi, bname in enumerate(("S1", "S2", "S3", "S4")):
        k = per_bin if bi < 3 else (n_pairs - 3 * per_bin)
        h = d[f"dr1_{bname}_hlr"].astype(np.float64)
        n = d[f"dr1_{bname}_n"].astype(np.float64)
        e = d[f"dr1_{bname}_e"].astype(np.float64)
        s = d[f"dr1_{bname}_snr"].astype(np.float64)
        ok = (
            np.isfinite(h) & np.isfinite(n) & np.isfinite(e) & np.isfinite(s)
            & (h > 0.08) & (h < 2.0) & (s > 10.0) & (s < 200.0)
        )
        idx = rng.integers(0, int(np.sum(ok)), size=k)
        hlrs.append(h[ok][idx])
        ns.append(np.clip(n[ok][idx], 0.5, 4.0))
        es.append(np.clip(e[ok][idx], 0.0, 0.70))
        snrs.append(s[ok][idx])
        bins.append(np.full(k, bi, dtype=np.int32))

    hlr_p = np.concatenate(hlrs)
    n_p = np.concatenate(ns)
    e_p = np.concatenate(es)
    snr_p = np.concatenate(snrs)
    bin_p = np.concatenate(bins)
    phi_p = rng.uniform(0.0, np.pi, size=n_pairs)
    dx_p = rng.uniform(-0.5, 0.5, size=n_pairs)
    dy_p = rng.uniform(-0.5, 0.5, size=n_pairs)

    hlr = np.repeat(hlr_p, 2)
    sersic_n = np.repeat(n_p, 2)
    e_mag = np.repeat(e_p, 2)
    snr = np.repeat(snr_p, 2)
    tomo_bin = np.repeat(bin_p, 2)
    phi = np.empty(2 * n_pairs, dtype=np.float64)
    phi[0::2] = phi_p
    phi[1::2] = phi_p + 0.5 * np.pi
    dx = np.repeat(dx_p, 2)
    dy = np.repeat(dy_p, 2)
    pair_id = np.repeat(np.arange(n_pairs, dtype=np.int64), 2)
    obj_seeds = rng.integers(1, 2**31 - 1, size=2 * n_pairs, dtype=np.int64)

    fwhm_p = np.clip(rng.normal(0.70, 0.06, size=n_pairs), 0.55, 0.90)
    psf_e1_p = rng.normal(0.0, 0.025, size=n_pairs)
    psf_e2_p = rng.normal(0.0, 0.025, size=n_pairs)

    return {
        "hlr": hlr,
        "sersic_n": sersic_n,
        "e1_int": e_mag * np.cos(2.0 * phi),
        "e2_int": e_mag * np.sin(2.0 * phi),
        "snr": snr,
        "tomo_bin": tomo_bin,
        "dx": dx,
        "dy": dy,
        "pair_id": pair_id,
        "obj_seeds": obj_seeds,
        "psf_fwhm": np.repeat(fwhm_p, 2),
        "psf_e1": np.repeat(psf_e1_p, 2),
        "psf_e2": np.repeat(psf_e2_p, 2),
    }


def _render_chunk(args: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    """Render 4 shear-arm noiseless galaxy stamps + PSF stamps for a chunk."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, hlr, sersic_n, e1_int, e2_int, snr, dx, dy, psf_fwhm, psf_e1, psf_e2 = args
    n_c = len(hlr)
    g_arms = ((G_TRUE, 0.0), (-G_TRUE, 0.0), (0.0, G_TRUE), (0.0, -G_TRUE))
    imgs = np.empty((4, n_c, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_c, PSF_SIZE, PSF_SIZE), dtype=np.float32)

    for i in range(n_c):
        psf = galsim.Moffat(beta=3.5, fwhm=float(psf_fwhm[i])).shear(
            g1=float(psf_e1[i]), g2=float(psf_e2[i])
        )
        p_im = psf.drawImage(nx=PSF_SIZE, ny=PSF_SIZE, scale=PX_SCALE).array
        psfs[i] = (p_im / float(np.sum(p_im))).astype(np.float32)

        gal0 = galsim.Sersic(n=float(sersic_n[i]), half_light_radius=float(hlr[i])).shear(
            g1=float(e1_int[i]), g2=float(e2_int[i])
        )
        du_off = float(PX_SCALE * dx[i])
        dv_off = float(PX_SCALE * dy[i])
        ref_im = galsim.Convolve(gal0, psf).shift(du_off, dv_off).drawImage(
            nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PX_SCALE
        ).array
        norm_snr = float(np.sqrt(np.sum(ref_im * ref_im)))
        flux = float(snr[i]) / max(norm_snr, 1e-9)

        for ai, (g1_s, g2_s) in enumerate(g_arms):
            g_sh = gal0.withFlux(flux).shear(g1=g1_s, g2=g2_s).shift(du_off, dv_off)
            im = galsim.Convolve(g_sh, psf).drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PX_SCALE).array
            imgs[ai, i] = im.astype(np.float32)

    return s0, imgs, psfs


def _metacal_worker(args: tuple) -> tuple[int, dict[str, np.ndarray]]:
    """Run 5-branch ngmix GaussFit Metacal (mcal_0.707) matching Burst 16."""
    os.environ["OMP_NUM_THREADS"] = "1"
    s0, imgs, psfs, dx, dy, obj_seeds, sigma_passed = args
    n_c = len(imgs)
    rng = np.random.RandomState(12345)
    g_prior = ngmix.priors.GPriorBA(sigma=0.25, rng=rng)
    t_prior = ngmix.priors.FlatPrior(-10.0, 1e6, rng=rng)
    f_prior = ngmix.priors.FlatPrior(-1e4, 1e10, rng=rng)
    cen_prior = ngmix.priors.CenPrior(0.0, 0.0, 0.5, 0.5, rng=rng)
    prior = ngmix.joint_prior.PriorSimpleSep(cen_prior, g_prior, t_prior, f_prior)

    psf_runner = ngmix.runners.PSFRunner(
        fitter=ngmix.fitting.Fitter(model="gauss"),
        guesser=ngmix.guessers.SimplePSFGuesser(rng=rng),
    )
    runner = ngmix.runners.Runner(
        fitter=ngmix.fitting.Fitter(model="gauss", prior=prior),
        guesser=ngmix.guessers.TPSFFluxAndPriorGuesser(rng=rng, T=0.2, prior=prior),
    )
    boot = ngmix.metacal.MetacalBootstrapper(
        runner=runner,
        psf_runner=psf_runner,
        rng=rng,
        psf="gauss",
        types=["noshear", "1p", "1m", "2p", "2m"],
        step=0.01,
        fixnoise=True,
    )

    cols = {
        k: np.full(n_c, np.nan, dtype=np.float64)
        for k in (
            "e1", "e2", "e1_1p", "e1_1m", "e2_2p", "e2_2m",
            "snr", "snr_1p", "snr_1m", "snr_2p", "snr_2m",
            "Tratio", "Tratio_1p", "Tratio_1m", "Tratio_2p", "Tratio_2m",
        )
    }
    cols["flags"] = np.ones(n_c, dtype=np.int32)
    pad = (STAMP_SIZE - MCAL_STAMP_SIZE) // 2
    half_m = (MCAL_STAMP_SIZE - 1) / 2.0
    half_p = (PSF_SIZE - 1) / 2.0
    p_jac = ngmix.Jacobian(row=half_p, col=half_p, dudrow=0.0, dudcol=PX_SCALE, dvdrow=PX_SCALE, dvdcol=0.0)

    for i in range(n_c):
        try:
            rng.seed(int(obj_seeds[i]) & 0xFFFFFFFF)
            im_c = imgs[i, pad : pad + MCAL_STAMP_SIZE, pad : pad + MCAL_STAMP_SIZE].astype(np.float64)
            sig = float(sigma_passed[i])
            wgt = np.full_like(im_c, 1.0 / (sig * sig))
            jac = ngmix.Jacobian(
                row=half_m + float(dy[i]), col=half_m + float(dx[i]),
                dudrow=0.0, dudcol=PX_SCALE, dvdrow=PX_SCALE, dvdcol=0.0,
            )
            psf_obs = ngmix.Observation(
                image=psfs[i].astype(np.float64),
                jacobian=p_jac,
            )
            obs = ngmix.Observation(image=im_c, weight=wgt, jacobian=jac, psf=psf_obs)
            res, obs_dict = boot.go(obs)
            ns, r1p, r1m, r2p, r2m = res["noshear"], res["1p"], res["1m"], res["2p"], res["2m"]
            if (
                ns["flags"] == 0 and r1p["flags"] == 0 and r1m["flags"] == 0
                and r2p["flags"] == 0 and r2m["flags"] == 0
            ):
                t_ns = float(obs_dict["noshear"].psf.meta["result"]["T"])
                t_1p = float(obs_dict["1p"].psf.meta["result"]["T"])
                t_1m = float(obs_dict["1m"].psf.meta["result"]["T"])
                t_2p = float(obs_dict["2p"].psf.meta["result"]["T"])
                t_2m = float(obs_dict["2m"].psf.meta["result"]["T"])
                if min(t_ns, t_1p, t_1m, t_2p, t_2m) <= 0.0:
                    continue
                cols["flags"][i] = 0
                cols["e1"][i] = float(ns["g"][0])
                cols["e2"][i] = float(ns["g"][1])
                cols["e1_1p"][i] = float(r1p["g"][0])
                cols["e1_1m"][i] = float(r1m["g"][0])
                cols["e2_2p"][i] = float(r2p["g"][1])
                cols["e2_2m"][i] = float(r2m["g"][1])
                cols["snr"][i] = float(ns["s2n"])
                cols["snr_1p"][i] = float(r1p["s2n"])
                cols["snr_1m"][i] = float(r1m["s2n"])
                cols["snr_2p"][i] = float(r2p["s2n"])
                cols["snr_2m"][i] = float(r2m["s2n"])
                cols["Tratio"][i] = float(ns["T"] / t_ns)
                cols["Tratio_1p"][i] = float(r1p["T"] / t_1p)
                cols["Tratio_1m"][i] = float(r1m["T"] / t_1m)
                cols["Tratio_2p"][i] = float(r2p["T"] / t_2p)
                cols["Tratio_2m"][i] = float(r2m["T"] / t_2m)
        except Exception:
            continue
    return s0, cols


def _run_genshear(
    imgs: np.ndarray,
    psfs: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    sigma_sky: np.ndarray,
    obj_seeds: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run gs_0.4_smooth (genshear Moments)."""
    n_obj = len(imgs)
    half = (STAMP_SIZE - 1) / 2.0
    jac = np.array([[PX_SCALE, 0.0], [0.0, PX_SCALE]], dtype=np.float64)
    jacs = np.broadcast_to(jac[None, :, :], (n_obj, 2, 2)).copy()
    cens = np.column_stack([half + dy, half + dx])
    batch = StampBatch(
        images=imgs.astype(np.float32),
        masks=np.zeros((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=bool),
        psfs=psfs.astype(np.float32),
        jacobians=jacs,
        centres=cens,
        sigma=sigma_sky.astype(np.float64),
        obj_start=np.arange(n_obj + 1, dtype=np.int64),
        seed=obj_seeds.astype(np.uint64),
        object_id=np.arange(1, n_obj + 1, dtype=np.int64),
    )
    cfg = GsConfig(
        estimator="moments",
        selection=GsSelection(snr=(12.5, 500.0), size=(0.40, 9.0), delta=0.25),
        batch_size=256,
        epoch_budget=512,
    )
    est = gs_measure(batch, cfg)
    return {
        "e1": np.asarray(est.e[:, 0], dtype=np.float64),
        "e2": np.asarray(est.e[:, 1], dtype=np.float64),
        "w": np.asarray(est.w, dtype=np.float64),
        "Rw11": np.asarray(est.Rw[:, 0, 0], dtype=np.float64),
        "Rw22": np.asarray(est.Rw[:, 1, 1], dtype=np.float64),
        "flags": np.asarray(est.flags, dtype=np.int32),
    }


def _eval_metacal_arm(
    res_p1: dict[str, np.ndarray],
    res_m1: dict[str, np.ndarray],
    res_p2: dict[str, np.ndarray],
    res_m2: dict[str, np.ndarray],
    pair_id: np.ndarray,
) -> dict[str, float]:
    """Compute Metacal (mcal_0.707) shear bias (m1, m2, c1, c2) with selection response."""
    def _sel(c: dict[str, np.ndarray], suf: str = "") -> np.ndarray:
        return (
            (c["flags"] == 0)
            & (c[f"snr{suf}"] > 10.0)
            & (c[f"Tratio{suf}"] > 0.5)
        )

    def _est_g(c: dict[str, np.ndarray], axis: int) -> tuple[float, float, np.ndarray, np.ndarray]:
        m_ns = _sel(c, "")
        R_g = float(np.nanmean((c["e1_1p"][m_ns] - c["e1_1m"][m_ns]) / 0.02)) if axis == 1 else float(
            np.nanmean((c["e2_2p"][m_ns] - c["e2_2m"][m_ns]) / 0.02)
        )
        m_p = _sel(c, "_1p" if axis == 1 else "_2p")
        m_m = _sel(c, "_1m" if axis == 1 else "_2m")
        ek = "e1" if axis == 1 else "e2"
        R_s = float((np.nanmean(c[ek][m_p]) - np.nanmean(c[ek][m_m])) / 0.02)
        R_tot = R_g + R_s
        g_est = float(np.nanmean(c[ek][m_ns]) / max(R_tot, 1e-6))
        # Per-pair values for jackknife/paired error
        return g_est, R_tot, m_ns, np.where(m_ns, c[ek] / max(R_tot, 1e-6), np.nan)

    g1p, r1p, m1p, v1p = _est_g(res_p1, 1)
    g1m, r1m, m1m, v1m = _est_g(res_m1, 1)
    g2p, r2p, m2p, v2p = _est_g(res_p2, 2)
    g2m, r2m, m2m, v2m = _est_g(res_m2, 2)

    m1 = (g1p - g1m) / (2.0 * G_TRUE) - 1.0
    c1 = 0.5 * (g1p + g1m)
    m2 = (g2p - g2m) / (2.0 * G_TRUE) - 1.0
    c2 = 0.5 * (g2p + g2m)

    # Pair-averaged jackknife uncertainties
    n_p = int(pair_id.max()) + 1
    def _pair_err(vp: np.ndarray, vm: np.ndarray) -> tuple[float, float]:
        vp2 = vp.reshape(n_p, 2)
        vm2 = vm.reshape(n_p, 2)
        ok = np.all(np.isfinite(vp2), axis=1) & np.all(np.isfinite(vm2), axis=1)
        if int(np.sum(ok)) < 20:
            return float("nan"), float("nan")
        dp = np.mean(vp2[ok], axis=1)
        dm = np.mean(vm2[ok], axis=1)
        m_err = float(np.std((dp - dm) / (2.0 * G_TRUE), ddof=1) / np.sqrt(np.sum(ok)))
        c_err = float(np.std(0.5 * (dp + dm), ddof=1) / np.sqrt(np.sum(ok)))
        return m_err, c_err

    m1_err, c1_err = _pair_err(v1p, v1m)
    m2_err, c2_err = _pair_err(v2p, v2m)
    det_frac = float(0.25 * (np.mean(m1p) + np.mean(m1m) + np.mean(m2p) + np.mean(m2m)))
    return {
        "m1": float(m1), "m1_err": m1_err, "m2": float(m2), "m2_err": m2_err,
        "m_mean": float(0.5 * (m1 + m2)), "m_mean_err": float(0.5 * np.hypot(m1_err, m2_err)),
        "c1": float(c1), "c1_err": c1_err, "c2": float(c2), "c2_err": c2_err,
        "R_mean": float(0.25 * (r1p + r1m + r2p + r2m)),
        "det_frac": det_frac,
    }


def _eval_genshear_arm(
    res_p1: dict[str, np.ndarray],
    res_m1: dict[str, np.ndarray],
    res_p2: dict[str, np.ndarray],
    res_m2: dict[str, np.ndarray],
    pair_id: np.ndarray,
) -> dict[str, float]:
    """Compute genshear (gs_0.4_smooth) shear bias (m1, m2, c1, c2) with CRN pair errors."""
    def _est_g(c: dict[str, np.ndarray], axis: int) -> tuple[float, float, np.ndarray, np.ndarray]:
        ok = (c["flags"] == 0) & np.isfinite(c["e1"]) & np.isfinite(c["e2"]) & (c["w"] > 0.0)
        ek = "e1" if axis == 1 else "e2"
        rk = "Rw11" if axis == 1 else "Rw22"
        num = float(np.sum(c["w"][ok] * c[ek][ok]))
        den = float(np.sum(c[rk][ok]))
        g_est = num / max(den, 1e-12)
        mean_r = den / max(float(np.sum(c["w"][ok])), 1e-12)
        # Linearized per-object contribution for pair-averaged error
        v = np.where(ok, (c["w"] * c[ek] - g_est * c[rk]) / max(den / float(np.sum(ok)), 1e-12) + g_est, np.nan)
        return g_est, mean_r, ok, v

    g1p, r1p, ok1p, v1p = _est_g(res_p1, 1)
    g1m, r1m, ok1m, v1m = _est_g(res_m1, 1)
    g2p, r2p, ok2p, v2p = _est_g(res_p2, 2)
    g2m, r2m, ok2m, v2m = _est_g(res_m2, 2)

    m1 = (g1p - g1m) / (2.0 * G_TRUE) - 1.0
    c1 = 0.5 * (g1p + g1m)
    m2 = (g2p - g2m) / (2.0 * G_TRUE) - 1.0
    c2 = 0.5 * (g2p + g2m)

    n_p = int(pair_id.max()) + 1
    def _pair_err(vp: np.ndarray, vm: np.ndarray) -> tuple[float, float]:
        vp2 = vp.reshape(n_p, 2)
        vm2 = vm.reshape(n_p, 2)
        ok = np.all(np.isfinite(vp2), axis=1) & np.all(np.isfinite(vm2), axis=1)
        if int(np.sum(ok)) < 20:
            return float("nan"), float("nan")
        dp = np.mean(vp2[ok], axis=1)
        dm = np.mean(vm2[ok], axis=1)
        m_err = float(np.std((dp - dm) / (2.0 * G_TRUE), ddof=1) / np.sqrt(np.sum(ok)))
        c_err = float(np.std(0.5 * (dp + dm), ddof=1) / np.sqrt(np.sum(ok)))
        return m_err, c_err

    m1_err, c1_err = _pair_err(v1p, v1m)
    m2_err, c2_err = _pair_err(v2p, v2m)
    det_frac = float(0.25 * (np.mean(ok1p) + np.mean(ok1m) + np.mean(ok2p) + np.mean(ok2m)))
    return {
        "m1": float(m1), "m1_err": m1_err, "m2": float(m2), "m2_err": m2_err,
        "m_mean": float(0.5 * (m1 + m2)), "m_mean_err": float(0.5 * np.hypot(m1_err, m2_err)),
        "c1": float(c1), "c1_err": c1_err, "c2": float(c2), "c2_err": c2_err,
        "R_mean": float(0.25 * (r1p + r1m + r2p + r2m)),
        "det_frac": det_frac,
    }


def _rotate_stamp_to_filament_frame(stamp: np.ndarray, phi_rad: float) -> np.ndarray:
    """Rotate a 63x63 empty-sky stamp by -phi_rad so the external dust filament lies along +x."""
    angle_deg = -float(np.rad2deg(phi_rad))
    return ndimage.rotate(stamp, angle=angle_deg, reshape=False, order=3, mode="reflect")


def _build_noise_batch(
    arm_name: str,
    n_obj: int,
    white_base: np.ndarray,
    real_stamps: dict[str, Any],
) -> np.ndarray:
    """Construct the (n_obj, 63, 63) background+noise batch for a given arm.

    Identical CRN noise realizations are used across paired synthetic arms (and paired
    real-sky realizations across 90-deg CRN pairs) for crisp differential cancellation.
    """
    if arm_name == "white_ref":
        return white_base.copy()

    if arm_name.startswith("real_"):
        want_hi = "high_cirrus" in arm_name
        rot_fil = "filframe" in arm_name
        sel = np.flatnonzero(real_stamps["regime"] == (1 if want_hi else 0))
        rng = np.random.default_rng(20261221 + (100 if want_hi else 200))
        # Assign identical real-sky stamp to both members of each 90-deg CRN pair!
        n_pairs = n_obj // 2
        picks = rng.choice(sel, size=n_pairs, replace=True)
        out = np.empty((n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
        for pi, idx in enumerate(picks):
            st = real_stamps["stamps_63"][idx].astype(np.float64)
            sig = max(float(real_stamps["sigma_pix"][idx]), 1e-6)
            st = (st - float(np.median(st))) / sig
            if rot_fil:
                st = _rotate_stamp_to_filament_frame(st, float(real_stamps["phi_cirrus_rad"][idx]))
                # Re-normalize single-pixel RMS after spline rotation to match white_ref
                med = float(np.median(st))
                mad = max(1.4826 * float(np.median(np.abs(st - med))), 1e-6)
                st = (st - med) / mad
            out[2 * pi] = st.astype(np.float32)
            out[2 * pi + 1] = st.astype(np.float32)
        return out

    # Controlled synthetic cirrus ladder on top of white_base
    if arm_name.startswith("syn_grad_"):
        amp = float(arm_name.split("syn_grad_")[1].replace("p", "."))
        bg = make_cirrus_background_stamp(
            STAMP_SIZE, pixel_scale_arcsec=PX_SCALE, grad_amp_per_arcsec=amp, grad_angle_rad=0.0
        )
        return (white_base + bg[None, :, :]).astype(np.float32)

    if arm_name.startswith("syn_quad_"):
        q1 = float(arm_name.split("syn_quad_")[1].replace("p", "."))
        bg = make_cirrus_background_stamp(
            STAMP_SIZE, pixel_scale_arcsec=PX_SCALE, q1_per_arcsec2=q1, q2_per_arcsec2=0.0
        )
        return (white_base + bg[None, :, :]).astype(np.float32)

    if arm_name.startswith("syn_lap_"):
        lap = float(arm_name.split("syn_lap_")[1].replace("p", "."))
        bg = make_cirrus_background_stamp(
            STAMP_SIZE, pixel_scale_arcsec=PX_SCALE, laplacian_per_arcsec2=lap
        )
        return (white_base + bg[None, :, :]).astype(np.float32)

    if arm_name in ("syn_filament_p95", "syn_filament_10x"):
        rms = 0.15 if arm_name == "syn_filament_p95" else 1.50
        n_pairs = n_obj // 2
        out = white_base.copy()
        for pi in range(n_pairs):
            bg = make_cirrus_background_stamp(
                STAMP_SIZE,
                pixel_scale_arcsec=PX_SCALE,
                filament_rms=rms,
                filament_alpha=2.9,
                filament_angle_rad=0.0,
                filament_anisotropy=3.0,
                seed=900000 + pi,
            ).astype(np.float32)
            out[2 * pi] += bg
            out[2 * pi + 1] += bg
        return out

    raise ValueError(f"Unknown arm_name: {arm_name}")


def main() -> None:
    t0 = time.time()
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "16"))
    log(f"Starting Burst 21 Stage 2 with N_PAIRS={N_PAIRS} ({2*N_PAIRS} galaxies/arm), workers={n_workers}...")

    stage1_meta = json.loads(STAGE1_JSON.read_text())
    s1_npz = np.load(STAGE1_NPZ)
    real_stamps = {k: s1_npz[k] for k in s1_npz.files}
    log(
        f"Loaded {real_stamps['stamps_63'].shape[0]} Stage 1 empty-sky stamps "
        f"(high_cirrus={int(np.sum(real_stamps['regime']==1))}, low_cirrus={int(np.sum(real_stamps['regime']==0))})."
    )

    pop = sample_dr1_population(N_PAIRS, seed=20261221)
    n_obj = len(pop["hlr"])

    # Render noiseless Euclid DR1 galaxies once across 4 shear arms
    log("Rendering noiseless Euclid DR1 S1-S4 galaxy stamps across 4 shear arms...")
    chunk_sz = max(1, (n_obj + n_workers - 1) // n_workers)
    render_tasks = []
    for s0 in range(0, n_obj, chunk_sz):
        s1 = min(n_obj, s0 + chunk_sz)
        render_tasks.append((
            s0,
            pop["hlr"][s0:s1], pop["sersic_n"][s0:s1],
            pop["e1_int"][s0:s1], pop["e2_int"][s0:s1],
            pop["snr"][s0:s1], pop["dx"][s0:s1], pop["dy"][s0:s1],
            pop["psf_fwhm"][s0:s1], pop["psf_e1"][s0:s1], pop["psf_e2"][s0:s1],
        ))
    clean_imgs = np.empty((4, n_obj, STAMP_SIZE, STAMP_SIZE), dtype=np.float32)
    psfs = np.empty((n_obj, PSF_SIZE, PSF_SIZE), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for s0, im_c, p_c in ex.map(_render_chunk, render_tasks):
            clean_imgs[:, s0 : s0 + im_c.shape[1]] = im_c
            psfs[s0 : s0 + p_c.shape[0]] = p_c
    log(f"Rendered {n_obj} galaxies x 4 shear arms in {time.time() - t0:.1f}s.")

    # Fixed CRN white Gaussian noise base (shared by pair members for crisp cancellation)
    rng_w = np.random.default_rng(20269921)
    w_pairs = rng_w.standard_normal((N_PAIRS, STAMP_SIZE, STAMP_SIZE)).astype(np.float32)
    white_base = np.repeat(w_pairs, 2, axis=0)
    sigma_ones = np.ones(n_obj, dtype=np.float64)

    arms = [
        "white_ref",
        "real_low_cirrus_pixframe",
        "real_high_cirrus_pixframe",
        "real_low_cirrus_filframe",
        "real_high_cirrus_filframe",
        "syn_grad_0p005",
        "syn_grad_0p020",
        "syn_grad_0p050",
        "syn_grad_0p150",
        "syn_quad_0p005",
        "syn_quad_0p020",
        "syn_quad_0p050",
        "syn_lap_0p020",
        "syn_filament_p95",
        "syn_filament_10x",
    ]

    results: dict[str, Any] = {}
    for arm in arms:
        ta = time.time()
        bg = _build_noise_batch(arm, n_obj, white_base, real_stamps)
        gs_arms: list[dict[str, np.ndarray]] = []
        mc_arms: list[dict[str, np.ndarray]] = []

        for ai in range(4):
            obs_imgs = clean_imgs[ai] + bg
            # Apply DES Y3/Y6 noise-replacement uberseg (Pruned #10)
            rng_u = np.random.default_rng(77000 + ai * 1000)
            for oi in range(n_obj):
                obs_imgs[oi] = _uberseg_noise_replace(obs_imgs[oi], 1.0, rng_u).astype(np.float32)

            gs_res = _run_genshear(
                obs_imgs, psfs, pop["dx"], pop["dy"], sigma_ones, pop["obj_seeds"]
            )
            gs_arms.append(gs_res)

            mc_tasks = []
            for s0 in range(0, n_obj, chunk_sz):
                s1 = min(n_obj, s0 + chunk_sz)
                mc_tasks.append((
                    s0, obs_imgs[s0:s1], psfs[s0:s1],
                    pop["dx"][s0:s1], pop["dy"][s0:s1],
                    pop["obj_seeds"][s0:s1], sigma_ones[s0:s1],
                ))
            mc_full: dict[str, np.ndarray] | None = None
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for s0, mc_c in ex.map(_metacal_worker, mc_tasks):
                    if mc_full is None:
                        mc_full = {k: np.empty(n_obj, dtype=v.dtype) for k, v in mc_c.items()}
                    for k, v in mc_c.items():
                        mc_full[k][s0 : s0 + len(v)] = v
            mc_arms.append(mc_full)  # type: ignore[arg-type]

        gs_sum = _eval_genshear_arm(gs_arms[0], gs_arms[1], gs_arms[2], gs_arms[3], pop["pair_id"])
        mc_sum = _eval_metacal_arm(mc_arms[0], mc_arms[1], mc_arms[2], mc_arms[3], pop["pair_id"])
        results[arm] = {
            "gs_0.4_smooth": gs_sum,
            "mcal_0.707": mc_sum,
            "elapsed_s": time.time() - ta,
        }
        log(
            f"  [{arm:26s}] gs: m={gs_sum['m_mean']:+.5f}±{gs_sum['m_mean_err']:.5f}, "
            f"c1={gs_sum['c1']:+.5f}±{gs_sum['c1_err']:.5f}, c2={gs_sum['c2']:+.5f}±{gs_sum['c2_err']:.5f} | "
            f"mcal: m={mc_sum['m_mean']:+.5f}±{mc_sum['m_mean_err']:.5f}, "
            f"c1={mc_sum['c1']:+.5f}±{mc_sum['c1_err']:.5f}, c2={mc_sum['c2']:+.5f}±{mc_sum['c2_err']:.5f} "
            f"({time.time() - ta:.1f}s)"
        )

    # Compute differential High-Cirrus minus Low-Cirrus contrast & synthetic scaling laws
    def _diff(arm_a: str, arm_b: str, est: str) -> dict[str, float]:
        a, b = results[arm_a][est], results[arm_b][est]
        return {
            "dm_mean": float(a["m_mean"] - b["m_mean"]),
            "dm_mean_err": float(np.hypot(a["m_mean_err"], b["m_mean_err"])),
            "dc1": float(a["c1"] - b["c1"]),
            "dc1_err": float(np.hypot(a["c1_err"], b["c1_err"])),
            "dc2": float(a["c2"] - b["c2"]),
            "dc2_err": float(np.hypot(a["c2_err"], b["c2_err"])),
        }

    contrasts = {
        "real_hi_minus_lo_pixframe": {
            est: _diff("real_high_cirrus_pixframe", "real_low_cirrus_pixframe", est)
            for est in ("gs_0.4_smooth", "mcal_0.707")
        },
        "real_hi_minus_lo_filframe": {
            est: _diff("real_high_cirrus_filframe", "real_low_cirrus_filframe", est)
            for est in ("gs_0.4_smooth", "mcal_0.707")
        },
    }

    # Propagate high-cirrus filament-frame bias into UNIONS xi_+(theta) & xi_B(theta) budgets
    dust_xi = stage1_meta["dust_quadrupole_xi"]
    q_xip = np.asarray(dust_xi["xi_plus_q_norm"], dtype=np.float64)
    q_xim = np.asarray(dust_xi["xi_minus_q_norm"], dtype=np.float64)
    q_var = float(dust_xi["var_q_norm"])
    if STAGE3_JSON.exists():
        s3 = json.loads(STAGE3_JSON.read_text())
        xip_fid = np.asarray(s3["mock_5bin_3x2pt_fisher_bias"]["xi_plus_fid_mean"], dtype=np.float64)
    else:
        theta = np.asarray(dust_xi["theta_arcmin"], dtype=np.float64)
        xip_fid = 2.5e-5 * (theta / 10.0) ** (-0.85)

    budgets = CirrusBudgetThresholds()
    xi_projection: dict[str, Any] = {}
    for est in ("gs_0.4_smooth", "mcal_0.707"):
        c_fil = contrasts["real_hi_minus_lo_filframe"][est]
        imp = compute_cirrus_additive_xi_impact(
            dc_parallel=c_fil["dc1"],
            dc_cross=c_fil["dc2"],
            dm_mean=c_fil["dm_mean"],
            cirrus_q_xi_plus=q_xip,
            cirrus_q_xi_minus=q_xim,
            cirrus_q_var=q_var,
            xi_plus_fiducial=xip_fid,
        )
        xi_projection[est] = {
            "high_cirrus_95p": imp,
            "passes_dm_budget": bool(abs(c_fil["dm_mean"]) < budgets.max_abs_dm),
            "passes_dc_budget": bool(max(abs(c_fil["dc1"]), abs(c_fil["dc2"])) < budgets.max_abs_dc),
            "passes_dxi_budget": bool(imp["max_abs_frac_dxi_plus_tot"] < budgets.max_frac_dxi_plus),
        }

    out_json = DELTA_DIR / "burst21_cirrus_shear_sims.json"
    payload = {
        "n_pairs": N_PAIRS,
        "g_true": G_TRUE,
        "arms": results,
        "contrasts": contrasts,
        "xi_projection": xi_projection,
        "budgets": {
            "max_abs_dm": budgets.max_abs_dm,
            "max_abs_dc": budgets.max_abs_dc,
            "max_frac_dxi_plus": budgets.max_frac_dxi_plus,
        },
        "elapsed_s": time.time() - t0,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    log(f"Saved {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
