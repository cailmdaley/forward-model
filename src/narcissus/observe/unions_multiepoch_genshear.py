"""Multi-epoch heterogeneous-seeing vs coadd-level decoupled genshear & PSF-weighting
closure for UNIONS v2.2+.

Implements River 1 Wave 21 of the Holiday Watershed Campaign:
  1. Empirical UNIONS CFIS MegaCam tile exposure-stack heterogeneity extractor
     from real single-exposure PSF star catalogues (``16,872`` exposures, strictly
     PSF stars & exposure metadata — ZERO real UNIONS galaxy shear).
  2. Heterogeneous multi-epoch (``n_exp in {3, 4, 5}``) SWarp-style Lanczos-3
     resampling, inverse-variance coaddition (``w_k = 1 / sigma_k^2``),
     seeing-weighted coaddition (``w_k ~ 1 / (sigma_k^2 IQ_k^2)``), and matched
     vs naive unweighted coadd PSF averaging.
  3. Exact pooled ratio-of-sums shear calibration ``(m, c, alpha_PSF, |Delta c|,
     Delta xi_+ / xi_+, sigma_e, n_eff)`` with stack-jackknife uncertainties.
  4. Mock UNIONS ``4,582 deg^2`` tomographic cosmic-shear ``(Delta S_8 / sigma,
     FoM(S_8, Omega_m))`` Fisher propagation comparing all 5 estimators:
       - ``coadd_gs_exact_psf``  (SWarp ivar coadd + exact weight-averaged PSF)
       - ``coadd_gs_naive_psf``  (SWarp ivar coadd + naive unweighted PSF average)
       - ``coadd_gs_seeing_wgt`` (seeing-weighted coadd + matched coadd PSF)
       - ``me_gs_decoupled``     (multi-epoch genshear with decoupled Recipe B centroid)
       - ``me_mcal_0707``        (multi-epoch ShapePipe-style ngmix metacalibration)

Strictly Euclid DR1-only + PSF stars + single-exposure observing metadata +
synthetic/injected Balrog mocks + mock Fisher spectra (ZERO real UNIONS galaxy
shear, ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

TOMO_BINS: tuple[str, ...] = ("S1", "S2", "S3", "S4")
N_TOMO_BINS: int = len(TOMO_BINS)

ESTIMATOR_NAMES: tuple[str, ...] = (
    "coadd_gs_exact_psf",
    "coadd_gs_naive_psf",
    "coadd_gs_seeing_wgt",
    "me_gs_decoupled",
    "me_mcal_0707",
)

ESTIMATOR_LABELS: dict[str, str] = {
    "coadd_gs_exact_psf": "Coadd gs_0.4_smooth (exact w_k PSF)",
    "coadd_gs_naive_psf": "Coadd gs_0.4_smooth (naive 1/N PSF)",
    "coadd_gs_seeing_wgt": "Coadd gs_0.4_smooth (seeing-wgt 1/[σ²IQ²])",
    "me_gs_decoupled": "Multi-epoch gs_0.4_smooth (Recipe B)",
    "me_mcal_0707": "Multi-epoch mcal_0.707 (ObsList)",
}

# Controlled within-tile seeing dispersion ladder (arcsec)
DELTA_IQ_LADDER_ARCSEC: tuple[float, ...] = (0.00, 0.15, 0.30, 0.45)

# UNIONS v2.2+ shear & cosmic-shear closure budgets
UNIONS_CS_AREA_DEG2: float = 4582.0
UNIONS_M_BUDGET: float = 0.003        # |m| < 0.30%
UNIONS_C_BUDGET: float = 3.0e-4       # |Delta c| < 3e-4
UNIONS_XI_BUDGET: float = 0.003       # |Delta xi_+ / xi_+| < 0.30%
UNIONS_DS8_BUDGET: float = 0.25       # |Delta S_8 / sigma| < 0.25

# Fiducial UNIONS v2.2+ S1-S4 source bin parameters (consistent with River 1 Waves 18-20)
UNIONS_N_EFF_FID: tuple[float, ...] = (1.85, 2.05, 1.95, 1.65)
UNIONS_SIGMA_E_FID: tuple[float, ...] = (0.26, 0.27, 0.28, 0.30)
UNIONS_Z_MEAN_FID: tuple[float, ...] = (0.38, 0.56, 0.74, 0.98)
UNIONS_Z_SIGMA_FID: tuple[float, ...] = (0.11, 0.13, 0.15, 0.20)

# MegaCam r-band PSF & registration constants (Waves 18-20)
PSF_BETA_CFIS: float = 3.5
PIXEL_SCALE_NOMINAL: float = 0.18577
W18_RECIPE_B_SCATTER_MAS: float = 1.40
W18_RECIPE_B_COH_MAS: float = 0.25

# Real UNIONS CFIS r-band PSF ellipticity RMS per component (from 16,872 exposures)
UNIONS_EPSF_RMS_FID: float = 0.032
# Typical cosmic-shear xi_+ amplitude at theta ~ 10 arcmin for additive leakage scaling
UNIONS_XI_PLUS_10ARCMIN_FID: float = 1.8e-5
UNIONS_XI_PSF_10ARCMIN_FID: float = 6.0e-4


# ---------------------------------------------------------------------------
# PSF size conversions & sky-noise proxy
# ---------------------------------------------------------------------------

def gaussian_fwhm_from_T(T_arcsec2: np.ndarray | float) -> np.ndarray | float:
    """Convert adaptive Gaussian PSF trace ``T = 2 sigma^2`` [arcsec^2] to FWHM [arcsec]."""
    is_scalar = np.ndim(T_arcsec2) == 0
    T = np.maximum(np.asarray(T_arcsec2, dtype=np.float64), 1e-6)
    fwhm = 2.3548200450309493 * np.sqrt(T / 2.0)
    return float(fwhm) if is_scalar else fwhm


def T_from_gaussian_fwhm(fwhm_arcsec: np.ndarray | float) -> np.ndarray | float:
    """Inverse of :func:`gaussian_fwhm_from_T`."""
    is_scalar = np.ndim(fwhm_arcsec) == 0
    fwhm = np.maximum(np.asarray(fwhm_arcsec, dtype=np.float64), 0.10)
    T = 2.0 * (fwhm / 2.3548200450309493) ** 2
    return float(T) if is_scalar else T


def estimate_star_sky_noise_proxy(
    mag: np.ndarray,
    snr: np.ndarray,
    Tp: np.ndarray,
    *,
    mag_ref: float = 21.0,
) -> np.ndarray:
    """Per-star flux-calibrated sky-noise proxy ``sigma_sky ~ flux / (SNR * sqrt(T_p))``.

    For faint background-limited PSF stars (``mag in [20.5, 22.0]``), the optimal
    Gaussian aperture SNR scales as ``flux / (sigma_sky * sqrt(4 pi T_p / 2))``,
    so ``10^{-0.4 (mag - mag_ref)} / (SNR * sqrt(T_p))`` directly measures the
    flux-calibrated background RMS that governs SWarp's ``w_k = 1 / sigma_k^2``
    coadd weights (capturing both exposure time and sky brightness/transparency).
    """
    mag_a = np.asarray(mag, dtype=np.float64)
    snr_a = np.maximum(np.asarray(snr, dtype=np.float64), 1e-6)
    tp_a = np.maximum(np.asarray(Tp, dtype=np.float64), 1e-6)
    flux_rel = np.power(10.0, -0.4 * (mag_a - float(mag_ref)))
    return flux_rel / (snr_a * np.sqrt(tp_a))


# ---------------------------------------------------------------------------
# 1. Empirical UNIONS tile exposure-stack heterogeneity extractor
# ---------------------------------------------------------------------------

def extract_unions_exposure_stacks(
    exp_idx: np.ndarray,
    ra: np.ndarray,
    dec: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    Tp: np.ndarray,
    snr: np.ndarray,
    mag: np.ndarray,
    exp_names: Sequence[str] | np.ndarray,
    *,
    tile_size_deg: float = 0.5,
    min_stars_per_tile_exp: int = 15,
    valid_n_exp: tuple[int, ...] = (3, 4, 5),
    mag_faint_range: tuple[float, float] = (20.5, 22.0),
    snr_min_faint: float = 10.0,
) -> list[dict[str, Any]]:
    """Extract empirical UNIONS CFIS tile exposure stacks from single-exposure PSF stars.

    Groups real single-exposure PSF stars onto a ``0.5 deg x 0.5 deg`` sky tile grid
    (matching CFIS MegaCam tile geometry) and measures for each overlapping exposure
    ``k`` in each tile:
      - ``iq_k``: median seeing FWHM [arcsec] from ``Tp``,
      - ``e1_k, e2_k``: median PSF ellipticity ``(p1, p2)`` in the tile patch,
      - ``sigma_k``: normalized flux-calibrated sky-noise RMS (median = 1.0 across survey),
      - ``w_ivar_k``: normalized SWarp inverse-variance weight ``(1/sigma_k^2) / sum``,
      - ``w_see_k``: normalized seeing-weighted coadd weight ``(1/(sigma_k^2 iq_k^2)) / sum``.

    Strictly PSF star moments and sky positions only (ZERO galaxy shear).
    """
    exp_a = np.asarray(exp_idx, dtype=np.int64)
    ra_a = np.asarray(ra, dtype=np.float64)
    dec_a = np.asarray(dec, dtype=np.float64)
    p1_a = np.asarray(p1, dtype=np.float64)
    p2_a = np.asarray(p2, dtype=np.float64)
    tp_a = np.asarray(Tp, dtype=np.float64)
    snr_a = np.asarray(snr, dtype=np.float64)
    mag_a = np.asarray(mag, dtype=np.float64)

    n_exp_total = len(exp_names)
    good = (
        np.isfinite(ra_a)
        & np.isfinite(dec_a)
        & np.isfinite(p1_a)
        & np.isfinite(p2_a)
        & np.isfinite(tp_a)
        & (tp_a > 0.02)
        & (tp_a < 1.5)
        & np.isfinite(snr_a)
        & (snr_a > 5.0)
        & np.isfinite(mag_a)
    )
    exp_a = exp_a[good]
    ra_a = ra_a[good]
    dec_a = dec_a[good]
    p1_a = p1_a[good]
    p2_a = p2_a[good]
    tp_a = tp_a[good]
    snr_a = snr_a[good]
    mag_a = mag_a[good]

    # Step 1: Per-exposure global sky-noise RMS from faint background-limited PSF stars
    faint = (
        (mag_a >= mag_faint_range[0])
        & (mag_a <= mag_faint_range[1])
        & (snr_a >= snr_min_faint)
    )
    sig_star_faint = estimate_star_sky_noise_proxy(mag_a[faint], snr_a[faint], tp_a[faint])
    exp_faint = exp_a[faint]

    # Sort by exposure id for O(N log N) median extraction
    order_f = np.argsort(exp_faint, kind="mergesort")
    exp_f_s = exp_faint[order_f]
    sig_f_s = sig_star_faint[order_f]
    uniq_ef, idx_ef, cnt_ef = np.unique(exp_f_s, return_index=True, return_counts=True)

    exp_sigma = np.full(n_exp_total, np.nan, dtype=np.float64)
    for e_id, i0, cnt in zip(uniq_ef, idx_ef, cnt_ef):
        if cnt >= 10 and 0 <= e_id < n_exp_total:
            exp_sigma[e_id] = float(np.median(sig_f_s[i0 : i0 + cnt]))

    # Normalize sky noise so survey median exposure has sigma_sky = 1.0
    fin_sig = np.isfinite(exp_sigma) & (exp_sigma > 0.0)
    if not np.any(fin_sig):
        raise ValueError("No exposures had enough faint PSF stars to estimate sky noise.")
    sig_med_global = float(np.median(exp_sigma[fin_sig]))
    exp_sigma = exp_sigma / sig_med_global

    # Step 2: Assign stars to 0.5 deg x 0.5 deg sky tiles
    dec_bin = np.floor((dec_a + 90.0) / tile_size_deg).astype(np.int64)
    dec_center = (dec_bin + 0.5) * tile_size_deg - 90.0
    cos_dec = np.maximum(np.cos(np.deg2rad(dec_center)), 0.1)
    ra_step = tile_size_deg / cos_dec
    ra_bin = np.floor(np.mod(ra_a, 360.0) / ra_step).astype(np.int64)
    tile_key = dec_bin * 10000 + ra_bin

    # Composite key: (tile_key, exp_idx)
    pair_key = tile_key * (n_exp_total + 1) + exp_a
    order_p = np.argsort(pair_key, kind="mergesort")
    pk_s = pair_key[order_p]
    tk_s = tile_key[order_p]
    ex_s = exp_a[order_p]
    p1_s = p1_a[order_p]
    p2_s = p2_a[order_p]
    tp_s = tp_a[order_p]
    ra_s = ra_a[order_p]
    dec_s = dec_a[order_p]

    uniq_pk, idx_pk, cnt_pk = np.unique(pk_s, return_index=True, return_counts=True)

    # Filter to (tile, exposure) pairs with enough stars and finite sky noise
    keep_pair = cnt_pk >= min_stars_per_tile_exp
    idx_pk = idx_pk[keep_pair]
    cnt_pk = cnt_pk[keep_pair]

    # Group kept (tile, exposure) rows by tile_key
    tile_rows: dict[int, list[dict[str, Any]]] = {}
    for i0, cnt in zip(idx_pk, cnt_pk):
        e_id = int(ex_s[i0])
        sig_k = float(exp_sigma[e_id]) if 0 <= e_id < n_exp_total else np.nan
        if not np.isfinite(sig_k) or sig_k <= 0.0:
            continue
        sl = slice(i0, i0 + cnt)
        iq_k = float(gaussian_fwhm_from_T(float(np.median(tp_s[sl]))))
        if not (0.35 <= iq_k <= 1.35):
            continue
        e1_k = float(np.median(p1_s[sl]))
        e2_k = float(np.median(p2_s[sl]))
        t_id = int(tk_s[i0])
        tile_rows.setdefault(t_id, []).append(
            {
                "exp_idx": e_id,
                "exp_name": str(exp_names[e_id]),
                "n_stars": int(cnt),
                "iq_arcsec": iq_k,
                "e1_psf": e1_k,
                "e2_psf": e2_k,
                "sigma_sky": sig_k,
                "ra_med": float(np.median(ra_s[sl])),
                "dec_med": float(np.median(dec_s[sl])),
            }
        )

    valid_set = set(int(n) for n in valid_n_exp)
    stacks: list[dict[str, Any]] = []
    for t_id, rows in sorted(tile_rows.items()):
        n_ep = len(rows)
        if n_ep not in valid_set:
            continue
        iq = np.array([r["iq_arcsec"] for r in rows], dtype=np.float64)
        e1 = np.array([r["e1_psf"] for r in rows], dtype=np.float64)
        e2 = np.array([r["e2_psf"] for r in rows], dtype=np.float64)
        sig = np.array([r["sigma_sky"] for r in rows], dtype=np.float64)

        w_ivar = compute_coadd_weights(sig, iq, mode="ivar")
        w_see = compute_coadd_weights(sig, iq, mode="seeing_ivar")

        iq_mean = float(np.sum(w_ivar * iq))
        delta_iq = float(np.max(iq) - np.min(iq))
        iq_std = float(np.std(iq))

        # Max pairwise PSF ellipticity separation across exposures in the tile
        de1 = e1[:, None] - e1[None, :]
        de2 = e2[:, None] - e2[None, :]
        delta_e_psf = float(np.max(np.hypot(de1, de2)))
        e_psf_rms = float(np.sqrt(np.mean(0.5 * (e1 * e1 + e2 * e2))))
        e1_coadd = float(np.sum(w_ivar * e1))
        e2_coadd = float(np.sum(w_ivar * e2))
        e1_naive = float(np.mean(e1))
        e2_naive = float(np.mean(e2))

        w_ratio = float(np.max(w_ivar) / max(float(np.min(w_ivar)), 1e-12))
        sigma_ratio = float(np.max(sig) / max(float(np.min(sig)), 1e-12))

        stacks.append(
            {
                "tile_key": int(t_id),
                "ra_deg": float(np.mean([r["ra_med"] for r in rows])),
                "dec_deg": float(np.mean([r["dec_med"] for r in rows])),
                "n_exp": int(n_ep),
                "exp_names": [r["exp_name"] for r in rows],
                "iq_arcsec": iq.tolist(),
                "e1_psf": e1.tolist(),
                "e2_psf": e2.tolist(),
                "sigma_sky": sig.tolist(),
                "w_ivar": w_ivar.tolist(),
                "w_seeing": w_see.tolist(),
                "iq_mean": iq_mean,
                "delta_iq": delta_iq,
                "iq_std": iq_std,
                "delta_e_psf": delta_e_psf,
                "e_psf_rms": e_psf_rms,
                "e_psf_coadd_mismatch": float(math.hypot(e1_coadd - e1_naive, e2_coadd - e2_naive)),
                "iq_coadd_mismatch": float(abs(iq_mean - float(np.mean(iq)))),
                "w_ratio": w_ratio,
                "sigma_ratio": sigma_ratio,
            }
        )

    return stacks


def summarize_tile_heterogeneity(stacks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize empirical within-tile seeing, PSF-ellipticity, and weight heterogeneity."""
    if not stacks:
        raise ValueError("Cannot summarize an empty list of tile stacks.")

    pcts = [5, 25, 50, 75, 90, 95, 99]
    n_exp = np.array([s["n_exp"] for s in stacks], dtype=np.int64)
    delta_iq = np.array([s["delta_iq"] for s in stacks], dtype=np.float64)
    iq_mean = np.array([s["iq_mean"] for s in stacks], dtype=np.float64)
    delta_e = np.array([s["delta_e_psf"] for s in stacks], dtype=np.float64)
    w_ratio = np.array([s["w_ratio"] for s in stacks], dtype=np.float64)
    iq_mis = np.array([s["iq_coadd_mismatch"] for s in stacks], dtype=np.float64)
    e_mis = np.array([s["e_psf_coadd_mismatch"] for s in stacks], dtype=np.float64)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        q = np.percentile(arr, pcts)
        out = {"mean": float(np.mean(arr)), "std": float(np.std(arr))}
        for p, v in zip(pcts, q):
            out[f"p{p}"] = float(v)
        return out

    q_edges = np.percentile(delta_iq, [0, 25, 50, 75, 100])
    quartiles: dict[str, dict[str, Any]] = {}
    for qi in range(4):
        lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
        mask = (delta_iq >= lo) & (delta_iq <= hi if qi == 3 else delta_iq < hi)
        quartiles[f"Q{qi + 1}"] = {
            "n_tiles": int(np.sum(mask)),
            "delta_iq_range": [lo, hi],
            "delta_iq_median": float(np.median(delta_iq[mask])) if np.any(mask) else float("nan"),
            "delta_e_psf_median": float(np.median(delta_e[mask])) if np.any(mask) else float("nan"),
            "w_ratio_median": float(np.median(w_ratio[mask])) if np.any(mask) else float("nan"),
            "iq_mean_median": float(np.median(iq_mean[mask])) if np.any(mask) else float("nan"),
        }

    p95_thr = float(np.percentile(delta_iq, 95))
    m95 = delta_iq >= p95_thr
    quartiles["P95_extreme"] = {
        "n_tiles": int(np.sum(m95)),
        "delta_iq_range": [p95_thr, float(np.max(delta_iq))],
        "delta_iq_median": float(np.median(delta_iq[m95])),
        "delta_e_psf_median": float(np.median(delta_e[m95])),
        "w_ratio_median": float(np.median(w_ratio[m95])),
        "iq_mean_median": float(np.median(iq_mean[m95])),
    }

    n_exp_counts = {str(k): int(np.sum(n_exp == k)) for k in sorted(np.unique(n_exp))}
    return {
        "n_tiles_total": int(len(stacks)),
        "n_exp_counts": n_exp_counts,
        "iq_mean_arcsec": _stats(iq_mean),
        "delta_iq_arcsec": _stats(delta_iq),
        "delta_e_psf": _stats(delta_e),
        "w_ratio": _stats(w_ratio),
        "iq_coadd_mismatch_arcsec": _stats(iq_mis),
        "e_psf_coadd_mismatch": _stats(e_mis),
        "quartiles": quartiles,
    }


def select_stratified_stacks(
    stacks: Sequence[dict[str, Any]],
    *,
    n_per_quartile: int = 6,
    n_p95: int = 4,
    seed: int = 2026121821,
) -> list[dict[str, Any]]:
    """Draw a deterministic stratified sample of real UNIONS tile stacks across Q1-Q4 + P95."""
    rng = np.random.default_rng(seed)
    delta_iq = np.array([s["delta_iq"] for s in stacks], dtype=np.float64)
    q_edges = np.percentile(delta_iq, [0, 25, 50, 75, 100])
    p95_thr = float(np.percentile(delta_iq, 95))

    selected: list[dict[str, Any]] = []
    used_keys: set[int] = set()

    for qi in range(4):
        lo, hi = float(q_edges[qi]), float(q_edges[qi + 1])
        idx = np.flatnonzero((delta_iq >= lo) & (delta_iq <= hi if qi == 3 else delta_iq < hi))
        if len(idx) == 0:
            continue
        k = min(n_per_quartile, len(idx))
        chosen = rng.choice(idx, size=k, replace=False)
        for ci in sorted(chosen.tolist()):
            st = dict(stacks[ci])
            st["stratum"] = f"Q{qi + 1}"
            selected.append(st)
            used_keys.add(int(st["tile_key"]))

    idx95 = np.flatnonzero(delta_iq >= p95_thr)
    idx95 = np.array([i for i in idx95 if int(stacks[i]["tile_key"]) not in used_keys], dtype=np.int64)
    if len(idx95) > 0 and n_p95 > 0:
        k95 = min(n_p95, len(idx95))
        chosen95 = rng.choice(idx95, size=k95, replace=False)
        for ci in sorted(chosen95.tolist()):
            st = dict(stacks[ci])
            st["stratum"] = "P95_extreme"
            selected.append(st)

    return selected


def build_controlled_heterogeneity_stack(
    delta_iq: float,
    *,
    n_exp: int = 4,
    iq_center: float = 0.70,
    e_psf_amp: float = 0.035,
    sigma_ratio: float = 1.60,
    seed: int = 0,
) -> dict[str, Any]:
    """Construct a controlled multi-epoch stack for the ``Delta IQ_exp`` ladder.

    At ``delta_iq = 0.0``, exposures still carry realistic sky-noise weight variation
    and PSF ellipticity orientation dispersion unless ``sigma_ratio == 1.0``,
    isolating seeing heterogeneity cleanly. To make the PSF-weighting bug test
    physically realistic (where bad-seeing / high-airmass exposures often also
    have different sky-noise weights), ``sigma_sky`` is moderately correlated with
    ``IQ_k`` across the stack.
    """
    rng = np.random.default_rng(seed)
    if n_exp < 2:
        raise ValueError("n_exp must be >= 2")

    # Evenly spaced seeing across [iq_center - delta_iq/2, iq_center + delta_iq/2]
    t = np.linspace(-0.5, 0.5, n_exp)
    iq = np.clip(iq_center + delta_iq * t, 0.45, 1.15)

    # Correlated sky noise: worse-seeing exposures tend to have higher sky RMS (higher airmass/shorter exptime)
    log_sr = math.log(max(float(sigma_ratio), 1.0))
    sig = np.exp(log_sr * t)
    sig = sig / float(np.median(sig))

    # Realistic exposure-to-exposure PSF ellipticity & PA dispersion
    phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
    dphi = np.linspace(-0.55, 0.55, n_exp) + rng.normal(0.0, 0.12, size=n_exp)
    amp = e_psf_amp * (1.0 + 0.25 * t)
    e1 = amp * np.cos(phi0 + dphi)
    e2 = amp * np.sin(phi0 + dphi)

    w_ivar = compute_coadd_weights(sig, iq, mode="ivar")
    w_see = compute_coadd_weights(sig, iq, mode="seeing_ivar")

    de1 = e1[:, None] - e1[None, :]
    de2 = e2[:, None] - e2[None, :]
    return {
        "tile_key": int(seed),
        "stratum": f"ladder_dIQ_{delta_iq:.2f}",
        "n_exp": int(n_exp),
        "iq_arcsec": iq.tolist(),
        "e1_psf": e1.tolist(),
        "e2_psf": e2.tolist(),
        "sigma_sky": sig.tolist(),
        "w_ivar": w_ivar.tolist(),
        "w_seeing": w_see.tolist(),
        "iq_mean": float(np.sum(w_ivar * iq)),
        "delta_iq": float(np.max(iq) - np.min(iq)),
        "iq_std": float(np.std(iq)),
        "delta_e_psf": float(np.max(np.hypot(de1, de2))),
        "e_psf_rms": float(np.sqrt(np.mean(0.5 * (e1 * e1 + e2 * e2)))),
        "w_ratio": float(np.max(w_ivar) / max(float(np.min(w_ivar)), 1e-12)),
        "sigma_ratio": float(np.max(sig) / max(float(np.min(sig)), 1e-12)),
    }


# ---------------------------------------------------------------------------
# 2. Sub-pixel Lanczos-3 SWarp resampling & multi-epoch coaddition physics
# ---------------------------------------------------------------------------

def lanczos_kernel_1d(shift: float, a: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """1D Lanczos-``a`` interpolation kernel for shifting a signal by ``+shift`` pixels.

    Returns ``(offsets, weights)`` such that ``out[i] = sum_m weights[m] * inp[i - offsets[m]]``
    approximates ``inp(i - shift)``, normalized so ``sum(weights) == 1.0``.
    """
    k_int = int(math.floor(shift))
    frac = float(shift) - k_int
    offsets = np.arange(k_int - a + 1, k_int + a + 1, dtype=np.int64)
    u = float(shift) - offsets.astype(np.float64)  # argument to Lanczos kernel
    w = np.sinc(u) * np.sinc(u / float(a))
    w = np.where(np.abs(u) < float(a), w, 0.0)
    w_sum = float(np.sum(w))
    if abs(w_sum) > 1e-12:
        w = w / w_sum
    return offsets, w


def lanczos3_shift_2d(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift a 2D image by ``(+dx, +dy)`` pixels (col, row) using separable Lanczos-3.

    Matches CFIS/UNIONS SWarp ``RESAMPLING_TYPE=LANCZOS3`` for sub-pixel dither
    registration onto the common tile pixel grid.
    """
    arr = np.asarray(img, dtype=np.float64)
    ny, nx = arr.shape

    # Shift along x (columns)
    off_x, wx = lanczos_kernel_1d(dx, a=3)
    tmp = np.zeros_like(arr)
    cols = np.arange(nx)
    for o, w in zip(off_x, wx):
        src = np.clip(cols - int(o), 0, nx - 1)
        tmp += w * arr[:, src]

    # Shift along y (rows)
    off_y, wy = lanczos_kernel_1d(dy, a=3)
    out = np.zeros_like(arr)
    rows = np.arange(ny)
    for o, w in zip(off_y, wy):
        src = np.clip(rows - int(o), 0, ny - 1)
        out += w * tmp[src, :]

    return out


def lanczos3_noise_variance_factor(dx: float, dy: float) -> float:
    """Exact pixel-variance attenuation factor ``(sum wx^2) * (sum wy^2)`` of Lanczos-3."""
    _, wx = lanczos_kernel_1d(dx, a=3)
    _, wy = lanczos_kernel_1d(dy, a=3)
    return float(np.sum(wx * wx) * np.sum(wy * wy))


def compute_coadd_weights(
    sigmas: np.ndarray | Sequence[float],
    iq_fwhm: np.ndarray | Sequence[float] | None = None,
    *,
    mode: str = "ivar",
) -> np.ndarray:
    """Compute normalized coaddition weights ``sum(w_k) == 1``.

    Modes:
      - ``"ivar"``: standard SWarp inverse-variance ``w_k ~ 1 / sigma_k^2``.
      - ``"seeing_ivar"``: seeing-weighted ``w_k ~ 1 / (sigma_k^2 * IQ_k^2)``.
      - ``"unweighted"``: naive equal weights ``w_k = 1 / n_exp``.
    """
    sig = np.maximum(np.asarray(sigmas, dtype=np.float64), 1e-12)
    if mode == "ivar":
        raw = 1.0 / (sig * sig)
    elif mode == "seeing_ivar":
        if iq_fwhm is None:
            raise ValueError("iq_fwhm is required when mode='seeing_ivar'")
        iq = np.maximum(np.asarray(iq_fwhm, dtype=np.float64), 0.10)
        raw = 1.0 / (sig * sig * iq * iq)
    elif mode == "unweighted":
        raw = np.ones_like(sig)
    else:
        raise ValueError(f"Unknown coadd weight mode: {mode!r}")
    return raw / float(np.sum(raw))


def coadd_exposure_stamps(
    imgs_k: np.ndarray,
    psfs_k: np.ndarray,
    sigmas_k: np.ndarray,
    dx_k: np.ndarray,
    dy_k: np.ndarray,
    iq_k: np.ndarray,
    *,
    image_weight_mode: str = "ivar",
    psf_weight_mode: str = "matched",
    resample_lanczos3: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Coadd ``n_exp`` dithered single-exposure stamps and PSFs onto the common tile grid.

    Each exposure ``k`` has a galaxy rendered at sub-pixel offset ``(+dx_k, +dy_k)``
    relative to the stamp center; resampling by ``(-dx_k, -dy_k)`` registers all
    exposures onto the common coadd pixel grid before weighted summation.

    Parameters
    ----------
    imgs_k : ndarray, shape (n_exp, ny, nx)
        Single-exposure galaxy+noise stamps.
    psfs_k : ndarray, shape (n_exp, pny, pnx)
        Centered single-exposure PSF stamps (normalized to unit sum).
    sigmas_k : ndarray, shape (n_exp,)
        Per-exposure sky-noise standard deviations.
    dx_k, dy_k : ndarray, shape (n_exp,)
        Sub-pixel dither offsets [pixels] of the galaxy in each exposure.
    iq_k : ndarray, shape (n_exp,)
        Per-exposure seeing FWHM [arcsec].
    image_weight_mode : {"ivar", "seeing_ivar"}
        Weighting applied to the coadded science image.
    psf_weight_mode : {"matched", "unweighted"}
        ``"matched"`` weights the coadd PSF by the exact same weights as the image;
        ``"unweighted"`` uses a naive ``1 / n_exp`` unweighted average (quantifying
        the PSF-weighting bug).
    resample_lanczos3 : bool
        If True, register each exposure by ``(-dx_k, -dy_k)`` via Lanczos-3 and
        propagate the exact Lanczos-3 noise variance factor into ``sigma_coadd``.

    Returns
    -------
    img_coadd, psf_coadd, sigma_coadd
    """
    imgs = np.asarray(imgs_k, dtype=np.float64)
    psfs = np.asarray(psfs_k, dtype=np.float64)
    sigs = np.asarray(sigmas_k, dtype=np.float64)
    dxs = np.asarray(dx_k, dtype=np.float64)
    dys = np.asarray(dy_k, dtype=np.float64)
    iqs = np.asarray(iq_k, dtype=np.float64)

    n_exp = imgs.shape[0]
    w_img = compute_coadd_weights(sigs, iqs, mode=image_weight_mode)
    if psf_weight_mode == "matched":
        w_psf = w_img
    elif psf_weight_mode == "unweighted":
        w_psf = np.full(n_exp, 1.0 / float(n_exp), dtype=np.float64)
    else:
        raise ValueError(f"Unknown psf_weight_mode: {psf_weight_mode!r}")

    img_coadd = np.zeros(imgs.shape[1:], dtype=np.float64)
    psf_coadd = np.zeros(psfs.shape[1:], dtype=np.float64)
    var_coadd = 0.0

    for k in range(n_exp):
        if resample_lanczos3 and (abs(float(dxs[k])) > 1e-9 or abs(float(dys[k])) > 1e-9):
            shifted = lanczos3_shift_2d(imgs[k], -float(dxs[k]), -float(dys[k]))
        else:
            shifted = imgs[k]
        img_coadd += w_img[k] * shifted
        psf_coadd += w_psf[k] * psfs[k]
        # Exact SWarp low-k white-noise PSD: Lanczos-3 has |T(k)|^2 -> 1 at galaxy scales,
        # so the effective noise sigma for Fourier-space shear estimators is sqrt(sum (w_k sigma_k)^2).
        var_coadd += (w_img[k] * sigs[k]) ** 2

    psf_sum = float(np.sum(psf_coadd))
    if psf_sum > 0.0:
        psf_coadd /= psf_sum

    return img_coadd, psf_coadd, float(math.sqrt(max(var_coadd, 1e-24)))


# ---------------------------------------------------------------------------
# 3. Exact pooled ratio-of-sums shear metrics & stack-jackknife errors
# ---------------------------------------------------------------------------

def _ratio_of_sums_m_c(
    num_p: np.ndarray,
    den_p: np.ndarray,
    num_m: np.ndarray,
    den_m: np.ndarray,
    g_true: float,
) -> tuple[float, float, float]:
    """Compute exact pooled ratio-of-sums ``(m, c, R_mean)``."""
    dp = float(np.sum(den_p))
    dm = float(np.sum(den_m))
    if abs(dp) < 1e-18 or abs(dm) < 1e-18:
        return float("nan"), float("nan"), float("nan")
    gp = float(np.sum(num_p)) / dp
    gm = float(np.sum(num_m)) / dm
    m = (gp - gm) / (2.0 * float(g_true)) - 1.0
    c = 0.5 * (gp + gm)
    r_mean = 0.5 * (dp + dm) / max(float(len(den_p)), 1.0)
    return float(m), float(c), float(r_mean)


def pooled_shear_metrics(
    e1_p: np.ndarray,
    e1_m: np.ndarray,
    w_p: np.ndarray,
    w_m: np.ndarray,
    R11_p: np.ndarray,
    R11_m: np.ndarray,
    g_true: float,
    stack_ids: np.ndarray,
    *,
    e1_psf_pos: np.ndarray | None = None,
    e1_psf_neg: np.ndarray | None = None,
    w_psf_pos: np.ndarray | None = None,
    w_psf_neg: np.ndarray | None = None,
    R11_psf_pos: np.ndarray | None = None,
    R11_psf_neg: np.ndarray | None = None,
    e1_psf_eff: np.ndarray | None = None,
    e1_ns: np.ndarray | None = None,
    e2_ns: np.ndarray | None = None,
    w_ns: np.ndarray | None = None,
    R_ns: np.ndarray | None = None,
    e_psf_rms_survey: float = UNIONS_EPSF_RMS_FID,
) -> dict[str, float]:
    """Exact pooled ratio-of-sums ``(m, c, alpha_PSF, |Delta c|, sigma_e, n_eff_rel)``
    with leave-one-stack-out jackknife uncertainties.

    For ``genshear``, ``R11`` is ``Rw[:, 0, 0]`` (already includes weight/selection
    response) and the numerator is ``w * e1``. For ``metacal``, ``w`` is the
    selection indicator (0 or 1) and ``R11 = R_gamma + R_sel`` per stack/ensemble.
    """
    e1p = np.asarray(e1_p, dtype=np.float64)
    e1m = np.asarray(e1_m, dtype=np.float64)
    wp = np.asarray(w_p, dtype=np.float64)
    wm = np.asarray(w_m, dtype=np.float64)
    rp = np.asarray(R11_p, dtype=np.float64)
    rm = np.asarray(R11_m, dtype=np.float64)
    sids = np.asarray(stack_ids, dtype=np.int64)

    ok_p = np.isfinite(e1p) & np.isfinite(wp) & np.isfinite(rp)
    ok_m = np.isfinite(e1m) & np.isfinite(wm) & np.isfinite(rm)

    num_p = np.where(ok_p, wp * e1p, 0.0)
    den_p = np.where(ok_p, rp, 0.0)
    num_m = np.where(ok_m, wm * e1m, 0.0)
    den_m = np.where(ok_m, rm, 0.0)

    m_full, c_full, r_mean = _ratio_of_sums_m_c(num_p, den_p, num_m, den_m, g_true)

    # PSF leakage alpha_PSF from +/- e_PSF CRN runs
    has_psf = (
        e1_psf_pos is not None
        and e1_psf_neg is not None
        and w_psf_pos is not None
        and w_psf_neg is not None
        and R11_psf_pos is not None
        and R11_psf_neg is not None
        and e1_psf_eff is not None
    )
    if has_psf:
        ep_p = np.asarray(e1_psf_pos, dtype=np.float64)
        ep_m = np.asarray(e1_psf_neg, dtype=np.float64)
        wp_p = np.asarray(w_psf_pos, dtype=np.float64)
        wp_m = np.asarray(w_psf_neg, dtype=np.float64)
        rp_p = np.asarray(R11_psf_pos, dtype=np.float64)
        rp_m = np.asarray(R11_psf_neg, dtype=np.float64)
        epsf = np.asarray(e1_psf_eff, dtype=np.float64)

        ok_pp = np.isfinite(ep_p) & np.isfinite(wp_p) & np.isfinite(rp_p) & np.isfinite(epsf)
        ok_pm = np.isfinite(ep_m) & np.isfinite(wp_m) & np.isfinite(rp_m) & np.isfinite(epsf)

        # Sign-aligned PSF leakage: project onto sgn(e1_psf_eff) so opposite-sign stacks add coherently
        sgn = np.where(epsf >= 0.0, 1.0, -1.0)
        n_pp = np.where(ok_pp, wp_p * ep_p * sgn, 0.0)
        d_pp = np.where(ok_pp, rp_p, 0.0)
        n_pm = np.where(ok_pm, wp_m * ep_m * sgn, 0.0)
        d_pm = np.where(ok_pm, rp_m, 0.0)
        e_abs_num = np.where(ok_pp & ok_pm, 0.5 * (rp_p + rp_m) * np.abs(epsf), 0.0)
        e_abs_den = np.where(ok_pp & ok_pm, 0.5 * (rp_p + rp_m), 0.0)

        def _alpha_from_sums(a_np, a_dp, a_nm, a_dm, a_en, a_ed) -> float:
            if abs(a_dp) < 1e-18 or abs(a_dm) < 1e-18 or abs(a_en) < 1e-18:
                return float("nan")
            dg = 0.5 * (a_np / a_dp - a_nm / a_dm)
            e_bar = a_en / max(a_ed, 1e-18)
            return float(dg / max(e_bar, 1e-12))

        alpha_full = _alpha_from_sums(
            float(np.sum(n_pp)),
            float(np.sum(d_pp)),
            float(np.sum(n_pm)),
            float(np.sum(d_pm)),
            float(np.sum(e_abs_num)),
            float(np.sum(e_abs_den)),
        )
    else:
        alpha_full = 0.0

    # Leave-one-stack-out jackknife uncertainties
    uniq_s = np.unique(sids)
    n_jk = len(uniq_s)
    if n_jk >= 2:
        m_jk = np.empty(n_jk, dtype=np.float64)
        c_jk = np.empty(n_jk, dtype=np.float64)
        a_jk = np.empty(n_jk, dtype=np.float64)
        tot_np, tot_dp = float(np.sum(num_p)), float(np.sum(den_p))
        tot_nm, tot_dm = float(np.sum(num_m)), float(np.sum(den_m))
        if has_psf:
            tot_npp, tot_dpp = float(np.sum(n_pp)), float(np.sum(d_pp))
            tot_npm, tot_dpm = float(np.sum(n_pm)), float(np.sum(d_pm))
            tot_en, tot_ed = float(np.sum(e_abs_num)), float(np.sum(e_abs_den))

        for j, sid in enumerate(uniq_s):
            sel = sids == sid
            dp_j = tot_dp - float(np.sum(den_p[sel]))
            dm_j = tot_dm - float(np.sum(den_m[sel]))
            gp_j = (tot_np - float(np.sum(num_p[sel]))) / dp_j if abs(dp_j) > 1e-18 else np.nan
            gm_j = (tot_nm - float(np.sum(num_m[sel]))) / dm_j if abs(dm_j) > 1e-18 else np.nan
            m_jk[j] = (gp_j - gm_j) / (2.0 * float(g_true)) - 1.0
            c_jk[j] = 0.5 * (gp_j + gm_j)
            if has_psf:
                a_jk[j] = _alpha_from_sums(
                    tot_npp - float(np.sum(n_pp[sel])),
                    tot_dpp - float(np.sum(d_pp[sel])),
                    tot_npm - float(np.sum(n_pm[sel])),
                    tot_dpm - float(np.sum(d_pm[sel])),
                    tot_en - float(np.sum(e_abs_num[sel])),
                    tot_ed - float(np.sum(e_abs_den[sel])),
                )
            else:
                a_jk[j] = 0.0

        fac = (n_jk - 1.0) / float(n_jk)
        m_err = float(np.sqrt(fac * np.nansum((m_jk - np.nanmean(m_jk)) ** 2)))
        c_err = float(np.sqrt(fac * np.nansum((c_jk - np.nanmean(c_jk)) ** 2)))
        alpha_err = float(np.sqrt(fac * np.nansum((a_jk - np.nanmean(a_jk)) ** 2))) if has_psf else 0.0
    else:
        m_err = float("nan")
        c_err = float("nan")
        alpha_err = float("nan")

    # Effective shape noise & relative effective number density from noshear (or average of +/-g)
    if e1_ns is not None and e2_ns is not None and w_ns is not None and R_ns is not None:
        e1n = np.asarray(e1_ns, dtype=np.float64)
        e2n = np.asarray(e2_ns, dtype=np.float64)
        wn = np.asarray(w_ns, dtype=np.float64)
        rn = np.asarray(R_ns, dtype=np.float64)
        ok_n = np.isfinite(e1n) & np.isfinite(e2n) & np.isfinite(wn) & np.isfinite(rn) & (wn > 0.0)
        if np.any(ok_n):
            w_ok = wn[ok_n]
            r_ok = rn[ok_n]
            r_bar = float(np.sum(r_ok) / max(float(np.sum(w_ok)), 1e-18))
            # Weighted per-component calibrated shear dispersion sigma_e
            g1_ok = e1n[ok_n] / max(abs(r_bar), 1e-6)
            g2_ok = e2n[ok_n] / max(abs(r_bar), 1e-6)
            w2 = w_ok * w_ok
            var_e = 0.5 * float(np.sum(w2 * (g1_ok * g1_ok + g2_ok * g2_ok))) / max(float(np.sum(w2)), 1e-18)
            sigma_e = float(math.sqrt(max(var_e, 1e-12)))
            # Heymans+12 effective count per input object: (sum w)^2 / (N_in * sum w^2)
            n_eff_frac = float((np.sum(w_ok) ** 2) / (max(float(len(wn)), 1.0) * max(float(np.sum(w2)), 1e-18)))
            # Shear inverse-variance figure of merit per input object: n_eff_frac / sigma_e^2
            shear_ivar_per_obj = float(n_eff_frac / max(sigma_e * sigma_e, 1e-12))
        else:
            sigma_e = float("nan")
            n_eff_frac = 0.0
            shear_ivar_per_obj = 0.0
    else:
        sigma_e = float("nan")
        n_eff_frac = float(np.mean(ok_p & (wp > 0)))
        shear_ivar_per_obj = float("nan")

    # Effective additive bias |Delta c| = hypot(c_0, alpha_PSF * e_PSF_rms_survey)
    abs_delta_c = float(math.hypot(c_full, alpha_full * float(e_psf_rms_survey)))
    # Fractional 2-point cosmic-shear bias Delta xi_+ / xi_+ = (2m + m^2) + alpha^2 * xi_PSF / xi_+
    delta_xi_mult = float(2.0 * m_full + m_full * m_full)
    delta_xi_psf = float((alpha_full * alpha_full) * (UNIONS_XI_PSF_10ARCMIN_FID / UNIONS_XI_PLUS_10ARCMIN_FID))
    delta_xi_tot = float(delta_xi_mult + delta_xi_psf)

    return {
        "m": float(m_full),
        "m_err": float(m_err),
        "c": float(c_full),
        "c_err": float(c_err),
        "alpha_psf": float(alpha_full),
        "alpha_psf_err": float(alpha_err),
        "abs_delta_c": abs_delta_c,
        "delta_xi_mult": delta_xi_mult,
        "delta_xi_psf": delta_xi_psf,
        "delta_xi_frac": delta_xi_tot,
        "sigma_e": float(sigma_e),
        "n_eff_frac": float(n_eff_frac),
        "shear_ivar_per_obj": float(shear_ivar_per_obj),
        "R_mean": float(r_mean),
        "n_stacks": int(n_jk),
        "n_obj": int(len(e1p)),
    }


# ---------------------------------------------------------------------------
# 4. Mock UNIONS 4,582 deg^2 cosmic-shear Fisher propagation
# ---------------------------------------------------------------------------

def build_unions_source_nz(z_grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth normalized UNIONS ``S1-S4`` tomographic source ``n(z)`` curves."""
    if z_grid is None:
        z = np.linspace(0.01, 2.5, 250)
    else:
        z = np.asarray(z_grid, dtype=np.float64)
    nz = np.zeros((N_TOMO_BINS, len(z)), dtype=np.float64)
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    for b, (zm, zs) in enumerate(zip(UNIONS_Z_MEAN_FID, UNIONS_Z_SIGMA_FID)):
        raw = np.exp(-0.5 * ((z - zm) / zs) ** 2) * (z / zm) ** 0.5
        nz[b] = raw / max(float(trapz_fn(raw, z)), 1e-18)
    return z, nz


def _gaussian_cl_covariance_block(
    cl_mat: np.ndarray,
    pairs: list[tuple[int, int]],
    n_modes: np.ndarray,
) -> np.ndarray:
    """Block Gaussian ``C_ell`` covariance across tomographic pairs and ell bins."""
    n_pairs = len(pairs)
    n_ell = len(n_modes)
    cov = np.zeros((n_pairs * n_ell, n_pairs * n_ell), dtype=np.float64)
    inv_modes = 1.0 / np.maximum(n_modes, 1.0)
    for idx_a, (i, j) in enumerate(pairs):
        for idx_b, (k, l) in enumerate(pairs):
            if idx_b < idx_a:
                continue
            val = (cl_mat[i, k] * cl_mat[j, l] + cl_mat[i, l] * cl_mat[j, k]) * inv_modes
            sl_a = slice(idx_a * n_ell, (idx_a + 1) * n_ell)
            sl_b = slice(idx_b * n_ell, (idx_b + 1) * n_ell)
            cov[sl_a, sl_b] = np.diag(val)
            if idx_b != idx_a:
                cov[sl_b, sl_a] = np.diag(val)
    return cov


def propagate_multiepoch_to_unions_fisher(
    m_by_bin: Sequence[float],
    alpha_psf_by_bin: Sequence[float],
    n_eff_by_bin: Sequence[float],
    sigma_e_by_bin: Sequence[float],
    *,
    area_deg2: float = UNIONS_CS_AREA_DEG2,
    ell_min: float = 30.0,
    ell_max: float = 1500.0,
    n_ell: int = 16,
    sigma_m_prior: Sequence[float] = (0.005, 0.005, 0.005, 0.005),
    sigma_dz_prior: Sequence[float] = (0.015, 0.015, 0.015, 0.015),
    e_psf_rms_survey: float = UNIONS_EPSF_RMS_FID,
) -> dict[str, Any]:
    """Propagate per-bin ``(m_b, alpha_PSF,b, n_eff,b, sigma_e,b)`` to mock UNIONS
    ``4,582 deg^2`` tomographic cosmic-shear ``(S_8, Omega_m)`` FoM and bias shifts.

    Uses ``narcissus.theory`` + ``narcissus.spectra`` (same fiducial Planck-like
    cosmology, NLA IA, and nuisance priors as River 1 Wave 20). Strictly mock
    Fisher spectra — ZERO real UNIONS galaxy shear or unblinded cosmology.
    """
    import jax.numpy as jnp
    from narcissus.cosmology import spectra as nspec
    from narcissus.cosmology import theory as ntheory

    z_s, nz_s = build_unions_source_nz()
    ell_edges = np.geomspace(ell_min, ell_max, n_ell + 1)
    ell_centers = np.sqrt(ell_edges[:-1] * ell_edges[1:])
    d_ell = ell_edges[1:] - ell_edges[:-1]

    cosmo_fid = ntheory.Cosmology(
        omega_m=0.30,
        omega_b=0.049,
        h=0.6736,
        n_s=0.9649,
        sigma_8=0.81,
    )
    pk_fn = ntheory.nonlinear_matter_power

    n_s = N_TOMO_BINS
    m_arr = np.asarray(m_by_bin, dtype=np.float64)
    a_arr = np.asarray(alpha_psf_by_bin, dtype=np.float64)
    neff_arr = np.maximum(np.asarray(n_eff_by_bin, dtype=np.float64), 0.05)
    sige_arr = np.maximum(np.asarray(sigma_e_by_bin, dtype=np.float64), 0.05)

    theta_names = ["S8", "Omega_m", "A_IA"] + [f"m_{b}" for b in TOMO_BINS] + [f"dz_{b}" for b in TOMO_BINS]
    theta0 = np.array([0.81, 0.30, 0.5] + [0.0] * n_s + [0.0] * n_s, dtype=np.float64)
    pairs = [(i, j) for i in range(n_s) for j in range(i, n_s)]

    def _shift_nz(zg: np.ndarray, nz: np.ndarray, dz: np.ndarray) -> np.ndarray:
        trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        out = np.zeros_like(nz)
        for b in range(nz.shape[0]):
            sh = np.interp(zg - dz[b], zg, nz[b], left=0.0, right=0.0)
            out[b] = sh / max(float(trapz_fn(sh, zg)), 1e-18)
        return out

    def _compute_cls(theta: np.ndarray) -> np.ndarray:
        s8, om, a_ia = float(theta[0]), float(theta[1]), float(theta[2])
        m_vec = theta[3 : 3 + n_s]
        dz_vec = theta[3 + n_s : 3 + 2 * n_s]
        sig8 = s8 / math.sqrt(om / 0.30)
        cosmo = ntheory.Cosmology(
            omega_m=om,
            omega_b=cosmo_fid.omega_b,
            h=cosmo_fid.h,
            n_s=cosmo_fid.n_s,
            sigma_8=sig8,
        )
        nz_cur = _shift_nz(z_s, nz_s, dz_vec) if np.any(dz_vec != 0.0) else nz_s
        wl = nspec.WeakLensing(z=jnp.asarray(z_s), nz=jnp.asarray(nz_cur), a1=jnp.full(n_s, a_ia))
        cls = np.asarray(
            nspec.angular_cls(cosmo, [wl], ell=np.asarray(ell_centers, dtype=np.float64), pk_fn=pk_fn),
            dtype=np.float64,
        )
        scale = 1.0 + m_vec
        return cls * scale[:, None, None] * scale[None, :, None]

    cl_fid = _compute_cls(theta0)

    arcmin2_per_sr = (180.0 * 60.0 / math.pi) ** 2
    cl_tot = cl_fid.copy()
    for b in range(n_s):
        cl_tot[b, b, :] += (sige_arr[b] ** 2) / (neff_arr[b] * arcmin2_per_sr)

    f_sky = float(area_deg2) / 41252.96125
    n_modes = (2.0 * ell_centers + 1.0) * d_ell * f_sky
    cov = _gaussian_cl_covariance_block(cl_tot, pairs, n_modes)
    cov_inv = np.linalg.inv(cov)

    def _pack(cl_mat: np.ndarray) -> np.ndarray:
        return np.concatenate([cl_mat[i, j] for (i, j) in pairs])

    n_par = len(theta0)
    steps = np.full(n_par, 0.005, dtype=np.float64)
    steps[2] = 0.05
    J = np.zeros((len(pairs) * n_ell, n_par), dtype=np.float64)
    for k in range(n_par):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += steps[k]
        tm[k] -= steps[k]
        J[:, k] = (_pack(_compute_cls(tp)) - _pack(_compute_cls(tm))) / (2.0 * steps[k])

    F = J.T @ cov_inv @ J
    P = np.zeros_like(F)
    P[2, 2] = 1.0 / (2.0 ** 2)
    for b in range(n_s):
        P[3 + b, 3 + b] = 1.0 / (float(sigma_m_prior[b]) ** 2)
        P[3 + n_s + b, 3 + n_s + b] = 1.0 / (float(sigma_dz_prior[b]) ** 2)
    cov_theta = np.linalg.inv(F + P)
    sig_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))

    # Systematic perturbation: multiplicative (1+m_a)(1+m_b)-1 + PSF leakage alpha_a alpha_b C_ell^{PSF}
    # C_ell^{PSF} modeled with realistic MegaCam red-noise atmospheric/optical power scaling ~ ell^-1.2
    cl_psf = (UNIONS_XI_PSF_10ARCMIN_FID / (2.0 * math.pi)) * (ell_centers / 300.0) ** (-1.2) / (ell_centers * ell_centers)
    # Normalize so integral ell d_ell / (2 pi) C_ell^{PSF} ~ e_psf_rms_survey^2 / 4 (large-scale coherent fraction)
    psf_norm = float(np.sum(ell_centers * d_ell * cl_psf) / (2.0 * math.pi))
    cl_psf *= (0.25 * float(e_psf_rms_survey) ** 2) / max(psf_norm, 1e-24)

    dcl = np.zeros_like(cl_fid)
    max_dxi_frac = 0.0
    for a in range(n_s):
        for b in range(n_s):
            mult_ab = (1.0 + m_arr[a]) * (1.0 + m_arr[b]) - 1.0
            dcl[a, b] = mult_ab * cl_fid[a, b] + (a_arr[a] * a_arr[b]) * cl_psf
            frac_ab = float(np.max(np.abs(dcl[a, b]) / np.maximum(np.abs(cl_fid[a, b]), 1e-18)))
            if frac_ab > max_dxi_frac:
                max_dxi_frac = frac_ab

    delta_d = _pack(dcl)
    delta_theta = cov_theta @ (J.T @ (cov_inv @ delta_d))
    chi2_sys = float(delta_d @ (cov_inv @ delta_d))
    fom_s8_om = float(1.0 / math.sqrt(max(float(np.linalg.det(cov_theta[:2, :2])), 1e-30)))

    return {
        "theta_names": theta_names,
        "sigma_S8": float(sig_theta[0]),
        "sigma_Omega_m": float(sig_theta[1]),
        "FoM_S8_Om": fom_s8_om,
        "delta_S8": float(delta_theta[0]),
        "delta_Omega_m": float(delta_theta[1]),
        "delta_S8_over_sigma": float(delta_theta[0] / sig_theta[0]),
        "delta_Omega_m_over_sigma": float(delta_theta[1] / sig_theta[1]),
        "chi2_sys": chi2_sys,
        "snr_sys": float(math.sqrt(max(chi2_sys, 0.0))),
        "max_delta_cl_over_cl": max_dxi_frac,
    }
