"""Higher-order MegaCam PSF mitigation for UNIONS v2.2+ (`M_40` coadd wings & spin-2 `M_31`).

Resolves the two 4th-order PSF systematics discovered in Curiosity Delta Burst 28
that breach UNIONS's 0.1 sigma cosmology gate:
1. Coadd seeing-mixture Moffat-wing kurtosis (`Delta M_40 / T^2`) via exact SWarp
   inverse-variance stacking of single-exposure PSF models (`PSF_coadd = sum w_k PSF_k / sum w_k`).
2. Spatially correlated spin-2 4th-moment residuals (`Delta M_31`) via a 40-CCD
   MegaCam static optical template + per-exposure isotropic atmospheric GP, and
   Zhang et al. (2023) two-parameter data-vector marginalization (`alpha_{M_31}`,
   `beta_{M_31}`).

SIGN CONVENTION (identical to Delta Burst 28):
- ``delta_rho4 = rho4_true_or_star - rho4_model``
- ``delta_m40_t2 = (M_40/T^2)_true_or_star - (M_40/T^2)_model``
- ``delta_m31 = M_31_true_or_star - M_31_model``
  with ``m31_1 = <u^4 - v^4> / rho4``, ``m31_2 = <2 u v (u^2 + v^2)> / rho4``,
  matching ShapePipe ``HSM_M4 = rho4 * m31`` identically.
Positive ``delta_m40_t2`` means the true/star PSF has heavier wings (smaller
Moffat ``beta``, higher radial kurtosis) than the PSF model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize_scalar

SIGN_CONVENTION_NOTE = (
    "delta_rho4 = rho4_star - rho4_model; "
    "frac_delta_rho4 = (rho4_star - rho4_model) / rho4_model; "
    "delta_m40_t2 = (M40/T^2)_star - (M40/T^2)_model; "
    "delta_m31 = M31_star - M31_model (normalized by rho4: HSM_M4 = rho4 * m31). "
    "Positive delta_rho4 / delta_m40_t2 means the true/star PSF has heavier "
    "wings (smaller Moffat beta, higher kurtosis) than the PSF model."
)

PSF_BETA_SINGLE_EXP = 3.513
PIXEL_SCALE_NOMINAL = 0.18577
MEGACAM_N_CCDS = 40
MEGACAM_CCD_NX = 2112.0
MEGACAM_CCD_NY = 4644.0


# ---------------------------------------------------------------------------
# 1. Exact adaptive-Gaussian 2nd & 4th moment measurement (Hirata & Seljak 2003)
# ---------------------------------------------------------------------------


def _sym_inv_sqrt_2x2(mxx: float, myy: float, mxy: float) -> tuple[float, float, float]:
    """Symmetric matrix inverse square root M^{-1/2} for a 2x2 SPD matrix."""
    det = mxx * myy - mxy * mxy
    if det <= 0.0:
        raise ValueError(f"Non-positive-definite 2x2 moment matrix (det={det}).")
    s = math.sqrt(det)
    tr = mxx + myy
    t = math.sqrt(tr + 2.0 * s)
    a = (mxx + s) / t
    d = (myy + s) / t
    b = mxy / t
    det_sqrt = a * d - b * b
    return d / det_sqrt, a / det_sqrt, -b / det_sqrt


def measure_adaptive_higher_moments(
    stamp: np.ndarray,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    max_iter: int = 120,
    tol: float = 1e-7,
    init_sigma_px: float | None = None,
) -> dict[str, float]:
    """Measure adaptive-Gaussian-weighted 2nd and 4th moments on a 2D stamp.

    Uses the Hirata & Seljak (2003) / GalSim HSM fixed point ``M_w = 2 Cov(I * W)``
    so that a 2D Gaussian yields ``rho4 = 2.0``, ``m40_over_t2 = 0.5``, and
    ``m31 = (0, 0)`` identically.
    """
    img = np.asarray(stamp, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D stamp, got shape {img.shape}")
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)

    x0 = 0.5 * (nx - 1)
    y0 = 0.5 * (ny - 1)
    s0 = float(init_sigma_px) if init_sigma_px is not None else min(2.5, max(1.2, min(nx, ny) / 14.0))
    mxx = s0 * s0
    myy = s0 * s0
    mxy = 0.0

    converged = False
    for _ in range(max_iter):
        det = mxx * myy - mxy * mxy
        if det <= 1e-12 or not np.isfinite(det):
            break
        inv_xx = myy / det
        inv_yy = mxx / det
        inv_xy = -mxy / det

        dx = xx - x0
        dy = yy - y0
        r2_w = inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy
        w = np.exp(-0.5 * np.minimum(r2_w, 100.0))
        wi = w * img
        sw = float(np.sum(wi))
        if not np.isfinite(sw) or sw <= 0.0:
            break

        x0_new = x0 + float(np.sum(wi * dx)) / sw
        y0_new = y0 + float(np.sum(wi * dy)) / sw

        dx_c = xx - x0_new
        dy_c = yy - y0_new
        mxx_new = 2.0 * float(np.sum(wi * dx_c * dx_c)) / sw
        myy_new = 2.0 * float(np.sum(wi * dy_c * dy_c)) / sw
        mxy_new = 2.0 * float(np.sum(wi * dx_c * dy_c)) / sw

        if (mxx_new * myy_new - mxy_new * mxy_new) <= 1e-12:
            break

        d_cen = math.hypot(x0_new - x0, y0_new - y0)
        d_m = max(abs(mxx_new - mxx), abs(myy_new - myy), abs(mxy_new - mxy)) / max(mxx_new + myy_new, 1e-12)
        x0, y0 = x0_new, y0_new
        mxx, myy, mxy = mxx_new, myy_new, mxy_new
        if d_cen < tol and d_m < tol:
            converged = True
            break

    det = mxx * myy - mxy * mxy
    if not converged or det <= 1e-12:
        return {
            "converged": 0.0,
            "x0_px": float(x0),
            "y0_px": float(y0),
            "T": float("nan"),
            "sigma": float("nan"),
            "e1": float("nan"),
            "e2": float("nan"),
            "g1": float("nan"),
            "g2": float("nan"),
            "rho4": float("nan"),
            "m40_over_t2": float("nan"),
            "m31_1": float("nan"),
            "m31_2": float("nan"),
            "flux_w": float("nan"),
        }

    inv_xx = myy / det
    inv_yy = mxx / det
    inv_xy = -mxy / det
    dx = xx - x0
    dy = yy - y0
    r2_w = inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy
    w = np.exp(-0.5 * np.minimum(r2_w, 100.0))
    wi = w * img
    sw = float(np.sum(wi))

    tr_px = mxx + myy
    ps2 = float(pixel_scale) ** 2
    t_arcsec2 = tr_px * ps2
    sigma_arcsec = (det ** 0.25) * float(pixel_scale)

    e1 = (mxx - myy) / tr_px
    e2 = (2.0 * mxy) / tr_px
    denom_g = tr_px + 2.0 * math.sqrt(det)
    g1 = (mxx - myy) / denom_g
    g2 = (2.0 * mxy) / denom_g

    # Whitened coordinates (u, v) = M^{-1/2} (dx, dy)
    sxx, syy, sxy = _sym_inv_sqrt_2x2(mxx, myy, mxy)
    u = sxx * dx + sxy * dy
    v = sxy * dx + syy * dy
    u2 = u * u
    v2 = v * v
    r2_uv = u2 + v2

    # Note: HSM weight W has covariance M, so I*W has covariance M/2, hence
    # <r_uv^2>_{IW} = 1 and <r_uv^4>_{IW} = 2.0 identically for a pure 2D Gaussian.
    rho4 = float(np.sum(wi * r2_uv * r2_uv)) / sw
    r2_phys = dx * dx + dy * dy
    m40_over_t2 = float(np.sum(wi * r2_phys * r2_phys)) / (sw * tr_px * tr_px)

    # Spin-2 4th moments in whitened coordinates (HSM_M4 = rho4 * m31)
    hsm_m4_1 = float(np.sum(wi * (u2 * u2 - v2 * v2))) / sw
    hsm_m4_2 = float(np.sum(wi * (2.0 * u * v * r2_uv))) / sw
    m31_1 = hsm_m4_1 / max(rho4, 1e-12)
    m31_2 = hsm_m4_2 / max(rho4, 1e-12)

    return {
        "converged": 1.0,
        "x0_px": float(x0),
        "y0_px": float(y0),
        "T": float(t_arcsec2),
        "sigma": float(sigma_arcsec),
        "e1": float(e1),
        "e2": float(e2),
        "g1": float(g1),
        "g2": float(g2),
        "rho4": float(rho4),
        "m40_over_t2": float(m40_over_t2),
        "m31_1": float(m31_1),
        "m31_2": float(m31_2),
        "hsm_m4_1": float(hsm_m4_1),
        "hsm_m4_2": float(hsm_m4_2),
        "flux_w": float(sw),
    }


def render_moffat_stamp(
    fwhm_arcsec: float,
    beta: float = PSF_BETA_SINGLE_EXP,
    g1: float = 0.0,
    g2: float = 0.0,
    stamp_size: int = 51,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    oversample: int = 3,
) -> np.ndarray:
    """Render a flux-normalized 2D elliptical Moffat PSF stamp (pure NumPy)."""
    n = int(stamp_size)
    osamp = max(1, int(oversample))
    sub = np.arange(n * osamp, dtype=np.float64)
    c = 0.5 * (n * osamp - 1)
    coords = (sub - c) * (float(pixel_scale) / osamp)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")

    # Apply inverse reduced-shear transformation
    g2_mag = g1 * g1 + g2 * g2
    if g2_mag >= 0.9:
        raise ValueError(f"Unphysical PSF shear |g|^2 = {g2_mag}")
    norm_s = 1.0 / math.sqrt(max(1.0 - g2_mag, 1e-12))
    # (1 - g) matrix maps observed -> circularized
    u = norm_s * ((1.0 - g1) * xx - g2 * yy)
    v = norm_s * (-g2 * xx + (1.0 + g1) * yy)
    r2 = u * u + v * v

    alpha = float(fwhm_arcsec) / (2.0 * math.sqrt(max(2.0 ** (1.0 / float(beta)) - 1.0, 1e-12)))
    prof = (1.0 + r2 / (alpha * alpha)) ** (-float(beta))
    prof = prof.reshape(n, osamp, n, osamp).mean(axis=(1, 3))
    s = float(np.sum(prof))
    if s > 0.0:
        prof /= s
    return prof


def fit_single_moffat_to_moments(
    target_T: float,
    target_g1: float,
    target_g2: float,
    beta: float = PSF_BETA_SINGLE_EXP,
    stamp_size: int = 51,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    oversample: int = 3,
) -> tuple[np.ndarray, float]:
    """Find a single Moffat stamp at fixed ``beta`` with exact matched 2nd-moment ``(T, g1, g2)``."""
    fwhm_guess = math.sqrt(max(target_T, 0.02)) * 1.665

    def _obj(fwhm: float) -> float:
        st = render_moffat_stamp(
            fwhm_arcsec=fwhm,
            beta=beta,
            g1=target_g1,
            g2=target_g2,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            oversample=oversample,
        )
        s0_px = max(1.0, fwhm / (2.35482 * pixel_scale))
        m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale, init_sigma_px=s0_px)
        return float(m["T"] - target_T)

    lo = max(0.32, 0.65 * fwhm_guess)
    hi = min(2.20, 1.50 * fwhm_guess)
    f_lo, f_hi = _obj(lo), _obj(hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0:
        lo, hi = 0.35, 2.20
    fwhm_matched = float(brentq(_obj, lo, hi, xtol=1e-7, rtol=1e-7))
    st = render_moffat_stamp(
        fwhm_arcsec=fwhm_matched,
        beta=beta,
        g1=target_g1,
        g2=target_g2,
        stamp_size=stamp_size,
        pixel_scale=pixel_scale,
        oversample=oversample,
    )
    return st, fwhm_matched


def fit_effective_moffat_beta(
    stamp: np.ndarray,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    beta_bounds: tuple[float, float] = (1.6, 12.0),
) -> float:
    """Fit effective Moffat ``beta`` matching the stamp's adaptive ``rho4`` at matched ``T``."""
    m_ref = measure_adaptive_higher_moments(stamp, pixel_scale=pixel_scale)
    if m_ref["converged"] < 0.5:
        return float("nan")
    target_T = float(m_ref["T"])
    target_rho4 = float(m_ref["rho4"])
    n = stamp.shape[0]

    def _loss(beta_val: float) -> float:
        st, _ = fit_single_moffat_to_moments(
            target_T=target_T,
            target_g1=float(m_ref["g1"]),
            target_g2=float(m_ref["g2"]),
            beta=float(beta_val),
            stamp_size=n,
            pixel_scale=pixel_scale,
            oversample=2,
        )
        m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
        return (float(m["rho4"]) - target_rho4) ** 2

    res = minimize_scalar(_loss, bounds=beta_bounds, method="bounded", options={"xatol": 1e-3})
    return float(res.x)


# ---------------------------------------------------------------------------
# 2. Coadd M_40 Moffat-wing closure via exact SWarp single-exposure stacking
# ---------------------------------------------------------------------------


def build_seeing_mixture_coadd_psfs(
    iq_arcsec: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    w_ivar: np.ndarray,
    *,
    beta_true: float = PSF_BETA_SINGLE_EXP,
    beta_single_exp_model: float | np.ndarray = PSF_BETA_SINGLE_EXP,
    stamp_size: int = 51,
    pixel_scale: float = PIXEL_SCALE_NOMINAL,
    oversample: int = 3,
) -> dict[str, Any]:
    """Construct true coadd PSF and 3 candidate coadd PSF models for a multi-epoch stack.

    Returns
    -------
    dict containing:
        - ``psf_true``: exact SWarp inverse-variance stacked true exposure PSFs
        - ``psf_swarp_stacked``: exact SWarp inverse-variance stacked single-exp PSF models
        - ``psf_single_moffat``: 2nd-moment-matched single-Moffat coadd PSF (``beta_true``)
        - ``psf_naive_unweighted``: naive ``1/N`` unweighted average of single-exp PSF models
        - ``moments``: adaptive 2nd & 4th moments for each PSF
        - ``residuals``: ``delta_m40_t2``, ``delta_rho4``, ``delta_T_rel`` vs ``psf_true``
    """
    iq = np.asarray(iq_arcsec, dtype=np.float64)
    e1 = np.asarray(e1_psf, dtype=np.float64)
    e2 = np.asarray(e2_psf, dtype=np.float64)
    w = np.asarray(w_ivar, dtype=np.float64)
    w = w / np.sum(w)
    n_exp = len(iq)

    if np.ndim(beta_single_exp_model) == 0:
        beta_mod = np.full(n_exp, float(beta_single_exp_model), dtype=np.float64)
    else:
        beta_mod = np.asarray(beta_single_exp_model, dtype=np.float64)

    true_stamps = []
    mod_stamps = []
    for k in range(n_exp):
        st_t = render_moffat_stamp(
            fwhm_arcsec=float(iq[k]),
            beta=float(beta_true),
            g1=float(e1[k]),
            g2=float(e2[k]),
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            oversample=oversample,
        )
        true_stamps.append(st_t)
        if abs(float(beta_mod[k]) - float(beta_true)) < 1e-10:
            mod_stamps.append(st_t)
        else:
            m_k = measure_adaptive_higher_moments(st_t, pixel_scale=pixel_scale)
            st_m, _ = fit_single_moffat_to_moments(
                target_T=float(m_k["T"]),
                target_g1=float(m_k["g1"]),
                target_g2=float(m_k["g2"]),
                beta=float(beta_mod[k]),
                stamp_size=stamp_size,
                pixel_scale=pixel_scale,
                oversample=oversample,
            )
            mod_stamps.append(st_m)

    true_arr = np.stack(true_stamps, axis=0)
    mod_arr = np.stack(mod_stamps, axis=0)

    psf_true = np.tensordot(w, true_arr, axes=(0, 0))
    psf_true /= float(np.sum(psf_true))

    psf_swarp = np.tensordot(w, mod_arr, axes=(0, 0))
    psf_swarp /= float(np.sum(psf_swarp))

    psf_naive = np.mean(mod_arr, axis=0)
    psf_naive /= float(np.sum(psf_naive))

    m_true = measure_adaptive_higher_moments(psf_true, pixel_scale=pixel_scale)
    psf_single, fwhm_single = fit_single_moffat_to_moments(
        target_T=float(m_true["T"]),
        target_g1=float(m_true["g1"]),
        target_g2=float(m_true["g2"]),
        beta=float(beta_true),
        stamp_size=stamp_size,
        pixel_scale=pixel_scale,
        oversample=oversample,
    )

    m_swarp = measure_adaptive_higher_moments(psf_swarp, pixel_scale=pixel_scale)
    m_single = measure_adaptive_higher_moments(psf_single, pixel_scale=pixel_scale)
    m_naive = measure_adaptive_higher_moments(psf_naive, pixel_scale=pixel_scale)

    def _res(m_mod: dict[str, float]) -> dict[str, float]:
        return {
            "delta_m40_t2": float(m_true["m40_over_t2"] - m_mod["m40_over_t2"]),
            "delta_rho4": float(m_true["rho4"] - m_mod["rho4"]),
            "frac_delta_rho4": float((m_true["rho4"] - m_mod["rho4"]) / m_mod["rho4"]),
            "delta_T_rel": float((m_true["T"] - m_mod["T"]) / m_true["T"]),
            "delta_g1": float(m_true["g1"] - m_mod["g1"]),
            "delta_g2": float(m_true["g2"] - m_mod["g2"]),
        }

    return {
        "psf_true": psf_true,
        "psf_swarp_stacked": psf_swarp,
        "psf_single_moffat": psf_single,
        "psf_naive_unweighted": psf_naive,
        "fwhm_single_matched": float(fwhm_single),
        "moments": {
            "true": m_true,
            "swarp_stacked": m_swarp,
            "single_moffat": m_single,
            "naive_unweighted": m_naive,
        },
        "residuals": {
            "swarp_stacked": _res(m_swarp),
            "single_moffat": _res(m_single),
            "naive_unweighted": _res(m_naive),
        },
    }


def compute_paired_crn_shear_bias(
    e1_p: np.ndarray,
    e1_m: np.ndarray,
    r11_p: np.ndarray,
    r11_m: np.ndarray,
    g_true: float = 0.02,
    n_jk: int = 20,
) -> dict[str, Any]:
    """Exact paired 90-deg CRN ratio-of-sums multiplicative and additive shear bias."""
    e1_p = np.asarray(e1_p, dtype=np.float64)
    e1_m = np.asarray(e1_m, dtype=np.float64)
    r11_p = np.asarray(r11_p, dtype=np.float64)
    r11_m = np.asarray(r11_m, dtype=np.float64)
    ok = np.isfinite(e1_p) & np.isfinite(e1_m) & np.isfinite(r11_p) & np.isfinite(r11_m)
    e1_p, e1_m, r11_p, r11_m = e1_p[ok], e1_m[ok], r11_p[ok], r11_m[ok]
    n = len(e1_p)
    if n < 4:
        return {"n": int(n), "m": float("nan"), "m_err": float("nan"), "c": float("nan"), "c_err": float("nan")}

    num_m = e1_p - e1_m
    den = r11_p + r11_m
    num_c = e1_p + e1_m

    m_val = float(np.sum(num_m) / (float(g_true) * np.sum(den)) - 1.0)
    c_val = float(np.sum(num_c) / np.sum(den))

    k = min(int(n_jk), n)
    idx = np.array_split(np.arange(n), k)
    m_jk = np.empty(k, dtype=np.float64)
    c_jk = np.empty(k, dtype=np.float64)
    tot_nm = float(np.sum(num_m))
    tot_nc = float(np.sum(num_c))
    tot_d = float(np.sum(den))
    for j, sl in enumerate(idx):
        d_j = tot_d - float(np.sum(den[sl]))
        m_jk[j] = (tot_nm - float(np.sum(num_m[sl]))) / (float(g_true) * d_j) - 1.0
        c_jk[j] = (tot_nc - float(np.sum(num_c[sl]))) / d_j
    m_err = float(math.sqrt((k - 1.0) / k * float(np.sum((m_jk - np.mean(m_jk)) ** 2))))
    c_err = float(math.sqrt((k - 1.0) / k * float(np.sum((c_jk - np.mean(c_jk)) ** 2))))
    return {"n": int(n), "m": m_val, "m_err": m_err, "c": c_val, "c_err": c_err}


# ---------------------------------------------------------------------------
# 3. 40-CCD MegaCam Static M_31 Optical Template + Per-Exposure Atmospheric GP
# ---------------------------------------------------------------------------


def _ccd_poly_design(x_px: np.ndarray, y_px: np.ndarray, degree: int = 3) -> np.ndarray:
    """Normalized 2D polynomial basis on a MegaCam CCD (u, v in [-1, 1])."""
    u = 2.0 * (np.asarray(x_px, dtype=np.float64) / MEGACAM_CCD_NX) - 1.0
    v = 2.0 * (np.asarray(y_px, dtype=np.float64) / MEGACAM_CCD_NY) - 1.0
    cols = []
    for total_deg in range(degree + 1):
        for j in range(total_deg + 1):
            i = total_deg - j
            cols.append((u ** i) * (v ** j))
    return np.column_stack(cols)


class StaticM31Template:
    """40-CCD MegaCam static optical template for spin-2 4th-moment residuals.

    Mirrors ``static_res_gp8_eb_cal``'s per-CCD static optical template by fitting
    a ridge-regularized 2D spatial polynomial (default degree 3, 10 terms/CCD =
    400 parameters across 40 CCDs) per CCD to ``(Delta M_{31,1}, Delta M_{31,2})``
    on training nights/exposures.
    """

    def __init__(
        self,
        n_ccds: int = MEGACAM_N_CCDS,
        degree: int = 3,
        ridge_lambda: float = 5.0,
        min_stars_per_ccd: int = 20,
    ) -> None:
        self.n_ccds = int(n_ccds)
        self.degree = int(degree)
        self.ridge_lambda = float(ridge_lambda)
        self.min_stars_per_ccd = int(min_stars_per_ccd)
        self.n_basis = (self.degree + 1) * (self.degree + 2) // 2
        self.coef_1 = np.zeros((self.n_ccds, self.n_basis), dtype=np.float64)
        self.coef_2 = np.zeros((self.n_ccds, self.n_basis), dtype=np.float64)
        self.ccd_counts = np.zeros(self.n_ccds, dtype=np.int64)
        self.is_fitted = False

    def fit(
        self,
        ccd: np.ndarray,
        x_px: np.ndarray,
        y_px: np.ndarray,
        dm31_1: np.ndarray,
        dm31_2: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> "StaticM31Template":
        ccd_arr = np.asarray(ccd, dtype=np.int64)
        x_arr = np.asarray(x_px, dtype=np.float64)
        y_arr = np.asarray(y_px, dtype=np.float64)
        y1 = np.asarray(dm31_1, dtype=np.float64)
        y2 = np.asarray(dm31_2, dtype=np.float64)
        w_all = np.ones_like(y1) if weights is None else np.asarray(weights, dtype=np.float64)

        reg = np.eye(self.n_basis, dtype=np.float64) * self.ridge_lambda
        reg[0, 0] = min(self.ridge_lambda * 0.1, 1.0)  # light regularization on CCD constant

        for c in range(self.n_ccds):
            mask = (ccd_arr == c) & np.isfinite(y1) & np.isfinite(y2) & np.isfinite(w_all) & (w_all > 0.0)
            cnt = int(np.sum(mask))
            self.ccd_counts[c] = cnt
            if cnt < self.min_stars_per_ccd:
                self.coef_1[c] = 0.0
                self.coef_2[c] = 0.0
                continue
            X = _ccd_poly_design(x_arr[mask], y_arr[mask], degree=self.degree)
            w = w_all[mask]
            w = w / np.mean(w)  # keep ridge scale invariant to weight normalization
            Xw = X * w[:, None]
            A = Xw.T @ X + reg
            b1 = Xw.T @ y1[mask]
            b2 = Xw.T @ y2[mask]
            self.coef_1[c] = np.linalg.solve(A, b1)
            self.coef_2[c] = np.linalg.solve(A, b2)

        self.is_fitted = True
        return self

    def predict(
        self,
        ccd: np.ndarray,
        x_px: np.ndarray,
        y_px: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("StaticM31Template must be fitted before predict().")
        ccd_arr = np.asarray(ccd, dtype=np.int64)
        x_arr = np.asarray(x_px, dtype=np.float64)
        y_arr = np.asarray(y_px, dtype=np.float64)
        p1 = np.zeros(len(ccd_arr), dtype=np.float64)
        p2 = np.zeros(len(ccd_arr), dtype=np.float64)
        for c in range(self.n_ccds):
            mask = ccd_arr == c
            if not np.any(mask):
                continue
            X = _ccd_poly_design(x_arr[mask], y_arr[mask], degree=self.degree)
            p1[mask] = X @ self.coef_1[c]
            p2[mask] = X @ self.coef_2[c]
        return p1, p2


def fit_predict_exposure_m31_gp_cv(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    res1: np.ndarray,
    res2: np.ndarray,
    *,
    length_scale_arcmin: float = 8.0,
    signal_var: float = 4.0e-6,
    noise_var: float = 2.0e-4,
    n_folds: int = 5,
    seed: int = 20261218,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly out-of-sample K-fold CV Matérn-3/2 atmospheric GP on one exposure.

    Operates on tangent-plane sky coordinates ``(dx_arcmin, dy_arcmin)`` within
    a single exposure, predicting each held-out fold exclusively from the other
    ``K - 1`` folds so zero in-sample leakage can contaminate held-out 2pt tests.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    y1 = np.asarray(res1, dtype=np.float64)
    y2 = np.asarray(res2, dtype=np.float64)
    n = len(ra)
    if n < max(6, n_folds):
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    ra0 = float(np.mean(ra))
    dec0 = float(np.mean(dec))
    cosd = math.cos(math.radians(dec0))
    dx = (ra - ra0) * cosd * 60.0
    dy = (dec - dec0) * 60.0
    coords = np.column_stack([dx, dy])

    # Pairwise Euclidean distance in arcmin
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    s = math.sqrt(3.0) * dist / max(float(length_scale_arcmin), 1e-3)
    K_all = float(signal_var) * (1.0 + s) * np.exp(-s)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, int(n_folds))

    pred1 = np.zeros(n, dtype=np.float64)
    pred2 = np.zeros(n, dtype=np.float64)
    for test_idx in folds:
        if len(test_idx) == 0:
            continue
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        train_idx = np.flatnonzero(train_mask)
        if len(train_idx) == 0:
            continue
        K_tt = K_all[np.ix_(train_idx, train_idx)].copy()
        K_tt[np.diag_indices_from(K_tt)] += float(noise_var)
        K_st = K_all[np.ix_(test_idx, train_idx)]
        cf = cho_factor(K_tt, lower=True, check_finite=False)
        a1 = cho_solve(cf, y1[train_idx], check_finite=False)
        a2 = cho_solve(cf, y2[train_idx], check_finite=False)
        pred1[test_idx] = K_st @ a1
        pred2[test_idx] = K_st @ a2
    return pred1, pred2


def fit_predict_exposure_m31_gp_holdout(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    res1: np.ndarray,
    res2: np.ndarray,
    val_mask: np.ndarray,
    *,
    length_scale_arcmin: float = 8.0,
    signal_var: float = 1.5e-6,
    noise_var: float = 8.0e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Matérn-3/2 atmospheric GP on training stars only, predict on held-out stars.

    Because validation stars never enter the GP weights, 2-point correlations
    measured strictly among validation stars have zero leave-one-out noise-echo
    anti-correlation artifact.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    y1 = np.asarray(res1, dtype=np.float64)
    y2 = np.asarray(res2, dtype=np.float64)
    vm = np.asarray(val_mask, dtype=bool)
    tr_idx = np.flatnonzero(~vm)
    va_idx = np.flatnonzero(vm)
    pred1 = np.zeros(len(va_idx), dtype=np.float64)
    pred2 = np.zeros(len(va_idx), dtype=np.float64)
    if len(tr_idx) < 4 or len(va_idx) == 0:
        return pred1, pred2

    ra0 = float(np.mean(ra))
    dec0 = float(np.mean(dec))
    cosd = math.cos(math.radians(dec0))
    coords = np.column_stack([(ra - ra0) * cosd * 60.0, (dec - dec0) * 60.0])

    c_tr = coords[tr_idx]
    c_va = coords[va_idx]
    d_tt = np.sqrt(np.sum((c_tr[:, None, :] - c_tr[None, :, :]) ** 2, axis=-1))
    d_vt = np.sqrt(np.sum((c_va[:, None, :] - c_tr[None, :, :]) ** 2, axis=-1))
    ls = max(float(length_scale_arcmin), 1e-3)
    s_tt = math.sqrt(3.0) * d_tt / ls
    s_vt = math.sqrt(3.0) * d_vt / ls
    K_tt = float(signal_var) * (1.0 + s_tt) * np.exp(-s_tt)
    K_tt[np.diag_indices_from(K_tt)] += float(noise_var)
    K_vt = float(signal_var) * (1.0 + s_vt) * np.exp(-s_vt)

    cf = cho_factor(K_tt, lower=True, check_finite=False)
    pred1 = K_vt @ cho_solve(cf, y1[tr_idx], check_finite=False)
    pred2 = K_vt @ cho_solve(cf, y2[tr_idx], check_finite=False)
    return pred1, pred2


def evaluate_m31_template_repeatability(
    ccd: np.ndarray,
    x_px: np.ndarray,
    y_px: np.ndarray,
    dm31_1: np.ndarray,
    dm31_2: np.ndarray,
    split_mask_train: np.ndarray,
    *,
    degree: int = 3,
    ridge_lambda: float = 5.0,
) -> dict[str, Any]:
    """Evaluate 40-CCD static M_31 template repeatability on a held-out split."""
    tr = np.asarray(split_mask_train, dtype=bool)
    va = ~tr
    tpl_tr = StaticM31Template(degree=degree, ridge_lambda=ridge_lambda).fit(
        ccd[tr], x_px[tr], y_px[tr], dm31_1[tr], dm31_2[tr]
    )
    tpl_va = StaticM31Template(degree=degree, ridge_lambda=ridge_lambda).fit(
        ccd[va], x_px[va], y_px[va], dm31_1[va], dm31_2[va]
    )

    # Evaluate both templates on a uniform 40-CCD grid (4x8 cells per CCD)
    gx = np.linspace(0.125, 0.875, 4) * MEGACAM_CCD_NX
    gy = np.linspace(0.0625, 0.9375, 8) * MEGACAM_CCD_NY
    xx, yy = np.meshgrid(gx, gy)
    grid_x = np.tile(xx.ravel(), MEGACAM_N_CCDS)
    grid_y = np.tile(yy.ravel(), MEGACAM_N_CCDS)
    grid_ccd = np.repeat(np.arange(MEGACAM_N_CCDS, dtype=np.int64), xx.size)

    t1_tr, t2_tr = tpl_tr.predict(grid_ccd, grid_x, grid_y)
    t1_va, t2_va = tpl_va.predict(grid_ccd, grid_x, grid_y)

    r1 = float(np.corrcoef(t1_tr, t1_va)[0, 1]) if np.std(t1_tr) > 0 and np.std(t1_va) > 0 else 0.0
    r2 = float(np.corrcoef(t2_tr, t2_va)[0, 1]) if np.std(t2_tr) > 0 and np.std(t2_va) > 0 else 0.0

    # Held-out star-level RMS before vs after static subtraction
    p1_va, p2_va = tpl_tr.predict(ccd[va], x_px[va], y_px[va])
    rms_before = float(np.sqrt(np.mean(dm31_1[va] ** 2 + dm31_2[va] ** 2)))
    rms_after = float(np.sqrt(np.mean((dm31_1[va] - p1_va) ** 2 + (dm31_2[va] - p2_va) ** 2)))

    # CCD-mean correlation on held-out split
    ccd_m1_tr, ccd_m1_va, ccd_m2_tr, ccd_m2_va = [], [], [], []
    for c in range(MEGACAM_N_CCDS):
        m_tr = tr & (ccd == c)
        m_va = va & (ccd == c)
        if np.sum(m_tr) >= 10 and np.sum(m_va) >= 10:
            ccd_m1_tr.append(float(np.mean(dm31_1[m_tr])))
            ccd_m1_va.append(float(np.mean(dm31_1[m_va])))
            ccd_m2_tr.append(float(np.mean(dm31_2[m_tr])))
            ccd_m2_va.append(float(np.mean(dm31_2[m_va])))
    r_ccd_1 = float(np.corrcoef(ccd_m1_tr, ccd_m1_va)[0, 1]) if len(ccd_m1_tr) >= 3 else 0.0
    r_ccd_2 = float(np.corrcoef(ccd_m2_tr, ccd_m2_va)[0, 1]) if len(ccd_m2_tr) >= 3 else 0.0

    return {
        "n_train": int(np.sum(tr)),
        "n_val": int(np.sum(va)),
        "r_grid_m31_1": r1,
        "r_grid_m31_2": r2,
        "r_ccd_mean_m31_1": r_ccd_1,
        "r_ccd_mean_m31_2": r_ccd_2,
        "val_rms_before": rms_before,
        "val_rms_after": rms_after,
        "val_var_explained_frac": float(1.0 - (rms_after / max(rms_before, 1e-18)) ** 2),
        "template_rms_m31_1": float(np.std(t1_tr)),
        "template_rms_m31_2": float(np.std(t2_tr)),
    }


# ---------------------------------------------------------------------------
# 4. Zhang+23 Two-Parameter Marginalization & Mock Fisher Propagation
# ---------------------------------------------------------------------------


def propagate_m40_to_tomo_dm(
    delta_m40_t2: float,
    dm_d_m40_t2_by_bin: dict[str, float],
) -> dict[str, float]:
    """Propagate radial kurtosis residual Delta(M_40/T^2) into tomographic Delta m_b."""
    return {b: float(delta_m40_t2) * float(slope) for b, slope in dm_d_m40_t2_by_bin.items()}


def zhang23_fisher_marginalization(
    J_cosmo: np.ndarray,
    inv_cov: np.ndarray,
    prior_prec: np.ndarray,
    delta_dv_sys: np.ndarray,
    templates: np.ndarray | None = None,
    template_prior_sigmas: np.ndarray | None = None,
    *,
    idx_s8: int = 0,
    idx_om: int = 1,
) -> dict[str, float]:
    """Evaluate Fisher parameter shifts and (S_8, Omega_m) FoM with optional Zhang+23 marginalization.

    Parameters
    ----------
    J_cosmo:
        Base Jacobian ``(n_data, n_params)`` with ``S_8`` at ``idx_s8`` and ``Omega_m`` at ``idx_om``.
    inv_cov:
        Inverse data-vector covariance ``(n_data, n_data)``.
    prior_prec:
        Prior precision matrix ``(n_params, n_params)``.
    delta_dv_sys:
        Unmodeled systematic data-vector shift ``(n_data,)``.
    templates:
        Optional ``(n_data, n_marg)`` matrix of Zhang+23 spin-2 4th-moment templates
        (e.g., 2 columns: ``[t_{Delta M_31}, t_{M_31^{PSF} x Delta M_31}]``).
    template_prior_sigmas:
        Optional ``(n_marg,)`` Gaussian prior widths on the marginalized nuisance
        amplitudes; ``None`` or ``inf`` corresponds to uninformative flat priors.
    """
    J0 = np.asarray(J_cosmo, dtype=np.float64)
    icov = np.asarray(inv_cov, dtype=np.float64)
    pp0 = np.asarray(prior_prec, dtype=np.float64)
    ddv = np.asarray(delta_dv_sys, dtype=np.float64)

    F0 = J0.T @ icov @ J0 + pp0
    C0 = np.linalg.inv(F0)
    sub0 = C0[np.ix_([idx_s8, idx_om], [idx_s8, idx_om])]
    fom0 = 1.0 / math.sqrt(max(float(np.linalg.det(sub0)), 1e-30))
    sig_s8_0 = math.sqrt(float(C0[idx_s8, idx_s8]))
    sig_om_0 = math.sqrt(float(C0[idx_om, idx_om]))

    if templates is None or np.asarray(templates).size == 0:
        dtheta = C0 @ (J0.T @ (icov @ ddv))
        return {
            "delta_s8": float(dtheta[idx_s8]),
            "sigma_s8": sig_s8_0,
            "delta_s8_over_sigma": float(dtheta[idx_s8]) / sig_s8_0,
            "delta_om": float(dtheta[idx_om]),
            "sigma_om": sig_om_0,
            "delta_om_over_sigma": float(dtheta[idx_om]) / sig_om_0,
            "delta_chi2": float(ddv @ (icov @ ddv)),
            "fom": fom0,
            "fom_ratio": 1.0,
            "sigma_s8_inflation": 1.0,
        }

    T = np.asarray(templates, dtype=np.float64)
    if T.ndim == 1:
        T = T[:, None]
    n_m = T.shape[1]
    J_aug = np.hstack([J0, T])
    n_p = J0.shape[1]
    pp_aug = np.zeros((n_p + n_m, n_p + n_m), dtype=np.float64)
    pp_aug[:n_p, :n_p] = pp0
    if template_prior_sigmas is not None:
        sigs = np.asarray(template_prior_sigmas, dtype=np.float64)
        for k in range(n_m):
            if np.isfinite(sigs[k]) and sigs[k] > 0.0:
                pp_aug[n_p + k, n_p + k] = 1.0 / (sigs[k] ** 2)

    F_aug = J_aug.T @ icov @ J_aug + pp_aug
    C_aug = np.linalg.inv(F_aug)
    sub_aug = C_aug[np.ix_([idx_s8, idx_om], [idx_s8, idx_om])]
    fom_aug = 1.0 / math.sqrt(max(float(np.linalg.det(sub_aug)), 1e-30))
    sig_s8 = math.sqrt(float(C_aug[idx_s8, idx_s8]))
    sig_om = math.sqrt(float(C_aug[idx_om, idx_om]))

    dtheta_aug = C_aug @ (J_aug.T @ (icov @ ddv))
    # Residual chi2 after best-fit nuisance absorption
    ddv_res = ddv - T @ dtheta_aug[n_p:]
    return {
        "delta_s8": float(dtheta_aug[idx_s8]),
        "sigma_s8": sig_s8,
        "delta_s8_over_sigma": float(dtheta_aug[idx_s8]) / sig_s8,
        "delta_om": float(dtheta_aug[idx_om]),
        "sigma_om": sig_om,
        "delta_om_over_sigma": float(dtheta_aug[idx_om]) / sig_om,
        "delta_chi2_raw": float(ddv @ (icov @ ddv)),
        "delta_chi2_post_marg": float(ddv_res @ (icov @ ddv_res)),
        "fom": fom_aug,
        "fom_ratio": fom_aug / fom0,
        "sigma_s8_inflation": sig_s8 / sig_s8_0,
    }
