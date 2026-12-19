"""Higher-order MegaCam PSF 4th-moment kurtosis (M_40, rho_4), spin-2/spin-4
residuals (M_31, M_22), Moffat-wing fitting, and Zhang+23 shear-bias closure.

Implements pure NumPy/SciPy adaptive-Gaussian-weighted 2nd and 4th moments
matching GalSim HSM (Hirata & Seljak 2003) and Zhang et al. (2023) conventions:

- ``rho4``: adaptive-weighted whitened radial 4th moment ``<r_w^4>_{IW}``
  (exact GalSim HSM ``moments_rho4``; ``2.0`` for a pure 2D Gaussian, ``> 2.0``
  for heavier Moffat wings).
- ``m40_over_t2``: physical radial 4th moment normalized by ``T^2``,
  ``<r^4>_{IW} / T^2`` (``0.5`` for a circular Gaussian, ``rho4 / 4`` for any
  circular profile).
- ``m31_1, m31_2``: Zhang+23 normalized spin-2 4th-order ellipticity in
  whitened coordinates ``(u, v) = M^{-1/2} (dx, dy)``:
  ``m31_1 = <u^4 - v^4> / rho4``, ``m31_2 = <2 u v (u^2 + v^2)> / rho4``.
  Vanishes identically for any sheared 2D Gaussian or axisymmetric Moffat.
- ``m22_1, m22_2``: normalized spin-4 4th-order moment in whitened coordinates:
  ``m22_1 = <u^4 - 6 u^2 v^2 + v^4> / rho4``,
  ``m22_2 = <4 u^3 v - 4 u v^3> / rho4``.

SIGN CONVENTION (uniform across real-sky forensics, Balrog, and Fisher):
- ``delta_rho4 = rho4_true_or_star - rho4_model``
- ``frac_delta_rho4 = (rho4_true_or_star - rho4_model) / rho4_model``
- ``delta_m40_t2 = (M40/T^2)_true_or_star - (M40/T^2)_model``
- ``delta_m31 = M31_true_or_star - M31_model``
Positive ``delta_rho4`` / ``delta_m40_t2`` means the real star (true PSF) has
heavier wings / higher kurtosis (smaller Moffat ``beta``) than the PSF model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar

SIGN_CONVENTION_NOTE = (
    "delta_rho4 = rho4_star - rho4_model; "
    "frac_delta_rho4 = (rho4_star - rho4_model) / rho4_model; "
    "delta_m40_t2 = (M40/T^2)_star - (M40/T^2)_model; "
    "delta_m31 = M31_star - M31_model. "
    "Positive delta_rho4 / delta_m40_t2 means the true/star PSF has heavier "
    "wings (smaller Moffat beta, higher kurtosis) than the PSF model."
)


def _sym_inv_sqrt_2x2(mxx: float, myy: float, mxy: float) -> tuple[float, float, float]:
    """Symmetric matrix inverse square root M^{-1/2} for a 2x2 SPD matrix."""
    det = mxx * myy - mxy * mxy
    if det <= 0.0:
        raise ValueError(f"Non-positive-definite 2x2 moment matrix (det={det}).")
    s = math.sqrt(det)
    tr = mxx + myy
    t = math.sqrt(tr + 2.0 * s)
    # M^{1/2} = (M + s I) / t; invert M^{1/2} analytically
    a = (mxx + s) / t
    d = (myy + s) / t
    b = mxy / t
    det_sqrt = a * d - b * b
    return d / det_sqrt, a / det_sqrt, -b / det_sqrt


def measure_adaptive_higher_moments(
    stamp: np.ndarray,
    pixel_scale: float = 0.18577,
    max_iter: int = 120,
    tol: float = 1e-7,
    init_sigma_px: float | None = None,
) -> dict[str, float]:
    """Measure adaptive-Gaussian-weighted 2nd and 4th moments on a 2D stamp.

    Uses the Hirata & Seljak (2003) / GalSim HSM adaptive-moment fixed point
    ``M_w = 2 Cov(I * W)`` so that for a 2D Gaussian ``exp(-0.5 x^T M^{-1} x)``,
    the converged matched covariance is ``M`` and ``rho4 = 2.0`` identically.

    Parameters
    ----------
    stamp:
        2D postage stamp array (ny, nx).
    pixel_scale:
        Pixel scale in arcsec/pixel.
    max_iter:
        Maximum adaptive-moment iterations.
    tol:
        Relative convergence tolerance on centroid and 2nd-moment tensor.
    init_sigma_px:
        Optional initial circular Gaussian sigma in pixels.

    Returns
    -------
    dict with keys:
        ``converged`` (1.0 or 0.0), ``x0_px``, ``y0_px``, ``T`` (arcsec^2),
        ``sigma`` (arcsec), ``e1``, ``e2`` (HSM distortion), ``g1``, ``g2``
        (reduced shear ellipticity), ``rho4``, ``m40_over_t2``,
        ``m31_1``, ``m31_2``, ``m22_1``, ``m22_2``, ``flux_w``.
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
    w = np.ones_like(img)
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

        dx_bar = float(np.sum(wi * dx)) / sw
        dy_bar = float(np.sum(wi * dy)) / sw
        x0_new = x0 + dx_bar
        y0_new = y0 + dy_bar

        dx_c = xx - x0_new
        dy_c = yy - y0_new
        # HSM fixed point: matched covariance M = 2 * Cov(I * W)
        mxx_new = 2.0 * float(np.sum(wi * dx_c * dx_c)) / sw
        myy_new = 2.0 * float(np.sum(wi * dy_c * dy_c)) / sw
        mxy_new = 2.0 * float(np.sum(wi * dx_c * dy_c)) / sw

        if (mxx_new * myy_new - mxy_new * mxy_new) <= 1e-12:
            break

        d_cen = math.hypot(x0_new - x0, y0_new - y0)
        d_m = max(
            abs(mxx_new - mxx),
            abs(myy_new - myy),
            abs(mxy_new - mxy),
        ) / max(mxx_new + myy_new, 1e-12)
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
            "m22_1": float("nan"),
            "m22_2": float("nan"),
            "flux_w": float("nan"),
        }

    # Final evaluation at converged (x0, y0, M)
    inv_xx = myy / det
    inv_yy = mxx / det
    inv_xy = -mxy / det
    dx = xx - x0
    dy = yy - y0
    r2_w = inv_xx * dx * dx + 2.0 * inv_xy * dx * dy + inv_yy * dy * dy
    w = np.exp(-0.5 * np.minimum(r2_w, 100.0))
    wi = w * img
    sw = float(np.sum(wi))

    t_px2 = mxx + myy
    e1 = (mxx - myy) / t_px2
    e2 = (2.0 * mxy) / t_px2
    e_sq = min(e1 * e1 + e2 * e2, 1.0 - 1e-12)
    denom_g = 1.0 + math.sqrt(1.0 - e_sq)
    g1 = e1 / denom_g
    g2 = e2 / denom_g

    # Whitened coordinates (u, v) = M^{-1/2} (dx, dy)
    s_xx, s_yy, s_xy = _sym_inv_sqrt_2x2(mxx, myy, mxy)
    u = s_xx * dx + s_xy * dy
    v = s_xy * dx + s_yy * dy
    u2 = u * u
    v2 = v * v
    r2_uv = u2 + v2
    r4_uv = r2_uv * r2_uv

    rho4 = float(np.sum(wi * r4_uv)) / sw
    r4_phys = (dx * dx + dy * dy) ** 2
    m40_over_t2 = float(np.sum(wi * r4_phys)) / (sw * t_px2 * t_px2)

    # Zhang+23 spin-2 and spin-4 normalized 4th moments in whitened coordinates
    m31_1 = float(np.sum(wi * (u2 * u2 - v2 * v2))) / (sw * rho4)
    m31_2 = float(np.sum(wi * (2.0 * u * v * r2_uv))) / (sw * rho4)
    m22_1 = float(np.sum(wi * (u2 * u2 - 6.0 * u2 * v2 + v2 * v2))) / (sw * rho4)
    m22_2 = float(np.sum(wi * (4.0 * u * v * (u2 - v2)))) / (sw * rho4)

    ps2 = float(pixel_scale) ** 2
    sigma_arcsec = (det ** 0.25) * float(pixel_scale)
    return {
        "converged": 1.0,
        "x0_px": float(x0),
        "y0_px": float(y0),
        "T": float(t_px2 * ps2),
        "sigma": float(sigma_arcsec),
        "e1": float(e1),
        "e2": float(e2),
        "g1": float(g1),
        "g2": float(g2),
        "rho4": float(rho4),
        "m40_over_t2": float(m40_over_t2),
        "m31_1": float(m31_1),
        "m31_2": float(m31_2),
        "m22_1": float(m22_1),
        "m22_2": float(m22_2),
        "flux_w": float(sw),
    }


def render_moffat_stamp(
    beta: float,
    rd_arcsec: float,
    stamp_size: int = 51,
    pixel_scale: float = 0.18577,
    g1: float = 0.0,
    g2: float = 0.0,
    oversample: int = 5,
) -> np.ndarray:
    """Render an oversampled, unit-flux 2D Moffat PSF stamp (pure NumPy)."""
    if beta <= 1.05:
        raise ValueError(f"Moffat beta must be > 1.05, got {beta}")
    if rd_arcsec <= 0.0:
        raise ValueError(f"rd_arcsec must be > 0, got {rd_arcsec}")
    c = 0.5 * (stamp_size - 1)
    # Sub-pixel grid
    sub = (np.arange(oversample, dtype=np.float64) + 0.5) / oversample - 0.5
    coords_1d = (np.arange(stamp_size, dtype=np.float64) - c)[:, None] + sub[None, :]
    coords_1d = coords_1d.ravel() * pixel_scale
    yy, xx = np.meshgrid(coords_1d, coords_1d, indexing="ij")

    # Apply inverse shear transformation to (xx, yy) for reduced shear (g1, g2)
    g2_norm = g1 * g1 + g2 * g2
    if g2_norm >= 0.95:
        raise ValueError(f"Unphysical shear |g|^2 = {g2_norm}")
    inv_fac = 1.0 / math.sqrt(1.0 - g2_norm)
    xs = inv_fac * ((1.0 - g1) * xx - g2 * yy)
    ys = inv_fac * (-g2 * xx + (1.0 + g1) * yy)

    r2 = (xs * xs + ys * ys) / (rd_arcsec * rd_arcsec)
    prof = (1.0 + r2) ** (-beta)
    prof = prof.reshape(stamp_size, oversample, stamp_size, oversample).mean(axis=(1, 3))
    prof_sum = float(np.sum(prof))
    return prof / prof_sum


def build_matched_t_moffat_stamp(
    beta: float,
    target_t_arcsec2: float,
    stamp_size: int = 51,
    pixel_scale: float = 0.18577,
    g1: float = 0.0,
    g2: float = 0.0,
    oversample: int = 5,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Build a Moffat(beta) stamp matched to exact adaptive 2nd-moment ``T``.

    Solves for the Moffat scale radius ``rd_arcsec`` via Brent's method so that
    ``|T_meas - target_t_arcsec2| / target_t_arcsec2 < 1e-6``, producing a pure
    radial kurtosis (``rho4`` / ``M_40/T^2``) perturbation with zero 2nd-moment
    size error.
    """
    sigma_guess = math.sqrt(0.5 * target_t_arcsec2)
    fwhm_guess = 2.35482 * sigma_guess
    rd_guess = fwhm_guess / (2.0 * math.sqrt(max(2.0 ** (1.0 / beta) - 1.0, 1e-6)))

    def obj(rd: float) -> float:
        st = render_moffat_stamp(
            beta=beta,
            rd_arcsec=rd,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            g1=g1,
            g2=g2,
            oversample=oversample,
        )
        m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
        if m["converged"] < 0.5 or not np.isfinite(m["T"]):
            return -target_t_arcsec2
        return float(m["T"] - target_t_arcsec2)

    lo = max(rd_guess * 0.55, 1.15 * pixel_scale)
    hi = max(rd_guess * 2.5, lo * 2.5)
    while obj(lo) > 0.0 and lo > 0.5 * pixel_scale:
        lo *= 0.85
    while obj(hi) < 0.0:
        hi *= 1.5
    rd_opt = float(brentq(obj, lo, hi, xtol=1e-7, rtol=1e-7, maxiter=60))
    stamp = render_moffat_stamp(
        beta=beta,
        rd_arcsec=rd_opt,
        stamp_size=stamp_size,
        pixel_scale=pixel_scale,
        g1=g1,
        g2=g2,
        oversample=oversample,
    )
    moments = measure_adaptive_higher_moments(stamp, pixel_scale=pixel_scale)
    return stamp, rd_opt, moments


def build_pure_m31_psf_stamp(
    beta: float,
    target_t_arcsec2: float,
    core_shear: float,
    angle_rad: float = 0.0,
    wing_frac: float = 0.35,
    wing_scale_ratio: float = 1.9,
    stamp_size: int = 51,
    pixel_scale: float = 0.18577,
    oversample: int = 5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Build a PSF stamp with nonzero spin-2 4th moment ``M_31`` and zero 2nd-moment ``e``.

    Combines a sheared Moffat core ``(1 - wing_frac)`` with an oppositely sheared
    broader Moffat wing ``wing_frac`` (at radius ``wing_scale_ratio * rd_core``).
    Solves for the wing ellipticity that cancels the adaptive 2nd-moment
    ellipticity ``(e1, e2) = (0, 0)`` to ``< 1e-6`` and rescales ``rd_core`` to
    match ``target_t_arcsec2`` to ``< 1e-5``.
    """
    c2 = math.cos(2.0 * angle_rad)
    s2 = math.sin(2.0 * angle_rad)
    g1_c = core_shear * c2
    g2_c = core_shear * s2

    sigma_guess = math.sqrt(0.5 * target_t_arcsec2)
    rd_init = 2.35482 * sigma_guess / (2.0 * math.sqrt(max(2.0 ** (1.0 / beta) - 1.0, 1e-6)))

    def make_composite(rd_c: float, g_wing_signed: float) -> np.ndarray:
        g1_w = g_wing_signed * c2
        g2_w = g_wing_signed * s2
        core = render_moffat_stamp(
            beta=beta,
            rd_arcsec=rd_c,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            g1=g1_c,
            g2=g2_c,
            oversample=oversample,
        )
        wing = render_moffat_stamp(
            beta=beta,
            rd_arcsec=rd_c * wing_scale_ratio,
            stamp_size=stamp_size,
            pixel_scale=pixel_scale,
            g1=g1_w,
            g2=g2_w,
            oversample=oversample,
        )
        st = (1.0 - wing_frac) * core + wing_frac * wing
        return st / float(np.sum(st))

    if abs(core_shear) < 1e-10:
        # Circular baseline with the same radial composite profile
        def obj_t0(rd_c: float) -> float:
            st = make_composite(rd_c, 0.0)
            m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
            if m["converged"] < 0.5 or not np.isfinite(m["T"]):
                return -target_t_arcsec2
            return float(m["T"] - target_t_arcsec2)

        lo0 = max(rd_init * 0.45, 1.0 * pixel_scale)
        hi0 = max(rd_init * 2.0, lo0 * 2.5)
        rd_opt = float(brentq(obj_t0, lo0, hi0, xtol=1e-7, rtol=1e-7))
        st = make_composite(rd_opt, 0.0)
        return st, measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)

    # Alternating 2-step exact cancellation of (e_proj, T - target_T)
    rd_c = max(rd_init * 0.85, 1.2 * pixel_scale)
    g_w = -core_shear * 0.8
    for _ in range(4):
        def obj_e(gw: float) -> float:
            st = make_composite(rd_c, gw)
            m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
            return float(m["e1"] * c2 + m["e2"] * s2)

        g_w = float(brentq(obj_e, -0.45, 0.45, xtol=1e-7, rtol=1e-7))

        def obj_t(rd_try: float) -> float:
            st = make_composite(rd_try, g_w)
            m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
            if m["converged"] < 0.5 or not np.isfinite(m["T"]):
                return -target_t_arcsec2
            return float(m["T"] - target_t_arcsec2)

        lo_c = max(rd_init * 0.45, 1.0 * pixel_scale)
        hi_c = max(rd_init * 2.0, lo_c * 2.5)
        rd_c = float(brentq(obj_t, lo_c, hi_c, xtol=1e-7, rtol=1e-7))

    # Final e cancellation at converged rd_c
    def obj_e_final(gw: float) -> float:
        st = make_composite(rd_c, gw)
        m = measure_adaptive_higher_moments(st, pixel_scale=pixel_scale)
        return float(m["e1"] * c2 + m["e2"] * s2)

    g_w = float(brentq(obj_e_final, -0.45, 0.45, xtol=1e-8, rtol=1e-8))
    stamp = make_composite(rd_c, g_w)
    moments = measure_adaptive_higher_moments(stamp, pixel_scale=pixel_scale)
    return stamp, moments


def fit_moffat_beta_from_stamp(
    stamp: np.ndarray,
    pixel_scale: float = 0.18577,
    beta_bounds: tuple[float, float] = (1.6, 15.0),
) -> dict[str, float]:
    """Fit an effective Moffat ``beta`` to a 2D PSF/star stamp via exact ``rho4`` matching.

    Given the stamp's adaptive-moment ``T`` and ``rho4``, finds the unique
    Moffat ``beta`` in ``beta_bounds`` whose ``T``-matched Moffat stamp has the
    same adaptive ``rho4`` (monotonic mapping for ``beta > 1.5``).
    """
    m = measure_adaptive_higher_moments(stamp, pixel_scale=pixel_scale)
    if m["converged"] < 0.5 or not np.isfinite(m["rho4"]):
        return {"beta": float("nan"), "rho4": float("nan"), "T": float("nan")}
    target_t = m["T"]
    target_rho4 = m["rho4"]
    ny = int(stamp.shape[0])

    def rho4_of_beta(beta: float) -> float:
        _, _, mm = build_matched_t_moffat_stamp(
            beta=beta,
            target_t_arcsec2=target_t,
            stamp_size=ny,
            pixel_scale=pixel_scale,
            oversample=3,
        )
        return float(mm["rho4"])

    r_lo = rho4_of_beta(beta_bounds[0])
    r_hi = rho4_of_beta(beta_bounds[1])
    if target_rho4 >= r_lo:
        beta_fit = beta_bounds[0]
    elif target_rho4 <= r_hi:
        beta_fit = beta_bounds[1]
    else:
        beta_fit = float(
            brentq(
                lambda b: rho4_of_beta(b) - target_rho4,
                beta_bounds[0],
                beta_bounds[1],
                xtol=1e-3,
                rtol=1e-3,
                maxiter=25,
            )
        )
    return {"beta": float(beta_fit), "rho4": float(target_rho4), "T": float(target_t)}


def evaluate_psfex_basis_stamp(
    psf_mask: np.ndarray,
    x: float,
    y: float,
    polzero1: float,
    polscal1: float,
    polzero2: float,
    polscal2: float,
    poldeg: int = 2,
) -> np.ndarray:
    """Evaluate a ShapePipe/PSFEx polynomial basis cube ``(n_basis, ny, nx)`` at ``(x, y)``.

    Matches PSFEx's exact monomial ordering: for total degree ``d = 0..poldeg``,
    iterating ``i2 = 0..d`` and ``i1 = 0..d-i2``? Specifically PSFEx stores
    monomials in order:
      ``for j in range(poldeg + 1): for i in range(poldeg + 1 - j): u^i * v^j``
    (e.g. for deg 2: ``1, u, u^2, v, u*v, v^2``).
    """
    basis = np.asarray(psf_mask, dtype=np.float64)
    if basis.ndim == 4:
        basis = basis[0]
    u = (float(x) - float(polzero1)) / float(polscal1)
    v = (float(y) - float(polzero2)) / float(polscal2)

    terms: list[float] = []
    for j in range(poldeg + 1):
        vj = v ** j
        for i in range(poldeg + 1 - j):
            terms.append((u ** i) * vj)
    coeffs = np.asarray(terms, dtype=np.float64)
    if coeffs.shape[0] != basis.shape[0]:
        raise ValueError(
            f"PSFEx basis count mismatch: got {basis.shape[0]}, expected {coeffs.shape[0]} for poldeg={poldeg}"
        )
    stamp = np.tensordot(coeffs, basis, axes=(0, 0))
    s = float(np.sum(stamp))
    if s > 0.0:
        stamp = stamp / s
    return stamp


def fit_coadd_poly_psf_model(
    stamps: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    poldeg: int = 2,
    ridge: float = 1e-6,
) -> dict[str, Any]:
    """Fit a PSFEx-equivalent 2D polynomial pixel-basis PSF model on star stamps."""
    st = np.asarray(stamps, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n_stars, ny, nx = st.shape

    x0 = float(np.mean(x_arr))
    y0 = float(np.mean(y_arr))
    xs = max(float(np.std(x_arr)), 1.0)
    ys = max(float(np.std(y_arr)), 1.0)
    u = (x_arr - x0) / xs
    v = (y_arr - y0) / ys

    cols = []
    for j in range(poldeg + 1):
        vj = v ** j
        for i in range(poldeg + 1 - j):
            cols.append((u ** i) * vj)
    design = np.column_stack(cols)  # (n_stars, n_basis)
    n_basis = design.shape[1]

    flat = st.reshape(n_stars, ny * nx)
    ata = design.T @ design + ridge * np.eye(n_basis)
    atb = design.T @ flat
    weights = np.linalg.solve(ata, atb)  # (n_basis, ny * nx)
    basis = weights.reshape(n_basis, ny, nx)
    return {
        "basis": basis,
        "polzero1": x0,
        "polscal1": xs,
        "polzero2": y0,
        "polscal2": ys,
        "poldeg": int(poldeg),
    }


def predict_coadd_poly_psf(model: dict[str, Any], x: float, y: float) -> np.ndarray:
    """Predict a normalized PSF stamp from a fitted ``fit_coadd_poly_psf_model`` dict."""
    return evaluate_psfex_basis_stamp(
        psf_mask=model["basis"],
        x=x,
        y=y,
        polzero1=model["polzero1"],
        polscal1=model["polscal1"],
        polzero2=model["polzero2"],
        polscal2=model["polscal2"],
        poldeg=model["poldeg"],
    )


def summarize_kurtosis_shear_slope(
    delta_x: np.ndarray,
    m_vals: np.ndarray,
    m_errs: np.ndarray,
) -> dict[str, float]:
    """Fit linear + quadratic multiplicative bias ``m(x) = m0 + slope * x + 0.5 * quad * x^2``.

    Here ``x`` is ``Delta(M_40/T^2)`` (or ``delta_rho4 / rho4``) evaluated across
    paired Balrog arms at matched 2nd-moment ``T``.
    """
    x = np.asarray(delta_x, dtype=np.float64)
    y = np.asarray(m_vals, dtype=np.float64)
    s = np.maximum(np.asarray(m_errs, dtype=np.float64), 1e-9)
    w = 1.0 / (s * s)

    # Weighted linear fit
    a_lin = np.column_stack([np.ones_like(x), x])
    cov_lin = np.linalg.inv(a_lin.T @ (w[:, None] * a_lin))
    p_lin = cov_lin @ (a_lin.T @ (w * y))
    resid_lin = y - a_lin @ p_lin
    chi2_lin = float(np.sum(w * resid_lin * resid_lin))

    out = {
        "m0": float(p_lin[0]),
        "m0_err": float(math.sqrt(max(cov_lin[0, 0], 0.0))),
        "slope": float(p_lin[1]),
        "slope_err": float(math.sqrt(max(cov_lin[1, 1], 0.0))),
        "chi2_lin": chi2_lin,
        "dof_lin": int(max(len(x) - 2, 1)),
    }
    if len(x) >= 3:
        a_quad = np.column_stack([np.ones_like(x), x, 0.5 * x * x])
        cov_q = np.linalg.inv(a_quad.T @ (w[:, None] * a_quad))
        p_q = cov_q @ (a_quad.T @ (w * y))
        out["quad_slope"] = float(p_q[1])
        out["quad_slope_err"] = float(math.sqrt(max(cov_q[1, 1], 0.0)))
        out["curvature"] = float(p_q[2])
        out["curvature_err"] = float(math.sqrt(max(cov_q[2, 2], 0.0)))
    return out


def summarize_spin2_m31_additive_slope(
    delta_m31: np.ndarray,
    c_vals: np.ndarray,
    c_errs: np.ndarray,
) -> dict[str, float]:
    """Fit additive shear leakage ``Delta c = c0 + alpha_m31 * Delta M_31``."""
    x = np.asarray(delta_m31, dtype=np.float64)
    y = np.asarray(c_vals, dtype=np.float64)
    s = np.maximum(np.asarray(c_errs, dtype=np.float64), 1e-9)
    w = 1.0 / (s * s)
    a = np.column_stack([np.ones_like(x), x])
    cov = np.linalg.inv(a.T @ (w[:, None] * a))
    p = cov @ (a.T @ (w * y))
    return {
        "c0": float(p[0]),
        "c0_err": float(math.sqrt(max(cov[0, 0], 0.0))),
        "alpha_m31": float(p[1]),
        "alpha_m31_err": float(math.sqrt(max(cov[1, 1], 0.0))),
    }


def compute_fisher_bias(
    delta_d: np.ndarray,
    jacobian: np.ndarray,
    cov_inv: np.ndarray,
    param_names: tuple[str, ...],
) -> dict[str, Any]:
    """Standard linear Fisher parameter bias ``Delta theta = F^{-1} J^T C^{-1} Delta d``."""
    dd = np.asarray(delta_d, dtype=np.float64)
    j = np.asarray(jacobian, dtype=np.float64)
    cinv = np.asarray(cov_inv, dtype=np.float64)

    fisher = j.T @ cinv @ j
    param_cov = np.linalg.inv(fisher)
    rhs = j.T @ (cinv @ dd)
    dtheta = param_cov @ rhs
    sigmas = np.sqrt(np.maximum(np.diag(param_cov), 0.0))
    chi2_sys = float(dd @ (cinv @ dd))

    shifts: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(param_names):
        sig = float(sigmas[idx])
        dt = float(dtheta[idx])
        shifts[name] = {
            "delta": dt,
            "sigma": sig,
            "delta_over_sigma": dt / sig if sig > 0.0 else float("nan"),
        }
    return {
        "chi2_sys": chi2_sys,
        "shifts": shifts,
    }


def propagate_higher_moments_to_tomo_bias(
    delta_m40_t2_survey: float,
    dm_d_m40_by_bin: dict[str, float],
    xi_m31_theta: np.ndarray | None = None,
    alpha_m31_by_bin: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Propagate measured ``Delta(M_40/T^2)`` and spin-2 ``xi_{Delta M_31}(theta)`` to ``S1-S4``.

    Returns per-bin multiplicative bias ``Delta m_b = (dm/d[M40/T^2])_b * Delta(M40/T^2)``
    and, when ``xi_m31_theta`` and ``alpha_m31_by_bin`` are given, additive cosmic-shear
    correlation bias ``Delta xi_+^{ab}(theta) = alpha_a * alpha_b * xi_{Delta M_31}(theta)``.
    """
    dm_by_bin = {
        b: float(slope) * float(delta_m40_t2_survey)
        for b, slope in dm_d_m40_by_bin.items()
    }
    out: dict[str, Any] = {
        "delta_m40_t2_survey": float(delta_m40_t2_survey),
        "dm_by_bin": dm_by_bin,
    }
    if xi_m31_theta is not None and alpha_m31_by_bin is not None:
        xi_arr = np.asarray(xi_m31_theta, dtype=np.float64)
        bins = list(alpha_m31_by_bin.keys())
        dxi_plus: dict[str, list[float]] = {}
        for i, ba in enumerate(bins):
            for j in range(i, len(bins)):
                bb = bins[j]
                key = f"{ba}-{bb}"
                val = float(alpha_m31_by_bin[ba]) * float(alpha_m31_by_bin[bb]) * xi_arr
                dxi_plus[key] = [float(v) for v in val]
        out["dxi_plus_m31"] = dxi_plus
    return out
