"""Parallactic-frame DCR / tracking-jitter anisotropy and conditioned focal-plane
PSF residual templates for `narcissus.psf`.

Plain-function tools strictly operating in instrumental / atmospheric coordinates
(zenith/parallactic angle, airmass, CCD axes) — never cosmological galaxy-galaxy 2pt.
"""
from __future__ import annotations

import numpy as np


def rotate_to_parallactic_frame(
    e1: np.ndarray,
    e2: np.ndarray,
    phi_zen_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate spin-2 ellipticities `(e1, e2)` into the zenith/parallactic frame.

    Parameters
    ----------
    e1, e2 : np.ndarray
        Input spin-2 ellipticities (sky/CCD frame).
    phi_zen_rad : np.ndarray
        Parallactic / zenith position angle in radians.

    Returns
    -------
    e_par, e_perp : tuple[np.ndarray, np.ndarray]
        Component parallel/perpendicular to the zenith axis (`e_par`) and the
        45-degree rotated null component (`e_perp`).
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    c2 = np.cos(2.0 * np.asarray(phi_zen_rad, dtype=np.float64))
    s2 = np.sin(2.0 * np.asarray(phi_zen_rad, dtype=np.float64))
    return e1 * c2 + e2 * s2, -e1 * s2 + e2 * c2


def rotate_to_spin2_vector(
    e1: np.ndarray,
    e2: np.ndarray,
    z1: np.ndarray,
    z2: np.ndarray,
    min_amp: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate `(e1, e2)` into the local direction of an exposure-averaged spin-2
    zenith vector `(z1, z2) = (<tan^2 z cos 2 phi>, <tan^2 z sin 2 phi>)`.

    Returns `(e_par, e_perp, z_amp)`; entries with `z_amp < min_amp` are NaN.
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    z1 = np.asarray(z1, dtype=np.float64)
    z2 = np.asarray(z2, dtype=np.float64)
    z_amp = np.hypot(z1, z2)
    valid = np.isfinite(z_amp) & (z_amp >= min_amp)
    e_par = np.full_like(e1, np.nan)
    e_perp = np.full_like(e2, np.nan)
    c2 = z1[valid] / z_amp[valid]
    s2 = z2[valid] / z_amp[valid]
    e_par[valid] = e1[valid] * c2 + e2[valid] * s2
    e_perp[valid] = -e1[valid] * s2 + e2[valid] * c2
    return e_par, e_perp, z_amp


def fit_dcr_bilinear_slope(
    e_par: np.ndarray,
    color: np.ndarray,
    z_amp: np.ndarray,
    weights: np.ndarray | None = None,
    jk_id: np.ndarray | None = None,
    response: float = 1.0,
) -> dict[str, float]:
    """Fit weighted bilinear DCR model `y / R = b0 + b_c * color + b_z * z_amp + b_dcr * (color * z_amp)`.

    Parameters
    ----------
    e_par : np.ndarray
        Zenith-aligned ellipticity (or 45-deg null `e_perp`).
    color : np.ndarray
        Broad-band color (e.g. `g - i` or `r - z`).
    z_amp : np.ndarray
        Zenith/airmass amplitude (`tan^2 z` or `hypot(zen1, zen2)`).
    weights : np.ndarray, optional
        Object weights (defaults to unit weights).
    jk_id : np.ndarray, optional
        Integer jackknife patch labels for spatial uncertainty estimation.
    response : float
        Shear response `R` dividing `e_par` (default `1.0`).
    """
    y = np.asarray(e_par, dtype=np.float64) / float(response)
    c = np.asarray(color, dtype=np.float64)
    z = np.asarray(z_amp, dtype=np.float64)
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(c) & np.isfinite(z) & np.isfinite(w) & (w > 0)
    y, c, z, w = y[ok], c[ok], z[ok], w[ok]

    def _solve(yy: np.ndarray, cc: np.ndarray, zz: np.ndarray, ww: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones_like(cc), cc, zz, cc * zz])
        return np.linalg.solve(X.T @ (ww[:, None] * X), X.T @ (ww * yy))

    b = _solve(y, c, z, w)
    out = {
        "b0": float(b[0]),
        "b_color": float(b[1]),
        "b_zamp": float(b[2]),
        "b_dcr": float(b[3]),
        "n_obj": int(len(y)),
    }
    if jk_id is not None:
        jk = np.asarray(jk_id)[ok]
        ujk = np.unique(jk)
        if len(ujk) > 1:
            jb = np.array([_solve(y[jk != j], c[jk != j], z[jk != j], w[jk != j]) for j in ujk])
            err = np.sqrt((len(ujk) - 1) / len(ujk) * np.var(jb, axis=0))
            out["b_zamp_err"] = float(err[2])
            out["b_dcr_err"] = float(err[3])
            out["b_zamp_snr"] = float(b[2] / max(err[2], 1e-12))
            out["b_dcr_snr"] = float(b[3] / max(err[3], 1e-12))
    return out


def poly2d_design(xn: np.ndarray, yn: np.ndarray, deg: int) -> np.ndarray:
    """2D monomial design matrix up to total degree `deg` on `[-1, 1]^2`."""
    xn = np.asarray(xn, dtype=np.float64)
    yn = np.asarray(yn, dtype=np.float64)
    cols = []
    for total in range(deg + 1):
        for i in range(total + 1):
            cols.append((xn ** i) * (yn ** (total - i)))
    return np.column_stack(cols)


def lono_conditioned_focal_plane_template(
    ccd: np.ndarray,
    night_id: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    cell: np.ndarray,
    y: np.ndarray,
    extra_features: np.ndarray | None = None,
    deg: int = 4,
    n_ccds: int = 40,
    n_cells: int = 40 * 8 * 16,
    ridge: float = 1e-4,
    shrink_n0: float = 20.0,
) -> np.ndarray:
    """Exact Leave-One-Night-Out per-CCD polynomial (+ optional conditioning covariates)
    plus Empirical-Bayes-shrunk residual grid template.

    Guarantees zero same-night leakage via exact sufficient-statistic subtraction.
    """
    ccd = np.asarray(ccd, dtype=np.int32)
    night_id = np.asarray(night_id, dtype=np.int64)
    cell = np.asarray(cell, dtype=np.int32)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    n, k = y.shape

    Xp = poly2d_design(xn, yn, deg)
    X = np.hstack([Xp, np.asarray(extra_features, dtype=np.float64)]) if extra_features is not None else Xp
    p = X.shape[1]
    reg = ridge * np.eye(p)
    reg[0, 0] = 1e-8

    pred = np.zeros((n, k), dtype=np.float64)
    for c in range(n_ccds):
        idx_c = np.flatnonzero(ccd == c)
        if len(idx_c) == 0:
            continue
        Xc = X[idx_c]
        Yc = y[idx_c]
        nc = night_id[idx_c]
        cc = cell[idx_c]
        G_tot = Xc.T @ Xc
        B_tot = Xc.T @ Yc

        # Sufficient statistics per cell within this CCD for exact zero-leakage LONO
        u_cells_c, cell_loc = np.unique(cc, return_inverse=True)
        nc_cells = len(u_cells_c)
        tot_cnt = np.bincount(cell_loc, minlength=nc_cells).astype(np.float64)
        tot_sum_y = np.column_stack([np.bincount(cell_loc, weights=Yc[:, j], minlength=nc_cells) for j in range(k)])
        tot_sum_x = np.column_stack([np.bincount(cell_loc, weights=Xc[:, j], minlength=nc_cells) for j in range(p)])

        order = np.argsort(nc, kind="stable")
        _, starts = np.unique(nc[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        for st, en in zip(starts, ends):
            sel = order[st:en]
            Xn = Xc[sel]
            Yn = Yc[sel]
            beta = np.linalg.solve(G_tot - (Xn.T @ Xn) + reg, B_tot - (Xn.T @ Yn))
            pred_p = Xn @ beta

            # Exact leave-night-n-out cell residual sum: (sum_{m!=n} y) - (sum_{m!=n} X) @ beta
            cl_n = cell_loc[sel]
            u_loc, inv = np.unique(cl_n, return_inverse=True)
            cnt_n = np.bincount(inv).astype(np.float64)
            denom = (tot_cnt[u_loc] - cnt_n) + shrink_n0
            sum_yn = np.column_stack([np.bincount(inv, weights=Yn[:, j]) for j in range(k)])
            sum_xn = np.column_stack([np.bincount(inv, weights=Xn[:, j]) for j in range(p)])
            res_sum_loo = (tot_sum_y[u_loc] - sum_yn) - (tot_sum_x[u_loc] - sum_xn) @ beta
            pred_g = (res_sum_loo / denom[:, None])[inv]
            pred[idx_c[sel]] = pred_p + pred_g

    return pred
