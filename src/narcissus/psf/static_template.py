"""Static focal-plane PSFEx residual templates with exact Leave-One-Night-Out
and strictly causal past-only evaluation.

Captures repeatable per-CCD polynomial + fine-cell post-PSFEx residual structure
(e.g., MegaCam chip-border, amplifier, and optical-aberration residuals) without
in-sample leakage.

Not differentiable (NumPy/SciPy array estimators).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "StaticPsfTemplate",
    "causal_static_psf_predictions",
    "fit_static_psf_template",
    "lono_static_psf_predictions",
    "poly2d_design",
    "predict_static_psf_template",
    "split_half_coherent_variance",
]


@dataclass(frozen=True)
class StaticPsfTemplate:
    """Per-CCD smooth polynomial + EB-shrunk fine-grid static PSF residual template."""

    n_ccds: int
    poly_deg: int
    nx: int
    ny: int
    x_bounds: tuple[float, float]
    y_bounds: tuple[float, float]
    poly_coefs: np.ndarray  # (n_ccds, P, K)
    grid_residuals: np.ndarray | None  # (n_ccds * nx * ny, K) or None


def poly2d_design(xn: np.ndarray, yn: np.ndarray, deg: int) -> np.ndarray:
    """2D monomial design matrix up to total degree `deg` on normalized `[-1, 1]^2`."""
    cols = []
    for total in range(deg + 1):
        for i in range(total + 1):
            j = total - i
            cols.append((xn**i) * (yn**j))
    return np.column_stack(cols)


def _norm_coords(
    x: np.ndarray,
    y: np.ndarray,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    xn = np.clip(2.0 * (x - x0) / max(x1 - x0, 1e-12) - 1.0, -1.0, 1.0)
    yn = np.clip(2.0 * (y - y0) / max(y1 - y0, 1e-12) - 1.0, -1.0, 1.0)
    return xn, yn


def _cell_index(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    nx: int,
    ny: int,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> np.ndarray:
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    ix = np.clip(np.floor((x - x0) / max(x1 - x0, 1e-12) * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((y - y0) / max(y1 - y0, 1e-12) * ny).astype(np.int64), 0, ny - 1)
    return ccd.astype(np.int64) * (nx * ny) + ix * ny + iy


def fit_static_psf_template(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    residuals: np.ndarray,
    *,
    n_ccds: int = 40,
    poly_deg: int = 4,
    nx: int = 8,
    ny: int = 16,
    ridge: float = 1e-4,
    shrink_n0: float = 30.0,
    use_grid: bool = True,
    x_bounds: tuple[float, float] = (32.0, 2080.0),
    y_bounds: tuple[float, float] = (9.0, 4610.0),
) -> StaticPsfTemplate:
    """Fit a per-CCD polynomial (+ optional EB-shrunk fine-grid) static PSF template."""
    Y = np.atleast_2d(residuals.T).T if residuals.ndim == 1 else np.asarray(residuals, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, K = Y.shape
    xn, yn = _norm_coords(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), x_bounds, y_bounds)
    ccd_i = np.asarray(ccd, dtype=np.int64)

    P = (poly_deg + 1) * (poly_deg + 2) // 2
    poly_coefs = np.zeros((n_ccds, P, K), dtype=np.float64)
    reg = ridge * np.eye(P)
    reg[0, 0] = 1e-8

    poly_pred = np.zeros((N, K), dtype=np.float64)
    for c in range(n_ccds):
        idx_c = np.flatnonzero(ccd_i == c)
        if len(idx_c) == 0:
            continue
        Xc = poly2d_design(xn[idx_c], yn[idx_c], poly_deg)
        Yc = Y[idx_c]
        beta = np.linalg.solve(Xc.T @ Xc + reg, Xc.T @ Yc)
        poly_coefs[c] = beta
        poly_pred[idx_c] = Xc @ beta

    grid_res = None
    if use_grid:
        n_cells = n_ccds * nx * ny
        cell = _cell_index(ccd_i, np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), nx, ny, x_bounds, y_bounds)
        rem = Y - poly_pred
        cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
        s = np.column_stack([np.bincount(cell, weights=rem[:, k], minlength=n_cells) for k in range(K)])
        grid_res = s / (cnt[:, None] + shrink_n0)

    return StaticPsfTemplate(
        n_ccds=n_ccds,
        poly_deg=poly_deg,
        nx=nx,
        ny=ny,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        poly_coefs=poly_coefs,
        grid_residuals=grid_res,
    )


def predict_static_psf_template(
    template: StaticPsfTemplate,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Evaluate a fitted `StaticPsfTemplate` at arbitrary `(ccd, x, y)` positions."""
    ccd_i = np.asarray(ccd, dtype=np.int64)
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    N = len(ccd_i)
    K = template.poly_coefs.shape[2]
    xn, yn = _norm_coords(xf, yf, template.x_bounds, template.y_bounds)

    pred = np.zeros((N, K), dtype=np.float64)
    for c in range(template.n_ccds):
        idx_c = np.flatnonzero(ccd_i == c)
        if len(idx_c) == 0:
            continue
        Xc = poly2d_design(xn[idx_c], yn[idx_c], template.poly_deg)
        pred[idx_c] = Xc @ template.poly_coefs[c]

    if template.grid_residuals is not None:
        cell = _cell_index(ccd_i, xf, yf, template.nx, template.ny, template.x_bounds, template.y_bounds)
        pred += template.grid_residuals[cell]
    return pred


def lono_static_psf_predictions(
    ccd: np.ndarray,
    night_id: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    residuals: np.ndarray,
    *,
    n_ccds: int = 40,
    poly_deg: int = 4,
    nx: int = 8,
    ny: int = 16,
    ridge: float = 1e-4,
    shrink_n0: float = 30.0,
    use_grid: bool = True,
    x_bounds: tuple[float, float] = (32.0, 2080.0),
    y_bounds: tuple[float, float] = (9.0, 4610.0),
) -> np.ndarray:
    """Exact zero-leakage Leave-One-Night-Out predictions via per-night sufficient statistics."""
    Y = np.asarray(residuals, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, K = Y.shape
    ccd_i = np.asarray(ccd, dtype=np.int64)
    nid = np.asarray(night_id, dtype=np.int64)
    xf = np.asarray(x, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    xn, yn = _norm_coords(xf, yf, x_bounds, y_bounds)

    P = (poly_deg + 1) * (poly_deg + 2) // 2
    reg = ridge * np.eye(P)
    reg[0, 0] = 1e-8
    poly_pred = np.zeros((N, K), dtype=np.float64)

    for c in range(n_ccds):
        idx_c = np.flatnonzero(ccd_i == c)
        if len(idx_c) == 0:
            continue
        Xc = poly2d_design(xn[idx_c], yn[idx_c], poly_deg)
        Yc = Y[idx_c]
        nc = nid[idx_c]
        G_tot = Xc.T @ Xc
        B_tot = Xc.T @ Yc

        order = np.argsort(nc, kind="stable")
        nc_s = nc[order]
        _, starts = np.unique(nc_s, return_index=True)
        ends = np.append(starts[1:], len(order))
        for st, en in zip(starts, ends):
            sel = order[st:en]
            Xn = Xc[sel]
            Yn = Yc[sel]
            beta = np.linalg.solve(G_tot - (Xn.T @ Xn) + reg, B_tot - (Xn.T @ Yn))
            poly_pred[idx_c[sel]] = Xn @ beta

    if not use_grid:
        return poly_pred

    # Exact LONO fine-grid residual on top of LONO polynomial residual
    n_cells = n_ccds * nx * ny
    cell = _cell_index(ccd_i, xf, yf, nx, ny, x_bounds, y_bounds)
    rem = Y - poly_pred
    tot_cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    tot_sum = np.column_stack([np.bincount(cell, weights=rem[:, k], minlength=n_cells) for k in range(K)])

    grid_pred = np.zeros((N, K), dtype=np.float64)
    order = np.argsort(nid, kind="stable")
    ns = nid[order]
    _, starts = np.unique(ns, return_index=True)
    ends = np.append(starts[1:], len(order))
    for st, en in zip(starts, ends):
        sel = order[st:en]
        cs = cell[sel]
        ncnt = np.bincount(cs, minlength=n_cells).astype(np.float64)
        nsum = np.column_stack([np.bincount(cs, weights=rem[sel, k], minlength=n_cells) for k in range(K)])
        loo_map = (tot_sum - nsum) / ((tot_cnt - ncnt)[:, None] + shrink_n0)
        grid_pred[sel] = loo_map[cs]

    return poly_pred + grid_pred


def causal_static_psf_predictions(
    ccd: np.ndarray,
    night_id: np.ndarray,
    night_mjd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    residuals: np.ndarray,
    *,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    window_days: float | None = None,
    shrink_n0: float = 20.0,
    min_prior_nights: int = 30,
    x_bounds: tuple[float, float] = (32.0, 2080.0),
    y_bounds: tuple[float, float] = (9.0, 4610.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal past-only cell-mean template (all-past or rolling `window_days`)."""
    Y = np.asarray(residuals, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, K = Y.shape
    n_cells = n_ccds * nx * ny
    cell = _cell_index(
        np.asarray(ccd, dtype=np.int64),
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        nx,
        ny,
        x_bounds,
        y_bounds,
    )
    nid = np.asarray(night_id, dtype=np.int64)
    mjd = np.asarray(night_mjd, dtype=np.float64)

    pred = np.zeros((N, K), dtype=np.float64)
    evaluated = np.zeros(N, dtype=bool)
    order = np.argsort(nid, kind="stable")
    ns = nid[order]
    un, starts = np.unique(ns, return_index=True)
    ends = np.append(starts[1:], len(order))
    night_slices = {int(ni): order[st:en] for ni, st, en in zip(un, starts, ends)}

    cum_cnt = np.zeros(n_cells, dtype=np.float64)
    cum_sum = np.zeros((n_cells, K), dtype=np.float64)
    hist_queue: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []

    for ni in range(len(mjd)):
        sel = night_slices.get(ni)
        mjd_now = float(mjd[ni])
        if window_days is not None:
            while hist_queue and (mjd_now - hist_queue[0][0]) > window_days:
                _, uc, cnt_u, sum_u = hist_queue.pop(0)
                cum_cnt[uc] -= cnt_u
                cum_sum[uc] -= sum_u

        if sel is not None:
            if ni >= min_prior_nights:
                cs = cell[sel]
                cmap = cum_sum / (cum_cnt[:, None] + shrink_n0)
                pred[sel] = cmap[cs]
                evaluated[sel] = True

            cs = cell[sel]
            uc, inv = np.unique(cs, return_inverse=True)
            cnt_u = np.bincount(inv).astype(np.float64)
            sum_u = np.column_stack([np.bincount(inv, weights=Y[sel, k]) for k in range(K)])
            cum_cnt[uc] += cnt_u
            cum_sum[uc] += sum_u
            if window_days is not None:
                hist_queue.append((mjd_now, uc, cnt_u, sum_u))

    return pred, evaluated


def split_half_coherent_variance(
    cell: np.ndarray,
    split_mask: np.ndarray,
    residuals: np.ndarray,
    n_cells: int,
    *,
    min_count: int = 10,
) -> np.ndarray:
    """Noise-free static focal-plane variance via split-half cross-covariance across cells."""
    Y = np.asarray(residuals, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    K = Y.shape[1]
    c = np.asarray(cell, dtype=np.int64)
    ev = np.asarray(split_mask, dtype=bool)
    od = ~ev

    cnt_e = np.bincount(c[ev], minlength=n_cells).astype(np.float64)
    cnt_o = np.bincount(c[od], minlength=n_cells).astype(np.float64)
    ok = (cnt_e >= min_count) & (cnt_o >= min_count)
    if not np.any(ok):
        return np.full(K, np.nan)
    w = cnt_e[ok] + cnt_o[ok]
    w /= w.sum()
    out = np.zeros(K, dtype=np.float64)
    for k in range(K):
        me = np.bincount(c[ev], weights=Y[ev, k], minlength=n_cells)[ok] / cnt_e[ok]
        mo = np.bincount(c[od], weights=Y[od, k], minlength=n_cells)[ok] / cnt_o[ok]
        out[k] = float(np.sum(w * me * mo))
    return out
