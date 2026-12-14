"""Static focal-plane PSFEx residual templates and Rowe-to-cosmic-shear bias utilities.

Delta Burst 4 showed on 16,872 UNIONS MegaCam exposures (11.19M reserve stars) that a
strictly out-of-sample (leave-one-night-out) Empirical-Bayes per-CCD size-only static
template cuts sky-coadded PSF-size Rowe statistics by 45x-79x (rho_5) and 4.4x (rho_3)
without unmasking dynamic rho_2 ellipticity bias. This module packages that template and
Paulin-Henriksson / Jarvis PSF-to-cosmic-shear propagation as plain NumPy functions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "StaticCcdTemplate",
    "apply_size_only_template",
    "cell_indices_ccd",
    "eval_static_ccd_template",
    "fisher_s8_bias_from_xi",
    "fit_static_ccd_template",
    "lono_static_ccd_template",
    "rowe_to_xi_plus_bias",
]


@dataclass(frozen=True)
class StaticCcdTemplate:
    """Per-CCD Empirical-Bayes shrunk 2D static residual grid."""

    grid: np.ndarray  # shape (n_ccds, ny, nx, K)
    counts: np.ndarray  # shape (n_ccds, ny, nx)
    n_ccds: int
    nx: int
    ny: int
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0
    shrink_n0: float = 20.0


def cell_indices_ccd(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
) -> np.ndarray:
    """Map 1-based CCD pixel positions `(ccd, x, y)` to flat cell indices in `[0, n_ccds*ny*nx)`."""
    c = np.asarray(ccd, dtype=np.int64)
    ix = np.clip(np.floor((np.asarray(x, dtype=np.float64) - 1.0) / ccd_nx * nx).astype(np.int64), 0, nx - 1)
    iy = np.clip(np.floor((np.asarray(y, dtype=np.float64) - 1.0) / ccd_ny * ny).astype(np.int64), 0, ny - 1)
    return (c * ny + iy) * nx + ix


def fit_static_ccd_template(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 20.0,
) -> StaticCcdTemplate:
    """Fit an Empirical-Bayes shrunk per-CCD `(ny, nx)` static residual template."""
    vals = np.asarray(values, dtype=np.float64)
    squeeze = vals.ndim == 1
    if squeeze:
        vals = vals[:, None]
    n_cells = int(n_ccds) * int(ny) * int(nx)
    cell = cell_indices_ccd(ccd, x, y, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny)
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    sums = np.column_stack([np.bincount(cell, weights=vals[:, k], minlength=n_cells) for k in range(vals.shape[1])])
    grid = (sums / (cnt[:, None] + float(shrink_n0))).reshape(n_ccds, ny, nx, vals.shape[1])
    return StaticCcdTemplate(
        grid=grid,
        counts=cnt.reshape(n_ccds, ny, nx),
        n_ccds=int(n_ccds),
        nx=int(nx),
        ny=int(ny),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
        shrink_n0=float(shrink_n0),
    )


def eval_static_ccd_template(
    template: StaticCcdTemplate,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Evaluate a fitted `StaticCcdTemplate` at `(ccd, x, y)` pixel coordinates."""
    cell = cell_indices_ccd(
        ccd,
        x,
        y,
        nx=template.nx,
        ny=template.ny,
        ccd_nx=template.ccd_nx,
        ccd_ny=template.ccd_ny,
    )
    flat = template.grid.reshape(-1, template.grid.shape[-1])
    out = flat[cell]
    return out[:, 0] if out.shape[1] == 1 else out


def lono_static_ccd_template(
    ccd: np.ndarray,
    night_id: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 20.0,
) -> tuple[np.ndarray, StaticCcdTemplate]:
    """Exact leave-one-night-out out-of-sample predictions and full-sample `StaticCcdTemplate`."""
    vals = np.asarray(values, dtype=np.float64)
    squeeze = vals.ndim == 1
    if squeeze:
        vals = vals[:, None]
    n_obj, k_dim = vals.shape
    n_cells = int(n_ccds) * int(ny) * int(nx)
    cell = cell_indices_ccd(ccd, x, y, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny)

    tot_cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    tot_sum = np.column_stack([np.bincount(cell, weights=vals[:, k], minlength=n_cells) for k in range(k_dim)])
    full_grid = (tot_sum / (tot_cnt[:, None] + float(shrink_n0))).reshape(n_ccds, ny, nx, k_dim)

    pred = np.zeros((n_obj, k_dim), dtype=np.float64)
    order = np.argsort(np.asarray(night_id, dtype=np.int64), kind="stable")
    ns = np.asarray(night_id, dtype=np.int64)[order]
    _, starts = np.unique(ns, return_index=True)
    ends = np.append(starts[1:], n_obj)
    for st, en in zip(starts, ends):
        sel = order[st:en]
        cs = cell[sel]
        uc, inv = np.unique(cs, return_inverse=True)
        ncnt = np.bincount(inv).astype(np.float64)
        nsum = np.column_stack([np.bincount(inv, weights=vals[sel, k]) for k in range(k_dim)])
        loo_cnt = tot_cnt[uc] - ncnt
        loo_sum = tot_sum[uc] - nsum
        loo_vals = loo_sum / (loo_cnt[:, None] + float(shrink_n0))
        pred[sel] = loo_vals[inv]

    tpl = StaticCcdTemplate(
        grid=full_grid,
        counts=tot_cnt.reshape(n_ccds, ny, nx),
        n_ccds=int(n_ccds),
        nx=int(nx),
        ny=int(ny),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
        shrink_n0=float(shrink_n0),
    )
    return (pred[:, 0] if squeeze else pred), tpl


def apply_size_only_template(
    T_model: np.ndarray,
    dT_over_T_pred: np.ndarray,
) -> np.ndarray:
    """Apply a predicted fractional size residual `dT/T = (T_star - T_model) / T_star` to `T_model`.

    Uses `T_corr = T_model / (1 - dT_over_T_pred)` (matching ShapePipe's `dT = (T_s - T_p) / T_s`
    convention) clipped against pathological denominators. Leaves PSF ellipticity untouched.
    """
    denom = np.clip(1.0 - np.asarray(dT_over_T_pred, dtype=np.float64), 0.5, 1.5)
    return np.asarray(T_model, dtype=np.float64) / denom


def rowe_to_xi_plus_bias(
    rho1: np.ndarray,
    rho2: np.ndarray,
    rho3: np.ndarray,
    rho4: np.ndarray,
    rho5: np.ndarray,
    *,
    alpha: float = 0.02,
    beta: float = 1.0,
    eta: float = 1.0,
) -> dict[str, np.ndarray]:
    """Paulin-Henriksson / Jarvis (2016) additive cosmic-shear bias `dxi_plus(theta)` from Rowe `rho_1..5`.

    From `delta e = alpha * e_p + beta * de_p + eta * (e_p * dT/T)`, the PSF model-error
    contribution to `xi_+(theta)` (excluding pure `alpha^2 <e_p e_p>`) is:
    `dxi_plus = beta^2 rho_1 + 2 alpha beta rho_2 + eta^2 rho_3 + 2 beta eta rho_4 + 2 alpha eta rho_5`
    where `rho_1 = <de de>`, `rho_2 = <e_p de>`, `rho_3 = <e_p dT/T, e_p dT/T>`,
    `rho_4 = <de, e_p dT/T>`, `rho_5 = <e_p, e_p dT/T>`.
    """
    a = float(alpha)
    b = float(beta)
    e = float(eta)
    t1 = (b * b) * np.asarray(rho1, dtype=np.float64)
    t2 = (2.0 * a * b) * np.asarray(rho2, dtype=np.float64)
    t3 = (e * e) * np.asarray(rho3, dtype=np.float64)
    t4 = (2.0 * b * e) * np.asarray(rho4, dtype=np.float64)
    t5 = (2.0 * a * e) * np.asarray(rho5, dtype=np.float64)
    return {
        "total": t1 + t2 + t3 + t4 + t5,
        "rho1_term": t1,
        "rho2_term": t2,
        "rho3_term": t3,
        "rho4_term": t4,
        "rho5_term": t5,
    }


def fisher_s8_bias_from_xi(
    dxi: np.ndarray,
    dxi_dS8: np.ndarray,
    cov_xi: np.ndarray,
) -> dict[str, float]:
    """Linear Fisher bias in `S_8` and `Delta chi^2` from an additive `dxi` vector."""
    dv = np.asarray(dxi, dtype=np.float64)
    jac = np.asarray(dxi_dS8, dtype=np.float64)
    cov = np.asarray(cov_xi, dtype=np.float64)
    cinv_dv = np.linalg.solve(cov, dv)
    cinv_j = np.linalg.solve(cov, jac)
    fisher = float(jac @ cinv_j)
    if fisher <= 0.0:
        raise ValueError("Non-positive Fisher information for S_8")
    sigma_s8 = float(1.0 / np.sqrt(fisher))
    delta_s8 = float((jac @ cinv_dv) / fisher)
    delta_chi2 = float(dv @ cinv_dv)
    return {
        "delta_S8": delta_s8,
        "sigma_S8": sigma_s8,
        "delta_S8_sigma": float(delta_s8 / sigma_s8),
        "delta_chi2": delta_chi2,
        "max_abs_dxi_over_sigma": float(np.max(np.abs(dv) / np.sqrt(np.diag(cov)))),
    }
