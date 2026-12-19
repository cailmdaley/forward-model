"""PSF closure diagnostics: frame-by-frame error decomposition, rho statistics, and power spectra.

Scores any PSF model's predicted moments ``[T, M1, M2]`` against the component trace from
:func:`narcissus.images.psf.physical.simulate_star_moments`.

Every error is sorted by the frame in which it repeats:
- **Jitter** (per-exposure constant): mean model error per exposure.
- **Optics** (focal-plane fixed): mean error across exposures in focal-plane cells, with both
  empirical and unbiased cross-exposure variance estimates.
- **Atmosphere** (per-exposure spatially correlated): isotropic correlation function against
  angular separation, along-wind vs across-wind anisotropy, and same-CCD vs cross-CCD
  continuity across chip boundaries.
- **White** (uncorrelated remainder): residual per-star variance beyond the correlated floor.

Also computes Rowe/Jarvis ``rho1``..``rho5`` statistics via ``treecorr`` (when installed),
unbiased scattered-point 2D error power spectra against angular scale (with the atmosphere
spectrum and star-noise floor), and two reference fitters: plain per-CCD polynomial
interpolation (PSFEx-like baseline) and ``fp6`` + ``gp8``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from jaxtyping import ArrayLike, Float, Int
import numpy as np

from .atmosphere_gp import Gp8Model, fit_gp8_hyperparams, predict_gp8
from .focal_plane import (
    fine_cell_index,
    fit_fp6_exposure,
    learn_fp6_prior,
    predict_fp6_moments,
)
from .physical import DriftConfig

__all__ = [
    "OracleWienerFitter",
    "angular_power_spectrum",
    "closure",
    "fit_predict_fp6_gp8",
    "fit_predict_poly_ccd",
    "fit_predict_psfex_tuned",
    "fit_predict_wiener_oracle",
    "moments_to_et",
    "rho_statistics",
    "shear_bias_from_rho",
    "shrinkage_bias",
    "slice_trace",
    "wiener_bound",
]


def moments_to_et(moments: Float[ArrayLike, "n 3"]) -> Float[np.ndarray, "n 3"]:
    """Convert moment rows ``[T, M1, M2]`` to ``[T, e1, e2]`` with ``e_k = M_k / T``.

    With :func:`narcissus.images.psf.physical.unweighted_moments` defining
    ``T = Qxx + Qyy``, ``M1 = (Qxx - Qyy) / 2``, and ``M2 = Qxy``, the ratios
    ``e1 = M1 / T = (Qxx - Qyy) / (2 T)`` and ``e2 = M2 / T = Qxy / T`` equal
    ``g / (1 + |g|^2)``, matching reduced shear ``g`` (not distortion ``2g``) to
    relative ``O(|g|^2)``.
    """
    m = np.asarray(moments, dtype=np.float64)
    t = np.where(np.abs(m[:, 0]) > 0.0, m[:, 0], 1.0)
    return np.column_stack([m[:, 0], m[:, 1] / t, m[:, 2] / t])


def slice_trace(
    trace: Mapping[str, Any],
    idx: Int[ArrayLike, "m"] | np.ndarray,
) -> dict[str, Any]:
    """Subset every per-star entry in a `simulate_star_moments` trace to indices or boolean mask `idx`."""
    n_stars = len(trace["exp_idx"])
    sel = np.asarray(idx)
    non_star_keys = {
        "wind_vec_uv",
        "ccd_centers_arcmin",
        "exposure_times_s",
        "drift_state",
        "ccd_shape_px",
    }
    out: dict[str, Any] = {}
    for key, val in trace.items():
        if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == n_stars and key not in non_star_keys:
            out[key] = val[sel]
        else:
            out[key] = val
    return out


def _focal_plane_cells(
    ccd: np.ndarray,
    u_arcmin: np.ndarray,
    v_arcmin: np.ndarray,
    *,
    cell_nx: int,
    cell_ny: int,
) -> np.ndarray:
    """Assign each star to a `(cell_nx, cell_ny)` sub-cell within its CCD from `(u, v)`."""
    n_ccd = int(ccd.max()) + 1 if ccd.size else 0
    cells = np.zeros(len(ccd), dtype=np.int64)
    n_per = int(cell_nx) * int(cell_ny)
    for cid in range(n_ccd):
        m = ccd == cid
        if not np.any(m):
            continue
        uc, vc = u_arcmin[m], v_arcmin[m]
        u0, u1 = float(uc.min()), float(uc.max())
        v0, v1 = float(vc.min()), float(vc.max())
        du = max(u1 - u0, 1e-9)
        dv = max(v1 - v0, 1e-9)
        ix = np.clip(((uc - u0) / du * cell_nx).astype(np.int64), 0, cell_nx - 1)
        iy = np.clip(((vc - v0) / dv * cell_ny).astype(np.int64), 0, cell_ny - 1)
        cells[m] = cid * n_per + ix * cell_ny + iy
    return cells


def _safe_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Column-wise Pearson correlation between `(N, C)` arrays, returning NaN for constant columns."""
    a0 = a - np.mean(a, axis=0, keepdims=True)
    b0 = b - np.mean(b, axis=0, keepdims=True)
    na = np.sqrt(np.sum(a0 * a0, axis=0))
    nb = np.sqrt(np.sum(b0 * b0, axis=0))
    denom = na * nb
    return np.where(denom > 1e-30, np.sum(a0 * b0, axis=0) / np.where(denom > 1e-30, denom, 1.0), np.nan)


def _decompose_frames(
    resid: np.ndarray,
    exp_idx: np.ndarray,
    ccd: np.ndarray,
    u_arcmin: np.ndarray,
    v_arcmin: np.ndarray,
    cell_idx: np.ndarray,
    wind_vec_uv: np.ndarray,
    sep_edges: np.ndarray,
    edge_sep_range: tuple[float, float],
    true_jitter: np.ndarray | None = None,
    true_optics: np.ndarray | None = None,
) -> dict[str, Any]:
    """Orthogonally split residual `(N, 3)` into jitter, focal-plane optics, atmosphere, and white."""
    n = resid.shape[0]
    n_exp = int(exp_idx.max()) + 1 if n > 0 else 0

    # 1. Per-exposure constant (jitter frame): mean error of each exposure.
    global_mean = np.mean(resid, axis=0) if n > 0 else np.zeros(3, dtype=np.float64)
    exp_counts = np.bincount(exp_idx, minlength=n_exp)
    exp_means = np.stack(
        [np.bincount(exp_idx, resid[:, j], minlength=n_exp) for j in range(3)], axis=1
    ) / np.maximum(exp_counts, 1)[:, None]
    exp_offsets = exp_means - global_mean[None, :]
    r_const = exp_means[exp_idx]
    r1 = resid - r_const

    var_total = np.mean(resid**2, axis=0)
    var_const = np.mean(r_const**2, axis=0)
    var_const_centered = np.mean(exp_offsets[exp_idx] ** 2, axis=0)

    jitter_corr = None
    if true_jitter is not None and n_exp >= 2:
        t_means = np.stack(
            [np.bincount(exp_idx, true_jitter[:, j], minlength=n_exp) for j in range(3)], axis=1
        ) / np.maximum(exp_counts, 1)[:, None]
        active = exp_counts > 0
        if int(active.sum()) >= 2:
            jitter_corr = _safe_corr(exp_means[active], t_means[active]).tolist()

    # 2. Focal-plane-fixed mean over exposures in cells (optics + CCD frame).
    n_cells = int(cell_idx.max()) + 1 if n > 0 else 0
    cell_counts = np.bincount(cell_idx, minlength=n_cells)
    cell_means = np.stack(
        [np.bincount(cell_idx, r1[:, j], minlength=n_cells) for j in range(3)], axis=1
    ) / np.maximum(cell_counts, 1)[:, None]
    r_fp = cell_means[cell_idx]
    r2 = r1 - r_fp
    var_fp_raw = np.mean(r_fp**2, axis=0)

    # Unbiased cross-exposure variance: pairs (e != e') within the same focal-plane cell.
    # For each cell c, sum_{e != e'} S_{c,e} S_{c,e'} = (sum_e S_{c,e})^2 - sum_e S_{c,e}^2.
    ce_key = cell_idx * max(n_exp, 1) + exp_idx
    uniq_ce, inv_ce = np.unique(ce_key, return_inverse=True)
    ce_cell = uniq_ce // max(n_exp, 1)
    n_ce = np.bincount(inv_ce).astype(np.float64)
    s_ce = np.stack([np.bincount(inv_ce, r1[:, j]) for j in range(3)], axis=1)
    denom_c = np.bincount(ce_cell, n_ce, minlength=n_cells) ** 2 - np.bincount(
        ce_cell, n_ce * n_ce, minlength=n_cells
    )
    num_c = np.stack(
        [
            np.bincount(ce_cell, s_ce[:, j], minlength=n_cells) ** 2
            - np.bincount(ce_cell, s_ce[:, j] ** 2, minlength=n_cells)
            for j in range(3)
        ],
        axis=1,
    )
    total_denom = float(denom_c.sum())
    if total_denom > 0.0:
        var_fp_unbiased = num_c.sum(axis=0) / total_denom
    else:
        var_fp_unbiased = np.full(3, np.nan, dtype=np.float64)

    optics_corr = None
    if true_optics is not None and n >= 2:
        optics_corr = _safe_corr(r_fp, true_optics).tolist()

    # 3. Per-exposure spatially correlated part (atmosphere frame).
    n_bins = len(sep_edges) - 1
    sum_iso = np.zeros((n_bins, 3), dtype=np.float64)
    cnt_iso = np.zeros(n_bins, dtype=np.int64)
    sum_sep = np.zeros(n_bins, dtype=np.float64)
    sum_along = np.zeros((n_bins, 3), dtype=np.float64)
    cnt_along = np.zeros(n_bins, dtype=np.int64)
    sum_across = np.zeros((n_bins, 3), dtype=np.float64)
    cnt_across = np.zeros(n_bins, dtype=np.int64)
    sum_same_bin = np.zeros((n_bins, 3), dtype=np.float64)
    cnt_same_bin = np.zeros(n_bins, dtype=np.int64)

    edge_lo, edge_hi = float(edge_sep_range[0]), float(edge_sep_range[1])
    sum_same_edge = np.zeros(3, dtype=np.float64)
    semi_same_edge = np.zeros(3, dtype=np.float64)
    cnt_same_edge = 0
    sum_cross_edge = np.zeros(3, dtype=np.float64)
    semi_cross_edge = np.zeros(3, dtype=np.float64)
    cnt_cross_edge = 0

    cos_split = np.sqrt(0.5)  # 45 deg splits all pairs 50/50 into along-wind vs across-wind.

    for e in range(n_exp):
        idx = np.flatnonzero(exp_idx == e)
        m = idx.size
        if m < 2:
            continue
        ue, ve, ce, re = u_arcmin[idx], v_arcmin[idx], ccd[idx], r2[idx]
        wu, wv = float(wind_vec_uv[e, 0]), float(wind_vec_uv[e, 1])

        ii, jj = np.triu_indices(m, k=1)
        du = ue[jj] - ue[ii]
        dv = ve[jj] - ve[ii]
        sep = np.hypot(du, dv)
        prod = re[ii] * re[jj]
        same_chip = ce[ii] == ce[jj]

        # Separation bins
        in_range = (sep >= sep_edges[0]) & (sep < sep_edges[-1])
        if np.any(in_range):
            b = np.digitize(sep[in_range], sep_edges) - 1
            b = np.clip(b, 0, n_bins - 1)
            p_in = prod[in_range]
            s_in = sep[in_range]
            cnt_iso += np.bincount(b, minlength=n_bins)
            sum_sep += np.bincount(b, s_in, minlength=n_bins)
            for j in range(3):
                sum_iso[:, j] += np.bincount(b, p_in[:, j], minlength=n_bins)

            # Same-CCD per separation bin (used for zero-lag correlated variance estimate)
            sc_in = same_chip[in_range]
            if np.any(sc_in):
                bs = b[sc_in]
                ps = p_in[sc_in]
                cnt_same_bin += np.bincount(bs, minlength=n_bins)
                for j in range(3):
                    sum_same_bin[:, j] += np.bincount(bs, ps[:, j], minlength=n_bins)

            # Along vs across wind
            cos_psi = np.abs(du[in_range] * wu + dv[in_range] * wv) / np.maximum(s_in, 1e-12)
            along = cos_psi >= cos_split
            across = ~along
            if np.any(along):
                ba = b[along]
                pa = p_in[along]
                cnt_along += np.bincount(ba, minlength=n_bins)
                for j in range(3):
                    sum_along[:, j] += np.bincount(ba, pa[:, j], minlength=n_bins)
            if np.any(across):
                bx = b[across]
                px = p_in[across]
                cnt_across += np.bincount(bx, minlength=n_bins)
                for j in range(3):
                    sum_across[:, j] += np.bincount(bx, px[:, j], minlength=n_bins)

        # Chip-edge continuity in matched small-separation band
        in_edge = (sep >= edge_lo) & (sep < edge_hi)
        if np.any(in_edge):
            pe = prod[in_edge]
            diff2 = 0.5 * (re[ii[in_edge]] - re[jj[in_edge]]) ** 2
            sc = same_chip[in_edge]
            if np.any(sc):
                sum_same_edge += pe[sc].sum(axis=0)
                semi_same_edge += diff2[sc].sum(axis=0)
                cnt_same_edge += int(sc.sum())
            cc_mask = ~sc
            if np.any(cc_mask):
                sum_cross_edge += pe[cc_mask].sum(axis=0)
                semi_cross_edge += diff2[cc_mask].sum(axis=0)
                cnt_cross_edge += int(cc_mask.sum())

    def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        d = den[:, None] if num.ndim == 2 else den
        return np.where(d > 0, num / np.where(d > 0, d, 1.0), np.nan)

    theta_mean = _safe_div(sum_sep, cnt_iso)
    xi_iso = _safe_div(sum_iso, cnt_iso)
    xi_along = _safe_div(sum_along, cnt_along)
    xi_across = _safe_div(sum_across, cnt_across)
    xi_same_bin = _safe_div(sum_same_bin, cnt_same_bin)

    xi_same_edge = sum_same_edge / cnt_same_edge if cnt_same_edge > 0 else np.full(3, np.nan)
    xi_cross_edge = sum_cross_edge / cnt_cross_edge if cnt_cross_edge > 0 else np.full(3, np.nan)
    semi_same = semi_same_edge / cnt_same_edge if cnt_same_edge > 0 else np.full(3, np.nan)
    semi_cross = semi_cross_edge / cnt_cross_edge if cnt_cross_edge > 0 else np.full(3, np.nan)
    continuity_ratio = np.where(
        np.isfinite(xi_same_edge) & (np.abs(xi_same_edge) > 1e-18),
        xi_cross_edge / np.where(np.abs(xi_same_edge) > 1e-18, xi_same_edge, 1.0),
        np.nan,
    )
    edge_jump_rms = np.sqrt(np.maximum(semi_cross - semi_same, 0.0))

    # Estimate zero-lag correlated variance from the innermost populated same-CCD bin
    # (falling back to isotropic innermost bin if same-CCD has too few pairs).
    var_r2 = np.mean(r2**2, axis=0)
    pop_same = np.flatnonzero(cnt_same_bin >= 10)
    pop_iso = np.flatnonzero(cnt_iso >= 10)
    if pop_same.size > 0:
        xi0 = xi_same_bin[pop_same[0]]
    elif pop_iso.size > 0:
        xi0 = xi_iso[pop_iso[0]]
    else:
        xi0 = np.zeros(3, dtype=np.float64)
    var_corr = np.clip(np.where(np.isfinite(xi0), xi0, 0.0), 0.0, var_r2)
    var_white = np.maximum(var_r2 - var_corr, 0.0)

    # Anisotropy summary over populated bins with >= 20 pairs in both along and across.
    both_ok = (cnt_along >= 20) & (cnt_across >= 20)
    xi_e_along = xi_along[:, 1] + xi_along[:, 2]
    xi_e_across = xi_across[:, 1] + xi_across[:, 2]
    if np.any(both_ok):
        mean_along_e = float(np.nanmean(xi_e_along[both_ok]))
        mean_across_e = float(np.nanmean(xi_e_across[both_ok]))
        aniso_ratio_e = (
            mean_along_e / mean_across_e if abs(mean_across_e) > 1e-18 else float("nan")
        )
        aniso_diff_e = mean_along_e - mean_across_e
    else:
        aniso_ratio_e = float("nan")
        aniso_diff_e = float("nan")

    return {
        "total": {
            "variance": var_total.tolist(),
            "rms": np.sqrt(var_total).tolist(),
            "rms_e": float(np.sqrt(0.5 * (var_total[1] + var_total[2]))),
        },
        "jitter": {
            "global_mean": global_mean.tolist(),
            "per_exposure_means": exp_means.tolist(),
            "per_exposure_offsets": exp_offsets.tolist(),
            "variance": var_const.tolist(),
            "rms": np.sqrt(var_const).tolist(),
            "rms_e": float(np.sqrt(0.5 * (var_const[1] + var_const[2]))),
            "variance_centered": var_const_centered.tolist(),
            "rms_e_centered": float(
                np.sqrt(0.5 * (var_const_centered[1] + var_const_centered[2]))
            ),
            "corr_with_true": jitter_corr,
        },
        "optics": {
            "n_cells": int(np.sum(cell_counts > 0)),
            "variance_raw": var_fp_raw.tolist(),
            "rms_raw": np.sqrt(var_fp_raw).tolist(),
            "variance_unbiased": var_fp_unbiased.tolist(),
            "rms_unbiased": np.sqrt(np.maximum(var_fp_unbiased, 0.0)).tolist(),
            "rms_e_unbiased": float(
                np.sqrt(0.5 * max(float(var_fp_unbiased[1] + var_fp_unbiased[2]), 0.0))
            )
            if np.all(np.isfinite(var_fp_unbiased[1:]))
            else float("nan"),
            "corr_with_true": optics_corr,
        },
        "atmosphere": {
            "variance": var_corr.tolist(),
            "rms": np.sqrt(var_corr).tolist(),
            "rms_e": float(np.sqrt(0.5 * (var_corr[1] + var_corr[2]))),
            "sep_edges_arcmin": sep_edges.tolist(),
            "theta_arcmin": theta_mean.tolist(),
            "n_pairs": cnt_iso.tolist(),
            "xi_comp": xi_iso.tolist(),
            "xi_e": (xi_iso[:, 1] + xi_iso[:, 2]).tolist(),
            "xi_along_comp": xi_along.tolist(),
            "xi_across_comp": xi_across.tolist(),
            "xi_along_e": xi_e_along.tolist(),
            "xi_across_e": xi_e_across.tolist(),
            "n_pairs_along": cnt_along.tolist(),
            "n_pairs_across": cnt_across.tolist(),
            "anisotropy_ratio_e": float(aniso_ratio_e),
            "anisotropy_diff_e": float(aniso_diff_e),
            "chip_edge": {
                "sep_range_arcmin": [edge_lo, edge_hi],
                "n_pairs_same": int(cnt_same_edge),
                "n_pairs_cross": int(cnt_cross_edge),
                "xi_same": xi_same_edge.tolist(),
                "xi_cross": xi_cross_edge.tolist(),
                "semivariance_same": semi_same.tolist(),
                "semivariance_cross": semi_cross.tolist(),
                "continuity_ratio": continuity_ratio.tolist(),
                "edge_jump_rms": edge_jump_rms.tolist(),
                "edge_jump_rms_e": float(
                    np.sqrt(0.5 * (edge_jump_rms[1] ** 2 + edge_jump_rms[2] ** 2))
                ),
            },
        },
        "white": {
            "variance": var_white.tolist(),
            "rms": np.sqrt(var_white).tolist(),
            "rms_e": float(np.sqrt(0.5 * (var_white[1] + var_white[2]))),
        },
    }


def rho_statistics(
    truth: Mapping[str, Any],
    model_moments: Float[ArrayLike, "n 3"],
    *,
    min_sep_arcmin: float = 0.5,
    max_sep_arcmin: float = 45.0,
    nbins: int = 10,
) -> dict[str, Any] | None:
    """Compute Rowe/Jarvis PSF residual statistics ``rho1``..``rho5`` with `treecorr`.

    Returns ``None`` when ``treecorr`` is not installed. Correlations are computed per exposure
    in flat-sky focal-plane coordinates ``(u_arcmin, v_arcmin)`` and combined across exposures
    weighted by pair counts.
    """
    try:
        import treecorr
    except ImportError:
        return None

    exp_idx = np.asarray(truth["exp_idx"], dtype=np.int64)
    u = np.asarray(truth["u_arcmin"], dtype=np.float64)
    v = np.asarray(truth["v_arcmin"], dtype=np.float64)
    true_et = moments_to_et(truth["total"])
    mod_et = moments_to_et(model_moments)

    e1, e2 = true_et[:, 1], true_et[:, 2]
    de1, de2 = e1 - mod_et[:, 1], e2 - mod_et[:, 2]
    dt_over_t = (true_et[:, 0] - mod_et[:, 0]) / true_et[:, 0]
    w1, w2 = e1 * dt_over_t, e2 * dt_over_t

    n_exp = int(exp_idx.max()) + 1 if exp_idx.size else 0
    names = ("rho1", "rho2", "rho3", "rho4", "rho5")
    num_xip = {k: np.zeros(nbins, dtype=np.float64) for k in names}
    num_var = {k: np.zeros(nbins, dtype=np.float64) for k in names}
    num_r = np.zeros(nbins, dtype=np.float64)
    den_pairs = np.zeros(nbins, dtype=np.float64)

    cfg = dict(min_sep=float(min_sep_arcmin), max_sep=float(max_sep_arcmin), nbins=int(nbins))
    for e in range(n_exp):
        m = exp_idx == e
        if int(m.sum()) < 2:
            continue
        cat_e = treecorr.Catalog(x=u[m], y=v[m], g1=e1[m], g2=e2[m])
        cat_de = treecorr.Catalog(x=u[m], y=v[m], g1=de1[m], g2=de2[m])
        cat_w = treecorr.Catalog(x=u[m], y=v[m], g1=w1[m], g2=w2[m])

        pairs_map = {
            "rho1": (cat_de, None),
            "rho2": (cat_e, cat_de),
            "rho3": (cat_w, None),
            "rho4": (cat_de, cat_w),
            "rho5": (cat_e, cat_w),
        }
        for name, (c1, c2) in pairs_map.items():
            gg = treecorr.GGCorrelation(**cfg)
            if c2 is None:
                gg.process(c1)
            else:
                gg.process(c1, c2)
            npairs = np.asarray(gg.npairs, dtype=np.float64)
            num_xip[name] += npairs * np.asarray(gg.xip, dtype=np.float64)
            num_var[name] += (npairs**2) * np.asarray(gg.varxip, dtype=np.float64)
            if name == "rho1":
                num_r += npairs * np.asarray(gg.meanr, dtype=np.float64)
                den_pairs += npairs

    out: dict[str, Any] = {
        "theta_arcmin": np.where(den_pairs > 0, num_r / np.where(den_pairs > 0, den_pairs, 1.0), np.nan).tolist(),
        "npairs": den_pairs.tolist(),
    }
    for name in names:
        xip = np.where(den_pairs > 0, num_xip[name] / np.where(den_pairs > 0, den_pairs, 1.0), np.nan)
        err = np.where(
            den_pairs > 0, np.sqrt(num_var[name]) / np.where(den_pairs > 0, den_pairs, 1.0), np.nan
        )
        out[name] = xip.tolist()
        out[f"{name}_err"] = err.tolist()
    return out


def angular_power_spectrum(
    exp_idx: Int[ArrayLike, "n"],
    u_arcmin: Float[ArrayLike, "n"],
    v_arcmin: Float[ArrayLike, "n"],
    values: Float[ArrayLike, "n c"],
    *,
    area_arcmin2: float | None = None,
    k_edges_inv_arcmin: Float[ArrayLike, "b"] | None = None,
    n_modes_per_axis: int = 16,
) -> dict[str, Any]:
    """Unbiased 2D azimuthally averaged power spectrum ``P(k)`` [arcmin^2] from scattered stars.

    Evaluates ``P_hat(k) = A / (N (N - 1)) * (|sum_i f_i exp(-i k . x_i)|^2 - sum_i f_i^2)``
    on the non-zero fundamental Fourier modes ``k = 2 pi (n_x / L_u, n_y / L_v)`` of the
    focal-plane bounding box (with per-exposure mean subtracted), averaged across exposures.
    Here ``k = |k|`` is angular wavenumber in ``rad / arcmin`` (so ``ell = k * 180 * 60 / pi``
    and angular scale is ``theta = pi / k`` [arcmin]).
    """
    exp = np.asarray(exp_idx, dtype=np.int64)
    u = np.asarray(u_arcmin, dtype=np.float64)
    v = np.asarray(v_arcmin, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    n_comp = vals.shape[1]

    lu = max(float(u.max() - u.min()), 1e-6)
    lv = max(float(v.max() - v.min()), 1e-6)
    area = float(lu * lv) if area_arcmin2 is None else float(area_arcmin2)

    nx_grid = np.arange(-n_modes_per_axis, n_modes_per_axis + 1, dtype=np.float64)
    ny_grid = np.arange(-n_modes_per_axis, n_modes_per_axis + 1, dtype=np.float64)
    kx_g, ky_g = np.meshgrid(2.0 * np.pi * nx_grid / lu, 2.0 * np.pi * ny_grid / lv, indexing="xy")
    kx, ky = kx_g.ravel(), ky_g.ravel()
    # Keep upper half-plane (excluding DC) since f is real-valued.
    keep = (ky > 0.0) | ((ky == 0.0) & (kx > 0.0))
    kx, ky = kx[keep], ky[keep]
    kmag = np.hypot(kx, ky)

    if k_edges_inv_arcmin is None:
        k_min = float(kmag.min()) * 0.99
        k_max = float(kmag.max()) * 1.01
        k_edges = np.geomspace(k_min, k_max, 11)
    else:
        k_edges = np.asarray(k_edges_inv_arcmin, dtype=np.float64)

    n_bins = len(k_edges) - 1
    k_bin = np.digitize(kmag, k_edges) - 1
    valid_mode = (k_bin >= 0) & (k_bin < n_bins)
    kx, ky, kmag, k_bin = kx[valid_mode], ky[valid_mode], kmag[valid_mode], k_bin[valid_mode]

    n_exp = int(exp.max()) + 1 if exp.size else 0
    mode_p_sum = np.zeros((len(kx), n_comp), dtype=np.float64)
    n_used_exp = 0

    for e in range(n_exp):
        m = exp == e
        ne = int(m.sum())
        if ne < 4:
            continue
        f = vals[m] - vals[m].mean(axis=0, keepdims=True)
        phase = np.exp(-1j * (kx[:, None] * u[m][None, :] + ky[:, None] * v[m][None, :]))
        ft = phase @ f  # (n_modes, n_comp)
        diag = np.sum(f * f, axis=0, keepdims=True)
        p_e = (area / (ne * (ne - 1))) * (np.abs(ft) ** 2 - diag)
        mode_p_sum += p_e
        n_used_exp += 1

    mode_p = mode_p_sum / max(n_used_exp, 1)
    cnt = np.bincount(k_bin, minlength=n_bins)
    k_mean = np.where(
        cnt > 0, np.bincount(k_bin, kmag, minlength=n_bins) / np.maximum(cnt, 1), np.nan
    )
    pk = np.stack(
        [
            np.where(
                cnt > 0,
                np.bincount(k_bin, mode_p[:, j], minlength=n_bins) / np.maximum(cnt, 1),
                np.nan,
            )
            for j in range(n_comp)
        ],
        axis=1,
    )
    ell = k_mean * (180.0 * 60.0 / np.pi)
    theta_arcmin = np.pi / k_mean
    return {
        "area_arcmin2": area,
        "k_edges_inv_arcmin": k_edges.tolist(),
        "k_inv_arcmin": k_mean.tolist(),
        "ell": ell.tolist(),
        "theta_arcmin": theta_arcmin.tolist(),
        "n_modes": cnt.tolist(),
        "power_arcmin2": pk.tolist(),
    }


def shrinkage_bias(
    true_moments: Float[ArrayLike, "n 3"],
    model_moments: Float[ArrayLike, "n 3"],
    *,
    n_bins: int = 5,
) -> dict[str, Any]:
    """Measure model-minus-truth ellipticity shrinkage as a function of true PSF ellipticity.

    Fits ``e_model - e_true = intercept + slope * e_true`` (negative slope means the model
    rounds elongated PSFs) and reports binned radial rounding across quantiles of ``|e_true|``
    plus the predicted fractional rounding at 1x and 3x the sky RMS ellipticity.
    """
    true_et = moments_to_et(true_moments)
    mod_et = moments_to_et(model_moments)
    e_true = true_et[:, 1:]
    e_mod = mod_et[:, 1:]
    diff = e_mod - e_true

    slopes = np.zeros(2, dtype=np.float64)
    intercepts = np.zeros(2, dtype=np.float64)
    for j in range(2):
        x = e_true[:, j]
        y = diff[:, j]
        vx = float(np.var(x))
        if vx > 1e-18:
            xm, ym = float(np.mean(x)), float(np.mean(y))
            slopes[j] = float(np.mean((x - xm) * (y - ym)) / vx)
            intercepts[j] = ym - slopes[j] * xm

    # Combined spin-2 slope (pooling both components).
    x_all = e_true.ravel()
    y_all = diff.ravel()
    v_all = float(np.var(x_all))
    if v_all > 1e-18:
        xm, ym = float(np.mean(x_all)), float(np.mean(y_all))
        slope_all = float(np.mean((x_all - xm) * (y_all - ym)) / v_all)
        intercept_all = ym - slope_all * xm
    else:
        slope_all = 0.0
        intercept_all = 0.0

    e_abs = np.hypot(e_true[:, 0], e_true[:, 1])
    sky_rms_e = float(np.sqrt(np.mean(e_true**2)))
    rad_dot = diff[:, 0] * e_true[:, 0] + diff[:, 1] * e_true[:, 1]
    rad_bias = np.where(e_abs > 1e-12, rad_dot / np.where(e_abs > 1e-12, e_abs, 1.0), 0.0)
    frac_rad = np.where(e_abs > 1e-12, rad_dot / np.where(e_abs > 1e-12, e_abs**2, 1.0), np.nan)

    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.quantile(e_abs, qs)
    bin_e_abs, bin_rad_bias, bin_frac = [], [], []
    for b in range(int(n_bins)):
        m = (e_abs >= edges[b]) & (e_abs <= edges[b + 1] if b == n_bins - 1 else e_abs < edges[b + 1])
        if np.any(m):
            bin_e_abs.append(float(np.mean(e_abs[m])))
            bin_rad_bias.append(float(np.mean(rad_bias[m])))
            fm = frac_rad[m]
            bin_frac.append(float(np.nanmean(fm)) if np.any(np.isfinite(fm)) else float("nan"))
        else:
            bin_e_abs.append(float("nan"))
            bin_rad_bias.append(float("nan"))
            bin_frac.append(float("nan"))

    # Predicted radial rounding delta_|e| / |e| at 1x and 3x sky RMS ellipticity.
    # For a linear shrinkage model e_mod = (1 + slope) * e_true + intercept, the fractional
    # rounding of |e| at large amplitude approaches slope.
    rounding_1x = float(slope_all)
    rounding_3x = float(slope_all)
    # Also evaluate empirical high-ellipticity tail (top 20% of |e_true|).
    tail = e_abs >= np.quantile(e_abs, 0.80)
    ft = frac_rad[tail]
    high_e_frac = float(np.nanmean(ft)) if np.any(np.isfinite(ft)) else float("nan")

    return {
        "slope_e1": float(slopes[0]),
        "slope_e2": float(slopes[1]),
        "slope_e": slope_all,
        "intercept_e1": float(intercepts[0]),
        "intercept_e2": float(intercepts[1]),
        "intercept_e": intercept_all,
        "sky_rms_e": sky_rms_e,
        "rounding_at_1x_rms": rounding_1x,
        "rounding_at_3x_rms": rounding_3x,
        "high_e_tail_fractional_rounding": high_e_frac,
        "bin_e_abs": bin_e_abs,
        "bin_radial_bias": bin_rad_bias,
        "bin_fractional_rounding": bin_frac,
    }


def _drift_correlation_matrix(
    exposure_times_s: np.ndarray,
    config: DriftConfig,
) -> np.ndarray:
    """Exact temporal correlation matrix ``R[e, e']`` for `DriftConfig` across exposure timestamps."""
    times = np.asarray(exposure_times_s, dtype=np.float64)
    n_exp = len(times)
    if n_exp == 0:
        return np.zeros((0, 0), dtype=np.float64)
    dt = np.abs(times[:, None] - times[None, :])
    r = float(config.w_fast) * np.exp(-dt / float(config.tau_fast_s)) + float(config.w_slow) * np.exp(
        -dt / float(config.tau_slow_s)
    )
    r[np.diag_indices(n_exp)] = 1.0
    return r


def _second_moment_prior(rows: np.ndarray) -> np.ndarray:
    """Well-conditioned PSD prior second-moment matrix with small-sample diagonal shrinkage."""
    n_rows, p = rows.shape
    if n_rows == 0 or not np.any(np.abs(rows) > 0.0):
        return np.zeros((p, p), dtype=np.float64)
    raw = (rows.T @ rows) / float(n_rows)
    diag = np.diag(np.diag(raw))
    shrink = min(1.0, float(p) / float(max(n_rows, 1)))
    cov = (1.0 - shrink) * raw + shrink * diag
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    return (eigvecs * eigvals) @ eigvecs.T


def _solve_wiener_state(
    train_truth: Mapping[str, Any],
    test_truth: Mapping[str, Any],
    *,
    degree: int = 2,
    drift_config: DriftConfig | None = None,
) -> dict[str, Any] | None:
    """Build exact single-exposure and pooled Wiener prior/posterior operators from truth covariances."""
    tr_exp = np.asarray(train_truth["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train_truth["ccd"], dtype=np.int64)
    tr_u = np.asarray(train_truth["u_arcmin"], dtype=np.float64)
    tr_v = np.asarray(train_truth["v_arcmin"], dtype=np.float64)
    tr_tot = np.asarray(train_truth["total"], dtype=np.float64)
    tr_ns = np.asarray(train_truth["noise_sigma"], dtype=np.float64)

    te_exp = np.asarray(test_truth["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test_truth["ccd"], dtype=np.int64)
    te_u = np.asarray(test_truth["u_arcmin"], dtype=np.float64)
    te_v = np.asarray(test_truth["v_arcmin"], dtype=np.float64)
    te_tot = np.asarray(test_truth["total"], dtype=np.float64)

    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    n_ccd = max(int(tr_ccd.max()) if tr_ccd.size else -1, int(te_ccd.max()) if te_ccd.size else -1) + 1
    p = (int(degree) + 1) * (int(degree) + 2) // 2

    if n_exp == 0 or n_ccd == 0 or tr_tot.size == 0 or te_tot.size == 0:
        return None

    # Chip normalisation boxes shared across train and test.
    u_mid = np.zeros(n_ccd, dtype=np.float64)
    v_mid = np.zeros(n_ccd, dtype=np.float64)
    u_half = np.ones(n_ccd, dtype=np.float64)
    v_half = np.ones(n_ccd, dtype=np.float64)
    all_ccd = np.concatenate([tr_ccd, te_ccd])
    all_u = np.concatenate([tr_u, te_u])
    all_v = np.concatenate([tr_v, te_v])
    for c in range(n_ccd):
        mc = all_ccd == c
        if np.any(mc):
            u_mid[c] = 0.5 * (all_u[mc].min() + all_u[mc].max())
            v_mid[c] = 0.5 * (all_v[mc].min() + all_v[mc].max())
            u_half[c] = max(0.5 * (all_u[mc].max() - all_u[mc].min()), 1e-3)
            v_half[c] = max(0.5 * (all_v[mc].max() - all_v[mc].min()), 1e-3)

    # Center total T by its global mean (additive shift does not affect polynomial variance).
    t_mean = float(np.mean(np.concatenate([tr_tot[:, 0], te_tot[:, 0]])))
    tr_m = tr_tot.copy()
    te_m = te_tot.copy()
    tr_m[:, 0] -= t_mean
    te_m[:, 0] -= t_mean
    tr_var = np.maximum(tr_ns**2, 1e-30)

    has_components = "component_sum" in train_truth and "optics" in train_truth

    def _sum_keys(src: Mapping[str, Any], keys: tuple[str, ...], n: int) -> np.ndarray:
        acc = np.zeros((n, 3), dtype=np.float64)
        for k in keys:
            if k in src:
                acc = acc + np.asarray(src[k], dtype=np.float64)
        return acc

    if has_components:
        static_keys = ("optics", "ccd_terms", "chip_flatness", "diffusion")
        tr_stat = _sum_keys(train_truth, static_keys, len(tr_exp))
        te_stat = _sum_keys(test_truth, static_keys, len(te_exp))
        st_t_mean = float(np.mean(np.concatenate([tr_stat[:, 0], te_stat[:, 0]])))
        tr_stat[:, 0] -= st_t_mean
        te_stat[:, 0] -= st_t_mean

        tr_dr = _sum_keys(train_truth, ("drift",), len(tr_exp))
        te_dr = _sum_keys(test_truth, ("drift",), len(te_exp))

    coefs_tot = np.full((n_exp, n_ccd, p, 3), np.nan, dtype=np.float64)
    coefs_stat = np.zeros((n_ccd, p, 3), dtype=np.float64)
    coefs_drift = np.zeros((n_exp, n_ccd, p, 3), dtype=np.float64)
    unmod_var = np.zeros((n_exp, n_ccd, 3), dtype=np.float64)
    info_ec = np.zeros((n_exp, n_ccd, 3, p, p), dtype=np.float64)
    a_tr_map: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    eval_items: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int, np.ndarray]] = {}

    for e in range(n_exp):
        for c in range(n_ccd):
            m_tr = (tr_exp == e) & (tr_ccd == c)
            m_te = (te_exp == e) & (te_ccd == c)
            n_tr_ec = int(m_tr.sum())
            n_te_ec = int(m_te.sum())
            if n_tr_ec >= 1:
                a_tr = _poly_basis_2d((tr_u[m_tr] - u_mid[c]) / u_half[c], (tr_v[m_tr] - v_mid[c]) / v_half[c], degree)
                a_tr_map[(e, c)] = (a_tr, np.flatnonzero(m_tr))
                for j in range(3):
                    w = 1.0 / tr_var[m_tr, j]
                    info_ec[e, c, j] = a_tr.T @ (w[:, None] * a_tr)
            if n_tr_ec < 2 or n_te_ec < 1:
                continue
            a_te = _poly_basis_2d((te_u[m_te] - u_mid[c]) / u_half[c], (te_v[m_te] - v_mid[c]) / v_half[c], degree)
            a_all = np.vstack([a_tr, a_te])
            y_all = np.vstack([tr_m[m_tr], te_m[m_te]])
            if a_all.shape[0] >= p:
                coef_ec, _, _, _ = np.linalg.lstsq(a_all, y_all, rcond=None)
                coefs_tot[e, c] = coef_ec
                res_te = (te_m[m_te] - a_te @ coef_ec) / te_tot[m_te, 0:1]
                unmod_var[e, c] = np.mean(res_te**2, axis=0)
                if has_components:
                    dr_all = np.vstack([tr_dr[m_tr], te_dr[m_te]])
                    if np.any(np.abs(dr_all) > 0.0):
                        coefs_drift[e, c], _, _, _ = np.linalg.lstsq(a_all, dr_all, rcond=None)
            eval_items[(e, c)] = (a_te, te_tot[m_te, 0], n_tr_ec, np.flatnonzero(m_te))

    valid = np.all(np.isfinite(coefs_tot), axis=(2, 3))
    if not np.any(valid):
        return None

    # Decompose coefficients into static camera-fixed, drifting camera-fixed, exposure-wide constant,
    # and per-(exp, ccd) fresh spatial residuals.
    if has_components:
        for c in range(n_ccd):
            mc_tr = tr_ccd == c
            mc_te = te_ccd == c
            u_c = np.concatenate([tr_u[mc_tr], te_u[mc_te]])
            v_c = np.concatenate([tr_v[mc_tr], te_v[mc_te]])
            y_c = np.vstack([tr_stat[mc_tr], te_stat[mc_te]])
            if len(u_c) >= p and np.any(np.abs(y_c) > 0.0):
                a_c = _poly_basis_2d((u_c - u_mid[c]) / u_half[c], (v_c - v_mid[c]) / v_half[c], degree)
                coefs_stat[c], _, _, _ = np.linalg.lstsq(a_c, y_c, rcond=None)
        rem = coefs_tot - coefs_stat[None, :, :, :] - coefs_drift
        exp_const = np.nanmean(rem[:, :, 0, :], axis=1)  # (n_exp, 3)
        exp_const = np.where(np.isfinite(exp_const), exp_const, 0.0)
    else:
        coefs_stat = np.nanmean(coefs_tot, axis=0)
        coefs_stat = np.where(np.isfinite(coefs_stat), coefs_stat, 0.0)
        rem = coefs_tot - coefs_stat[None, :, :, :]
        exp_const = np.nanmean(rem[:, :, 0, :], axis=1)
        exp_const = np.where(np.isfinite(exp_const), exp_const, 0.0)

    coefs_fresh = rem.copy()
    coefs_fresh[:, :, 0, :] -= exp_const[:, None, :]

    sigma_static = np.zeros((3, p, p), dtype=np.float64)
    sigma_drift = np.zeros((3, p, p), dtype=np.float64)
    sigma_fresh = np.zeros((3, p, p), dtype=np.float64)
    var_const = np.zeros(3, dtype=np.float64)
    sigma_single = np.zeros((3, p, p), dtype=np.float64)

    valid_ccd = np.any(valid, axis=0)
    for j in range(3):
        sigma_static[j] = _second_moment_prior(coefs_stat[valid_ccd, :, j])
        sigma_drift[j] = _second_moment_prior(coefs_drift[valid, :, j])
        sigma_fresh[j] = _second_moment_prior(coefs_fresh[valid, :, j])
        var_const[j] = float(np.mean(exp_const[:, j] ** 2))
        s_single = sigma_static[j] + sigma_drift[j] + sigma_fresh[j]
        s_single[0, 0] += var_const[j]
        sigma_single[j] = s_single

    # Temporal correlation matrix R_drift across exposures.
    d_cfg = DriftConfig() if drift_config is None else drift_config
    times_s = (
        np.asarray(train_truth["exposure_times_s"], dtype=np.float64)
        if "exposure_times_s" in train_truth
        else np.arange(n_exp, dtype=np.float64) * 240.0
    )
    r_drift = _drift_correlation_matrix(times_s[:n_exp], d_cfg)
    ones_ee = np.ones((n_exp, n_exp), dtype=np.float64)
    eye_e = np.eye(n_exp, dtype=np.float64)
    eye_p = np.eye(p, dtype=np.float64)
    eye_ep = np.eye(n_exp * p, dtype=np.float64)

    # Selector U = I_E \otimes e_0 mapping exposure-wide constant vector (E,) to per-CCD stacked (E*p,).
    u_sel = np.zeros((n_exp * p, n_exp), dtype=np.float64)
    for e in range(n_exp):
        u_sel[e * p, e] = 1.0

    # Exact single-exposure and pooled Schur-complement posterior operators per (e, c, j).
    post_pooled = np.zeros((n_exp, n_ccd, 3, p, p), dtype=np.float64)
    post_single = np.zeros((n_exp, n_ccd, 3, p, p), dtype=np.float64)
    post_static_known = np.zeros((n_exp, n_ccd, 3, p, p), dtype=np.float64)
    p_cond_all: list[list[np.ndarray]] = [[] for _ in range(3)]
    g_all: list[list[np.ndarray]] = [[] for _ in range(3)]
    p_const_all: list[np.ndarray] = []

    for j in range(3):
        sigma_ccd = (
            np.kron(ones_ee, sigma_static[j])
            + np.kron(r_drift, sigma_drift[j])
            + np.kron(eye_e, sigma_fresh[j])
        )
        sigma_dyn = sigma_drift[j] + sigma_fresh[j]
        sigma_dyn[0, 0] += var_const[j]

        prec_const_sum = np.zeros((n_exp, n_exp), dtype=np.float64)

        for c in range(n_ccd):
            j_c = np.zeros((n_exp * p, n_exp * p), dtype=np.float64)
            for e in range(n_exp):
                s = slice(e * p, (e + 1) * p)
                j_ec = info_ec[e, c, j]
                j_c[s, s] = j_ec
                post_single[e, c, j] = np.linalg.solve(eye_p + sigma_single[j] @ j_ec, sigma_single[j])
                post_static_known[e, c, j] = np.linalg.solve(eye_p + sigma_dyn @ j_ec, sigma_dyn)

            a_c = eye_ep + sigma_ccd @ j_c
            p_cond_c = np.linalg.solve(a_c, sigma_ccd)
            g_c = np.linalg.solve(a_c, u_sel)
            p_cond_all[j].append(p_cond_c)
            g_all[j].append(g_c)
            prec_const_sum += u_sel.T @ (j_c @ g_c)

        vc = var_const[j]
        if vc > 0.0:
            p_const = vc * np.linalg.solve(eye_e + vc * prec_const_sum, eye_e)
        else:
            p_const = np.zeros((n_exp, n_exp), dtype=np.float64)
        p_const_all.append(p_const)

        for c in range(n_ccd):
            p_tot_c = p_cond_all[j][c] + g_all[j][c] @ p_const @ g_all[j][c].T
            for e in range(n_exp):
                s = slice(e * p, (e + 1) * p)
                post_pooled[e, c, j] = p_tot_c[s, s]

    return {
        "n_exp": n_exp,
        "n_ccd": n_ccd,
        "p": p,
        "degree": int(degree),
        "t_mean": t_mean,
        "u_mid": u_mid,
        "v_mid": v_mid,
        "u_half": u_half,
        "v_half": v_half,
        "tr_var": tr_var,
        "a_tr_map": a_tr_map,
        "eval_items": eval_items,
        "unmod_var": unmod_var,
        "post_single": post_single,
        "post_pooled": post_pooled,
        "post_static_known": post_static_known,
        "p_cond_all": p_cond_all,
        "g_all": g_all,
        "p_const_all": p_const_all,
        "sigma_static": sigma_static,
        "sigma_drift": sigma_drift,
        "sigma_fresh": sigma_fresh,
        "var_const": var_const,
        "r_drift": r_drift,
        "info_ec": info_ec,
        "n_test": len(te_exp),
    }


def wiener_bound(
    train_truth: Mapping[str, Any],
    test_truth: Mapping[str, Any],
    *,
    degree: int = 2,
    drift_config: DriftConfig | None = None,
) -> dict[str, Any]:
    """Compute single-exposure and cross-exposure pooled Wiener bounds at the realised star counts.

    Works in linear unweighted moment space ``[T, M1, M2]`` (so camera-fixed optics remain
    strictly static across exposures even when atmospheric seeing varies) and converts posterior
    MSE at held-out test stars to fractional ``(dT/T, e1, e2)`` units by dividing by ``T^2``.

    Returns both:
    - **Single-exposure per-CCD bound** (``mean_rms_e``, ``mean_rms_T``): optimal Bayesian
      polynomial fit on each ``(exposure, ccd)`` independently with the marginal prior covariance.
    - **Pooled cross-exposure bound** (``mean_rms_e_pooled``, ``mean_rms_T_pooled``): exact joint
      Wiener posterior that pools static camera-fixed optics across all exposures, pools drifting
      camera modes with the exact temporal correlation matrix ``R_drift(|t_e - t_{e'}|)``, and
      pools exposure-wide constant jitter/seeing across all CCDs in each exposure.
    """
    state = _solve_wiener_state(train_truth, test_truth, degree=degree, drift_config=drift_config)
    if state is None:
        return {
            "n_ccd_exp": 0,
            "degree": int(degree),
            "mean_train_stars_per_ccd": 0.0,
            "mean_var_T": float("nan"),
            "mean_var_e": float("nan"),
            "mean_rms_T": float("nan"),
            "mean_rms_e": float("nan"),
            "median_rms_e": float("nan"),
            "mean_var_T_pooled": float("nan"),
            "mean_var_e_pooled": float("nan"),
            "mean_rms_T_pooled": float("nan"),
            "mean_rms_e_pooled": float("nan"),
            "median_rms_e_pooled": float("nan"),
            "mean_rms_T_static_prior": float("nan"),
            "mean_rms_e_static_prior": float("nan"),
            "per_ccd_exp_rms_e": [],
            "per_ccd_exp_rms_e_pooled": [],
        }

    eval_items = state["eval_items"]
    post_single = state["post_single"]
    post_pooled = state["post_pooled"]
    post_static_known = state["post_static_known"]
    unmod_var = state["unmod_var"]

    mse_single_list, mse_pooled_list, mse_dyn_list, n_tr_list = [], [], [], []
    for (e, c), (a_te, t_te, n_tr_ec, _idx_te) in eval_items.items():
        n_tr_list.append(n_tr_ec)
        inv_t2 = 1.0 / np.maximum(t_te**2, 1e-30)
        mse_s = np.zeros(3, dtype=np.float64)
        mse_p = np.zeros(3, dtype=np.float64)
        mse_d = np.zeros(3, dtype=np.float64)
        for j in range(3):
            vs = np.einsum("ni,ij,nj->n", a_te, post_single[e, c, j], a_te)
            vp = np.einsum("ni,ij,nj->n", a_te, post_pooled[e, c, j], a_te)
            vd = np.einsum("ni,ij,nj->n", a_te, post_static_known[e, c, j], a_te)
            mse_s[j] = float(np.mean(vs * inv_t2)) + float(unmod_var[e, c, j])
            mse_p[j] = float(np.mean(vp * inv_t2)) + float(unmod_var[e, c, j])
            mse_d[j] = float(np.mean(vd * inv_t2)) + float(unmod_var[e, c, j])
        mse_single_list.append(mse_s)
        mse_pooled_list.append(mse_p)
        mse_dyn_list.append(mse_d)

    ms = np.asarray(mse_single_list, dtype=np.float64)
    mp = np.asarray(mse_pooled_list, dtype=np.float64)
    md = np.asarray(mse_dyn_list, dtype=np.float64)
    per_e_rms = np.sqrt(0.5 * (ms[:, 1] + ms[:, 2]))
    per_e_rms_pooled = np.sqrt(0.5 * (mp[:, 1] + mp[:, 2]))
    return {
        "n_ccd_exp": len(eval_items),
        "degree": int(degree),
        "mean_train_stars_per_ccd": float(np.mean(n_tr_list)),
        "mean_var_T": float(np.mean(ms[:, 0])),
        "mean_var_e": float(0.5 * np.mean(ms[:, 1] + ms[:, 2])),
        "mean_rms_T": float(np.sqrt(np.mean(ms[:, 0]))),
        "mean_rms_e": float(np.sqrt(0.5 * np.mean(ms[:, 1] + ms[:, 2]))),
        "median_rms_e": float(np.median(per_e_rms)),
        "mean_var_T_pooled": float(np.mean(mp[:, 0])),
        "mean_var_e_pooled": float(0.5 * np.mean(mp[:, 1] + mp[:, 2])),
        "mean_rms_T_pooled": float(np.sqrt(np.mean(mp[:, 0]))),
        "mean_rms_e_pooled": float(np.sqrt(0.5 * np.mean(mp[:, 1] + mp[:, 2]))),
        "median_rms_e_pooled": float(np.median(per_e_rms_pooled)),
        "mean_rms_T_static_prior": float(np.sqrt(np.mean(md[:, 0]))),
        "mean_rms_e_static_prior": float(np.sqrt(0.5 * np.mean(md[:, 1] + md[:, 2]))),
        "per_ccd_exp_rms_e": per_e_rms.tolist(),
        "per_ccd_exp_rms_e_pooled": per_e_rms_pooled.tolist(),
    }


def fit_predict_wiener_oracle(
    train_truth: Mapping[str, Any],
    test_truth: Mapping[str, Any],
    *,
    pooled: bool = False,
    degree: int = 2,
    drift_config: DriftConfig | None = None,
    use_clean_measured: bool = False,
) -> Float[np.ndarray, "n_test 3"]:
    """Oracle Wiener predictor: Gaussian posterior mean using the exact prior covariances and star noise.

    Evaluates the exact linear-Gaussian estimator whose theoretical MSE is given by
    :func:`wiener_bound`, predicting at held-out test stars strictly from the noisy training
    observations ``train_truth["measured"]`` (or ``total + noise`` when ``use_clean_measured=True``
    to isolate non-Gaussian contamination such as unresolved binaries and brighter-fatter).

    When ``pooled=False``, fits each ``(exposure, ccd)`` independently with the marginal prior
    covariance ``Sigma_single``. When ``pooled=True``, computes the exact Schur-complement joint
    posterior mean pooling static optics across exposures, drifting modes with ``R_drift``, and
    exposure-wide constant jitter/seeing across all CCDs.
    """
    state = _solve_wiener_state(train_truth, test_truth, degree=degree, drift_config=drift_config)
    te_exp = np.asarray(test_truth["exp_idx"], dtype=np.int64)
    if state is None:
        return np.zeros((len(te_exp), 3), dtype=np.float64)

    n_exp = state["n_exp"]
    n_ccd = state["n_ccd"]
    p = state["p"]
    t_mean = state["t_mean"]
    tr_var = state["tr_var"]
    a_tr_map = state["a_tr_map"]
    eval_items = state["eval_items"]

    if use_clean_measured and "noise" in train_truth:
        y_obs = np.asarray(train_truth["total"], dtype=np.float64) + np.asarray(
            train_truth["noise"], dtype=np.float64
        )
    else:
        y_obs = np.asarray(train_truth["measured"], dtype=np.float64).copy()
    y_obs[:, 0] -= t_mean

    # Sufficient statistics b_{e,c,j} = A_{e,c}^T D_{e,c,j}^{-1} y_{e,c,j}.
    b_ec = np.zeros((n_exp, n_ccd, 3, p), dtype=np.float64)
    for (e, c), (a_tr, idx_tr) in a_tr_map.items():
        for j in range(3):
            w = 1.0 / tr_var[idx_tr, j]
            b_ec[e, c, j] = a_tr.T @ (w * y_obs[idx_tr, j])

    coef_hat = np.zeros((n_exp, n_ccd, p, 3), dtype=np.float64)
    if not pooled:
        post_single = state["post_single"]
        for e in range(n_exp):
            for c in range(n_ccd):
                for j in range(3):
                    coef_hat[e, c, :, j] = post_single[e, c, j] @ b_ec[e, c, j]
    else:
        p_cond_all = state["p_cond_all"]
        g_all = state["g_all"]
        p_const_all = state["p_const_all"]
        for j in range(3):
            b_stacked: list[np.ndarray] = []
            rhs_const = np.zeros(n_exp, dtype=np.float64)
            for c in range(n_ccd):
                b_c = np.concatenate([b_ec[e, c, j] for e in range(n_exp)])
                b_stacked.append(b_c)
                rhs_const += g_all[j][c].T @ b_c
            j_hat = p_const_all[j] @ rhs_const
            for c in range(n_ccd):
                c_hat_c = p_cond_all[j][c] @ b_stacked[c] + g_all[j][c] @ j_hat
                for e in range(n_exp):
                    s = slice(e * p, (e + 1) * p)
                    coef_hat[e, c, :, j] = c_hat_c[s]

    pred = np.zeros((state["n_test"], 3), dtype=np.float64)
    pred[:, 0] = t_mean
    for (e, c), (a_te, _t_te, _n_tr_ec, idx_te) in eval_items.items():
        m_hat = a_te @ coef_hat[e, c]
        m_hat[:, 0] += t_mean
        pred[idx_te] = m_hat
    return pred


class OracleWienerFitter:
    """Callable benchmark adapter for :func:`fit_predict_wiener_oracle`.

    Pass an instance to :func:`narcissus.images.psf.benchmark` to score the exact single-exposure
    (``pooled=False``) or cross-exposure pooled (``pooled=True``) Wiener predictor on the exact
    same keys and stars as non-oracle PSF models.
    """

    _uses_oracle_truth: bool = True

    def __init__(
        self,
        *,
        pooled: bool = False,
        degree: int = 2,
        drift_config: DriftConfig | None = None,
        use_clean_measured: bool = False,
    ) -> None:
        self.pooled = bool(pooled)
        self.degree = int(degree)
        self.drift_config = drift_config
        self.use_clean_measured = bool(use_clean_measured)

    def __call__(
        self,
        train_truth: Mapping[str, Any],
        test_truth: Mapping[str, Any],
    ) -> Float[np.ndarray, "n_test 3"]:
        return fit_predict_wiener_oracle(
            train_truth,
            test_truth,
            pooled=self.pooled,
            degree=self.degree,
            drift_config=self.drift_config,
            use_clean_measured=self.use_clean_measured,
        )


def shear_bias_from_rho(
    truth: Mapping[str, Any],
    model_moments: Float[ArrayLike, "n 3"],
    rho: Mapping[str, Any] | None,
    *,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
    scale_range_arcmin: tuple[float, float] = (1.0, 10.0),
) -> dict[str, Any]:
    """Propagate PSF residuals and ``rho1``..``rho5`` to cosmic-shear additive and multiplicative bias.

    Uses the Paulin-Henriksson (2008) / Jarvis et al. (2016) propagation for a UNIONS-like
    galaxy sample with mean PSF-to-galaxy size ratio ``r_gal = <T_PSF / T_gal>`` (default 0.75)
    and residual PSF-ellipticity leakage ``alpha_psf`` (default 0.03):

    - Multiplicative bias: ``m = r_gal * mean(dT / T)``, with RMS ``sigma_m = r_gal * rms(dT / T)``.
    - Additive 2pt contamination:
      ``delta_xi_plus = beta^2 rho1 + 2 alpha beta rho2 + eta^2 rho3 + 2 beta eta rho4 + 2 alpha eta rho5``
      with ``beta = eta = r_gal``.
    - Coherent additive shear bias amplitude across ``scale_range_arcmin``:
      ``additive_shear_rms = sqrt(mean(|delta_xi_plus|))``.
    """
    true_et = moments_to_et(truth["total"])
    mod_et = moments_to_et(model_moments)
    dt_over_t = (true_et[:, 0] - mod_et[:, 0]) / true_et[:, 0]
    m_bias = float(r_gal * np.mean(dt_over_t))
    m_rms = float(r_gal * np.sqrt(np.mean(dt_over_t**2)))

    beta = float(r_gal)
    eta = float(r_gal)
    alpha = float(alpha_psf)

    if rho is None:
        de1 = true_et[:, 1] - mod_et[:, 1]
        de2 = true_et[:, 2] - mod_et[:, 2]
        var_e = float(0.5 * np.mean(de1**2 + de2**2))
        return {
            "r_gal": float(r_gal),
            "alpha_psf": float(alpha_psf),
            "multiplicative_bias": m_bias,
            "multiplicative_rms": m_rms,
            "delta_xi_plus_1_10_arcmin": float(beta * beta * 2.0 * var_e),
            "additive_shear_rms": float(beta * np.sqrt(2.0 * var_e)),
            "theta_arcmin": [],
            "delta_xi_plus": [],
        }

    theta = np.asarray(rho["theta_arcmin"], dtype=np.float64)
    r1 = np.asarray(rho["rho1"], dtype=np.float64)
    r2 = np.asarray(rho["rho2"], dtype=np.float64)
    r3 = np.asarray(rho["rho3"], dtype=np.float64)
    r4 = np.asarray(rho["rho4"], dtype=np.float64)
    r5 = np.asarray(rho["rho5"], dtype=np.float64)
    dxi = (
        (beta**2) * r1
        + 2.0 * alpha * beta * r2
        + (eta**2) * r3
        + 2.0 * beta * eta * r4
        + 2.0 * alpha * eta * r5
    )

    lo, hi = float(scale_range_arcmin[0]), float(scale_range_arcmin[1])
    in_band = np.isfinite(theta) & np.isfinite(dxi) & (theta >= lo) & (theta <= hi)
    if not np.any(in_band):
        in_band = np.isfinite(dxi)
    mean_abs_dxi = float(np.mean(np.abs(dxi[in_band]))) if np.any(in_band) else float("nan")
    add_shear_rms = float(np.sqrt(mean_abs_dxi)) if np.isfinite(mean_abs_dxi) else float("nan")
    return {
        "r_gal": float(r_gal),
        "alpha_psf": float(alpha_psf),
        "scale_range_arcmin": [lo, hi],
        "multiplicative_bias": m_bias,
        "multiplicative_rms": m_rms,
        "delta_xi_plus_1_10_arcmin": mean_abs_dxi,
        "additive_shear_rms": add_shear_rms,
        "theta_arcmin": theta.tolist(),
        "delta_xi_plus": dxi.tolist(),
    }


def closure(
    truth: Mapping[str, Any],
    model_moments: Float[ArrayLike, "n 3"],
    *,
    train_truth: Mapping[str, Any] | None = None,
    cell_nx: int = 2,
    cell_ny: int = 4,
    sep_edges_arcmin: Float[ArrayLike, "b"] | None = None,
    edge_sep_range_arcmin: tuple[float, float] = (0.5, 3.5),
    k_edges_inv_arcmin: Float[ArrayLike, "kb"] | None = None,
    n_power_modes: int = 16,
    rho_min_sep_arcmin: float = 0.5,
    rho_max_sep_arcmin: float = 45.0,
    rho_nbins: int = 10,
    train_star_density_per_arcmin2: float | None = None,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
) -> dict[str, Any]:
    """Score a PSF model's predicted moments against a physical component trace, split by frame.

    Parameters
    ----------
    truth : Mapping[str, Any]
        Component trace returned by :func:`narcissus.images.psf.physical.simulate_star_moments`
        (typically sliced to held-out reserve stars with :func:`slice_trace`).
    model_moments : Float[ArrayLike, "n 3"]
        Model predicted moments ``[T, M1, M2]`` [arcsec^2] at the same stars as `truth`.
    cell_nx, cell_ny : int, optional
        Per-CCD focal-plane cell subdivision when ``truth`` does not carry ``fine_cell``.
    sep_edges_arcmin : array-like, optional
        Angular separation bin edges [arcmin] for atmospheric correlation functions.
    edge_sep_range_arcmin : tuple[float, float], optional
        Matched separation window [arcmin] comparing same-CCD and cross-CCD pairs across edges.
    k_edges_inv_arcmin : array-like, optional
        Wavenumber bin edges [rad/arcmin] for 2D error power spectra.
    train_star_density_per_arcmin2 : float, optional
        Training-star surface density [arcmin^-2] used to set the star-noise power floor
        ``P_noise = sigma^2 / n_bar``. Defaults to the held-out density in `truth`.

    Returns
    -------
    dict
        Frame decomposition in fractional-size/ellipticity units ``(dT/T, de1, de2)`` under
        ``"frames"`` and in linear moment units ``(dT, dM1, dM2)`` under ``"frames_moments"``,
        plus ``"rho"`` (``rho1``..``rho5`` via ``treecorr`` when installed) and
        ``"power_spectrum"`` (error power, atmosphere power, star-noise floor, and crossing scale).
    """
    exp_idx = np.asarray(truth["exp_idx"], dtype=np.int64)
    ccd = np.asarray(truth["ccd"], dtype=np.int64)
    u = np.asarray(truth["u_arcmin"], dtype=np.float64)
    v = np.asarray(truth["v_arcmin"], dtype=np.float64)
    tot = np.asarray(truth["total"], dtype=np.float64)
    mod = np.asarray(model_moments, dtype=np.float64)
    n_exp = int(exp_idx.max()) + 1 if exp_idx.size else 0

    wind = (
        np.asarray(truth["wind_vec_uv"], dtype=np.float64)
        if "wind_vec_uv" in truth
        else np.tile(np.array([[1.0, 0.0]]), (max(n_exp, 1), 1))
    )

    # Cell index for focal-plane-fixed frame.
    cell_idx = _focal_plane_cells(ccd, u, v, cell_nx=cell_nx, cell_ny=cell_ny)

    if sep_edges_arcmin is None:
        max_extent = float(np.hypot(u.max() - u.min(), v.max() - v.min())) if u.size else 60.0
        sep_edges = np.geomspace(0.5, max(min(0.7 * max_extent, 45.0), 4.0), 10)
    else:
        sep_edges = np.asarray(sep_edges_arcmin, dtype=np.float64)

    # Moment-space residuals (exact linear space) and fractional-size/ellipticity residuals.
    dm = tot - mod
    t_true = tot[:, 0]
    true_et = moments_to_et(tot)
    mod_et = moments_to_et(mod)
    de = np.column_stack(
        [(t_true - mod_et[:, 0]) / t_true, true_et[:, 1] - mod_et[:, 1], true_et[:, 2] - mod_et[:, 2]]
    )

    true_jit_m = np.asarray(truth["jitter"], dtype=np.float64) if "jitter" in truth else None
    true_jit_e = (
        np.column_stack([true_jit_m[:, 0] / t_true, true_jit_m[:, 1] / t_true, true_jit_m[:, 2] / t_true])
        if true_jit_m is not None
        else None
    )
    true_opt_m = None
    if any(k in truth for k in ("optics", "ccd_terms", "chip_flatness")):
        true_opt_m = np.zeros_like(tot)
        for k in ("optics", "ccd_terms", "chip_flatness"):
            if k in truth:
                true_opt_m = true_opt_m + np.asarray(truth[k], dtype=np.float64)
    true_opt_e = (
        np.column_stack([true_opt_m[:, 0] / t_true, true_opt_m[:, 1] / t_true, true_opt_m[:, 2] / t_true])
        if true_opt_m is not None
        else None
    )

    frames_et = _decompose_frames(
        de,
        exp_idx,
        ccd,
        u,
        v,
        cell_idx,
        wind,
        sep_edges,
        edge_sep_range_arcmin,
        true_jitter=true_jit_e,
        true_optics=true_opt_e,
    )
    frames_mom = _decompose_frames(
        dm,
        exp_idx,
        ccd,
        u,
        v,
        cell_idx,
        wind,
        sep_edges,
        edge_sep_range_arcmin,
        true_jitter=true_jit_m,
        true_optics=true_opt_m,
    )

    rho = rho_statistics(
        truth,
        mod,
        min_sep_arcmin=rho_min_sep_arcmin,
        max_sep_arcmin=rho_max_sep_arcmin,
        nbins=rho_nbins,
    )

    # Power spectra in (dT/T, de1, de2) + atmosphere truth + star-noise floor.
    ps_err = angular_power_spectrum(
        exp_idx, u, v, de, k_edges_inv_arcmin=k_edges_inv_arcmin, n_modes_per_axis=n_power_modes
    )
    k_edges_used = np.asarray(ps_err["k_edges_inv_arcmin"], dtype=np.float64)
    area = float(ps_err["area_arcmin2"])
    p_err_arr = np.asarray(ps_err["power_arcmin2"], dtype=np.float64)

    ps_atm_e = None
    ps_atm_t = None
    if "atmosphere" in truth:
        atm = np.asarray(truth["atmosphere"], dtype=np.float64)
        atm_et = np.column_stack(
            [(atm[:, 0] - atm[:, 0].mean()) / t_true, atm[:, 1] / t_true, atm[:, 2] / t_true]
        )
        ps_atm = angular_power_spectrum(
            exp_idx,
            u,
            v,
            atm_et,
            area_arcmin2=area,
            k_edges_inv_arcmin=k_edges_used,
            n_modes_per_axis=n_power_modes,
        )
        p_atm_arr = np.asarray(ps_atm["power_arcmin2"], dtype=np.float64)
        ps_atm_t = p_atm_arr[:, 0]
        ps_atm_e = p_atm_arr[:, 1] + p_atm_arr[:, 2]

    # Star-noise white floor P_noise = sigma_eff^2 / n_bar [arcmin^2].
    n_bar = (
        float(train_star_density_per_arcmin2)
        if train_star_density_per_arcmin2 is not None
        else float(len(exp_idx) / max(n_exp, 1) / area)
    )
    if "noise_sigma" in truth:
        ns = np.asarray(truth["noise_sigma"], dtype=np.float64)
        sig_dt = ns[:, 0] / t_true
        sig_e1 = ns[:, 1] / t_true
        sig_e2 = ns[:, 2] / t_true
        # Inverse-variance weighted effective variance per star for S/N-weighted estimators.
        var_eff_t = 1.0 / float(np.mean(1.0 / np.maximum(sig_dt**2, 1e-30)))
        var_eff_e = 1.0 / float(np.mean(1.0 / np.maximum(sig_e1**2, 1e-30))) + 1.0 / float(
            np.mean(1.0 / np.maximum(sig_e2**2, 1e-30))
        )
        p_noise_t = var_eff_t / max(n_bar, 1e-12)
        p_noise_e = var_eff_e / max(n_bar, 1e-12)
    else:
        p_noise_t = float("nan")
        p_noise_e = float("nan")

    # Crossing scale where atmosphere power drops below the star-noise floor.
    k_cross_e = float("nan")
    theta_cross_e = float("nan")
    if ps_atm_e is not None and np.isfinite(p_noise_e) and p_noise_e > 0.0:
        km = np.asarray(ps_err["k_inv_arcmin"], dtype=np.float64)
        ok = np.isfinite(km) & np.isfinite(ps_atm_e) & (ps_atm_e > 0.0)
        if int(ok.sum()) >= 2:
            lk = np.log(km[ok])
            lp = np.log(ps_atm_e[ok])
            target = np.log(p_noise_e)
            for j in range(len(lk) - 1):
                if (lp[j] - target) * (lp[j + 1] - target) <= 0.0 and lp[j] != lp[j + 1]:
                    frac = (target - lp[j]) / (lp[j + 1] - lp[j])
                    k_cross_e = float(np.exp(lk[j] + frac * (lk[j + 1] - lk[j])))
                    theta_cross_e = float(np.pi / k_cross_e)
                    break

    power_summary = {
        "area_arcmin2": area,
        "star_density_per_arcmin2": n_bar,
        "k_inv_arcmin": ps_err["k_inv_arcmin"],
        "ell": ps_err["ell"],
        "theta_arcmin": ps_err["theta_arcmin"],
        "n_modes": ps_err["n_modes"],
        "P_error_T": p_err_arr[:, 0].tolist(),
        "P_error_e": (p_err_arr[:, 1] + p_err_arr[:, 2]).tolist(),
        "P_atmosphere_T": None if ps_atm_t is None else ps_atm_t.tolist(),
        "P_atmosphere_e": None if ps_atm_e is None else ps_atm_e.tolist(),
        "P_noise_T": float(p_noise_t),
        "P_noise_e": float(p_noise_e),
        "k_cross_e_inv_arcmin": k_cross_e,
        "theta_cross_e_arcmin": theta_cross_e,
    }

    shrink = shrinkage_bias(tot, mod)
    shear = shear_bias_from_rho(truth, mod, rho, r_gal=r_gal, alpha_psf=alpha_psf)
    wiener = None
    if train_truth is not None:
        wiener = wiener_bound(train_truth, truth)
        w_var_e = wiener.get("mean_var_e", float("nan"))
        wp_var_e = wiener.get("mean_var_e_pooled", float("nan"))
        m_var_e = 0.5 * (frames_et["total"]["variance"][1] + frames_et["total"]["variance"][2])
        wiener["model_to_wiener_var_ratio_e"] = (
            float(m_var_e / w_var_e) if np.isfinite(w_var_e) and w_var_e > 0.0 else float("nan")
        )
        wiener["model_to_wiener_rms_ratio_e"] = (
            float(np.sqrt(m_var_e / w_var_e)) if np.isfinite(w_var_e) and w_var_e > 0.0 else float("nan")
        )
        wiener["model_to_wiener_pooled_var_ratio_e"] = (
            float(m_var_e / wp_var_e) if np.isfinite(wp_var_e) and wp_var_e > 0.0 else float("nan")
        )
        wiener["model_to_wiener_pooled_rms_ratio_e"] = (
            float(np.sqrt(m_var_e / wp_var_e)) if np.isfinite(wp_var_e) and wp_var_e > 0.0 else float("nan")
        )

    return {
        "n_stars": int(len(exp_idx)),
        "n_exposures": int(n_exp),
        "frames": frames_et,
        "frames_moments": frames_mom,
        "rho": rho,
        "shrinkage_bias": shrink,
        "wiener_bound": wiener,
        "shear_bias": shear,
        "power_spectrum": power_summary,
    }


def _poly_basis_2d(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    """2D monomial Vandermonde matrix up to total degree `degree`."""
    cols = []
    for d in range(int(degree) + 1):
        for i in range(d + 1):
            cols.append((x ** (d - i)) * (y**i))
    return np.column_stack(cols)


def _legendre_basis_2d(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Orthonormal Legendre degree-2 basis on ``[-1, 1]^2`` (6 modes: deg 0, 1, 1, 2, 2, 2)."""
    s3 = np.sqrt(3.0)
    s5 = np.sqrt(5.0)
    return np.column_stack(
        [
            np.ones_like(x),
            s3 * x,
            s3 * y,
            s5 * 0.5 * (3.0 * x * x - 1.0),
            3.0 * x * y,
            s5 * 0.5 * (3.0 * y * y - 1.0),
        ]
    )


def fit_predict_psfex_tuned(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    fp_degree: int | None = None,
    clip_sigma: float | None = 3.5,
    ccd_rms_e: tuple[float, float, float] | None = None,
) -> Float[np.ndarray, "n_test 3"]:
    """Tuned-PSFEx-like single-exposure baseline: per-CCD degree-2 fits shrunk toward the exposure's focal plane.

    Mirrors ShapePipe rc.2's ``fit_exposure_jointly``: on each exposure independently, models
    star moments about the exposure's S/N-weighted mean as a smooth focal-plane polynomial plus
    independent per-CCD Legendre degree-0..2 departures, solving the exact joint linear-Gaussian
    posterior ``P (I + W P)^-1 b`` using S/N inverse-variance star weights. Per-CCD departure
    variances are estimated via noise-debiased Empirical Bayes from `train` unless `ccd_rms_e`
    is supplied; optional `clip_sigma` rejects binary/outlier training stars like PSFEx's sigma
    clipping.
    """
    tr_exp = np.asarray(train["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    tr_u = np.asarray(train["u_arcmin"], dtype=np.float64)
    tr_v = np.asarray(train["v_arcmin"], dtype=np.float64)
    tr_snr = np.maximum(np.asarray(train["snr"], dtype=np.float64), 1.0)
    tr_m = np.asarray(train["measured"], dtype=np.float64)

    te_exp = np.asarray(test["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    te_u = np.asarray(test["u_arcmin"], dtype=np.float64)
    te_v = np.asarray(test["v_arcmin"], dtype=np.float64)

    pred = np.zeros((len(te_exp), 3), dtype=np.float64)
    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    n_ccd = max(int(tr_ccd.max()) if tr_ccd.size else -1, int(te_ccd.max()) if te_ccd.size else -1) + 1
    if n_exp == 0 or n_ccd == 0 or tr_m.size == 0:
        return pred

    # Chip normalisation boxes and focal-plane normalisation.
    u_mid = np.zeros(n_ccd, dtype=np.float64)
    v_mid = np.zeros(n_ccd, dtype=np.float64)
    u_half = np.ones(n_ccd, dtype=np.float64)
    v_half = np.ones(n_ccd, dtype=np.float64)
    for c in range(n_ccd):
        mc = tr_ccd == c
        if np.any(mc):
            u_mid[c] = 0.5 * (tr_u[mc].min() + tr_u[mc].max())
            v_mid[c] = 0.5 * (tr_v[mc].min() + tr_v[mc].max())
            u_half[c] = max(0.5 * (tr_u[mc].max() - tr_u[mc].min()), 1e-3)
            v_half[c] = max(0.5 * (tr_v[mc].max() - tr_v[mc].min()), 1e-3)

    su = max(float(np.abs(tr_u).max()), 1e-3)
    sv = max(float(np.abs(tr_v).max()), 1e-3)
    fp_deg = int(fp_degree) if fp_degree is not None else (6 if n_ccd >= 16 else 3)

    # Project focal-plane monomials onto each CCD's 6 orthonormal Legendre modes via 4x4 Gauss-Legendre.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    qx, qy = (a.ravel() for a in np.meshgrid(nodes, nodes))
    proj = _legendre_basis_2d(qx, qy) * (np.outer(weights, weights).ravel() / 4.0)[:, None]
    phi_blocks = []
    for c in range(n_ccd):
        fp_q = _poly_basis_2d((u_mid[c] + u_half[c] * qx) / su, (v_mid[c] + v_half[c] * qy) / sv, fp_deg)
        phi_blocks.append(proj.T @ fp_q)
    phi_fp = np.vstack(phi_blocks)  # (6 * n_ccd, n_fp)

    deg_idx = np.array([0, 1, 1, 2, 2, 2], dtype=np.int64)
    comp_noise_scale = np.array([np.sqrt(2.0), 1.0, 1.0], dtype=np.float64)

    # First pass per exposure: optional outlier clipping + per-exposure mean + Empirical Bayes residuals.
    exp_data: list[dict[str, Any] | None] = [None] * n_exp
    eb_var_accum = np.zeros((3, 3), dtype=np.float64)  # (deg, comp) in fractional units^2
    eb_cnt = 0

    for e in range(n_exp):
        em = tr_exp == e
        if not np.any(em):
            continue
        u_e, v_e, c_e, snr_e, m_e = tr_u[em], tr_v[em], tr_ccd[em], tr_snr[em], tr_m[em]
        w0 = snr_e**2
        mean_e = np.sum(w0[:, None] * m_e, axis=0) / float(w0.sum())
        t_e = max(float(mean_e[0]), 1e-3)

        keep = np.ones(len(u_e), dtype=bool)
        if clip_sigma is not None and len(u_e) >= 12:
            # Fit an exposure-wide focal-plane polynomial (or per-CCD deg-1) to flag bright binary outliers.
            a_fp_e = _poly_basis_2d(u_e / su, v_e / sv, fp_deg)
            w_fp = w0 / float(w0.mean())
            ata = a_fp_e.T @ (w_fp[:, None] * a_fp_e) + 1e-2 * np.eye(a_fp_e.shape[1])
            atb = a_fp_e.T @ (w_fp[:, None] * (m_e - mean_e))
            r_init = (m_e - mean_e) - a_fp_e @ np.linalg.solve(ata, atb)
            # Also remove per-CCD median offset so genuine CCD jumps are never clipped.
            for c in range(n_ccd):
                mc = c_e == c
                if int(mc.sum()) >= 4:
                    r_init[mc] -= np.median(r_init[mc], axis=0, keepdims=True)
            mad = 1.4826 * np.median(np.abs(r_init - np.median(r_init, axis=0, keepdims=True)), axis=0)
            sig_star = (t_e / snr_e)[:, None] * comp_noise_scale[None, :]
            thresh = float(clip_sigma) * np.maximum(mad[None, :], sig_star)
            cand = np.all(np.abs(r_init) <= thresh, axis=1)
            if int(cand.sum()) >= max(6, len(u_e) // 2):
                keep = cand

        u_e, v_e, c_e, snr_e, m_e = u_e[keep], v_e[keep], c_e[keep], snr_e[keep], m_e[keep]
        w_e = snr_e**2
        mean_e = np.sum(w_e[:, None] * m_e, axis=0) / float(w_e.sum())
        t_e = max(float(mean_e[0]), 1e-3)
        y_e = m_e - mean_e[None, :]
        inv_var_e = 1.0 / np.maximum(((t_e / snr_e)[:, None] * comp_noise_scale[None, :]) ** 2, 1e-30)

        # Estimate focal-plane residual per CCD for Empirical Bayes departure variance.
        if ccd_rms_e is None:
            a_fp_e = _poly_basis_2d(u_e / su, v_e / sv, fp_deg)
            w_fp = w_e / float(w_e.mean())
            ata = a_fp_e.T @ (w_fp[:, None] * a_fp_e) + 1e-2 * np.eye(a_fp_e.shape[1])
            fp_res = y_e - a_fp_e @ np.linalg.solve(ata, a_fp_e.T @ (w_fp[:, None] * y_e))
            for c in range(n_ccd):
                mc = c_e == c
                if int(mc.sum()) < 8:
                    continue
                psi = _legendre_basis_2d((u_e[mc] - u_mid[c]) / u_half[c], (v_e[mc] - v_mid[c]) / v_half[c])
                for j in range(3):
                    wj = inv_var_e[mc, j]
                    gram = psi.T @ (wj[:, None] * psi)
                    gram_reg = gram + 1e-12 * np.eye(6)
                    coef_c = np.linalg.solve(gram_reg, psi.T @ (wj * fp_res[mc, j]))
                    noise_var_diag = np.diag(np.linalg.inv(gram_reg))
                    excess = (coef_c**2 - noise_var_diag) / (t_e * t_e)
                    for d in range(3):
                        eb_var_accum[d, j] += float(np.mean(excess[deg_idx == d]))
                eb_cnt += 1

        exp_data[e] = {
            "u": u_e,
            "v": v_e,
            "c": c_e,
            "y": y_e,
            "inv_var": inv_var_e,
            "mean": mean_e,
            "t_e": t_e,
        }

    # Per-CCD fractional departure variances (3 degrees x 3 components).
    if ccd_rms_e is not None:
        c0, c1, c2 = (float(x) for x in ccd_rms_e)
        ccd_var_frac = np.column_stack(
            [
                np.array([c0, c1, c2]) ** 2 * 4.0,  # size ~2x ellipticity RMS
                np.array([c0, c1, c2]) ** 2,
                np.array([c0, c1, c2]) ** 2,
            ]
        )
    else:
        raw_eb = eb_var_accum / max(eb_cnt, 1)
        # Pool e1 and e2 variances for spin-2 isotropy.
        e_var = np.maximum(0.5 * (raw_eb[:, 1] + raw_eb[:, 2]), 1e-8)
        t_var = np.maximum(raw_eb[:, 0], 1e-8)
        ccd_var_frac = np.column_stack([t_var, e_var, e_var])

    # Second pass: exact single-exposure joint posterior P (I + W P)^-1 b.
    dim = 6 * n_ccd
    eye_dim = np.eye(dim, dtype=np.float64)
    fp_prior_mat = phi_fp @ phi_fp.T

    for e in range(n_exp):
        em_te = te_exp == e
        if not np.any(em_te):
            continue
        ed = exp_data[e]
        if ed is None:
            continue
        u_e, v_e, c_e, y_e, inv_var_e = ed["u"], ed["v"], ed["c"], ed["y"], ed["inv_var"]
        mean_e, t_e = ed["mean"], ed["t_e"]
        fp_scale2 = (0.20 * t_e) ** 2

        coef_e = np.zeros((n_ccd, 6, 3), dtype=np.float64)
        for j in range(3):
            d_var = ccd_var_frac[:, j] * (t_e * t_e)
            diag_ccd = np.tile([d_var[0], d_var[1], d_var[1], d_var[2], d_var[2], d_var[2]], n_ccd)
            prior = fp_scale2 * fp_prior_mat + np.diag(diag_ccd)
            info = np.zeros((dim, dim), dtype=np.float64)
            rhs = np.zeros(dim, dtype=np.float64)
            for c in range(n_ccd):
                mc = c_e == c
                if not np.any(mc):
                    continue
                psi = _legendre_basis_2d((u_e[mc] - u_mid[c]) / u_half[c], (v_e[mc] - v_mid[c]) / v_half[c])
                wj = inv_var_e[mc, j]
                sl = slice(6 * c, 6 * c + 6)
                info[sl, sl] = psi.T @ (wj[:, None] * psi)
                rhs[sl] = psi.T @ (wj * y_e[mc, j])
            solved = np.linalg.solve(eye_dim + info @ prior, rhs)
            coef_e[:, :, j] = (prior @ solved).reshape(n_ccd, 6)

        for c in range(n_ccd):
            m_te = em_te & (te_ccd == c)
            if not np.any(m_te):
                continue
            psi_te = _legendre_basis_2d(
                (te_u[m_te] - u_mid[c]) / u_half[c], (te_v[m_te] - v_mid[c]) / v_half[c]
            )
            pred[m_te] = mean_e[None, :] + psi_te @ coef_e[c]

    return pred


def fit_predict_poly_ccd(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    degree: int = 2,
    ridge: float = 1e-6,
) -> Float[np.ndarray, "n_test 3"]:
    """Per-CCD 2D polynomial PSF moment interpolation (PSFEx-like baseline).

    Fits an independent S/N-weighted 2D polynomial of total degree `degree` in chip-centred
    coordinates on every `(exposure, ccd)` using `train["measured"]` and predicts `[T, M1, M2]`
    at `test` positions.
    """
    tr_exp = np.asarray(train["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    tr_u = np.asarray(train["u_arcmin"], dtype=np.float64)
    tr_v = np.asarray(train["v_arcmin"], dtype=np.float64)
    tr_snr = np.asarray(train["snr"], dtype=np.float64)
    tr_m = np.asarray(train["measured"], dtype=np.float64)

    te_exp = np.asarray(test["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    te_u = np.asarray(test["u_arcmin"], dtype=np.float64)
    te_v = np.asarray(test["v_arcmin"], dtype=np.float64)

    pred = np.zeros((len(te_exp), 3), dtype=np.float64)
    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    n_ccd = max(int(tr_ccd.max()) if tr_ccd.size else -1, int(te_ccd.max()) if te_ccd.size else -1) + 1

    # Chip bounding scales shared across exposures for stable polynomial conditioning.
    u_mid = np.zeros(n_ccd, dtype=np.float64)
    v_mid = np.zeros(n_ccd, dtype=np.float64)
    u_half = np.ones(n_ccd, dtype=np.float64)
    v_half = np.ones(n_ccd, dtype=np.float64)
    for c in range(n_ccd):
        mc = tr_ccd == c
        if np.any(mc):
            u_mid[c] = 0.5 * (tr_u[mc].min() + tr_u[mc].max())
            v_mid[c] = 0.5 * (tr_v[mc].min() + tr_v[mc].max())
            u_half[c] = max(0.5 * (tr_u[mc].max() - tr_u[mc].min()), 1e-3)
            v_half[c] = max(0.5 * (tr_v[mc].max() - tr_v[mc].min()), 1e-3)

    for e in range(n_exp):
        em_tr = tr_exp == e
        em_te = te_exp == e
        if not np.any(em_te):
            continue
        exp_fallback = tr_m[em_tr].mean(axis=0) if np.any(em_tr) else np.zeros(3)
        for c in range(n_ccd):
            m_te = em_te & (te_ccd == c)
            if not np.any(m_te):
                continue
            m_tr = em_tr & (tr_ccd == c)
            if int(m_tr.sum()) == 0:
                pred[m_te] = exp_fallback
                continue
            x_tr = (tr_u[m_tr] - u_mid[c]) / u_half[c]
            y_tr = (tr_v[m_tr] - v_mid[c]) / v_half[c]
            x_te = (te_u[m_te] - u_mid[c]) / u_half[c]
            y_te = (te_v[m_te] - v_mid[c]) / v_half[c]
            deg = degree if int(m_tr.sum()) >= (degree + 1) * (degree + 2) // 2 else min(1, int(m_tr.sum()) - 1)
            a_tr = _poly_basis_2d(x_tr, y_tr, deg)
            a_te = _poly_basis_2d(x_te, y_te, deg)
            w = np.maximum(tr_snr[m_tr], 1.0) ** 2
            w = w / float(np.mean(w))
            ata = a_tr.T @ (w[:, None] * a_tr)
            ata[np.diag_indices_from(ata)] += float(ridge) * max(float(np.trace(ata)) / ata.shape[0], 1.0)
            atb = a_tr.T @ (w[:, None] * tr_m[m_tr])
            coef = np.linalg.solve(ata, atb)
            pred[m_te] = a_te @ coef
    return pred


def fit_predict_fp6_gp8(
    train: Mapping[str, Any],
    test: Mapping[str, Any],
    *,
    ccd_centers_arcmin: Float[ArrayLike, "n_ccd 2"] | None = None,
    nx_sub: int = 2,
    ny_sub: int = 4,
    static_shrinkage: float = 5.0,
    min_length_arcmin: float = 1.5,
    maxiter: int = 40,
    n_hyper: int = 300,
    seed: int = 0,
) -> Float[np.ndarray, "n_test 3"]:
    """Fit ``fp6`` across exposures (static focal-plane map + dilation-preserving exposure terms)
    followed by ``gp8`` cross-CCD atmospheric GP interpolation on per-exposure residuals.

    Uses per-exposure mean star moments as the zero-variance base model so ``fp6`` learns the
    repeating focal-plane optics and chip-edge pattern across exposures without inheriting
    per-CCD polynomial overfitting noise, then ``gp8`` interpolates the spatially correlated
    atmosphere continuously across CCD boundaries.
    """
    tr_exp = np.asarray(train["exp_idx"], dtype=np.int64)
    tr_ccd = np.asarray(train["ccd"], dtype=np.int64)
    tr_uv = np.column_stack([train["u_arcmin"], train["v_arcmin"]]).astype(np.float64)
    tr_snr = np.asarray(train["snr"], dtype=np.float64)
    tr_m = np.asarray(train["measured"], dtype=np.float64)

    te_exp = np.asarray(test["exp_idx"], dtype=np.int64)
    te_ccd = np.asarray(test["ccd"], dtype=np.int64)
    te_uv = np.column_stack([test["u_arcmin"], test["v_arcmin"]]).astype(np.float64)

    if ccd_centers_arcmin is None:
        if "ccd_centers_arcmin" in train:
            centers = np.asarray(train["ccd_centers_arcmin"], dtype=np.float64)
        else:
            nc = max(int(tr_ccd.max()), int(te_ccd.max())) + 1
            centers = np.array(
                [tr_uv[tr_ccd == c].mean(axis=0) if np.any(tr_ccd == c) else [0.0, 0.0] for c in range(nc)],
                dtype=np.float64,
            )
    else:
        centers = np.asarray(ccd_centers_arcmin, dtype=np.float64)
    n_ccd = centers.shape[0]
    n_exp = max(int(tr_exp.max()) if tr_exp.size else -1, int(te_exp.max()) if te_exp.size else -1) + 1
    n_fine = n_ccd * int(nx_sub) * int(ny_sub)

    # Consistent per-CCD cell index across train and test.
    all_ccd = np.concatenate([tr_ccd, te_ccd])
    all_u = np.concatenate([tr_uv[:, 0], te_uv[:, 0]])
    all_v = np.concatenate([tr_uv[:, 1], te_uv[:, 1]])
    all_cell = _focal_plane_cells(all_ccd, all_u, all_v, cell_nx=nx_sub, cell_ny=ny_sub)
    tr_cell = all_cell[: len(tr_exp)]
    te_cell = all_cell[len(tr_exp) :]

    # Exposure-mean base model (captures per-exposure seeing + jitter cleanly with minimal variance).
    tr_base = np.zeros_like(tr_m)
    te_base = np.zeros((len(te_exp), 3), dtype=np.float64)
    for e in range(n_exp):
        m_tr = tr_exp == e
        if not np.any(m_tr):
            continue
        w = np.maximum(tr_snr[m_tr], 1.0) ** 2
        mean_e = np.sum(w[:, None] * tr_m[m_tr], axis=0) / float(w.sum())
        tr_base[m_tr] = mean_e
        m_te = te_exp == e
        if np.any(m_te):
            te_base[m_te] = mean_e

    # Stage 1: fp6 learns the repeating focal-plane optics + per-CCD static map across exposures.
    prior = learn_fp6_prior(
        tr_exp,
        tr_m,
        tr_base,
        tr_cell,
        tr_ccd,
        n_fine=n_fine,
        n_ccd=n_ccd,
        static_shrinkage=static_shrinkage,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    pred = np.zeros((len(te_exp), 3), dtype=np.float64)
    for e in range(n_exp):
        m_tr = tr_exp == e
        m_te = te_exp == e
        if not np.any(m_te):
            continue
        if not np.any(m_tr):
            pred[m_te] = te_base[m_te]
            continue

        fp6_fit = fit_fp6_exposure(
            tr_m[m_tr],
            tr_base[m_tr],
            prior,
            parts=("S", "c"),
            fine_cell=tr_cell[m_tr],
            ccd=tr_ccd[m_tr],
        )
        fp6_tr = predict_fp6_moments(
            fp6_fit, tr_base[m_tr], fine_cell=tr_cell[m_tr], ccd=tr_ccd[m_tr]
        )
        fp6_te = predict_fp6_moments(
            fp6_fit, te_base[m_te], fine_cell=te_cell[m_te], ccd=te_ccd[m_te]
        )

        # Stage 2: gp8 interpolates the remaining per-exposure atmospheric field across CCDs.
        tr_et = moments_to_et(tr_m[m_tr])
        fp6_tr_et = moments_to_et(fp6_tr)
        fp6_te_et = moments_to_et(fp6_te)

        res_e1 = tr_et[:, 1] - fp6_tr_et[:, 1]
        res_e2 = tr_et[:, 2] - fp6_tr_et[:, 2]
        res_dt = (tr_et[:, 0] - fp6_tr_et[:, 0]) / fp6_tr_et[:, 0]
        y_res = np.column_stack([res_e1, res_e2, res_dt])
        mean_res = y_res.mean(axis=0)
        y_c = y_res - mean_res

        snr_e = tr_snr[m_tr]
        q_raw = 1.0 / np.maximum(snr_e, 1.0) ** 2
        q_norm = q_raw / max(float(np.median(q_raw)), 1e-30)

        uv_e = tr_uv[m_tr]
        ccd_e = tr_ccd[m_tr]
        sub = (
            rng.choice(len(y_c), size=min(int(n_hyper), len(y_c)), replace=False)
            if len(y_c) > n_hyper
            else np.arange(len(y_c))
        )
        pe = fit_gp8_hyperparams(
            uv_e[sub],
            ccd_e[sub],
            y_c[sub, :2],
            snr_e[sub],
            ccd_centers=centers,
            field="e",
            maxiter=maxiter,
            min_length=min_length_arcmin,
        )
        pt = fit_gp8_hyperparams(
            uv_e[sub],
            ccd_e[sub],
            y_c[sub, 2],
            snr_e[sub],
            ccd_centers=centers,
            field="t",
            maxiter=maxiter,
            min_length=min_length_arcmin,
        )
        gp_model = Gp8Model(
            uv_train=uv_e,
            ccd_train=ccd_e,
            fine_train=None,
            q_train=q_norm,
            residuals_train=y_c,
            mean_offset=mean_res,
            t_median=1.0,
            ccd_centers=centers,
            params_e=pe,
            params_t=pt,
        )
        gp_pred = predict_gp8(gp_model, te_uv[m_te], te_ccd[m_te])
        t_out = fp6_te_et[:, 0] * gp_pred[:, 2]
        e1_out = fp6_te_et[:, 1] + gp_pred[:, 0]
        e2_out = fp6_te_et[:, 2] + gp_pred[:, 1]
        pred[m_te] = np.column_stack([t_out, e1_out * t_out, e2_out * t_out])

    return pred
