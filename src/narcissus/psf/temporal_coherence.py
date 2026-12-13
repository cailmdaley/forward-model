"""Multi-timescale temporal coherence analysis for ground-based PSF fields.

Provides noise-free split-half temporal autocorrelation estimators from minutes
to months, cross-half metadata conditioning (pointing, dome thermal state, wind),
and strictly causal temporal-prior variance-reduction scoring on focal-plane PSF
and PSF-residual fields.

Not differentiable (NumPy/SciPy array estimators and block bootstraps).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DEFAULT_LAG_EDGES_HR",
    "DEFAULT_LAG_LABELS",
    "CausalPriorResult",
    "TemporalAcfResult",
    "causal_temporal_prior",
    "condition_on_metadata",
    "split_half_field_temporal_acf",
    "split_half_temporal_acf",
]

DEFAULT_LAG_EDGES_HR: tuple[float, ...] = (
    0.0,
    0.05,
    0.10,
    0.20,
    0.42,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    72.0,
    168.0,
    360.0,
    720.0,
    2160.0,
    8760.0,
)

DEFAULT_LAG_LABELS: tuple[str, ...] = (
    "0-3m",
    "3-6m",
    "6-12m",
    "12-25m",
    "25-60m",
    "1-2h",
    "2-4h",
    "4-8h",
    "8-16h",
    "16-32h (next night)",
    "1.3-3d",
    "3-7d",
    "7-15d",
    "15-30d",
    "30-90d",
    "90-365d",
)


@dataclass(frozen=True)
class TemporalAcfResult:
    """Binned noise-free temporal autocorrelation curve."""

    lag_edges_hr: np.ndarray
    dt_med_hr: np.ndarray
    corr: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    n_pairs: np.ndarray
    n_blocks: np.ndarray
    var0: float
    tot_var: float
    signal_frac: float


@dataclass(frozen=True)
class CausalPriorResult:
    """Held-out variance reduction from a causal exponential temporal prior."""

    tau_hr: float
    min_lag_hr: float
    max_lag_hr: float
    n_eval: int
    alpha_opt: float
    sig_var0: float
    sig_var_after: float
    tot_var0: float
    tot_var_after: float
    frac_sig_var_reduced: float
    frac_tot_var_reduced: float


def _enumerate_lag_pairs(
    t_hr: np.ndarray,
    lo_hr: float,
    hi_hr: float,
    max_pairs: int,
    long_lag_anchor_cap: int = 1500,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted index pairs `(ii, jj)` with `lo_hr <= t[jj] - t[ii] < hi_hr`."""
    n = len(t_hr)
    if hi_hr <= 720.0:
        starts = np.arange(n, dtype=np.int64)
    else:
        step = max(1, n // long_lag_anchor_cap)
        starts = np.arange(0, n, step, dtype=np.int64)

    j_lo = np.maximum(np.searchsorted(t_hr, t_hr[starts] + lo_hr, side="left"), starts + 1)
    j_hi = np.searchsorted(t_hr, t_hr[starts] + hi_hr, side="left")
    counts = np.maximum(j_hi - j_lo, 0)
    tot = int(counts.sum())
    if tot == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if tot > max_pairs:
        keep = max(1, int(len(starts) * (max_pairs / tot)))
        sel = np.linspace(0, len(starts) - 1, keep, dtype=np.int64)
        starts, j_lo, counts = starts[sel], j_lo[sel], counts[sel]
        tot = int(counts.sum())

    ii = np.repeat(starts, counts)
    offsets = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    jj = np.repeat(j_lo, counts) + offsets
    return ii, jj


def _block_bootstrap_corr(
    prod: np.ndarray,
    va_i: np.ndarray,
    va_j: np.ndarray,
    blocks: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, int]:
    """Block-bootstrap standard error of `sum(prod) / sqrt(sum(va_i) * sum(va_j))`."""
    _, inv = np.unique(blocks, return_inverse=True)
    n_blocks = int(inv.max()) + 1 if len(inv) else 0
    if n_blocks < 5 or n_boot <= 1:
        return float("nan"), n_blocks

    bp = np.bincount(inv, weights=prod, minlength=n_blocks)
    bvi = np.bincount(inv, weights=va_i, minlength=n_blocks)
    bvj = np.bincount(inv, weights=va_j, minlength=n_blocks)
    boots = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        w = np.bincount(rng.integers(0, n_blocks, size=n_blocks), minlength=n_blocks).astype(
            np.float64
        )
        d_i = float(np.dot(w, bvi))
        d_j = float(np.dot(w, bvj))
        if d_i <= 0.0 or d_j <= 0.0:
            boots[r] = np.nan
        else:
            boots[r] = float(np.dot(w, bp)) / np.sqrt(d_i * d_j)
    valid_boots = boots[np.isfinite(boots)]
    if len(valid_boots) < 5:
        return float("nan"), n_blocks
    return float(np.std(valid_boots, ddof=1)), n_blocks


def split_half_temporal_acf(
    values_a: np.ndarray,
    values_b: np.ndarray,
    mjd: np.ndarray,
    *,
    lag_edges_hr: np.ndarray | tuple[float, ...] = DEFAULT_LAG_EDGES_HR,
    night_ids: np.ndarray | None = None,
    pair_mask_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    n_boot: int = 100,
    max_pairs_per_bin: int = 500_000,
    seed: int = 0,
) -> TemporalAcfResult:
    """Measure noise-free split-half temporal autocorrelation `C(Delta t)`.

    Uses two independent per-exposure star halves `(values_a, values_b)` so
    single-exposure measurement noise cancels in both the lag-0 variance
    `<a * b>` and the lag-`Delta t` cross-covariance `0.5 * <a_i b_j + b_i a_j>`.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    t = np.asarray(mjd, dtype=np.float64)
    edges = np.asarray(lag_edges_hr, dtype=np.float64)
    if night_ids is None:
        nights = np.floor(t).astype(np.int64)
    else:
        nights = np.asarray(night_ids, dtype=np.int64)

    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(t)
    idx = np.where(ok)[0]
    idx = idx[np.argsort(t[idx], kind="stable")]
    t_hr = (t[idx] - t[idx[0]]) * 24.0
    a_s = a[idx] - 0.5 * (np.mean(a[idx]) + np.mean(b[idx]))
    b_s = b[idx] - 0.5 * (np.mean(a[idx]) + np.mean(b[idx]))
    ni_s = nights[idx]

    var0 = float(np.mean(a_s * b_s))
    tot_var = float(0.5 * (np.mean(a_s**2) + np.mean(b_s**2)))
    signal_frac = var0 / tot_var if tot_var > 0 else float("nan")

    nbins = len(edges) - 1
    dt_med = np.full(nbins, np.nan)
    corr = np.full(nbins, np.nan)
    se = np.full(nbins, np.nan)
    cov = np.full(nbins, np.nan)
    n_pairs = np.zeros(nbins, dtype=np.int64)
    n_blocks = np.zeros(nbins, dtype=np.int64)
    rng = np.random.default_rng(seed)

    for k in range(nbins):
        ii, jj = _enumerate_lag_pairs(t_hr, edges[k], edges[k + 1], max_pairs_per_bin)
        if pair_mask_fn is not None and len(ii) > 0:
            pm = np.asarray(pair_mask_fn(idx[ii], idx[jj]), dtype=bool)
            ii, jj = ii[pm], jj[pm]
        n_pairs[k] = len(ii)
        if len(ii) < 20:
            continue

        prod = 0.5 * (a_s[ii] * b_s[jj] + b_s[ii] * a_s[jj])
        va_i = a_s[ii] * b_s[ii]
        va_j = a_s[jj] * b_s[jj]
        cov[k] = float(np.mean(prod))
        vi_m = float(np.mean(va_i))
        vj_m = float(np.mean(va_j))
        corr[k] = cov[k] / np.sqrt(vi_m * vj_m) if (vi_m > 0.0 and vj_m > 0.0) else np.nan
        dt_med[k] = float(np.median(t_hr[jj] - t_hr[ii]))
        se[k], n_blocks[k] = _block_bootstrap_corr(prod, va_i, va_j, ni_s[ii], n_boot, rng)

    return TemporalAcfResult(
        lag_edges_hr=edges,
        dt_med_hr=dt_med,
        corr=corr,
        se=se,
        cov=cov,
        n_pairs=n_pairs,
        n_blocks=n_blocks,
        var0=var0,
        tot_var=tot_var,
        signal_frac=signal_frac,
    )


def split_half_field_temporal_acf(
    field_a: np.ndarray,
    field_b: np.ndarray,
    valid_mask: np.ndarray,
    mjd: np.ndarray,
    *,
    lag_edges_hr: np.ndarray | tuple[float, ...] = DEFAULT_LAG_EDGES_HR,
    night_ids: np.ndarray | None = None,
    min_cell_frac: float = 0.70,
    min_shared_cells: int = 20,
    n_boot: int = 60,
    max_pairs_per_bin: int = 40_000,
    seed: int = 0,
) -> TemporalAcfResult:
    """Noise-free temporal autocorrelation of a 2D focal-plane field `(n_exp, n_cells, [n_comp])`."""
    fa = np.asarray(field_a, dtype=np.float64)
    fb = np.asarray(field_b, dtype=np.float64)
    if fa.ndim == 2:
        fa = fa[:, :, None]
        fb = fb[:, :, None]
    n_exp, n_cells, n_comp = fa.shape
    mask = np.asarray(valid_mask, dtype=bool)
    t = np.asarray(mjd, dtype=np.float64)
    edges = np.asarray(lag_edges_hr, dtype=np.float64)
    nights = np.floor(t).astype(np.int64) if night_ids is None else np.asarray(night_ids, dtype=np.int64)

    ok_exp = (mask.mean(axis=1) >= min_cell_frac) & np.isfinite(t)
    idx = np.where(ok_exp)[0]
    idx = idx[np.argsort(t[idx], kind="stable")]
    t_hr = (t[idx] - t[idx[0]]) * 24.0
    ni_s = nights[idx]

    m_ok = mask[idx].astype(np.float64)
    A = np.where(m_ok[:, :, None] > 0, fa[idx], 0.0).reshape(len(idx), n_cells * n_comp)
    B = np.where(m_ok[:, :, None] > 0, fb[idx], 0.0).reshape(len(idx), n_cells * n_comp)
    n_valid = np.maximum(m_ok.sum(axis=1) * n_comp, 1.0)
    auto = np.sum(A * B, axis=1) / n_valid
    tot = 0.5 * np.sum(A**2 + B**2, axis=1) / n_valid
    var0 = float(np.mean(auto))
    tot_var = float(np.mean(tot))
    signal_frac = var0 / tot_var if tot_var > 0 else float("nan")

    nbins = len(edges) - 1
    dt_med = np.full(nbins, np.nan)
    corr = np.full(nbins, np.nan)
    se = np.full(nbins, np.nan)
    cov = np.full(nbins, np.nan)
    n_pairs = np.zeros(nbins, dtype=np.int64)
    n_blocks = np.zeros(nbins, dtype=np.int64)
    rng = np.random.default_rng(seed)

    for k in range(nbins):
        ii, jj = _enumerate_lag_pairs(t_hr, edges[k], edges[k + 1], max_pairs_per_bin, 800)
        if len(ii) == 0:
            continue
        n_shared = np.sum(m_ok[ii] * m_ok[jj], axis=1)
        keep = n_shared >= min_shared_cells
        ii, jj, n_shared = ii[keep], jj[keep], n_shared[keep]
        n_pairs[k] = len(ii)
        if len(ii) < 20:
            continue

        prod = 0.5 * (np.sum(A[ii] * B[jj], axis=1) + np.sum(B[ii] * A[jj], axis=1)) / (
            n_comp * n_shared
        )
        va_i = auto[ii]
        va_j = auto[jj]
        cov[k] = float(np.mean(prod))
        vi_m = float(np.mean(va_i))
        vj_m = float(np.mean(va_j))
        corr[k] = cov[k] / np.sqrt(vi_m * vj_m) if (vi_m > 0.0 and vj_m > 0.0) else np.nan
        dt_med[k] = float(np.median(t_hr[jj] - t_hr[ii]))
        se[k], n_blocks[k] = _block_bootstrap_corr(prod, va_i, va_j, ni_s[ii], n_boot, rng)

    return TemporalAcfResult(
        lag_edges_hr=edges,
        dt_med_hr=dt_med,
        corr=corr,
        se=se,
        cov=cov,
        n_pairs=n_pairs,
        n_blocks=n_blocks,
        var0=var0,
        tot_var=tot_var,
        signal_frac=signal_frac,
    )


def condition_on_metadata(
    values_a: np.ndarray,
    values_b: np.ndarray,
    design_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Cross-half OLS conditioning on observing metadata (zero in-sample noise bias).

    Fits linear regression weights on `values_a` to subtract from `values_b`, and
    weights on `values_b` to subtract from `values_a`. Returns `(res_a, res_b, valid_mask, r2_nf)`.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    X_in = np.asarray(design_matrix, dtype=np.float64)
    if X_in.ndim == 1:
        X_in = X_in[:, None]

    ok = np.isfinite(a) & np.isfinite(b) & np.all(np.isfinite(X_in), axis=1)
    if ok.sum() < X_in.shape[1] + 5:
        return np.full_like(a, np.nan), np.full_like(b, np.nan), ok, float("nan")

    X = X_in[ok]
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-12)
    Xn = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    ca = np.linalg.lstsq(Xn, a[ok], rcond=None)[0]
    cb = np.linalg.lstsq(Xn, b[ok], rcond=None)[0]

    res_a = np.full_like(a, np.nan)
    res_b = np.full_like(b, np.nan)
    res_a[ok] = a[ok] - Xn @ cb
    res_b[ok] = b[ok] - Xn @ ca

    a0 = a[ok] - 0.5 * (np.mean(a[ok]) + np.mean(b[ok]))
    b0 = b[ok] - 0.5 * (np.mean(a[ok]) + np.mean(b[ok]))
    var_tot = float(np.mean(a0 * b0))
    var_res = float(np.mean(res_a[ok] * res_b[ok]))
    r2_nf = float(1.0 - var_res / var_tot) if var_tot > 0 else float("nan")
    return res_a, res_b, ok, r2_nf


def causal_temporal_prior(
    field_a: np.ndarray,
    field_b: np.ndarray,
    valid_mask: np.ndarray,
    mjd: np.ndarray,
    *,
    tau_hr: float,
    min_lag_hr: float = 0.0,
    max_lag_hr: float | None = None,
    min_cell_frac: float = 0.70,
    eval_stride: int = 1,
) -> CausalPriorResult:
    """Evaluate a strictly causal exponential temporal prior on held-out exposures.

    For each target exposure `i`, forms an exponentially weighted average of past
    exposures `j < i` with `min_lag_hr <= t_i - t_j <= max_lag_hr`. Optimal scalar
    shrinkage `alpha_opt` is fit on odd-indexed targets and scored on even-indexed
    targets so both noise-free and total variance reductions are strictly out-of-sample.
    """
    fa = np.asarray(field_a, dtype=np.float64)
    fb = np.asarray(field_b, dtype=np.float64)
    if fa.ndim == 2:
        fa = fa[:, :, None]
        fb = fb[:, :, None]
    mask = np.asarray(valid_mask, dtype=bool)
    t = np.asarray(mjd, dtype=np.float64)
    if max_lag_hr is None:
        max_lag_hr = 5.0 * tau_hr

    ok_exp = (mask.mean(axis=1) >= min_cell_frac) & np.isfinite(t)
    idx = np.where(ok_exp)[0]
    idx = idx[np.argsort(t[idx], kind="stable")]
    t_hr = (t[idx] - t[idx[0]]) * 24.0
    m_ok = mask[idx].astype(np.float64)
    A = np.where(m_ok[:, :, None] > 0, fa[idx], 0.0)
    B = np.where(m_ok[:, :, None] > 0, fb[idx], 0.0)
    X_past = 0.5 * (A + B)

    eval_idx = np.arange(1, len(idx), max(1, eval_stride))
    preds = np.zeros((len(eval_idx), A.shape[1], A.shape[2]), dtype=np.float64)
    has_pred = np.zeros(len(eval_idx), dtype=bool)

    for k, i in enumerate(eval_idx):
        j_lo = int(np.searchsorted(t_hr[:i], t_hr[i] - max_lag_hr, side="left"))
        j_hi = int(np.searchsorted(t_hr[:i], t_hr[i] - min_lag_hr, side="right"))
        if j_hi <= j_lo:
            continue
        js = np.arange(j_lo, j_hi)
        w = np.exp(-(t_hr[i] - t_hr[js]) / tau_hr)
        w_cell = w[:, None] * m_ok[js]
        w_sum = w_cell.sum(axis=0)
        if (w_sum > 0).mean() < min_cell_frac:
            continue
        preds[k] = np.einsum("jc,jcd->cd", w_cell, X_past[js]) / np.maximum(w_sum, 1e-12)[:, None]
        has_pred[k] = True

    sel = eval_idx[has_pred]
    if len(sel) < 4:
        return CausalPriorResult(
            tau_hr=tau_hr,
            min_lag_hr=min_lag_hr,
            max_lag_hr=max_lag_hr,
            n_eval=int(len(sel)),
            alpha_opt=float("nan"),
            sig_var0=float("nan"),
            sig_var_after=float("nan"),
            tot_var0=float("nan"),
            tot_var_after=float("nan"),
            frac_sig_var_reduced=float("nan"),
            frac_tot_var_reduced=float("nan"),
        )

    P = preds[has_pred]
    Ai, Bi, Mi = A[sel], B[sel], m_ok[sel][:, :, None]
    odd = np.arange(len(sel)) % 2 == 1
    even = ~odd

    num_fit = float(np.sum(0.5 * (Ai[odd] + Bi[odd]) * P[odd] * Mi[odd]))
    den_fit = float(np.sum((P[odd] ** 2) * Mi[odd]))
    alpha = float(np.clip(num_fit / max(den_fit, 1e-30), 0.0, 1.5))

    w_tot = float(np.sum(Mi[even]) * A.shape[2])
    sig_var0 = float(np.sum(Ai[even] * Bi[even] * Mi[even]) / w_tot)
    sig_var_after = float(
        np.sum((Ai[even] - alpha * P[even]) * (Bi[even] - alpha * P[even]) * Mi[even]) / w_tot
    )
    tot_var0 = float(np.sum(0.5 * (Ai[even] ** 2 + Bi[even] ** 2) * Mi[even]) / w_tot)
    tot_var_after = float(
        np.sum(
            0.5 * ((Ai[even] - alpha * P[even]) ** 2 + (Bi[even] - alpha * P[even]) ** 2) * Mi[even]
        )
        / w_tot
    )
    return CausalPriorResult(
        tau_hr=tau_hr,
        min_lag_hr=min_lag_hr,
        max_lag_hr=max_lag_hr,
        n_eval=int(len(sel)),
        alpha_opt=alpha,
        sig_var0=sig_var0,
        sig_var_after=sig_var_after,
        tot_var0=tot_var0,
        tot_var_after=tot_var_after,
        frac_sig_var_reduced=float(1.0 - sig_var_after / sig_var0) if sig_var0 > 0 else float("nan"),
        frac_tot_var_reduced=float(1.0 - tot_var_after / tot_var0) if tot_var0 > 0 else float("nan"),
    )
