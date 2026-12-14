"""Per-size-half metacalibration shear & selection-response estimator.

When a metacalibration catalogue is split by a measured size quantity (such as `T / T_PSF`
or physical half-light radius `R_e(z)`), the interior split boundary sits near the peak of
the galaxy size distribution. Because measured size responds to applied shear
(`dT/dg != 0`), galaxies cross the split boundary asymmetrically between `1p` and `1m`,
creating large, opposite-sign selection responses `R_S` in the small and large halves.
Omitting `R_S` (or substituting the global `R_S`, where the interior boundary cancels)
biases `m_large - m_small` by ~10-25%.

This module provides plain NumPy functions to compute exact per-size-half metacal
responses (`R_gamma`, `R_S`, `R_tot = R_gamma + R_S`), decompose outer vs interior-split
selection responses, and evaluate paired-shear multiplicative bias `m_small`, `m_large`,
and `Delta m = m_large - m_small`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "MetacalHalfResponse",
    "PairedSizeSplitResult",
    "calibrate_paired_size_split",
    "compute_metacal_response",
    "decompose_size_split_selection_response",
]


@dataclass(frozen=True)
class MetacalHalfResponse:
    """Metacal shear and selection response for one selected subset."""

    n_sel: int
    w_sum: float
    mean_e1: float
    mean_e2: float
    R_gamma_11: float
    R_gamma_22: float
    R_S_11: float
    R_S_22: float
    R_tot_11: float
    R_tot_22: float


@dataclass(frozen=True)
class PairedSizeSplitResult:
    """Multiplicative shear calibration bias `m` and `Delta m` across estimators."""

    m_small: float
    m_small_err: float
    m_large: float
    m_large_err: float
    delta_m: float
    delta_m_err: float
    R_small: float
    R_large: float


def _wmean(values: np.ndarray, mask: np.ndarray, weights: np.ndarray | None) -> tuple[float, float]:
    sel = np.asarray(mask, dtype=bool)
    if not np.any(sel):
        return float("nan"), 0.0
    v = np.asarray(values, dtype=np.float64)[sel]
    if weights is None:
        return float(np.mean(v)), float(v.size)
    w = np.asarray(weights, dtype=np.float64)[sel]
    ws = float(np.sum(w))
    if ws <= 0.0:
        return float("nan"), 0.0
    return float(np.sum(w * v) / ws), ws


def compute_metacal_response(
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e1_1m: np.ndarray,
    e2_2p: np.ndarray,
    e2_2m: np.ndarray,
    sel_ns: np.ndarray,
    sel_1p: np.ndarray,
    sel_1m: np.ndarray,
    sel_2p: np.ndarray,
    sel_2m: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    dg: float = 0.01,
) -> MetacalHalfResponse:
    """Compute exact metacal `R_gamma`, `R_S`, and `R_tot = R_gamma + R_S` for a selection mask.

    `sel_1p`, `sel_1m`, `sel_2p`, `sel_2m` MUST evaluate the complete selection — including
    both outer quality/size/SNR cuts AND any interior size-split cut (`T/T_PSF <= T_split`
    or `> T_split`) — on the correspondingly sheared metacal images.
    """
    step = 2.0 * float(dg)
    m_ns = np.asarray(sel_ns, dtype=bool)
    e1_mean, w_sum = _wmean(e1_ns, m_ns, weights)
    e2_mean, _ = _wmean(e2_ns, m_ns, weights)

    r_g11, _ = _wmean((np.asarray(e1_1p) - np.asarray(e1_1m)) / step, m_ns, weights)
    r_g22, _ = _wmean((np.asarray(e2_2p) - np.asarray(e2_2m)) / step, m_ns, weights)

    e1_s1p, _ = _wmean(e1_ns, sel_1p, weights)
    e1_s1m, _ = _wmean(e1_ns, sel_1m, weights)
    r_s11 = (e1_s1p - e1_s1m) / step

    e2_s2p, _ = _wmean(e2_ns, sel_2p, weights)
    e2_s2m, _ = _wmean(e2_ns, sel_2m, weights)
    r_s22 = (e2_s2p - e2_s2m) / step

    return MetacalHalfResponse(
        n_sel=int(np.sum(m_ns)),
        w_sum=w_sum,
        mean_e1=e1_mean,
        mean_e2=e2_mean,
        R_gamma_11=float(r_g11),
        R_gamma_22=float(r_g22),
        R_S_11=float(r_s11),
        R_S_22=float(r_s22),
        R_tot_11=float(r_g11 + r_s11),
        R_tot_22=float(r_g22 + r_s22),
    )


def decompose_size_split_selection_response(
    e1_ns: np.ndarray,
    outer_ns: np.ndarray,
    outer_1p: np.ndarray,
    outer_1m: np.ndarray,
    split_ns: np.ndarray,
    split_1p: np.ndarray,
    split_1m: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    dg: float = 0.01,
) -> dict[str, float]:
    """Decompose `R_S_11` into outer-cut (`S/N`, `T_min`) vs interior size-split boundary terms.

    - `R_S_full`: both `outer` and `split` evaluated on `1p`/`1m`
    - `R_S_outer_only`: `outer` on `1p`/`1m`, `split` held at `noshear`
    - `R_S_split_only`: `outer` held at `noshear`, `split` evaluated on `1p`/`1m`
    """
    step = 2.0 * float(dg)
    o_ns = np.asarray(outer_ns, dtype=bool)
    o_1p = np.asarray(outer_1p, dtype=bool)
    o_1m = np.asarray(outer_1m, dtype=bool)
    s_ns = np.asarray(split_ns, dtype=bool)
    s_1p = np.asarray(split_1p, dtype=bool)
    s_1m = np.asarray(split_1m, dtype=bool)

    r_full = (_wmean(e1_ns, o_1p & s_1p, weights)[0] - _wmean(e1_ns, o_1m & s_1m, weights)[0]) / step
    r_outer = (_wmean(e1_ns, o_1p & s_ns, weights)[0] - _wmean(e1_ns, o_1m & s_ns, weights)[0]) / step
    r_split = (_wmean(e1_ns, o_ns & s_1p, weights)[0] - _wmean(e1_ns, o_ns & s_1m, weights)[0]) / step
    return {
        "R_S_full": float(r_full),
        "R_S_outer_only": float(r_outer),
        "R_S_split_only": float(r_split),
        "R_S_cross_term": float(r_full - r_outer - r_split),
    }


def calibrate_paired_size_split(
    pos: dict[str, np.ndarray],
    neg: dict[str, np.ndarray],
    *,
    g_true: float = 0.02,
    dg: float = 0.01,
    n_jackknife: int = 20,
    response_mode: str = "per_half_full",
) -> PairedSizeSplitResult:
    """Measure `m_small`, `m_large`, and `Delta m = m_large - m_small` on paired `(+g, -g)` sims.

    `pos` and `neg` are dicts with keys:
    `e1_ns, e2_ns, e1_1p, e1_1m, e2_2p, e2_2m, outer_ns, outer_1p, outer_1m, outer_2p, outer_2m,
    small_ns, small_1p, small_1m, small_2p, small_2m` (optional `weights`, `pair_id`).

    `response_mode` is one of:
    - `"R_gamma_only"`: per-half `R_gamma` only (omits `R_S` entirely)
    - `"global_Rs"`: per-half `R_gamma` + global `R_S` (interior split boundary cancels in global `R_S`)
    - `"per_half_full"`: exact per-half `R_gamma + R_S` (includes interior size-split boundary `R_S`)
    """
    if response_mode not in ("R_gamma_only", "global_Rs", "per_half_full"):
        raise ValueError(f"Unknown response_mode={response_mode!r}")

    def _eval_subset(idx_mask: np.ndarray) -> tuple[float, float, float, float]:
        def _resp(d: dict[str, np.ndarray], which: str) -> MetacalHalfResponse:
            o_ns = np.asarray(d["outer_ns"], dtype=bool) & idx_mask
            o_1p = np.asarray(d["outer_1p"], dtype=bool) & idx_mask
            o_1m = np.asarray(d["outer_1m"], dtype=bool) & idx_mask
            o_2p = np.asarray(d["outer_2p"], dtype=bool) & idx_mask
            o_2m = np.asarray(d["outer_2m"], dtype=bool) & idx_mask
            if which == "all":
                s_ns, s_1p, s_1m, s_2p, s_2m = o_ns, o_1p, o_1m, o_2p, o_2m
            elif which == "small":
                s_ns = o_ns & np.asarray(d["small_ns"], dtype=bool)
                s_1p = o_1p & np.asarray(d["small_1p"], dtype=bool)
                s_1m = o_1m & np.asarray(d["small_1m"], dtype=bool)
                s_2p = o_2p & np.asarray(d["small_2p"], dtype=bool)
                s_2m = o_2m & np.asarray(d["small_2m"], dtype=bool)
            else:
                s_ns = o_ns & (~np.asarray(d["small_ns"], dtype=bool))
                s_1p = o_1p & (~np.asarray(d["small_1p"], dtype=bool))
                s_1m = o_1m & (~np.asarray(d["small_1m"], dtype=bool))
                s_2p = o_2p & (~np.asarray(d["small_2p"], dtype=bool))
                s_2m = o_2m & (~np.asarray(d["small_2m"], dtype=bool))
            return compute_metacal_response(
                d["e1_ns"], d["e2_ns"], d["e1_1p"], d["e1_1m"], d["e2_2p"], d["e2_2m"],
                s_ns, s_1p, s_1m, s_2p, s_2m,
                weights=d.get("weights"),
                dg=dg,
            )

        rp_all, rn_all = _resp(pos, "all"), _resp(neg, "all")
        r_s_glob = 0.5 * (rp_all.R_S_11 + rn_all.R_S_11)

        out = {}
        for half in ("small", "large"):
            rp, rn = _resp(pos, half), _resp(neg, half)
            if response_mode == "R_gamma_only":
                r_eff = 0.5 * (rp.R_gamma_11 + rn.R_gamma_11)
            elif response_mode == "global_Rs":
                r_eff = 0.5 * (rp.R_gamma_11 + rn.R_gamma_11) + r_s_glob
            else:
                r_eff = 0.5 * (rp.R_tot_11 + rn.R_tot_11)
            g_est = (rp.mean_e1 - rn.mean_e1) / (2.0 * r_eff)
            out[half] = (g_est / float(g_true) - 1.0, r_eff)
        return out["small"][0], out["large"][0], out["small"][1], out["large"][1]

    n_obj = len(pos["e1_ns"])
    all_mask = np.ones(n_obj, dtype=bool)
    m_sm, m_lg, r_sm, r_lg = _eval_subset(all_mask)

    pair_id = np.asarray(pos.get("pair_id", np.arange(n_obj)), dtype=np.int64)
    uniq_pairs = np.unique(pair_id)
    n_jk = min(int(n_jackknife), len(uniq_pairs))
    if n_jk >= 3:
        jk_bins = np.array_split(uniq_pairs, n_jk)
        jk_sm, jk_lg, jk_dm = [], [], []
        for grp in jk_bins:
            keep = ~np.isin(pair_id, grp)
            s_i, l_i, _, _ = _eval_subset(keep)
            jk_sm.append(s_i)
            jk_lg.append(l_i)
            jk_dm.append(l_i - s_i)
        jk_sm_a = np.asarray(jk_sm)
        jk_lg_a = np.asarray(jk_lg)
        jk_dm_a = np.asarray(jk_dm)
        fac = (n_jk - 1.0) / n_jk
        err_sm = float(np.sqrt(fac * np.sum((jk_sm_a - np.mean(jk_sm_a)) ** 2)))
        err_lg = float(np.sqrt(fac * np.sum((jk_lg_a - np.mean(jk_lg_a)) ** 2)))
        err_dm = float(np.sqrt(fac * np.sum((jk_dm_a - np.mean(jk_dm_a)) ** 2)))
    else:
        err_sm = err_lg = err_dm = float("nan")

    return PairedSizeSplitResult(
        m_small=float(m_sm),
        m_small_err=err_sm,
        m_large=float(m_lg),
        m_large_err=err_lg,
        delta_m=float(m_lg - m_sm),
        delta_m_err=err_dm,
        R_small=float(r_sm),
        R_large=float(r_lg),
    )
