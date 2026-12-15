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
    "GenshearSizeSplitResult",
    "MetacalHalfResponse",
    "PairedSizeSplitResult",
    "SmoothSizeSplitSpec",
    "calibrate_genshear_paired_size_split",
    "calibrate_paired_size_split",
    "compute_metacal_response",
    "decompose_size_split_selection_response",
    "evaluate_smooth_size_split_weights",
    "smooth_window_weight",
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


@dataclass(frozen=True)
class SmoothSizeSplitSpec:
    """Drop-in smooth Stein size-split window specification for `genshear` and `sp_validation`.

    Mirrors ``genshear.selection.Selection``:
    ``w(snr, T/T_psf) = W(ln snr; ln snr_min, ln snr_max, delta_snr)
                      * W(ln T/T_psf; ln size_lo, ln size_hi, delta_size)``
    with ``W(x; a, b, d) = sigmoid((x - a) / d) * sigmoid((b - x) / d)``.
    Because ``w`` is C-infinity, Stein's lemma automatically calibrates the interior
    size-split boundary selection response without opposite-sign hard-cut boundary bias.
    """

    t_min: float = 0.707
    t_split: float = 1.74
    t_max: float = 9.0
    snr_min: float = 10.0
    snr_max: float = 500.0
    delta_size: float = 0.075
    delta_snr: float = 0.075
    estimator: str = "moments"
    band: str = "cfis_megacam_r"
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "t_min": float(self.t_min),
            "t_split": float(self.t_split),
            "t_max": float(self.t_max),
            "snr_min": float(self.snr_min),
            "snr_max": float(self.snr_max),
            "delta_size": float(self.delta_size),
            "delta_snr": float(self.delta_snr),
            "estimator": str(self.estimator),
            "band": str(self.band),
            "window_formula": (
                "w = sigmoid((ln(snr)-ln(snr_min))/delta_snr) * sigmoid((ln(snr_max)-ln(snr))/delta_snr) "
                "* sigmoid((ln(T/T_psf)-ln(size_lo))/delta_size) * sigmoid((ln(size_hi)-ln(T/T_psf))/delta_size)"
            ),
            "halves": {
                "all": {"snr": [float(self.snr_min), float(self.snr_max)], "size": [float(self.t_min), float(self.t_max)], "delta": float(self.delta_size)},
                "small": {"snr": [float(self.snr_min), float(self.snr_max)], "size": [float(self.t_min), float(self.t_split)], "delta": float(self.delta_size)},
                "large": {"snr": [float(self.snr_min), float(self.snr_max)], "size": [float(self.t_split), float(self.t_max)], "delta": float(self.delta_size)},
            },
            "notes": str(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> SmoothSizeSplitSpec:
        return cls(
            t_min=float(data["t_min"]),
            t_split=float(data["t_split"]),
            t_max=float(data["t_max"]),
            snr_min=float(data["snr_min"]),
            snr_max=float(data["snr_max"]),
            delta_size=float(data["delta_size"]),
            delta_snr=float(data["delta_snr"]),
            estimator=str(data.get("estimator", "moments")),
            band=str(data.get("band", "cfis_megacam_r")),
            notes=str(data.get("notes", "")),
        )


@dataclass(frozen=True)
class GenshearSizeSplitResult:
    """Paired-shear multiplicative (`m`) and additive (`c1`, `c2`) calibration for `genshear` size-split."""

    m_all: float
    m_all_err: float
    m_small: float
    m_small_err: float
    m_large: float
    m_large_err: float
    delta_m: float
    delta_m_err: float
    c1_small: float
    c1_small_err: float
    c1_large: float
    c1_large_err: float
    delta_c1: float
    delta_c1_err: float
    c2_small: float
    c2_small_err: float
    c2_large: float
    c2_large_err: float
    R_eff_small: float
    R_eff_large: float
    w_sum_small: float
    w_sum_large: float


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zc))


def smooth_window_weight(
    x: np.ndarray,
    lo: float,
    hi: float,
    delta: float = 0.075,
) -> np.ndarray:
    """Smooth log-space top-hat window ``sigmoid((ln x - ln lo)/delta) * sigmoid((ln hi - ln x)/delta)``."""
    if lo <= 0.0 or hi <= lo or delta <= 0.0:
        raise ValueError(f"Require 0 < lo < hi and delta > 0; got lo={lo}, hi={hi}, delta={delta}")
    xa = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(xa, dtype=np.float64)
    pos = np.isfinite(xa) & (xa > 0.0)
    lx = np.log(xa[pos])
    out[pos] = _sigmoid((lx - np.log(lo)) / float(delta)) * _sigmoid((np.log(hi) - lx) / float(delta))
    return out


def evaluate_smooth_size_split_weights(
    snr: np.ndarray,
    size_ratio: np.ndarray,
    spec: SmoothSizeSplitSpec,
) -> dict[str, np.ndarray]:
    """Evaluate smooth Stein selection weights for ``all``, ``small``, and ``large`` size halves."""
    w_snr = smooth_window_weight(snr, spec.snr_min, spec.snr_max, spec.delta_snr)
    return {
        "all": w_snr * smooth_window_weight(size_ratio, spec.t_min, spec.t_max, spec.delta_size),
        "small": w_snr * smooth_window_weight(size_ratio, spec.t_min, spec.t_split, spec.delta_size),
        "large": w_snr * smooth_window_weight(size_ratio, spec.t_split, spec.t_max, spec.delta_size),
    }


def calibrate_genshear_paired_size_split(
    gs_pos: dict[str, dict[str, np.ndarray]],
    gs_neg: dict[str, dict[str, np.ndarray]],
    pair_id: np.ndarray,
    *,
    g_true: float = 0.02,
    n_jackknife: int = 20,
) -> GenshearSizeSplitResult:
    """Calibrate `genshear` smooth size-split `m`, `Delta m`, and additive `c1`/`c2` with pair jackknife.

    ``gs_pos`` and ``gs_neg`` map ``{"all", "small", "large"}`` to dicts containing
    ``e1, w, Rw11, flags`` (and optionally ``e2, Rw22`` for additive ``c2``).
    For paired ``(+g_true, -g_true)`` shear along component 1:
    - ``m = (g1_pos - g1_neg) / (2 * g_true) - 1``
    - ``c1 = 0.5 * (g1_pos + g1_neg)``
    - ``c2 = 0.5 * (g2_pos + g2_neg)``
    """
    pid = np.asarray(pair_id, dtype=np.int64)
    n_obj = len(pid)
    all_mask = np.ones(n_obj, dtype=bool)

    def _eval_half(gp: dict[str, np.ndarray], gn: dict[str, np.ndarray], mask: np.ndarray) -> tuple[float, float, float, float, float]:
        ok_p = (np.asarray(gp["flags"]) == 0) & np.isfinite(gp["e1"]) & np.isfinite(gp["Rw11"]) & np.isfinite(gp["w"]) & mask
        ok_n = (np.asarray(gn["flags"]) == 0) & np.isfinite(gn["e1"]) & np.isfinite(gn["Rw11"]) & np.isfinite(gn["w"]) & mask
        wp = np.asarray(gp["w"], dtype=np.float64)[ok_p]
        wn = np.asarray(gn["w"], dtype=np.float64)[ok_n]
        den_p = float(np.sum(np.asarray(gp["Rw11"], dtype=np.float64)[ok_p]))
        den_n = float(np.sum(np.asarray(gn["Rw11"], dtype=np.float64)[ok_n]))
        if den_p == 0.0 or den_n == 0.0:
            return (float("nan"),) * 5
        g1_p = float(np.sum(wp * np.asarray(gp["e1"], dtype=np.float64)[ok_p])) / den_p
        g1_n = float(np.sum(wn * np.asarray(gn["e1"], dtype=np.float64)[ok_n])) / den_n
        m_val = (g1_p - g1_n) / (2.0 * float(g_true)) - 1.0
        c1_val = 0.5 * (g1_p + g1_n)
        if "e2" in gp and "Rw22" in gp and "e2" in gn and "Rw22" in gn:
            ok2_p = ok_p & np.isfinite(gp["e2"]) & np.isfinite(gp["Rw22"])
            ok2_n = ok_n & np.isfinite(gn["e2"]) & np.isfinite(gn["Rw22"])
            den2_p = float(np.sum(np.asarray(gp["Rw22"], dtype=np.float64)[ok2_p]))
            den2_n = float(np.sum(np.asarray(gn["Rw22"], dtype=np.float64)[ok2_n]))
            if den2_p != 0.0 and den2_n != 0.0:
                g2_p = float(np.sum(np.asarray(gp["w"], dtype=np.float64)[ok2_p] * np.asarray(gp["e2"], dtype=np.float64)[ok2_p])) / den2_p
                g2_n = float(np.sum(np.asarray(gn["w"], dtype=np.float64)[ok2_n] * np.asarray(gn["e2"], dtype=np.float64)[ok2_n])) / den2_n
                c2_val = 0.5 * (g2_p + g2_n)
            else:
                c2_val = float("nan")
        else:
            c2_val = float("nan")
        w_tot = 0.5 * (float(np.sum(wp)) + float(np.sum(wn)))
        r_eff = 0.5 * (den_p / max(float(np.sum(wp)), 1e-12) + den_n / max(float(np.sum(wn)), 1e-12))
        return m_val, c1_val, c2_val, r_eff, w_tot

    m_all, _, _, _, _ = _eval_half(gs_pos["all"], gs_neg["all"], all_mask)
    m_sm, c1_sm, c2_sm, r_sm, w_sm = _eval_half(gs_pos["small"], gs_neg["small"], all_mask)
    m_lg, c1_lg, c2_lg, r_lg, w_lg = _eval_half(gs_pos["large"], gs_neg["large"], all_mask)

    uniq_pairs = np.unique(pid)
    n_jk = min(int(n_jackknife), len(uniq_pairs))
    if n_jk >= 3:
        jk_bins = np.array_split(uniq_pairs, n_jk)
        cols: dict[str, list[float]] = {k: [] for k in ("m_all", "m_sm", "m_lg", "dm", "c1_sm", "c1_lg", "dc1", "c2_sm", "c2_lg")}
        for grp in jk_bins:
            keep = ~np.isin(pid, grp)
            ma, _, _, _, _ = _eval_half(gs_pos["all"], gs_neg["all"], keep)
            ms, c1s, c2s, _, _ = _eval_half(gs_pos["small"], gs_neg["small"], keep)
            ml, c1l, c2l, _, _ = _eval_half(gs_pos["large"], gs_neg["large"], keep)
            cols["m_all"].append(ma)
            cols["m_sm"].append(ms)
            cols["m_lg"].append(ml)
            cols["dm"].append(ml - ms)
            cols["c1_sm"].append(c1s)
            cols["c1_lg"].append(c1l)
            cols["dc1"].append(c1l - c1s)
            cols["c2_sm"].append(c2s)
            cols["c2_lg"].append(c2l)
        fac = (n_jk - 1.0) / n_jk
        errs = {
            k: float(np.sqrt(fac * np.sum((np.asarray(v) - np.mean(v)) ** 2)))
            for k, v in cols.items()
        }
    else:
        errs = {k: float("nan") for k in ("m_all", "m_sm", "m_lg", "dm", "c1_sm", "c1_lg", "dc1", "c2_sm", "c2_lg")}

    return GenshearSizeSplitResult(
        m_all=float(m_all),
        m_all_err=errs["m_all"],
        m_small=float(m_sm),
        m_small_err=errs["m_sm"],
        m_large=float(m_lg),
        m_large_err=errs["m_lg"],
        delta_m=float(m_lg - m_sm),
        delta_m_err=errs["dm"],
        c1_small=float(c1_sm),
        c1_small_err=errs["c1_sm"],
        c1_large=float(c1_lg),
        c1_large_err=errs["c1_lg"],
        delta_c1=float(c1_lg - c1_sm),
        delta_c1_err=errs["dc1"],
        c2_small=float(c2_sm),
        c2_small_err=errs["c2_sm"],
        c2_large=float(c2_lg),
        c2_large_err=errs["c2_lg"],
        R_eff_small=float(r_sm),
        R_eff_large=float(r_lg),
        w_sum_small=float(w_sm),
        w_sum_large=float(w_lg),
    )
