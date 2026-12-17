"""Closure checks licensing an observation emulator against its pixel oracle.

`closure(oracle_table, emulated_table, *, bins=...)` evaluates the six tests
that decide whether a catalogue-level emulator reproduces a pixel oracle:

1. **Completeness** against true magnitude.
2. **Calibration** of the detection probability (ECE, Brier score, ROC AUC,
   reliability bins).
3. **Measured-minus-true residuals**: weighted medians and 16–84% half-widths,
   overall and in bins of true magnitude.
4. **Mean shear response** from weighted regression of measured shapes on true
   shear.
5. **Selected density** against each survey condition in quantile bins.
6. **Angular power spectrum ratio** ``C_ell(emulated) / C_ell(oracle)`` of the
   two selected samples (shot-noise subtracted, flat-sky FFT on small patches
   or HEALPix on large footprints).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import ducc0
import jax.numpy as jnp
from jaxtyping import ArrayLike
import numpy as np

from narcissus.fields import sht

__all__ = ["closure"]

_RESERVED_COLUMNS = frozenset({"ra", "dec", "p_det", "weight", "e1", "e2", "e1_int", "e2_int", "gamma1", "gamma2", "gamma", "kappa"})


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
    """Weighted quantiles of 1D finite `values` with non-negative `weights`."""
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return np.full(len(quantiles), np.nan, dtype=np.float64)
    v = values[ok]
    w = weights[ok]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) - 0.5 * w
    cdf /= float(np.sum(w))
    return np.interp(np.asarray(quantiles, dtype=np.float64), cdf, v)


def _roc_auc(p: np.ndarray, y: np.ndarray) -> float:
    y_b = y > 0.5
    n1 = int(np.sum(y_b))
    n0 = len(y_b) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1, dtype=np.float64)
    return float((ranks[y_b].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _resolve_truth_column(
    name: str,
    truth: Mapping[str, ArrayLike] | None,
    oracle: Mapping[str, ArrayLike],
) -> np.ndarray | None:
    if truth is not None and name in truth:
        return np.asarray(truth[name], dtype=np.float64)
    for key in (f"{name}_true", f"true_{name}"):
        if key in oracle:
            return np.asarray(oracle[key], dtype=np.float64)
    return None


def _resolve_edges(spec: int | Sequence[float] | np.ndarray, x: np.ndarray) -> np.ndarray:
    if isinstance(spec, (int, np.integer)):
        fin = x[np.isfinite(x)]
        lo, hi = float(np.min(fin)), float(np.max(fin))
        if hi <= lo:
            return np.array([lo - 0.5, hi + 0.5], dtype=np.float64)
        return np.linspace(lo, hi, int(spec) + 1)
    return np.asarray(spec, dtype=np.float64)


def _completeness(
    mag_true: np.ndarray,
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    edges: np.ndarray,
) -> dict[str, Any]:
    nb = len(edges) - 1
    idx = np.digitize(mag_true, edges) - 1
    ok = np.isfinite(mag_true) & (idx >= 0) & (idx < nb)
    # Include the upper edge in the last bin.
    at_hi = np.isfinite(mag_true) & (mag_true == edges[-1])
    idx = np.where(at_hi, nb - 1, idx)
    ok |= at_hi

    cnt = np.bincount(idx[ok], minlength=nb)
    ora = np.where(cnt > 0, np.bincount(idx[ok], w_ora[ok], minlength=nb) / np.maximum(cnt, 1), np.nan)
    emu = np.where(cnt > 0, np.bincount(idx[ok], w_emu[ok], minlength=nb) / np.maximum(cnt, 1), np.nan)
    ora_err = np.where(cnt > 0, np.sqrt(np.clip(ora * (1.0 - ora), 0.0, 1.0) / np.maximum(cnt, 1)), np.nan)
    diff = emu - ora
    pop = cnt >= 5 if np.any(cnt >= 5) else cnt > 0
    max_abs = float(np.nanmax(np.abs(diff[pop]))) if np.any(pop) else float("nan")
    return {
        "edges": edges.tolist(),
        "centers": (0.5 * (edges[:-1] + edges[1:])).tolist(),
        "count": cnt.tolist(),
        "oracle": ora.tolist(),
        "oracle_err": ora_err.tolist(),
        "emulated": emu.tolist(),
        "diff": diff.tolist(),
        "max_abs_diff": max_abs,
        "oracle_fraction": float(np.mean(w_ora)),
        "emulated_fraction": float(np.mean(w_emu)),
    }


def _calibration(p_ora: np.ndarray, p_emu: np.ndarray, n_bins: int) -> dict[str, Any]:
    y = (p_ora > 0.5).astype(np.float64)
    p = np.clip(p_emu, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, int(n_bins) - 1)
    cnt = np.bincount(idx, minlength=int(n_bins))
    mean_p = np.where(cnt > 0, np.bincount(idx, p, minlength=int(n_bins)) / np.maximum(cnt, 1), np.nan)
    freq = np.where(cnt > 0, np.bincount(idx, y, minlength=int(n_bins)) / np.maximum(cnt, 1), np.nan)
    valid = cnt > 0
    ece = float(np.sum(cnt[valid] * np.abs(mean_p[valid] - freq[valid])) / np.maximum(np.sum(cnt), 1))
    return {
        "edges": edges.tolist(),
        "mean_p": mean_p.tolist(),
        "frequency": freq.tolist(),
        "count": cnt.tolist(),
        "ece": ece,
        "brier": float(np.mean((p - y) ** 2)),
        "auc": _roc_auc(p, y),
        "mean_predicted": float(np.mean(p)),
        "detected_fraction": float(np.mean(y)),
    }


def _residuals(
    oracle: Mapping[str, ArrayLike],
    emulated: Mapping[str, ArrayLike],
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    truth: Mapping[str, ArrayLike] | None,
    measured_columns: Sequence[str] | None,
    mag_true: np.ndarray | None,
    mag_edges: np.ndarray | None,
) -> dict[str, Any]:
    if measured_columns is None:
        cols = [
            k
            for k in oracle
            if k in emulated
            and k not in _RESERVED_COLUMNS
            and not k.endswith("_true")
            and not k.startswith("true_")
        ]
    else:
        cols = list(measured_columns)

    out: dict[str, Any] = {}
    for col in cols:
        vo = np.asarray(oracle[col], dtype=np.float64)
        ve = np.asarray(emulated[col], dtype=np.float64)
        if vo.ndim != 1 or ve.ndim != 1:
            continue
        t = _resolve_truth_column(col, truth, oracle)
        ro = vo - t if t is not None else vo
        re = ve - t if t is not None else ve
        qo = _weighted_quantiles(ro, w_ora, (0.16, 0.5, 0.84))
        qe = _weighted_quantiles(re, w_emu, (0.16, 0.5, 0.84))
        wo_half = 0.5 * (qo[2] - qo[0])
        we_half = 0.5 * (qe[2] - qe[0])
        entry: dict[str, Any] = {
            "has_truth": t is not None,
            "oracle_median": float(qo[1]),
            "emulated_median": float(qe[1]),
            "median_diff": float(qe[1] - qo[1]),
            "oracle_width": float(wo_half),
            "emulated_width": float(we_half),
            "width_rel_diff": float(we_half / wo_half - 1.0) if np.isfinite(wo_half) and wo_half > 0 else float("nan"),
        }
        if mag_true is not None and mag_edges is not None:
            nb = len(mag_edges) - 1
            idx = np.digitize(mag_true, mag_edges) - 1
            idx = np.where(mag_true == mag_edges[-1], nb - 1, idx)
            om, em, ow, ew = [], [], [], []
            for b in range(nb):
                sel = idx == b
                qob = _weighted_quantiles(ro[sel], w_ora[sel], (0.16, 0.5, 0.84))
                qeb = _weighted_quantiles(re[sel], w_emu[sel], (0.16, 0.5, 0.84))
                om.append(float(qob[1]))
                em.append(float(qeb[1]))
                ow.append(float(0.5 * (qob[2] - qob[0])))
                ew.append(float(0.5 * (qeb[2] - qeb[0])))
            entry["by_mag"] = {
                "edges": mag_edges.tolist(),
                "centers": (0.5 * (mag_edges[:-1] + mag_edges[1:])).tolist(),
                "oracle_median": om,
                "emulated_median": em,
                "oracle_width": ow,
                "emulated_width": ew,
            }
        out[col] = entry
    return out


def _weighted_slope(e: np.ndarray, g: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(e) & np.isfinite(g) & np.isfinite(w) & (w > 0.0)
    if np.sum(ok) < 3:
        return float("nan"), float("nan")
    eo, go, wo = e[ok], g[ok], w[ok]
    wsum = float(np.sum(wo))
    gm = float(np.sum(wo * go) / wsum)
    em = float(np.sum(wo * eo) / wsum)
    dg = go - gm
    de = eo - em
    denom = float(np.sum(wo * dg * dg))
    if denom <= 0.0:
        return float("nan"), float("nan")
    slope = float(np.sum(wo * dg * de) / denom)
    resid = de - slope * dg
    se = float(math.sqrt(np.sum((wo * dg * resid) ** 2)) / denom)
    return slope, se


def _shear_response(
    oracle: Mapping[str, ArrayLike],
    emulated: Mapping[str, ArrayLike],
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    truth: Mapping[str, ArrayLike] | None,
) -> dict[str, Any] | None:
    if not all(k in oracle and k in emulated for k in ("e1", "e2")):
        return None
    g1 = g2 = None
    for src in (truth, oracle):
        if src is None:
            continue
        if "gamma1" in src and "gamma2" in src:
            g1 = np.asarray(src["gamma1"], dtype=np.float64)
            g2 = np.asarray(src["gamma2"], dtype=np.float64)
            break
        if "gamma" in src:
            g = np.asarray(src["gamma"], dtype=np.float64)
            g1, g2 = g[:, 0], g[:, 1]
            break
    if g1 is None or g2 is None:
        return None
    if float(np.nanstd(g1)) == 0.0 and float(np.nanstd(g2)) == 0.0:
        return None

    r1_o, s1_o = _weighted_slope(np.asarray(oracle["e1"], dtype=np.float64), g1, w_ora)
    r2_o, s2_o = _weighted_slope(np.asarray(oracle["e2"], dtype=np.float64), g2, w_ora)
    r1_e, s1_e = _weighted_slope(np.asarray(emulated["e1"], dtype=np.float64), g1, w_emu)
    r2_e, s2_e = _weighted_slope(np.asarray(emulated["e2"], dtype=np.float64), g2, w_emu)

    r_o = 0.5 * (r1_o + r2_o)
    se_o = 0.5 * math.hypot(s1_o, s2_o)
    r_e = 0.5 * (r1_e + r2_e)
    se_e = 0.5 * math.hypot(s1_e, s2_e)
    return {
        "oracle_R": float(r_o),
        "oracle_R_err": float(se_o),
        "emulated_R": float(r_e),
        "emulated_R_err": float(se_e),
        "diff": float(r_e - r_o),
        "oracle_R1": float(r1_o),
        "oracle_R2": float(r2_o),
        "emulated_R1": float(r1_e),
        "emulated_R2": float(r2_e),
    }


def _condition_density(
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    conditions: Mapping[str, ArrayLike] | None,
    oracle: Mapping[str, ArrayLike],
    condition_columns: Sequence[str] | None,
    n_bins: int,
) -> dict[str, Any]:
    cond_map: dict[str, np.ndarray] = {}
    if conditions is not None:
        for k, v in conditions.items():
            arr = np.asarray(v, dtype=np.float64)
            if arr.ndim == 1 and len(arr) == len(w_ora):
                cond_map[k] = arr
    if condition_columns is not None:
        for k in condition_columns:
            if k not in cond_map and k in oracle:
                arr = np.asarray(oracle[k], dtype=np.float64)
                if arr.ndim == 1 and len(arr) == len(w_ora):
                    cond_map[k] = arr

    n = len(w_ora)
    mean_o = float(np.sum(w_ora) / max(n, 1))
    mean_e = float(np.sum(w_emu) / max(n, 1))
    out: dict[str, Any] = {}
    if mean_o <= 0.0 or mean_e <= 0.0:
        return out

    for name, vals in cond_map.items():
        fin = np.isfinite(vals)
        if np.sum(fin) < 2 * n_bins or float(np.std(vals[fin])) == 0.0:
            continue
        edges = np.unique(np.quantile(vals[fin], np.linspace(0.0, 1.0, int(n_bins) + 1)))
        if len(edges) < 3:
            continue
        nb = len(edges) - 1
        idx = np.clip(np.digitize(vals[fin], edges) - 1, 0, nb - 1)
        wo_f, we_f = w_ora[fin], w_emu[fin]
        cnt = np.bincount(idx, minlength=nb)
        o_rel = (np.bincount(idx, wo_f, minlength=nb) / np.maximum(cnt, 1)) / mean_o
        e_rel = (np.bincount(idx, we_f, minlength=nb) / np.maximum(cnt, 1)) / mean_e
        o_err = (np.sqrt(np.bincount(idx, wo_f * wo_f, minlength=nb)) / np.maximum(cnt, 1)) / mean_o
        centers = [float(np.median(vals[fin][idx == b])) if cnt[b] > 0 else float("nan") for b in range(nb)]
        diff = e_rel - o_rel
        out[name] = {
            "edges": edges.tolist(),
            "centers": centers,
            "count": cnt.tolist(),
            "oracle": o_rel.tolist(),
            "oracle_err": o_err.tolist(),
            "emulated": e_rel.tolist(),
            "diff": diff.tolist(),
            "max_abs_diff": float(np.max(np.abs(diff))),
        }
    return out


def _flat_sky_power(
    ra: np.ndarray,
    dec: np.ndarray,
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    *,
    ell_bins: int | Sequence[float] | np.ndarray,
    ngrid: int,
) -> dict[str, Any]:
    ra0 = 0.5 * float(np.min(ra) + np.max(ra))
    dec0 = 0.5 * float(np.min(dec) + np.max(dec))
    cos_d = max(math.cos(math.radians(dec0)), 1e-6)
    x = np.radians(ra - ra0) * cos_d
    y = np.radians(dec - dec0)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    lx = x_max - x_min
    ly = y_max - y_min
    omega = lx * ly
    if omega <= 0.0:
        return {}

    dx, dy = lx / ngrid, ly / ngrid
    x_edges = np.linspace(x_min, x_max, ngrid + 1)
    y_edges = np.linspace(y_min, y_max, ngrid + 1)
    go, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=w_ora)
    ge, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=w_emu)

    sum_o, sum_e = float(np.sum(w_ora)), float(np.sum(w_emu))
    if sum_o <= 0.0 or sum_e <= 0.0:
        return {}
    npix = float(ngrid * ngrid)
    do = go / (sum_o / npix) - 1.0
    de = ge / (sum_e / npix) - 1.0

    fko = np.fft.rfft2(do)
    fke = np.fft.rfft2(de)
    norm = omega / (npix * npix)
    po_2d = (fko.real**2 + fko.imag**2) * norm
    pe_2d = (fke.real**2 + fke.imag**2) * norm
    px_2d = (fko.real * fke.real + fko.imag * fke.imag) * norm

    shot_o = omega * float(np.sum(w_ora * w_ora)) / (sum_o * sum_o)
    shot_e = omega * float(np.sum(w_emu * w_emu)) / (sum_e * sum_e)
    shot_x = omega * float(np.sum(w_ora * w_emu)) / (sum_o * sum_e)

    kx = 2.0 * math.pi * np.fft.fftfreq(ngrid, d=dx)
    ky = 2.0 * math.pi * np.fft.rfftfreq(ngrid, d=dy)
    ell_2d = np.hypot(kx[:, None], ky[None, :])
    # Real-FFT mode multiplicity: 1 at ky=0 and Nyquist, 2 for interior ky.
    mult = np.full(ell_2d.shape, 2.0, dtype=np.float64)
    mult[:, 0] = 1.0
    if ngrid % 2 == 0:
        mult[:, -1] = 1.0

    ell_min = 2.0 * math.pi / max(lx, ly)
    ell_max = 0.5 * math.pi / max(dx, dy)
    if isinstance(ell_bins, (int, np.integer)):
        edges = np.geomspace(ell_min, ell_max, int(ell_bins) + 1)
    else:
        edges = np.asarray(ell_bins, dtype=np.float64)

    ell_f = ell_2d.ravel()
    m_f = mult.ravel()
    po_f = po_2d.ravel()
    pe_f = pe_2d.ravel()
    px_f = px_2d.ravel()

    nb = len(edges) - 1
    ell_c, cl_o, cl_e, cl_x, ratio, r_corr, n_modes, snr_o = [], [], [], [], [], [], [], []
    for b in range(nb):
        sel = (ell_f >= edges[b]) & (ell_f < edges[b + 1])
        nm = float(np.sum(m_f[sel]))
        if nm <= 0.0:
            ell_c.append(float(math.sqrt(edges[b] * edges[b + 1])))
            cl_o.append(float("nan"))
            cl_e.append(float("nan"))
            cl_x.append(float("nan"))
            ratio.append(float("nan"))
            r_corr.append(float("nan"))
            n_modes.append(0)
            snr_o.append(float("nan"))
            continue
        w = m_f[sel]
        ec = float(np.sum(w * ell_f[sel]) / nm)
        co = float(np.sum(w * po_f[sel]) / nm) - shot_o
        ce = float(np.sum(w * pe_f[sel]) / nm) - shot_e
        cx = float(np.sum(w * px_f[sel]) / nm) - shot_x
        sig_shot = shot_o * math.sqrt(2.0 / nm)
        ell_c.append(ec)
        cl_o.append(co)
        cl_e.append(ce)
        cl_x.append(cx)
        ratio.append(float(ce / co) if co > 0.0 else float("nan"))
        r_corr.append(float(cx / math.sqrt(co * ce)) if (co > 0.0 and ce > 0.0) else float("nan"))
        n_modes.append(int(round(nm)))
        snr_o.append(float(co / sig_shot) if sig_shot > 0.0 else float("nan"))

    snr_arr = np.asarray(snr_o, dtype=np.float64)
    rat_arr = np.asarray(ratio, dtype=np.float64)
    sig_bins = np.isfinite(snr_arr) & (snr_arr > 2.0) & np.isfinite(rat_arr)
    mean_ratio = float(np.mean(rat_arr[sig_bins])) if np.any(sig_bins) else float(np.nanmean(rat_arr))
    return {
        "geometry": "flat",
        "clustered": bool(np.any(np.isfinite(snr_arr) & (snr_arr > 3.0))),
        "ell_edges": edges.tolist(),
        "ell": ell_c,
        "cl_oracle": cl_o,
        "cl_emulated": cl_e,
        "cl_cross": cl_x,
        "ratio": ratio,
        "r_corr": r_corr,
        "n_modes": n_modes,
        "shot_oracle": float(shot_o),
        "shot_emulated": float(shot_e),
        "mean_ratio": mean_ratio,
    }


def _healpix_power(
    ra: np.ndarray,
    dec: np.ndarray,
    w_ora: np.ndarray,
    w_emu: np.ndarray,
    *,
    nside: int,
    lmax: int | None,
    ell_bins: int | Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    npix = 12 * nside * nside
    lmax_eff = int(2 * nside if lmax is None else lmax)
    theta = np.radians(90.0 - dec)
    phi = np.radians(np.mod(ra, 360.0))
    pix = ducc0.healpix.Healpix_Base(int(nside), "RING").ang2pix(np.column_stack([theta, phi]))

    n_truth = np.bincount(pix, minlength=npix)
    mask = n_truth > 0
    n_mask = int(np.sum(mask))
    f_sky = n_mask / float(npix)
    sum_o, sum_e = float(np.sum(w_ora)), float(np.sum(w_emu))
    if n_mask == 0 or sum_o <= 0.0 or sum_e <= 0.0:
        return {}

    mo = np.bincount(pix, w_ora, minlength=npix)
    me = np.bincount(pix, w_emu, minlength=npix)
    do = np.where(mask, mo / (sum_o / n_mask) - 1.0, 0.0)
    de = np.where(mask, me / (sum_e / n_mask) - 1.0, 0.0)

    ao = sht.map2alm(jnp.asarray(do), lmax_eff)
    ae = sht.map2alm(jnp.asarray(de), lmax_eff)
    clo_raw = np.asarray(sht.alm2cl(ao, lmax=lmax_eff), dtype=np.float64) / f_sky
    cle_raw = np.asarray(sht.alm2cl(ae, lmax=lmax_eff), dtype=np.float64) / f_sky
    clx_raw = np.asarray(sht.alm2cl(ao, ae, lmax=lmax_eff), dtype=np.float64) / f_sky

    omega_mask = 4.0 * math.pi * f_sky
    shot_o = omega_mask * float(np.sum(w_ora * w_ora)) / (sum_o * sum_o)
    shot_e = omega_mask * float(np.sum(w_emu * w_emu)) / (sum_e * sum_e)
    shot_x = omega_mask * float(np.sum(w_ora * w_emu)) / (sum_o * sum_e)

    ells = np.arange(lmax_eff + 1, dtype=np.float64)
    if isinstance(ell_bins, (int, np.integer)):
        edges = np.unique(np.geomspace(2, lmax_eff + 1, int(ell_bins) + 1).astype(int)).astype(np.float64)
    else:
        edges = np.asarray(ell_bins, dtype=np.float64)

    ell_c, cl_o, cl_e, cl_x, ratio, r_corr, n_modes, snr_o = [], [], [], [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ells >= lo) & (ells < hi)
        if not np.any(sel):
            continue
        w = (2.0 * ells[sel] + 1.0) * f_sky
        nm = float(np.sum(w))
        co = float(np.sum(w * clo_raw[sel]) / nm) - shot_o
        ce = float(np.sum(w * cle_raw[sel]) / nm) - shot_e
        cx = float(np.sum(w * clx_raw[sel]) / nm) - shot_x
        sig_shot = shot_o * math.sqrt(2.0 / max(nm, 1.0))
        ell_c.append(float(np.sum(w * ells[sel]) / nm))
        cl_o.append(co)
        cl_e.append(ce)
        cl_x.append(cx)
        ratio.append(float(ce / co) if co > 0.0 else float("nan"))
        r_corr.append(float(cx / math.sqrt(co * ce)) if (co > 0.0 and ce > 0.0) else float("nan"))
        n_modes.append(int(round(nm)))
        snr_o.append(float(co / sig_shot) if sig_shot > 0.0 else float("nan"))

    snr_arr = np.asarray(snr_o, dtype=np.float64)
    rat_arr = np.asarray(ratio, dtype=np.float64)
    sig_bins = np.isfinite(snr_arr) & (snr_arr > 2.0) & np.isfinite(rat_arr)
    mean_ratio = float(np.mean(rat_arr[sig_bins])) if np.any(sig_bins) else float(np.nanmean(rat_arr))
    return {
        "geometry": "healpix",
        "nside": int(nside),
        "clustered": bool(np.any(np.isfinite(snr_arr) & (snr_arr > 3.0))),
        "ell_edges": edges.tolist(),
        "ell": ell_c,
        "cl_oracle": cl_o,
        "cl_emulated": cl_e,
        "cl_cross": cl_x,
        "ratio": ratio,
        "r_corr": r_corr,
        "n_modes": n_modes,
        "shot_oracle": float(shot_o),
        "shot_emulated": float(shot_e),
        "mean_ratio": mean_ratio,
    }


def closure(
    oracle_table: Mapping[str, ArrayLike],
    emulated_table: Mapping[str, ArrayLike],
    *,
    bins: int | Sequence[float] | np.ndarray | Mapping[str, Any] = 10,
    truth: Mapping[str, ArrayLike] | None = None,
    conditions: Mapping[str, ArrayLike] | None = None,
    measured_columns: Sequence[str] | None = None,
    condition_columns: Sequence[str] | None = None,
    nside: int | None = None,
    lmax: int | None = None,
    ngrid: int = 64,
) -> dict[str, Any]:
    """Compute closure diagnostics comparing an emulated catalogue against its pixel oracle.

    Parameters
    ----------
    oracle_table, emulated_table
        Aligned length-``N`` catalogue dicts (as returned by `pixels.observe`
        and `emulated.observe`) evaluated on the same held-out truth catalogue.
        Each must carry ``weight`` (and ``p_det`` for detection calibration).
    bins
        Binning specification: an ``int`` applied to all binned diagnostics, a
        1D sequence of true-magnitude bin edges, or a dict keyed by
        ``"mag"``, ``"calibration"``, ``"conditions"``, ``"ell"``.
    truth
        Optional truth catalogue dict supplying true ``mag``, ``hlr``,
        ``gamma1``, ``gamma2`` (or ``gamma``), ``ra``, ``dec``. When omitted,
        ``*_true`` / ``true_*`` columns on ``oracle_table`` are used.
    conditions
        Optional dict of per-object condition arrays (e.g. ``depth``,
        ``psf_fwhm``, ``blend_flux``) for density-trend checks.
    measured_columns
        Optional list of measured columns for residual checks (defaults to all
        shared non-reserved scalar columns).
    condition_columns
        Optional column names on ``oracle_table`` to treat as conditions.
    nside, lmax
        HEALPix resolution and maximum multipole for large-footprint angular
        power spectra (defaults to flat-sky FFT when span < 15 deg, HEALPix
        ``nside=64`` otherwise).
    ngrid
        Flat-sky FFT grid size per axis for small-patch angular power spectra.

    Returns
    -------
    dict
        Keys ``n_objects``, ``completeness``, ``calibration``, ``residuals``,
        ``shear_response``, ``condition_density``, and
        ``angular_power_spectrum`` (each omitted or ``None`` only when its
        required columns are absent).
    """
    w_ora = np.asarray(oracle_table["weight"], dtype=np.float64)
    w_emu = np.asarray(emulated_table["weight"], dtype=np.float64)
    p_ora = (
        np.asarray(oracle_table["p_det"], dtype=np.float64)
        if "p_det" in oracle_table
        else (w_ora > 0.0).astype(np.float64)
    )
    p_emu = (
        np.asarray(emulated_table["p_det"], dtype=np.float64)
        if "p_det" in emulated_table
        else w_emu
    )

    if isinstance(bins, Mapping):
        mag_bin_spec = bins.get("mag", 10)
        cal_bins = int(bins.get("calibration", 10))
        cond_bins = int(bins.get("conditions", 8))
        ell_bins = bins.get("ell", 8)
    elif isinstance(bins, (int, np.integer)):
        mag_bin_spec = int(bins)
        cal_bins = int(bins)
        cond_bins = int(bins)
        ell_bins = int(bins)
    else:
        mag_bin_spec = np.asarray(bins, dtype=np.float64)
        cal_bins = 10
        cond_bins = 8
        ell_bins = 8

    mag_true = _resolve_truth_column("mag", truth, oracle_table)
    mag_edges = _resolve_edges(mag_bin_spec, mag_true) if mag_true is not None else None

    result: dict[str, Any] = {
        "n_objects": int(len(w_ora)),
        "completeness": (
            _completeness(mag_true, w_ora, w_emu, mag_edges)
            if mag_true is not None and mag_edges is not None
            else None
        ),
        "calibration": _calibration(p_ora, p_emu, cal_bins),
        "residuals": _residuals(
            oracle_table, emulated_table, w_ora, w_emu, truth, measured_columns, mag_true, mag_edges
        ),
        "shear_response": _shear_response(oracle_table, emulated_table, w_ora, w_emu, truth),
        "condition_density": _condition_density(
            w_ora, w_emu, conditions, oracle_table, condition_columns, cond_bins
        ),
        "angular_power_spectrum": None,
    }

    ra = dec = None
    for src in (truth, oracle_table):
        if src is not None and "ra" in src and "dec" in src:
            ra = np.asarray(src["ra"], dtype=np.float64)
            dec = np.asarray(src["dec"], dtype=np.float64)
            break
    if ra is not None and dec is not None and len(ra) > 0:
        dec0 = 0.5 * float(np.min(dec) + np.max(dec))
        span_ra = float(np.max(ra) - np.min(ra)) * max(math.cos(math.radians(dec0)), 1e-6)
        span_dec = float(np.max(dec) - np.min(dec))
        span = max(span_ra, span_dec)
        if span > 0.0:
            if nside is not None or span >= 15.0:
                result["angular_power_spectrum"] = _healpix_power(
                    ra, dec, w_ora, w_emu, nside=int(nside or 64), lmax=lmax, ell_bins=ell_bins
                )
            else:
                result["angular_power_spectrum"] = _flat_sky_power(
                    ra, dec, w_ora, w_emu, ell_bins=ell_bins, ngrid=int(ngrid)
                )

    return result
