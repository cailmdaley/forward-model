"""Epoch-binned & rolling-window MegaCam optical templates and real-sky coadd B-mode budget.

Extends `narcissus.psf.sparse_interp` (River 1 Wave 5) to test:
1. Temporal stability and epoch drift of the 40-CCD MegaCam static optical template across
   yearly/multi-year epochs, seasons, and rolling time windows (with hierarchical
   Empirical-Bayes shrinkage toward the survey-wide template and strict night-grouped
   exclusion).
2. Direct multi-exposure coadd stacking of held-out reserve-star PSF residuals on real
   overlapping sky visits, plus pure B-mode `<M_x^2(R)>` and Rowe-statistic B-mode budgets.

HARD BLINDING WALL: Strictly star/PSF diagnostics and pure B-mode statistics only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .sparse_interp import (
    StaticOpticalTemplate,
    _cell_indices,
    compute_rowe_stats_and_bmodes,
    fit_static_optical_template,
)

__all__ = [
    "EpochTemplateBank",
    "TemplateDriftMetrics",
    "compute_coadd_bmode_budget",
    "compute_template_drift_metrics",
    "fit_epoch_template_bank",
    "fit_rolling_window_template",
    "stack_real_sky_coadd_residuals",
]


@dataclass(frozen=True)
class EpochTemplateBank:
    """Collection of epoch-binned 40-CCD optical templates shrunk toward a global template."""

    global_template: StaticOpticalTemplate
    epoch_templates: dict[str, StaticOpticalTemplate]
    epoch_n_exposures: dict[str, int]
    shrink_n0_global: float = 15.0

    def get(self, epoch_label: str) -> StaticOpticalTemplate:
        """Return the template for `epoch_label`, falling back to `global_template`."""
        return self.epoch_templates.get(str(epoch_label), self.global_template)


@dataclass(frozen=True)
class TemplateDriftMetrics:
    """Pairwise comparison metrics between two 40-CCD `StaticOpticalTemplate`s."""

    n_valid_cells: int
    rms_dT: float
    rms_de1: float
    rms_de2: float
    rms_de: float
    corr_dT: float
    corr_de1: float
    corr_de2: float
    p95_abs_de: float


def _fit_shrunk_template_from_rel(
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    dT_rel: np.ndarray,
    de1_rel: np.ndarray,
    de2_rel: np.ndarray,
    *,
    prior_template: StaticOpticalTemplate | None = None,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 20.0,
    t_mode: str = "additive",
) -> StaticOpticalTemplate:
    """Fit a 40-CCD template from pre-centered exposure residuals, shrunk toward `prior_template`."""
    valid = (
        np.isfinite(dT_rel)
        & np.isfinite(de1_rel)
        & np.isfinite(de2_rel)
        & (ccd >= 0)
        & (ccd < n_ccds)
    )
    n_cells = int(n_ccds) * int(ny) * int(nx)
    if not np.any(valid):
        if prior_template is not None:
            return prior_template
        return StaticOpticalTemplate(
            grid=np.zeros((n_ccds, ny, nx, 3), dtype=np.float64),
            counts=np.zeros((n_ccds, ny, nx), dtype=np.float64),
            n_ccds=int(n_ccds),
            nx=int(nx),
            ny=int(ny),
            ccd_nx=float(ccd_nx),
            ccd_ny=float(ccd_ny),
            shrink_n0=float(shrink_n0),
            t_mode=t_mode,
        )

    vals = np.column_stack([dT_rel[valid], de1_rel[valid], de2_rel[valid]])
    cell = _cell_indices(
        ccd[valid],
        x[valid],
        y[valid],
        nx=nx,
        ny=ny,
        ccd_nx=ccd_nx,
        ccd_ny=ccd_ny,
    )
    cnt = np.bincount(cell, minlength=n_cells).astype(np.float64)
    sums = np.column_stack(
        [np.bincount(cell, weights=vals[:, k], minlength=n_cells) for k in range(3)]
    )
    if prior_template is not None:
        prior_flat = prior_template.grid.reshape(n_cells, 3)
        grid = ((sums + float(shrink_n0) * prior_flat) / (cnt[:, None] + float(shrink_n0))).reshape(
            n_ccds, ny, nx, 3
        )
    else:
        grid = (sums / (cnt[:, None] + float(shrink_n0))).reshape(n_ccds, ny, nx, 3)

    return StaticOpticalTemplate(
        grid=grid,
        counts=cnt.reshape(n_ccds, ny, nx),
        n_ccds=int(n_ccds),
        nx=int(nx),
        ny=int(ny),
        ccd_nx=float(ccd_nx),
        ccd_ny=float(ccd_ny),
        shrink_n0=float(shrink_n0),
        t_mode=t_mode,
    )


def _center_per_exposure(
    exp_id: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    t_mode: str = "additive",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract each exposure's focal-plane median `(T_med, e1_med, e2_med)`."""
    exp_arr = np.asarray(exp_id, dtype=np.int64)
    T_arr = np.asarray(T, dtype=np.float64)
    e1_arr = np.asarray(e1, dtype=np.float64)
    e2_arr = np.asarray(e2, dtype=np.float64)
    n_obj = len(exp_arr)
    order = np.argsort(exp_arr, kind="stable")
    exp_sorted = exp_arr[order]
    _, starts = np.unique(exp_sorted, return_index=True)
    ends = np.append(starts[1:], n_obj)

    dT_rel = np.empty(n_obj, dtype=np.float64)
    de1_rel = np.empty(n_obj, dtype=np.float64)
    de2_rel = np.empty(n_obj, dtype=np.float64)
    for st, en in zip(starts, ends):
        sel = order[st:en]
        t_med = float(np.nanmedian(T_arr[sel]))
        e1_med = float(np.nanmedian(e1_arr[sel]))
        e2_med = float(np.nanmedian(e2_arr[sel]))
        if t_mode == "additive":
            dT_rel[sel] = T_arr[sel] - t_med
        else:
            dT_rel[sel] = (T_arr[sel] - t_med) / max(t_med, 1e-6)
        de1_rel[sel] = e1_arr[sel] - e1_med
        de2_rel[sel] = e2_arr[sel] - e2_med
    return dT_rel, de1_rel, de2_rel


def fit_epoch_template_bank(
    exp_id: np.ndarray,
    epoch_labels: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0: float = 20.0,
    shrink_n0_global: float = 15.0,
    t_mode: str = "additive",
) -> EpochTemplateBank:
    """Fit a survey-wide template and per-epoch templates shrunk toward the survey-wide prior.

    Parameters
    ----------
    exp_id : array of int, shape (N,)
        Exposure identifier per star.
    epoch_labels : array of str/int, shape (N,)
        Epoch label per star (e.g., calendar year, multi-year block, or season).
    ccd, x, y, T, e1, e2 : arrays of shape (N,)
        Star focal-plane coordinates and PSF second moments.
    shrink_n0 : float
        Empirical-Bayes shrinkage weight toward zero for the survey-wide template.
    shrink_n0_global : float
        Hierarchical Empirical-Bayes shrinkage weight pulling each epoch's cell toward the
        survey-wide template when that cell has few stars.
    """
    if t_mode not in ("additive", "fractional"):
        raise ValueError(f"t_mode must be 'additive' or 'fractional', got {t_mode!r}")

    exp_arr = np.asarray(exp_id, dtype=np.int64)
    lbl_arr = np.asarray(epoch_labels).astype(str)
    ccd_arr = np.asarray(ccd, dtype=np.int64)
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    dT_rel, de1_rel, de2_rel = _center_per_exposure(exp_arr, T, e1, e2, t_mode=t_mode)
    global_tpl = _fit_shrunk_template_from_rel(
        ccd_arr,
        x_arr,
        y_arr,
        dT_rel,
        de1_rel,
        de2_rel,
        prior_template=None,
        n_ccds=n_ccds,
        nx=nx,
        ny=ny,
        ccd_nx=ccd_nx,
        ccd_ny=ccd_ny,
        shrink_n0=shrink_n0,
        t_mode=t_mode,
    )

    epoch_templates: dict[str, StaticOpticalTemplate] = {}
    epoch_n_exp: dict[str, int] = {}
    for lbl in sorted(set(lbl_arr.tolist())):
        m = lbl_arr == lbl
        epoch_n_exp[lbl] = int(len(np.unique(exp_arr[m])))
        epoch_templates[lbl] = _fit_shrunk_template_from_rel(
            ccd_arr[m],
            x_arr[m],
            y_arr[m],
            dT_rel[m],
            de1_rel[m],
            de2_rel[m],
            prior_template=global_tpl if shrink_n0_global > 0.0 else None,
            n_ccds=n_ccds,
            nx=nx,
            ny=ny,
            ccd_nx=ccd_nx,
            ccd_ny=ccd_ny,
            shrink_n0=shrink_n0_global if shrink_n0_global > 0.0 else shrink_n0,
            t_mode=t_mode,
        )

    return EpochTemplateBank(
        global_template=global_tpl,
        epoch_templates=epoch_templates,
        epoch_n_exposures=epoch_n_exp,
        shrink_n0_global=float(shrink_n0_global),
    )


def fit_rolling_window_template(
    exp_id: np.ndarray,
    exp_mjd: np.ndarray,
    exp_night: np.ndarray,
    ccd: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    *,
    target_mjd: float,
    half_window_days: float = 180.0,
    exclude_nights: set[int] | np.ndarray | None = None,
    prior_template: StaticOpticalTemplate | None = None,
    n_ccds: int = 40,
    nx: int = 8,
    ny: int = 16,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
    shrink_n0_global: float = 15.0,
    t_mode: str = "additive",
) -> StaticOpticalTemplate:
    """Fit a rolling-window 40-CCD template around `target_mjd`, excluding `exclude_nights`."""
    mjd_arr = np.asarray(exp_mjd, dtype=np.float64)
    night_arr = np.asarray(exp_night, dtype=np.int64)
    sel = np.abs(mjd_arr - float(target_mjd)) <= float(half_window_days)
    if exclude_nights is not None and len(exclude_nights) > 0:
        excl = np.asarray(list(exclude_nights), dtype=np.int64)
        sel &= ~np.isin(night_arr, excl)

    if not np.any(sel):
        if prior_template is not None:
            return prior_template
        return fit_static_optical_template(
            exp_id, ccd, x, y, T, e1, e2,
            n_ccds=n_ccds, nx=nx, ny=ny, ccd_nx=ccd_nx, ccd_ny=ccd_ny,
            shrink_n0=shrink_n0_global, t_mode=t_mode,
        )

    dT_rel, de1_rel, de2_rel = _center_per_exposure(
        exp_id[sel], T[sel], e1[sel], e2[sel], t_mode=t_mode
    )
    return _fit_shrunk_template_from_rel(
        np.asarray(ccd, dtype=np.int64)[sel],
        np.asarray(x, dtype=np.float64)[sel],
        np.asarray(y, dtype=np.float64)[sel],
        dT_rel,
        de1_rel,
        de2_rel,
        prior_template=prior_template,
        n_ccds=n_ccds,
        nx=nx,
        ny=ny,
        ccd_nx=ccd_nx,
        ccd_ny=ccd_ny,
        shrink_n0=shrink_n0_global,
        t_mode=t_mode,
    )


def compute_template_drift_metrics(
    tpl_a: StaticOpticalTemplate,
    tpl_b: StaticOpticalTemplate,
    *,
    min_count: float = 10.0,
) -> TemplateDriftMetrics:
    """Quantify cell-by-cell optical drift between two 40-CCD `StaticOpticalTemplate`s."""
    if tpl_a.grid.shape != tpl_b.grid.shape:
        raise ValueError(f"Template shape mismatch: {tpl_a.grid.shape} vs {tpl_b.grid.shape}")
    valid = (tpl_a.counts >= float(min_count)) & (tpl_b.counts >= float(min_count))
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return TemplateDriftMetrics(
            n_valid_cells=n_valid,
            rms_dT=float("nan"),
            rms_de1=float("nan"),
            rms_de2=float("nan"),
            rms_de=float("nan"),
            corr_dT=float("nan"),
            corr_de1=float("nan"),
            corr_de2=float("nan"),
            p95_abs_de=float("nan"),
        )
    a = tpl_a.grid[valid]
    b = tpl_b.grid[valid]
    diff = b - a
    abs_de = np.hypot(diff[:, 1], diff[:, 2])

    def _corr(u: np.ndarray, v: np.ndarray) -> float:
        su, sv = float(np.std(u)), float(np.std(v))
        if su < 1e-12 or sv < 1e-12:
            return float("nan")
        return float(np.corrcoef(u, v)[0, 1])

    return TemplateDriftMetrics(
        n_valid_cells=n_valid,
        rms_dT=float(np.sqrt(np.mean(diff[:, 0] ** 2))),
        rms_de1=float(np.sqrt(np.mean(diff[:, 1] ** 2))),
        rms_de2=float(np.sqrt(np.mean(diff[:, 2] ** 2))),
        rms_de=float(np.sqrt(np.mean(diff[:, 1] ** 2 + diff[:, 2] ** 2))),
        corr_dT=_corr(a[:, 0], b[:, 0]),
        corr_de1=_corr(a[:, 1], b[:, 1]),
        corr_de2=_corr(a[:, 2], b[:, 2]),
        p95_abs_de=float(np.percentile(abs_de, 95)),
    )


def stack_real_sky_coadd_residuals(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    *,
    dT_frac: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    match_radius_arcsec: float = 1.0,
    min_visits: int = 1,
) -> dict[str, np.ndarray]:
    """Coadd single-exposure held-out star PSF residuals across repeat sky visits.

    Groups detections within `match_radius_arcsec` on the celestial sphere using a 3D
    unit-sphere `cKDTree` and union-find, then computes weighted mean `(de1, de2, dT_frac)`
    per unique physical sky star.
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    g1 = np.asarray(de1, dtype=np.float64)
    g2 = np.asarray(de2, dtype=np.float64)
    n = len(ra)
    if n == 0:
        out = {
            "ra": np.empty(0, dtype=np.float64),
            "dec": np.empty(0, dtype=np.float64),
            "de1": np.empty(0, dtype=np.float64),
            "de2": np.empty(0, dtype=np.float64),
            "weights": np.empty(0, dtype=np.float64),
            "n_visits": np.empty(0, dtype=np.int32),
        }
        if dT_frac is not None:
            out["dT_frac"] = np.empty(0, dtype=np.float64)
        return out

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    dt = None if dT_frac is None else np.asarray(dT_frac, dtype=np.float64)

    ra_r = np.deg2rad(ra)
    dec_r = np.deg2rad(dec)
    cosd = np.cos(dec_r)
    xyz = np.column_stack([cosd * np.cos(ra_r), cosd * np.sin(ra_r), np.sin(dec_r)])
    rad_chord = 2.0 * np.sin(0.5 * np.deg2rad(float(match_radius_arcsec) / 3600.0))

    tree = cKDTree(xyz)
    pairs = tree.query_pairs(r=rad_chord, output_type="ndarray")

    parent = np.arange(n, dtype=np.int64)

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return int(i)

    for i, j in pairs:
        ri, rj = _find(int(i)), _find(int(j))
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    roots = np.array([_find(i) for i in range(n)], dtype=np.int64)
    _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    n_groups = len(counts)

    w_sum = np.bincount(inv, weights=w, minlength=n_groups)
    w_safe = np.maximum(w_sum, 1e-30)
    # Unit-sphere mean for RA/Dec to avoid wrap-around at RA = 0/360
    xm = np.bincount(inv, weights=w * xyz[:, 0], minlength=n_groups) / w_safe
    ym = np.bincount(inv, weights=w * xyz[:, 1], minlength=n_groups) / w_safe
    zm = np.bincount(inv, weights=w * xyz[:, 2], minlength=n_groups) / w_safe
    norm = np.maximum(np.sqrt(xm * xm + ym * ym + zm * zm), 1e-30)
    dec_out = np.rad2deg(np.arcsin(np.clip(zm / norm, -1.0, 1.0)))
    ra_out = np.mod(np.rad2deg(np.arctan2(ym, xm)), 360.0)

    de1_out = np.bincount(inv, weights=w * g1, minlength=n_groups) / w_safe
    de2_out = np.bincount(inv, weights=w * g2, minlength=n_groups) / w_safe

    keep = counts >= int(min_visits)
    out = {
        "ra": ra_out[keep],
        "dec": dec_out[keep],
        "de1": de1_out[keep],
        "de2": de2_out[keep],
        "weights": w_sum[keep],
        "n_visits": counts[keep].astype(np.int32),
    }
    if dt is not None:
        dt_out = np.bincount(inv, weights=w * dt, minlength=n_groups) / w_safe
        out["dT_frac"] = dt_out[keep]
    return out


def compute_coadd_bmode_budget(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    *,
    e1_psf: np.ndarray | None = None,
    e2_psf: np.ndarray | None = None,
    dT_frac: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    theta_min_arcmin: float = 0.5,
    theta_max_arcmin: float = 40.0,
    nbins: int = 15,
    r_ap_arcmin: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0),
    bin_slop: float = 0.25,
    num_threads: int = 4,
) -> dict[str, object]:
    """Compute pure B-mode `<M_x^2(R)>` and Rowe-stat budget for a coadded PSF residual field.

    Strictly operates on PSF residuals `(de1, de2, dT_frac)` and computes pure B-mode
    aperture mass `<M_x^2(R)>` plus Rowe statistics `rho_1..rho_5`. Never computes real
    galaxy E-mode shear auto-spectra.
    """
    import treecorr

    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    q1 = np.asarray(de1, dtype=np.float64)
    q2 = np.asarray(de2, dtype=np.float64)
    n = len(ra)
    p1 = np.zeros(n, dtype=np.float64) if e1_psf is None else np.asarray(e1_psf, dtype=np.float64)
    p2 = np.zeros(n, dtype=np.float64) if e2_psf is None else np.asarray(e2_psf, dtype=np.float64)
    dt = np.zeros(n, dtype=np.float64) if dT_frac is None else np.asarray(dT_frac, dtype=np.float64)
    r_ap = np.asarray(r_ap_arcmin, dtype=np.float64)

    if weights is None:
        res = compute_rowe_stats_and_bmodes(
            ra, dec, p1, p2, q1, q2, dt,
            theta_min_arcmin=theta_min_arcmin,
            theta_max_arcmin=theta_max_arcmin,
            nbins=nbins,
            r_ap_arcmin=r_ap,
            bin_slop=bin_slop,
            num_threads=num_threads,
        )
    else:
        w = np.asarray(weights, dtype=np.float64)
        w1, w2 = p1 * dt, p2 * dt
        cat_p = treecorr.Catalog(ra=ra, dec=dec, g1=p1, g2=p2, w=w, ra_units="deg", dec_units="deg")
        cat_q = treecorr.Catalog(ra=ra, dec=dec, g1=q1, g2=q2, w=w, ra_units="deg", dec_units="deg")
        cat_w = treecorr.Catalog(ra=ra, dec=dec, g1=w1, g2=w2, w=w, ra_units="deg", dec_units="deg")
        cfg = dict(
            min_sep=float(theta_min_arcmin),
            max_sep=float(theta_max_arcmin),
            nbins=int(nbins),
            sep_units="arcmin",
            bin_slop=float(bin_slop),
            num_threads=int(num_threads),
        )

        def _run(c1, c2=None):
            gg = treecorr.GGCorrelation(**cfg)
            if c2 is None:
                gg.process(c1)
            else:
                gg.process(c1, c2)
            return gg

        g1 = _run(cat_q)
        g2 = _run(cat_p, cat_q)
        g3 = _run(cat_w)
        g4 = _run(cat_q, cat_w)
        g5 = _run(cat_p, cat_w)

        fine_cfg = dict(
            min_sep=max(0.1, float(np.min(r_ap)) / 10.0),
            max_sep=float(np.max(r_ap)) * 2.5,
            bin_size=0.05,
            sep_units="arcmin",
            bin_slop=float(bin_slop),
            num_threads=int(num_threads),
        )
        gg_q_fine = treecorr.GGCorrelation(**fine_cfg)
        gg_q_fine.process(cat_q)
        _, _, mx2_q, _, var_q = gg_q_fine.calculateMapSq(R=r_ap, m2_uform="Schneider")

        gg_w_fine = treecorr.GGCorrelation(**fine_cfg)
        gg_w_fine.process(cat_w)
        _, _, mx2_w, _, var_w = gg_w_fine.calculateMapSq(R=r_ap, m2_uform="Schneider")

        res = {
            "theta_arcmin": [float(v) for v in g1.meanr],
            "rho1_xip": [float(v) for v in g1.xip],
            "rho1_xim": [float(v) for v in g1.xim],
            "rho1_err": [float(v) for v in np.sqrt(np.maximum(g1.varxip, 0.0))],
            "rho2_xip": [float(v) for v in g2.xip],
            "rho2_err": [float(v) for v in np.sqrt(np.maximum(g2.varxip, 0.0))],
            "rho3_xip": [float(v) for v in g3.xip],
            "rho3_err": [float(v) for v in np.sqrt(np.maximum(g3.varxip, 0.0))],
            "rho4_xip": [float(v) for v in g4.xip],
            "rho4_err": [float(v) for v in np.sqrt(np.maximum(g4.varxip, 0.0))],
            "rho5_xip": [float(v) for v in g5.xip],
            "rho5_err": [float(v) for v in np.sqrt(np.maximum(g5.varxip, 0.0))],
            "r_ap_arcmin": [float(v) for v in r_ap],
            "de_mx2": [float(v) for v in mx2_q],
            "de_mx2_err": [float(v) for v in np.sqrt(np.maximum(var_q, 0.0))],
            "ep_dT_mx2": [float(v) for v in mx2_w],
            "ep_dT_mx2_err": [float(v) for v in np.sqrt(np.maximum(var_w, 0.0))],
        }

    r_arr = np.asarray(res["r_ap_arcmin"], dtype=np.float64)
    mx2_arr = np.asarray(res["de_mx2"], dtype=np.float64)
    mx2_sig = np.asarray(res["de_mx2_err"], dtype=np.float64)
    theta_arr = np.asarray(res["theta_arcmin"], dtype=np.float64)
    rho1_arr = np.asarray(res["rho1_xip"], dtype=np.float64)
    rho3_arr = np.asarray(res["rho3_xip"], dtype=np.float64)

    sub5 = theta_arr < 5.0
    summary = {
        "n_objects": int(n),
        "rms_de": float(np.sqrt(np.mean(q1**2 + q2**2))),
        "rho1_lt5_mean": float(np.mean(rho1_arr[sub5])) if np.any(sub5) else float("nan"),
        "rho3_lt5_mean": float(np.mean(rho3_arr[sub5])) if np.any(sub5) else float("nan"),
    }
    for r_target in (3.0, 4.0, 5.0):
        idx = int(np.argmin(np.abs(r_arr - r_target)))
        key = f"mx2_{int(r_target)}arcmin"
        summary[key] = float(mx2_arr[idx])
        summary[f"{key}_sigma"] = float(mx2_sig[idx])
    res["summary"] = summary
    return res
