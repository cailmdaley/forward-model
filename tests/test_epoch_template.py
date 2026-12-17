"""Unit tests for epoch-binned & rolling-window PSF templates and real-sky coadd B-mode budget."""

from __future__ import annotations

import numpy as np

from narcissus.images.psf import (
    compute_coadd_bmode_budget,
    compute_template_drift_metrics,
    fit_epoch_template_bank,
    fit_rolling_window_template,
    fit_static_template_residual_psf,
    predict_static_template_residual_psf,
    stack_real_sky_coadd_residuals,
)


def _drifting_synthetic_dataset(
    n_exp_per_epoch: int = 20,
    n_ccds: int = 2,
    n_stars_per_ccd: int = 40,
    drift_amp: float = 0.015,
    seed: int = 2026,
):
    rng = np.random.default_rng(seed)
    exp_list, lbl_list, mjd_list, night_list = [], [], [], []
    ccd_list, x_list, y_list = [], [], []
    T_list, e1_list, e2_list = [], [], []
    ie_global = 0
    for ep_idx, lbl in enumerate(("2018", "2022")):
        sign = -1.0 if ep_idx == 0 else +1.0
        base_mjd = 58200.0 if ep_idx == 0 else 59660.0
        for j in range(n_exp_per_epoch):
            mjd = base_mjd + 5.0 * j
            night = int(np.floor(mjd))
            T_exp = 0.16 + 0.03 * rng.standard_normal()
            e1_exp = 0.02 * rng.standard_normal()
            e2_exp = 0.02 * rng.standard_normal()
            for c in range(n_ccds):
                x = rng.uniform(1.0, 2048.0, size=n_stars_per_ccd)
                y = rng.uniform(1.0, 4612.0, size=n_stars_per_ccd)
                u = 2.0 * (x - 1.0) / 2048.0 - 1.0
                v = 2.0 * (y - 1.0) / 4612.0 - 1.0
                dT_opt = 0.010 * (u**4 + v**4) + sign * 0.5 * drift_amp * u**2
                de1_opt = 0.018 * (u**3 - 0.5 * v**2) + sign * drift_amp * np.cos(np.pi * v)
                de2_opt = 0.015 * (u * v**2) + sign * drift_amp * np.sin(np.pi * u)

                T = T_exp + dT_opt + 0.001 * rng.standard_normal(n_stars_per_ccd)
                e1 = e1_exp + de1_opt + 0.002 * rng.standard_normal(n_stars_per_ccd)
                e2 = e2_exp + de2_opt + 0.002 * rng.standard_normal(n_stars_per_ccd)

                exp_list.append(np.full(n_stars_per_ccd, ie_global, dtype=np.int64))
                lbl_list.append(np.full(n_stars_per_ccd, lbl))
                mjd_list.append(np.full(n_stars_per_ccd, mjd, dtype=np.float64))
                night_list.append(np.full(n_stars_per_ccd, night, dtype=np.int64))
                ccd_list.append(np.full(n_stars_per_ccd, c, dtype=np.int64))
                x_list.append(x)
                y_list.append(y)
                T_list.append(T)
                e1_list.append(e1)
                e2_list.append(e2)
            ie_global += 1
    return (
        np.concatenate(exp_list),
        np.concatenate(lbl_list),
        np.concatenate(mjd_list),
        np.concatenate(night_list),
        np.concatenate(ccd_list),
        np.concatenate(x_list),
        np.concatenate(y_list),
        np.concatenate(T_list),
        np.concatenate(e1_list),
        np.concatenate(e2_list),
    )


def test_epoch_template_bank_detects_drift_and_beats_global_on_drifting_optics():
    exp, lbl, mjd, night, ccd, x, y, T, e1, e2 = _drifting_synthetic_dataset(
        n_exp_per_epoch=24, n_ccds=2, n_stars_per_ccd=45, drift_amp=0.016, seed=101
    )
    # Train on first 18 exposures of each epoch, test on last 6 of each epoch
    exp_in_ep = exp % 24
    tr = exp_in_ep < 18
    bank = fit_epoch_template_bank(
        exp[tr], lbl[tr], ccd[tr], x[tr], y[tr], T[tr], e1[tr], e2[tr],
        n_ccds=2, nx=8, ny=16, shrink_n0=10.0, shrink_n0_global=5.0,
    )
    assert set(bank.epoch_templates.keys()) == {"2018", "2022"}
    assert bank.epoch_n_exposures["2018"] == 18
    assert bank.epoch_n_exposures["2022"] == 18

    drift = compute_template_drift_metrics(bank.get("2018"), bank.get("2022"), min_count=5.0)
    assert drift.n_valid_cells > 100
    assert drift.rms_de > 0.015  # Shrunk toward global prior (~0.55 * 0.032)

    err_glob, err_ep = [], []
    for ie in np.unique(exp[~tr]):
        ep_lbl = str(lbl[exp == ie][0])
        for c in range(2):
            idx = np.flatnonzero((exp == ie) & (ccd == c))
            s_tr, s_te = idx[:12], idx[12:]
            f_g = fit_static_template_residual_psf(
                c, x[s_tr], y[s_tr], T[s_tr], e1[s_tr], e2[s_tr], bank.global_template,
                method="poly", degree=1, ridge=0.05,
            )
            _, g1, g2 = predict_static_template_residual_psf(f_g, bank.global_template, x[s_te], y[s_te])
            err_glob.append(np.hypot(e1[s_te] - g1, e2[s_te] - g2))

            tpl_e = bank.get(ep_lbl)
            f_e = fit_static_template_residual_psf(
                c, x[s_tr], y[s_tr], T[s_tr], e1[s_tr], e2[s_tr], tpl_e,
                method="poly", degree=1, ridge=0.05,
            )
            _, p1, p2 = predict_static_template_residual_psf(f_e, tpl_e, x[s_te], y[s_te])
            err_ep.append(np.hypot(e1[s_te] - p1, e2[s_te] - p2))

    assert float(np.median(np.concatenate(err_ep))) < 0.65 * float(np.median(np.concatenate(err_glob)))


def test_rolling_window_template_excludes_target_night():
    exp, lbl, mjd, night, ccd, x, y, T, e1, e2 = _drifting_synthetic_dataset(
        n_exp_per_epoch=12, n_ccds=2, n_stars_per_ccd=30, drift_amp=0.012, seed=202
    )
    target_night = int(night[0])
    tpl = fit_rolling_window_template(
        exp, mjd, night, ccd, x, y, T, e1, e2,
        target_mjd=float(mjd[0]), half_window_days=120.0,
        exclude_nights={target_night}, n_ccds=2, nx=8, ny=16, shrink_n0_global=5.0,
    )
    # 11 remaining exposures in 2018 * 2 ccds * 30 stars = 660 stars
    assert int(np.sum(tpl.counts)) == 11 * 2 * 30


def test_stack_real_sky_coadd_residuals_and_bmode_budget():
    rng = np.random.default_rng(303)
    n_stars = 400
    ra0 = rng.uniform(180.0, 181.0, size=n_stars)
    dec0 = rng.uniform(65.0, 66.0, size=n_stars)

    # 3 overlapping visits per star with small astrometric jitter (< 0.1")
    ra = np.concatenate([ra0 + rng.normal(0.0, 0.05 / 3600.0, n_stars) for _ in range(3)])
    dec = np.concatenate([dec0 + rng.normal(0.0, 0.05 / 3600.0, n_stars) for _ in range(3)])
    de1 = rng.normal(0.0, 0.015, size=3 * n_stars)
    de2 = rng.normal(0.0, 0.015, size=3 * n_stars)
    w = np.concatenate([np.full(n_stars, 1.0), np.full(n_stars, 2.0), np.full(n_stars, 1.0)])

    stacked = stack_real_sky_coadd_residuals(
        ra, dec, de1, de2, weights=w, match_radius_arcsec=0.8, min_visits=2
    )
    assert len(stacked["ra"]) == n_stars
    assert np.all(stacked["n_visits"] == 3)
    # Variance should drop by weighted-average factor: sum(w_i^2)/(sum w_i)^2 = (1+4+1)/16 = 0.375
    rms_single = float(np.sqrt(np.mean(de1**2 + de2**2)))
    rms_coadd = float(np.sqrt(np.mean(stacked["de1"] ** 2 + stacked["de2"] ** 2)))
    assert rms_coadd < 0.72 * rms_single

    budget = compute_coadd_bmode_budget(
        stacked["ra"], stacked["dec"], stacked["de1"], stacked["de2"],
        weights=stacked["weights"], nbins=10, num_threads=2,
    )
    assert "summary" in budget
    assert budget["summary"]["n_objects"] == n_stars
    assert np.isfinite(budget["summary"]["mx2_4arcmin"])
