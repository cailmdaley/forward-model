#!/usr/bin/env python3
"""River 1 Wave 7 Pillar 1:
Export the survey-wide 40-CCD MegaCam static optical template (2017-2025, all 16,872
UNIONS exposures) as a self-contained, versioned ShapePipe-ready artifact, verify exact
(< 1e-12) parity between the standalone pure-NumPy/SciPy evaluator and `narcissus.images.psf`,
and run strictly night-disjoint held-out validation on real UNIONS exposures overlapping
Euclid DR1 Wide North (184 deg^2, STRICTLY DR1 - ZERO Q1!) clean isolated stars.

HARD BLINDING WALL: Strictly star/PSF diagnostics and Euclid DR1 star/galaxy truth ONLY.
ZERO real galaxy E-mode shear or cosmology!
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from scipy.spatial import cKDTree

from narcissus.images.psf import (
    ShapePipeTemplateMetadata,
    ccd_edge_fraction,
    export_shapepipe_static_template,
    fit_ccd_poly_psf,
    fit_static_optical_template,
    fit_static_template_residual_psf,
    predict_ccd_poly_psf,
    predict_static_template_residual_psf,
    verify_standalone_evaluator_parity,
)

STARS_PATH = Path("/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz")
META_PATH = Path("/project/6001537/cmurray/psf_atmosphere/out/expmeta.npz")
DR1_NORTH_H225_DIR = Path("/project/6001537/cmurray/euclid_spherex/data/galaxies_dr1/north_h225")
SHARED_EXPORT_DIR = Path(
    "/project/6001537/cmurray/holiday_watershed/shared/shapepipe_megacam_static_psf_template_v1"
)
OUT_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/data/r1_w7_shapepipe_export_and_dr1_validation.json"
)


def log(*args: object) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra_r = np.deg2rad(ra_deg)
    dec_r = np.deg2rad(dec_deg)
    cosd = np.cos(dec_r)
    return np.column_stack([cosd * np.cos(ra_r), cosd * np.sin(ra_r), np.sin(dec_r)])


def _chord(arcsec: float) -> float:
    return float(2.0 * np.sin(0.5 * np.deg2rad(arcsec / 3600.0)))


def _mad_sigma(x: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _summarize_residuals(
    T_true: np.ndarray,
    e1_true: np.ndarray,
    e2_true: np.ndarray,
    T_pred: np.ndarray,
    e1_pred: np.ndarray,
    e2_pred: np.ndarray,
    edge_frac: np.ndarray,
) -> dict[str, float | int]:
    ok = np.isfinite(T_pred) & np.isfinite(e1_pred) & np.isfinite(e2_pred)
    if int(np.sum(ok)) < 10:
        return {"n": int(np.sum(ok))}
    dT_f = (T_true[ok] - T_pred[ok]) / np.maximum(T_true[ok], 1e-4)
    de1 = e1_true[ok] - e1_pred[ok]
    de2 = e2_true[ok] - e2_pred[ok]
    de_mag = np.hypot(de1, de2)
    ef = edge_frac[ok]
    m_edge = ef < 0.10
    m_int = ef >= 0.10
    rms_edge = float(np.sqrt(np.mean(de_mag[m_edge] ** 2))) if np.any(m_edge) else float("nan")
    rms_int = float(np.sqrt(np.mean(de_mag[m_int] ** 2))) if np.any(m_int) else float("nan")
    return {
        "n": int(np.sum(ok)),
        "sigma_mad_de": float(0.5 * (_mad_sigma(de1) + _mad_sigma(de2))),
        "rms_de": float(np.sqrt(np.mean(de_mag ** 2))),
        "p95_abs_de": float(np.percentile(de_mag, 95)),
        "sigma_mad_dT_frac": _mad_sigma(dT_f),
        "rms_dT_frac": float(np.sqrt(np.mean(dT_f ** 2))),
        "rms_de_edge": rms_edge,
        "rms_de_interior": rms_int,
        "edge_to_interior_rms_ratio": float(rms_edge / max(rms_int, 1e-12)),
    }


def _git_sha(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    t0 = time.time()
    log("River 1 Wave 7 Pillar 1: ShapePipe 40-CCD static PSF template export & Euclid DR1 validation")

    # 1. Load all 16,872 UNIONS exposures & clean PSF stars
    meta = np.load(META_PATH, allow_pickle=True)
    exp_nstar = meta["nstar"].astype(np.int64)
    exp_Tmed = meta["T_med"].astype(np.float64)
    exp_fwhm = 2.35482 * np.sqrt(np.maximum(exp_Tmed, 1e-4) / 2.0)
    exp_mjd = meta["MJD_OBS"].astype(np.float64)
    exp_night = meta["night"].astype(np.int64)
    q25_nstar = float(np.percentile(exp_nstar, 25))
    n_exp_total = int(len(exp_mjd))
    n_nights_total = int(len(np.unique(exp_night)))
    date_min = str(Time(float(np.min(exp_mjd)), format="mjd").iso[:10])
    date_max = str(Time(float(np.max(exp_mjd)), format="mjd").iso[:10])
    log(
        f"Loaded expmeta: {n_exp_total:,} exposures, {n_nights_total} nights, "
        f"{date_min}..{date_max}, Q1 nstar <= {q25_nstar:.1f}"
    )

    s = np.load(STARS_PATH)
    exp_raw = s["exp"].astype(np.int32)
    ccd_raw = s["ccd"].astype(np.int16)
    p1_raw, p2_raw = s["p1"].astype(np.float64), s["p2"].astype(np.float64)
    q1_raw, q2_raw = s["q1"].astype(np.float64), s["q2"].astype(np.float64)
    Tp_raw, dT_raw = s["Tp"].astype(np.float64), s["dT"].astype(np.float64)
    T_raw = Tp_raw / np.clip(1.0 - dT_raw, 0.5, 1.5)
    e1_raw, e2_raw = p1_raw + q1_raw, p2_raw + q2_raw
    ok = (
        np.isfinite(T_raw) & np.isfinite(e1_raw) & np.isfinite(e2_raw)
        & (Tp_raw > 0.02) & (Tp_raw < 1.5) & (np.abs(dT_raw) < 0.35)
        & (np.abs(q1_raw) < 0.25) & (np.abs(q2_raw) < 0.25)
        & (ccd_raw >= 0) & (ccd_raw < 40)
    )
    exp = exp_raw[ok]
    ccd = ccd_raw[ok]
    x = s["x"][ok].astype(np.float64)
    y = s["y"][ok].astype(np.float64)
    ra = s["ra"][ok].astype(np.float64)
    dec = s["dec"][ok].astype(np.float64)
    T, e1, e2 = T_raw[ok], e1_raw[ok], e2_raw[ok]
    n_stars_clean = int(len(exp))
    log(f"Loaded {n_stars_clean:,} clean UNIONS PSF stars across {int(len(np.unique(exp))):,} exposures")

    # 2. Fit survey-wide 40-CCD static optical template (2017-2025, all 16,872 exposures)
    t_fit = time.time()
    survey_tpl = fit_static_optical_template(
        exp, ccd, x, y, T, e1, e2, n_ccds=40, nx=8, ny=16, shrink_n0=20.0, t_mode="additive"
    )
    log(f"Fitted survey-wide 40-CCD static optical template in {time.time() - t_fit:.1f}s")

    # 3. Export versioned ShapePipe-ready artifact to group-readable def-mjhudson path
    repo_root = Path(__file__).resolve().parents[1]
    meta_obj = ShapePipeTemplateMetadata(
        n_exposures=int(len(np.unique(exp))),
        n_stars=n_stars_clean,
        n_nights=n_nights_total,
        date_min=date_min,
        date_max=date_max,
        source_git_sha=_git_sha(repo_root),
    )
    written = export_shapepipe_static_template(
        survey_tpl,
        SHARED_EXPORT_DIR,
        metadata=meta_obj,
        write_fits=True,
        write_npz=True,
        write_parquet=True,
        write_standalone_evaluator=True,
    )
    # Ensure group-readable def-mjhudson permissions
    subprocess.run(["chgrp", "-R", "def-mjhudson", str(SHARED_EXPORT_DIR)], check=False)
    subprocess.run(["chmod", "-R", "g+rX", str(SHARED_EXPORT_DIR)], check=False)
    schema_loaded = json.loads((SHARED_EXPORT_DIR / "schema.json").read_text())
    log(f"Exported ShapePipe artifact to {SHARED_EXPORT_DIR} (sha256={schema_loaded['template_sha256'][:16]}...)")

    # 4. Verify exact (< 1e-12) parity between standalone evaluator and narcissus.images.psf
    parity = verify_standalone_evaluator_parity(SHARED_EXPORT_DIR, rng_seed=202612157, n_test_points=1000)
    log(f"Standalone vs narcissus.images.psf synthetic parity max_abs_diff = {parity['overall_max_abs_diff']:.3e}")
    assert parity["overall_max_abs_diff"] < 1e-12, f"Parity failed: {parity}"

    # 5. Held-out validation on real UNIONS exposures overlapping Euclid DR1 Wide North (184 deg^2, ZERO Q1!)
    log("Matching UNIONS PSF stars against Euclid DR1 Wide North 184 deg^2 (north_h225, STRICTLY DR1)...")
    n_fits = sorted(DR1_NORTH_H225_DIR.glob("*.fits"))
    assert len(n_fits) > 0, f"No DR1 FITS found in {DR1_NORTH_H225_DIR}"
    dr1_star_indices = []
    dr1_clean_flags = []
    for fp in n_fits:
        with fits.open(fp, memmap=True) as hdul:
            dat = hdul[1].data
            d_ra = np.asarray(dat["m_right_ascension"], dtype=np.float64)
            d_dec = np.asarray(dat["m_declination"], dtype=np.float64)
            d_plp = np.asarray(dat["m_point_like_prob"], dtype=np.float64)
            d_ext = np.asarray(dat["m_extended_flag"], dtype=np.int32)
        m_box = (
            (ra >= float(d_ra.min()) - 0.05) & (ra <= float(d_ra.max()) + 0.05)
            & (dec >= float(d_dec.min()) - 0.05) & (dec <= float(d_dec.max()) + 0.05)
        )
        idx_box = np.flatnonzero(m_box)
        if len(idx_box) == 0:
            continue
        tree = cKDTree(_radec_to_xyz(d_ra, d_dec))
        dists, inds = tree.query(_radec_to_xyz(ra[idx_box], dec[idx_box]), k=2, distance_upper_bound=_chord(1.5), workers=4)
        d1_arc = 2.0 * np.arcsin(np.clip(dists[:, 0] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
        d2_arc = 2.0 * np.arcsin(np.clip(dists[:, 1] / 2.0, 0.0, 1.0)) * (180.0 / np.pi) * 3600.0
        matched = np.isfinite(d1_arc) & (d1_arc <= 0.7) & (inds[:, 0] < len(d_ra))
        if not np.any(matched):
            continue
        s_m = idx_box[matched]
        i1 = inds[matched, 0]
        has_pair = np.isfinite(d2_arc[matched]) & (d2_arc[matched] <= 1.5) & (inds[matched, 1] < len(d_ra))
        is_clean = (d_plp[i1] >= 0.5) & (d_ext[i1] != 1) & (~has_pair)
        dr1_star_indices.append(s_m)
        dr1_clean_flags.append(is_clean)

    m_idx = np.concatenate(dr1_star_indices)
    m_clean = np.concatenate(dr1_clean_flags)
    _, uniq = np.unique(m_idx, return_index=True)
    m_idx, m_clean = m_idx[uniq], m_clean[uniq]

    is_dr1_clean = np.zeros(n_stars_clean, dtype=bool)
    is_dr1_clean[m_idx[m_clean]] = True
    dr1_exps = np.unique(exp[m_idx])
    dr1_nights = np.unique(exp_night[dr1_exps])
    log(
        f"Matched {len(m_idx):,} UNIONS PSF stars ({int(np.sum(m_clean)):,} DR1-confirmed clean isolated stars) "
        f"across {len(dr1_exps)} exposures on {len(dr1_nights)} nights"
    )

    # Strictly night-disjoint template: exclude ALL nights overlapping DR1 Wide North!
    star_night = exp_night[exp]
    keep_train = ~np.isin(star_night, dr1_nights)
    log(
        f"Fitting strictly night-disjoint static template on {int(np.sum(keep_train)):,} stars "
        f"({int(len(np.unique(exp[keep_train]))):,} exposures, excluding all {len(dr1_nights)} DR1 nights)..."
    )
    heldout_tpl = fit_static_optical_template(
        exp[keep_train], ccd[keep_train], x[keep_train], y[keep_train],
        T[keep_train], e1[keep_train], e2[keep_train],
        n_ccds=40, nx=8, ny=16, shrink_n0=20.0, t_mode="additive",
    )

    # Export held-out template to $SLURM_TMPDIR and load via the STANDALONE ShapePipe evaluator
    tmp_root = Path(os.environ.get("SLURM_TMPDIR", tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="r1w7_ho_") as tmp_dir:
        ho_written = export_shapepipe_static_template(
            heldout_tpl,
            tmp_dir,
            metadata=ShapePipeTemplateMetadata(
                artifact_name="heldout_dr1_validation_tpl",
                n_exposures=int(len(np.unique(exp[keep_train]))),
                n_stars=int(np.sum(keep_train)),
                n_nights=int(n_nights_total - len(dr1_nights)),
            ),
            write_fits=True,
            write_npz=True,
            write_parquet=False,
            write_standalone_evaluator=True,
        )
        # Load standalone module dynamically (zero narcissus dependency!)
        ev_spec = importlib.util.spec_from_file_location("sp_eval_real", SHARED_EXPORT_DIR / "shapepipe_static_psf_evaluator.py")
        assert ev_spec is not None and ev_spec.loader is not None
        sp_mod = importlib.util.module_from_spec(ev_spec)
        sys.modules["sp_eval_real"] = sp_mod
        ev_spec.loader.exec_module(sp_mod)

        sp_interp_deg1 = sp_mod.ShapePipeStaticPsfInterpolator.from_artifact(
            ho_written["fits"], method="poly", degree=1, ridge=1e-2
        )
        sp_interp_rbf = sp_mod.ShapePipeStaticPsfInterpolator.from_artifact(
            ho_written["fits"], method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.05
        )

        # Evaluate on every DR1-overlapping exposure (deterministic 50/50 split per (exp, ccd),
        # scored strictly on held-out DR1-confirmed clean isolated stars)
        in_dr1_exp = np.isin(exp, dr1_exps)
        sub_idx = np.flatnonzero(in_dr1_exp)
        sub_exp = exp[sub_idx]
        sub_ccd = ccd[sub_idx]
        sub_x, sub_y = x[sub_idx], y[sub_idx]
        sub_T, sub_e1, sub_e2 = T[sub_idx], e1[sub_idx], e2[sub_idx]
        sub_clean = is_dr1_clean[sub_idx]

        # Group by (exp, ccd)
        key_ec = sub_exp.astype(np.int64) * 64 + sub_ccd.astype(np.int64)
        order = np.argsort(key_ec, kind="stable")
        k_sorted = key_ec[order]
        _, starts = np.unique(k_sorted, return_index=True)
        ends = np.append(starts[1:], len(order))

        eval_T, eval_e1, eval_e2, eval_edge, eval_fwhm, eval_nstar = [], [], [], [], [], []
        preds = {m: ([], [], []) for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf")}
        max_parity_deg1 = 0.0
        max_parity_rbf = 0.0
        n_ccds_eval = 0

        rng = np.random.default_rng(2026121571)
        for st, en in zip(starts, ends):
            sel = order[st:en]
            n_tot = len(sel)
            if n_tot < 12:
                continue
            c_id = int(sub_ccd[sel[0]])
            e_id = int(sub_exp[sel[0]])
            # Deterministic 50/50 train/test split within CCD
            perm = rng.permutation(n_tot)
            n_tr = n_tot // 2
            tr = sel[perm[:n_tr]]
            te_all = sel[perm[n_tr:]]
            # Score ONLY on Euclid DR1-confirmed clean isolated stars!
            te = te_all[sub_clean[te_all]]
            if len(te) == 0:
                continue

            x_tr, y_tr = sub_x[tr], sub_y[tr]
            T_tr, e1_tr, e2_tr = sub_T[tr], sub_e1[tr], sub_e2[tr]
            x_te, y_te = sub_x[te], sub_y[te]

            # 1. Baseline psfex_deg3
            f_p3 = fit_ccd_poly_psf(x_tr, y_tr, np.column_stack([T_tr, e1_tr, e2_tr]), degree=3, ridge=0.0)
            pr_p3 = predict_ccd_poly_psf(f_p3, x_te, y_te)
            preds["psfex_deg3"][0].append(pr_p3[:, 0])
            preds["psfex_deg3"][1].append(pr_p3[:, 1])
            preds["psfex_deg3"][2].append(pr_p3[:, 2])

            # 2. Standalone ShapePipe static_res_deg1 + parity check vs narcissus.images.psf
            f_sp1 = sp_interp_deg1.fit_ccd(c_id, x_tr, y_tr, T_tr, e1_tr, e2_tr)
            p1_T, p1_e1, p1_e2 = sp_interp_deg1.predict_ccd(f_sp1, x_te, y_te)
            preds["static_res_deg1"][0].append(p1_T)
            preds["static_res_deg1"][1].append(p1_e1)
            preds["static_res_deg1"][2].append(p1_e2)

            f_n1 = fit_static_template_residual_psf(
                c_id, x_tr, y_tr, T_tr, e1_tr, e2_tr, heldout_tpl, method="poly", degree=1, ridge=1e-2
            )
            n1_T, n1_e1, n1_e2 = predict_static_template_residual_psf(f_n1, heldout_tpl, x_te, y_te)
            max_parity_deg1 = max(
                max_parity_deg1,
                float(np.max(np.abs(p1_T - n1_T))),
                float(np.max(np.abs(p1_e1 - n1_e1))),
                float(np.max(np.abs(p1_e2 - n1_e2))),
            )

            # 3. Standalone ShapePipe static_res_rbf + parity check vs narcissus.images.psf
            f_spr = sp_interp_rbf.fit_ccd(c_id, x_tr, y_tr, T_tr, e1_tr, e2_tr)
            pr_T, pr_e1, pr_e2 = sp_interp_rbf.predict_ccd(f_spr, x_te, y_te)
            preds["static_res_rbf"][0].append(pr_T)
            preds["static_res_rbf"][1].append(pr_e1)
            preds["static_res_rbf"][2].append(pr_e2)

            f_nr = fit_static_template_residual_psf(
                c_id, x_tr, y_tr, T_tr, e1_tr, e2_tr, heldout_tpl,
                method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.05,
            )
            nr_T, nr_e1, nr_e2 = predict_static_template_residual_psf(f_nr, heldout_tpl, x_te, y_te)
            max_parity_rbf = max(
                max_parity_rbf,
                float(np.max(np.abs(pr_T - nr_T))),
                float(np.max(np.abs(pr_e1 - nr_e1))),
                float(np.max(np.abs(pr_e2 - nr_e2))),
            )

            eval_T.append(sub_T[te])
            eval_e1.append(sub_e1[te])
            eval_e2.append(sub_e2[te])
            eval_edge.append(ccd_edge_fraction(x_te, y_te))
            eval_fwhm.append(np.full(len(te), exp_fwhm[e_id], dtype=np.float64))
            eval_nstar.append(np.full(len(te), exp_nstar[e_id], dtype=np.float64))
            n_ccds_eval += 1

    eT = np.concatenate(eval_T)
    ee1 = np.concatenate(eval_e1)
    ee2 = np.concatenate(eval_e2)
    eedge = np.concatenate(eval_edge)
    efwhm = np.concatenate(eval_fwhm)
    enstar = np.concatenate(eval_nstar)

    log(
        f"Evaluated {len(eT):,} held-out DR1-confirmed clean stars across {n_ccds_eval:,} exposure-CCDs; "
        f"real-sky parity max_abs_diff: deg1={max_parity_deg1:.3e}, rbf={max_parity_rbf:.3e}"
    )
    assert max_parity_deg1 < 1e-12 and max_parity_rbf < 1e-12

    strata = {
        "all": np.ones(len(eT), dtype=bool),
        "Q1_sparse": enstar <= q25_nstar,
        "sharp_lt055": efwhm < 0.55,
        "Q1_and_sharp": (enstar <= q25_nstar) & (efwhm < 0.55),
    }

    val_summary: dict[str, dict[str, object]] = {}
    for sname, smask in strata.items():
        val_summary[sname] = {}
        for m in ("psfex_deg3", "static_res_deg1", "static_res_rbf"):
            pT = np.concatenate(preds[m][0])[smask]
            pe1 = np.concatenate(preds[m][1])[smask]
            pe2 = np.concatenate(preds[m][2])[smask]
            val_summary[sname][m] = _summarize_residuals(
                eT[smask], ee1[smask], ee2[smask], pT, pe1, pe2, eedge[smask]
            )
        log(
            f"  [{sname}] n={int(np.sum(smask)):,} | "
            f"psfex_deg3 rms_de={val_summary[sname]['psfex_deg3']['rms_de']:.5f} "
            f"(edge/int={val_summary[sname]['psfex_deg3']['edge_to_interior_rms_ratio']:.2f}x) | "
            f"deg1 rms_de={val_summary[sname]['static_res_deg1']['rms_de']:.5f} "
            f"(edge/int={val_summary[sname]['static_res_deg1']['edge_to_interior_rms_ratio']:.2f}x) | "
            f"rbf rms_de={val_summary[sname]['static_res_rbf']['rms_de']:.5f} "
            f"(edge/int={val_summary[sname]['static_res_rbf']['edge_to_interior_rms_ratio']:.2f}x)"
        )

    out = {
        "artifact_dir": str(SHARED_EXPORT_DIR),
        "artifact_files": {k: str(v) for k, v in written.items()},
        "artifact_sizes_bytes": {k: int(v.stat().st_size) for k, v in written.items()},
        "schema": schema_loaded,
        "synthetic_parity_vs_narcissus": parity,
        "real_sky_dr1_validation": {
            "euclid_catalog": "Euclid DR1 Wide North north_h225 (184 deg^2, STRICTLY DR1 - ZERO Q1)",
            "n_dr1_exposures": int(len(dr1_exps)),
            "n_dr1_nights_excluded_from_template": int(len(dr1_nights)),
            "n_training_exposures_heldout_template": int(len(np.unique(exp[keep_train]))),
            "n_training_stars_heldout_template": int(np.sum(keep_train)),
            "n_eval_ccds": int(n_ccds_eval),
            "n_eval_dr1_clean_stars": int(len(eT)),
            "real_sky_parity_deg1_max_abs_diff": float(max_parity_deg1),
            "real_sky_parity_rbf_max_abs_diff": float(max_parity_rbf),
            "strata": val_summary,
        },
        "runtime_s": float(time.time() - t0),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    log(f"DONE in {time.time() - t0:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
