#!/usr/bin/env python3
"""River 1 Wave 22 (Stage 3): End-to-End Mock Cosmic-Shear & 5-Bin 3x2pt Fisher
Closure + 2 Publication-Grade PNG Figures + Summary JSON.

Propagates Stage 1 (real MegaCam Euclid-DR1-pure star 40-CCD static M_31 +
atmospheric GP + Zhang+23 templates, and 8,856-tile coadd M_40 stacking) and
Stage 2 (90-deg CRN Euclid DR1 Balrog M_40 mitigation) into strictly MOCK
UNIONS 4,582.4 deg^2 cosmic-shear-only and 5-bin frostz 3x2pt Fisher (S_8, Omega_m)
shifts and FoM cost against UNIONS's 0.1 sigma systematics gate.

HARD BLINDING WALL:
- Strictly pure-theory ThreeByTwoEngine + analytic Gaussian+SSC+cNG covariance +
  Euclid-DR1-pure stars + synthetic Balrog mocks.
- ZERO real UNIONS galaxy shear, ZERO real data vectors, ZERO unblinded cosmology,
  ZERO Euclid Q1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

import importlib.util

REPO_ROOT = Path(__file__).resolve().parents[1]
_mod_path = REPO_ROOT / "src" / "narcissus" / "images" / "psf" / "higher_order_mitigation.py"
_spec = importlib.util.spec_from_file_location("higher_order_mitigation", _mod_path)
assert _spec is not None and _spec.loader is not None
_hom = importlib.util.module_from_spec(_spec)
sys.modules["higher_order_mitigation"] = _hom
_spec.loader.exec_module(_hom)

SIGN_CONVENTION_NOTE = _hom.SIGN_CONVENTION_NOTE
propagate_m40_to_tomo_dm = _hom.propagate_m40_to_tomo_dm
zhang23_fisher_marginalization = _hom.zhang23_fisher_marginalization

SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w14/papers/tomographic/3x2pt/blinded_validation")
if not SPVAL_BV.exists():
    SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation/papers/tomographic/3x2pt/blinded_validation")
NARC_R4_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river4/src")
for mod_name in [k for k in list(sys.modules) if k == "narcissus" or k.startswith("narcissus.")]:
    if mod_name != "narcissus.images.psf.higher_order_mitigation":
        sys.modules.pop(mod_name, None)
sys.path.insert(0, str(NARC_R4_SRC))
sys.path.insert(0, str(SPVAL_BV))

from theory_3x2pt import (  # noqa: E402
    ThreeByTwoEngine,
    build_bessel_matrices,
    build_scale_cut_mask,
    build_theta_grid,
    load_analysis_config,
    load_source_nz,
)

R1W22_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w22_stage1_m40_m31.json")
R1W22_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w22_stage2_balrog_m40.json")
B28_S1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage1_real_sky_higher_moments.json")
B28_S2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage2_balrog_kurtosis_closure.json")

W10_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave10_frostz_som_nz.json")
W12_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave12_l5_bright_som_nz_and_alpha.json")
META_5BIN_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
)

OUT_SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/river1/r1_w22_higher_order_psf_mitigation_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "r1_w22_coadd_m40_wing_stacking_closure.png"
FIG2_PATH = FIG_DIR / "r1_w22_spin2_m31_static_template_and_fisher_closure.png"

SOURCE_BINS = ("S1", "S2", "S3", "S4")
ESTIMATORS = ("gs_0.4_smooth", "mcal_0.707")
UNIONS_AREA_DEG2 = 4582.4


def log(msg: str, t0: float) -> None:
    print(f"[r1w22-s3 {time.time() - t0:6.1f}s] {msg}", flush=True)


def comoving_distance_mpc_h(z: float, omega_m: float) -> float:
    zs = np.linspace(0.0, float(z), 512)
    ez = np.sqrt(omega_m * (1.0 + zs) ** 3 + (1.0 - omega_m))
    return float(2997.92458 * np.trapezoid(1.0 / ez, zs))


def build_pure_theory_5bin_engine() -> tuple[ThreeByTwoEngine, dict, dict]:
    cfg = load_analysis_config()
    meta = json.loads(META_5BIN_JSON.read_text())
    w10 = json.loads(W10_NZ_JSON.read_text())
    w12 = json.loads(W12_NZ_JSON.read_text())

    z_s, nz_s = load_source_nz()
    z_l = np.asarray(w10["opt_4bin_strat_q70"]["nz_curves"]["1"]["z"], dtype=np.float64)
    nz_cols = []
    for k in ("1", "2", "3", "4"):
        nz_k = np.asarray(w10["opt_4bin_strat_q70"]["nz_curves"][k]["nz_som_deep"], dtype=np.float64)
        nz_k = nz_k / np.trapezoid(nz_k, z_l)
        nz_cols.append(nz_k)
    l5_curve = w12["som_nz"]["nz_curves"]
    z_l5 = np.asarray(l5_curve["z"], dtype=np.float64)
    nz_l5_raw = np.asarray(l5_curve["nz_som_deep"], dtype=np.float64)
    nz_l5 = np.interp(z_l, z_l5, nz_l5_raw, left=0.0, right=0.0)
    nz_l5 = nz_l5 / np.trapezoid(nz_l5, z_l)
    nz_cols.append(nz_l5)
    nz_l = np.column_stack(nz_cols)

    lens_meta = {
        "n_bins": 5,
        "z_means": list(meta["z_means_som_deep"]),
        "n_bar_arcmin2": list(meta["n_bar_arcmin2"]),
        "alpha_mag": list(meta["alpha_mag_flux"]),
        "b1_fid": list(meta["b1_fid"]),
        "dz_sigma": list(meta["dz_sigma_total"]),
    }

    _, theta = build_theta_grid(cfg)
    ell_grid = np.unique(
        np.concatenate([np.arange(2, 50, 1, dtype=np.float64), np.geomspace(50, 6000, 140, dtype=np.float64)])
    )
    bessel = build_bessel_matrices(ell_grid, theta)
    z_grid = np.linspace(0.01, 2.4, 96)
    k_grid = np.geomspace(1e-4, 30.0, 180)
    engine = ThreeByTwoEngine(
        z_s=z_s,
        nz_s=nz_s,
        z_l=z_l,
        nz_l=nz_l,
        lens_meta=lens_meta,
        cfg=cfg,
        theta_arcmin=theta,
        ell_grid=ell_grid,
        bessel=bessel,
        z_grid=z_grid,
        k_grid=k_grid,
    )
    return engine, meta, cfg


def _build_add_dv(
    masks: dict[str, np.ndarray],
    theta_eng: np.ndarray,
    tp_dict: dict[str, list[float]],
    alpha_by_bin: dict[str, float],
    *,
    cosmic_shear_only: bool,
) -> np.ndarray:
    theta_tc = np.asarray(tp_dict["theta_arcmin"], dtype=np.float64)
    xip_tc = np.asarray(tp_dict["xi_p"], dtype=np.float64)
    xim_tc = np.asarray(tp_dict["xi_m"], dtype=np.float64)
    xip_interp = np.interp(theta_eng, theta_tc, xip_tc, left=xip_tc[0], right=0.0)
    xim_interp = np.interp(theta_eng, theta_tc, xim_tc, left=xim_tc[0], right=0.0)

    pair_list = [(i, j) for i in range(4) for j in range(i, 4)]
    d_xip = np.zeros_like(masks["xi_p"], dtype=np.float64)
    d_xim = np.zeros_like(masks["xi_m"], dtype=np.float64)
    for pi, (ia, ib) in enumerate(pair_list):
        fac = float(alpha_by_bin[SOURCE_BINS[ia]]) * float(alpha_by_bin[SOURCE_BINS[ib]])
        d_xip[pi] = fac * xip_interp
        d_xim[pi] = fac * xim_interp

    if cosmic_shear_only:
        return np.concatenate([d_xip[masks["xi_p"]], d_xim[masks["xi_m"]]])
    return np.concatenate(
        [
            d_xip[masks["xi_p"]],
            d_xim[masks["xi_m"]],
            np.zeros(int(masks["gt"].sum()), dtype=np.float64),
            np.zeros(int(masks["w"].sum()), dtype=np.float64),
        ]
    )


def evaluate_probe(
    engine: ThreeByTwoEngine,
    meta: dict,
    cfg: dict,
    cov_full: np.ndarray,
    s1: dict,
    s2: dict,
    b28_s1: dict,
    b28_s2: dict,
    *,
    cosmic_shear_only: bool,
) -> dict[str, Any]:
    fid = cfg["fiducial_cosmology"]
    om_fid = float(fid["omega_m"])
    s8_fid = float(fid["S_8"])
    b1_fid = np.asarray(meta["b1_fid"], dtype=np.float64)
    a_ia_fid = float(fid["A_IA"])
    alpha_mag = jnp.asarray(meta["alpha_mag_flux"], dtype=jnp.float64)
    z_means = np.asarray(meta["z_means_som_deep"], dtype=np.float64)

    masks = build_scale_cut_mask(engine.theta_arcmin, meta["z_means_som_deep"], cfg, mode="eft_1loop")
    th_le100 = engine.theta_arcmin <= 100.0
    chi_l = np.array([comoving_distance_mpc_h(z, om_fid) for z in z_means], dtype=np.float64)
    theta_min_w = np.rad2deg(8.0 / chi_l) * 60.0
    theta_min_gt = np.rad2deg(6.0 / chi_l) * 60.0
    w_mask = np.zeros_like(masks["w"], dtype=bool)
    gt_mask_3d = np.zeros_like(masks["gt"], dtype=bool)
    for i in range(5):
        w_mask[i] = (engine.theta_arcmin >= theta_min_w[i]) & th_le100
        for j in range(4):
            gt_mask_3d[i, j] = (engine.theta_arcmin >= theta_min_gt[i]) & th_le100
    masks["w"] = w_mask
    masks["gt"] = gt_mask_3d

    if cosmic_shear_only:
        flat_mask = np.concatenate(
            [
                masks["xi_p"].ravel(),
                masks["xi_m"].ravel(),
                np.zeros(masks["gt"].size, dtype=bool),
                np.zeros(masks["w"].size, dtype=bool),
            ]
        )
    else:
        flat_mask = np.concatenate(
            [masks["xi_p"].ravel(), masks["xi_m"].ravel(), masks["gt"].ravel(), masks["w"].ravel()]
        )

    cov = 0.5 * (cov_full[np.ix_(flat_mask, flat_mask)] + cov_full[np.ix_(flat_mask, flat_mask)].T)
    inv_cov = np.linalg.inv(cov)
    n_d = int(cov.shape[0])

    def predict_flat(
        s8: float = s8_fid,
        om: float = om_fid,
        b1: np.ndarray = b1_fid,
        a_ia: float = a_ia_fid,
        dz_l: np.ndarray | None = None,
        dz_s: np.ndarray | None = None,
        m_s: np.ndarray | None = None,
    ) -> np.ndarray:
        dv = engine.predict_real_space(
            omega_m=om,
            S_8=s8,
            b1=jnp.asarray(b1, dtype=jnp.float64),
            A_IA=a_ia,
            dz_l=jnp.zeros(5) if dz_l is None else jnp.asarray(dz_l, dtype=jnp.float64),
            dz_s=jnp.zeros(4) if dz_s is None else jnp.asarray(dz_s, dtype=jnp.float64),
            m_s=jnp.zeros(4) if m_s is None else jnp.asarray(m_s, dtype=jnp.float64),
            alpha_mag=alpha_mag,
        )
        if cosmic_shear_only:
            return np.concatenate(
                [
                    np.asarray(dv["xi_p"], dtype=np.float64)[masks["xi_p"]],
                    np.asarray(dv["xi_m"], dtype=np.float64)[masks["xi_m"]],
                ]
            )
        return np.concatenate(
            [
                np.asarray(dv["xi_p"], dtype=np.float64)[masks["xi_p"]],
                np.asarray(dv["xi_m"], dtype=np.float64)[masks["xi_m"]],
                np.asarray(dv["gt"], dtype=np.float64)[masks["gt"]],
                np.asarray(dv["w"], dtype=np.float64)[masks["w"]],
            ]
        )

    d_fid = predict_flat()
    eps_s8, eps_om, eps_b, eps_ia, eps_dz, eps_m = 0.005, 0.005, 0.02, 0.05, 0.003, 0.003
    if cosmic_shear_only:
        n_p = 11
        J = np.zeros((n_d, n_p), dtype=np.float64)
        J[:, 0] = (predict_flat(s8=s8_fid + eps_s8) - predict_flat(s8=s8_fid - eps_s8)) / (2.0 * eps_s8)
        J[:, 1] = (predict_flat(om=om_fid + eps_om) - predict_flat(om=om_fid - eps_om)) / (2.0 * eps_om)
        J[:, 2] = (predict_flat(a_ia=a_ia_fid + eps_ia) - predict_flat(a_ia=a_ia_fid - eps_ia)) / (2.0 * eps_ia)
        for i in range(4):
            dp, dm = np.zeros(4), np.zeros(4)
            dp[i], dm[i] = eps_dz, -eps_dz
            J[:, 3 + i] = (predict_flat(dz_s=dp) - predict_flat(dz_s=dm)) / (2.0 * eps_dz)
            mp, mm = np.zeros(4), np.zeros(4)
            mp[i], mm[i] = eps_m, -eps_m
            J[:, 7 + i] = (predict_flat(m_s=mp) - predict_flat(m_s=mm)) / (2.0 * eps_m)
        prior_prec = np.zeros((n_p, n_p), dtype=np.float64)
        prior_prec[2, 2] = 1.0 / (2.0 ** 2)
        for i, sb in enumerate(cfg["survey"]["source_bins"]):
            prior_prec[3 + i, 3 + i] = 1.0 / (float(sb["dz_prior_sigma"]) ** 2)
            prior_prec[7 + i, 7 + i] = 1.0 / (float(sb["m_prior_sigma"]) ** 2)
    else:
        n_p = 21
        J = np.zeros((n_d, n_p), dtype=np.float64)
        J[:, 0] = (predict_flat(s8=s8_fid + eps_s8) - predict_flat(s8=s8_fid - eps_s8)) / (2.0 * eps_s8)
        J[:, 1] = (predict_flat(om=om_fid + eps_om) - predict_flat(om=om_fid - eps_om)) / (2.0 * eps_om)
        for i in range(5):
            bp, bm = b1_fid.copy(), b1_fid.copy()
            bp[i] += eps_b
            bm[i] -= eps_b
            J[:, 2 + i] = (predict_flat(b1=bp) - predict_flat(b1=bm)) / (2.0 * eps_b)
        J[:, 7] = (predict_flat(a_ia=a_ia_fid + eps_ia) - predict_flat(a_ia=a_ia_fid - eps_ia)) / (2.0 * eps_ia)
        for i in range(5):
            dp, dm = np.zeros(5), np.zeros(5)
            dp[i], dm[i] = eps_dz, -eps_dz
            J[:, 8 + i] = (predict_flat(dz_l=dp) - predict_flat(dz_l=dm)) / (2.0 * eps_dz)
        for i in range(4):
            dp, dm = np.zeros(4), np.zeros(4)
            dp[i], dm[i] = eps_dz, -eps_dz
            J[:, 13 + i] = (predict_flat(dz_s=dp) - predict_flat(dz_s=dm)) / (2.0 * eps_dz)
            mp, mm = np.zeros(4), np.zeros(4)
            mp[i], mm[i] = eps_m, -eps_m
            J[:, 17 + i] = (predict_flat(m_s=mp) - predict_flat(m_s=mm)) / (2.0 * eps_m)
        prior_prec = np.zeros((n_p, n_p), dtype=np.float64)
        prior_prec[7, 7] = 1.0 / (2.0 ** 2)
        for i, sig in enumerate(meta["dz_sigma_total"]):
            prior_prec[8 + i, 8 + i] = 1.0 / (float(sig) ** 2)
        for i, sb in enumerate(cfg["survey"]["source_bins"]):
            prior_prec[13 + i, 13 + i] = 1.0 / (float(sb["dz_prior_sigma"]) ** 2)
            prior_prec[17 + i, 17 + i] = 1.0 / (float(sb["m_prior_sigma"]) ** 2)

    theta_eng = np.asarray(engine.theta_arcmin, dtype=np.float64)
    tp_all = s1["part1a_spin2_m31_static_and_gp"]["two_point_1_60_arcmin"]
    m40_surv = s1["part1b_coadd_m40_stacking"]["empirical_8856_tile_survey"]
    dm40_coadd_b28 = float(b28_s1["part1b_coadd_and_single_exp_stamps"]["coadd_summary"]["delta_m40_t2_mean"])
    dm40_single_moffat_8856 = float(m40_surv["single_moffat_dm40_t2"]["mean"])
    dm40_swarp_real_8856 = float(m40_surv["swarp_stacked_realistic_dm40_t2"]["mean"])

    unit_alpha = {b: 1.0 for b in SOURCE_BINS}
    # Zhang+23 two-parameter templates: (1) auto Delta M_31, (2) cross M_31^PSF x Delta M_31
    t_z23_base_1 = _build_add_dv(masks, theta_eng, tp_all["baseline_psfex"], unit_alpha, cosmic_shear_only=cosmic_shear_only)
    t_z23_base_2 = _build_add_dv(
        masks, theta_eng, tp_all["zhang23_m31_psf_x_base_dm31"], unit_alpha, cosmic_shear_only=cosmic_shear_only
    )
    T_z23_base = np.column_stack([t_z23_base_1, t_z23_base_2])

    t_z23_gp8_1 = _build_add_dv(
        masks, theta_eng, tp_all["static_40ccd_plus_gp8_cv"], unit_alpha, cosmic_shear_only=cosmic_shear_only
    )
    t_z23_gp8_2 = _build_add_dv(
        masks, theta_eng, tp_all["zhang23_m31_psf_x_gp8_dm31"], unit_alpha, cosmic_shear_only=cosmic_shear_only
    )
    T_z23_gp8 = np.column_stack([t_z23_gp8_1, t_z23_gp8_2])

    base_ref = zhang23_fisher_marginalization(J, inv_cov, prior_prec, np.zeros(n_d))

    scenarios: dict[str, Any] = {}
    for est in ESTIMATORS:
        slopes_m40 = {b: float(b28_s2["arm_a_radial_kurtosis"]["estimators"][est][b]["dm_d_m40_t2"]) for b in SOURCE_BINS}
        alphas_m31 = {b: float(b28_s2["arm_b_spin2_m31"]["estimators"][est][b]["alpha_m31_iso"]) for b in SOURCE_BINS}

        # Multiplicative M_40 data-vector shifts
        def _ddv_from_dm40(dm40_val: float) -> np.ndarray:
            dm_b = propagate_m40_to_tomo_dm(dm40_val, slopes_m40)
            m_vec = np.asarray([dm_b[b] for b in SOURCE_BINS], dtype=np.float64)
            return predict_flat(m_s=m_vec) - d_fid

        ddv_m40_coadd_b28 = _ddv_from_dm40(dm40_coadd_b28)
        ddv_m40_single_moffat = _ddv_from_dm40(dm40_single_moffat_8856)
        ddv_m40_swarp_real = _ddv_from_dm40(dm40_swarp_real_8856)

        # Direct Stage 2 Balrog pooled Q1-Q4 paired Delta m_b for single_moffat vs swarp_stacked_realistic
        emp_pool = s2["empirical_survey_Q1_Q4_pooled"]["estimators"][est]
        m_balrog_single = np.asarray([float(emp_pool["single_moffat"][b]["dm_vs_swarp_exact"]) for b in SOURCE_BINS])
        m_balrog_swarp_r = np.asarray(
            [float(emp_pool["swarp_stacked_realistic"][b]["dm_vs_swarp_exact"]) for b in SOURCE_BINS]
        )
        ddv_balrog_single = predict_flat(m_s=m_balrog_single) - d_fid
        ddv_balrog_swarp_r = predict_flat(m_s=m_balrog_swarp_r) - d_fid

        # Additive spin-2 M_31 data-vector shifts
        ddv_m31_base = _build_add_dv(
            masks, theta_eng, tp_all["baseline_psfex"], alphas_m31, cosmic_shear_only=cosmic_shear_only
        )
        ddv_m31_static = _build_add_dv(
            masks, theta_eng, tp_all["static_40ccd_deg3_cv"], alphas_m31, cosmic_shear_only=cosmic_shear_only
        )
        ddv_m31_gp8 = _build_add_dv(
            masks, theta_eng, tp_all["static_40ccd_plus_gp8_cv"], alphas_m31, cosmic_shear_only=cosmic_shear_only
        )

        # Evaluate all mitigation stages
        scenarios[f"{est}__m40_coadd_psfex_b28_unmitigated"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_coadd_b28
        )
        scenarios[f"{est}__m40_single_moffat_8856_analytic"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_single_moffat
        )
        scenarios[f"{est}__m40_swarp_stacked_realistic_8856_analytic"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_swarp_real
        )
        scenarios[f"{est}__m40_balrog_single_moffat_Q1_Q4"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_balrog_single
        )
        scenarios[f"{est}__m40_balrog_swarp_realistic_Q1_Q4"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_balrog_swarp_r
        )

        scenarios[f"{est}__m31_baseline_psfex"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_base
        )
        scenarios[f"{est}__m31_static_40ccd_cv"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_static
        )
        scenarios[f"{est}__m31_static_40ccd_plus_gp8_cv"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_gp8
        )
        # Zhang+23 two-parameter marginalization (uninformative flat prior & Balrog-calibrated prior sigma=1.0 on alpha^2)
        scenarios[f"{est}__m31_zhang23_2param_flat_on_baseline"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_base, templates=T_z23_base
        )
        scenarios[f"{est}__m31_zhang23_2param_prior_on_baseline"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_base, templates=T_z23_base, template_prior_sigmas=np.array([5.0, 5.0])
        )
        scenarios[f"{est}__m31_static_gp8_plus_zhang23_2param_flat"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m31_gp8, templates=T_z23_gp8
        )

        # Combined end-to-end totals (M_40 + M_31)
        scenarios[f"{est}__TOTAL_unmitigated_coadd_b28_plus_m31"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_coadd_b28 + ddv_m31_base
        )
        scenarios[f"{est}__TOTAL_swarp_m40_plus_static_gp8_m31"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_swarp_real + ddv_m31_gp8
        )
        scenarios[f"{est}__TOTAL_swarp_m40_plus_static_gp8_plus_zhang23"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_swarp_real + ddv_m31_gp8, templates=T_z23_gp8
        )
        scenarios[f"{est}__TOTAL_swarp_m40_plus_zhang23_only"] = zhang23_fisher_marginalization(
            J, inv_cov, prior_prec, ddv_m40_swarp_real + ddv_m31_base, templates=T_z23_base
        )

    return {
        "n_data": n_d,
        "sigma_S8": base_ref["sigma_s8"],
        "sigma_Om": base_ref["sigma_om"],
        "fom_fid": base_ref["fom"],
        "scenarios": scenarios,
    }


def make_figure1_coadd_m40(s1: dict, s2: dict, probes: dict) -> None:
    """Figure 1: Coadd M_40 wing stacking closure across Delta IQ ladder & 8,856 UNIONS tiles."""
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)

    # Panel A: Delta(M_40/T^2) vs Delta IQ_exp ladder & empirical Q1-P95
    ax = axes[0]
    lad = s1["part1b_coadd_m40_stacking"]["ladder_dIQ_0_to_0p45"]
    lkeys = sorted(lad.keys())
    diq_l = [lad[k]["delta_iq_mean"] for k in lkeys]
    dm40_s_l = [1e3 * lad[k]["single_moffat_dm40_t2_mean"] for k in lkeys]
    dm40_w_l = [1e3 * lad[k]["swarp_real_dm40_t2_mean"] for k in lkeys]

    ax.plot(diq_l, dm40_s_l, "o-", color="#d62728", lw=2.3, ms=6, label=r"Single-Moffat coadd ($\beta=3.51$)")
    ax.plot(diq_l, dm40_w_l, "s-", color="#1f77b4", lw=2.3, ms=6, label="SWarp stacked single-exp PSFEx")
    ax.axhline(0.0, color="0.4", ls="--", lw=1.0)

    emp = s1["part1b_coadd_m40_stacking"]["empirical_stratified_Q1_to_P95"]
    ekeys = [k for k in ("Q1", "Q2", "Q3", "Q4", "P95_extreme") if k in emp]
    ax.scatter(
        [emp[k]["delta_iq_mean"] for k in ekeys],
        [1e3 * emp[k]["single_moffat_dm40_t2_mean"] for k in ekeys],
        s=55,
        marker="D",
        color="#ff7f0e",
        zorder=5,
        label="Empirical UNIONS Q1-P95 (single Moffat)",
    )
    ax.scatter(
        [emp[k]["delta_iq_mean"] for k in ekeys],
        [1e3 * emp[k]["swarp_real_dm40_t2_mean"] for k in ekeys],
        s=55,
        marker="^",
        color="#2ca02c",
        zorder=5,
        label="Empirical UNIONS Q1-P95 (SWarp stack)",
    )
    ax.set_xlabel(r"Within-Tile Seeing Spread $\Delta \mathrm{IQ}_{\rm exp}$ (arcsec)")
    ax.set_ylabel(r"$10^3 \times \Delta(M_{40}/T^2)$")
    ax.set_title("(a) Coadd Radial Kurtosis Residual vs Seeing Spread")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: 90-deg CRN Balrog paired Delta m (%) vs Delta IQ_exp for gs_0.4_smooth & mcal_0.707
    ax = axes[1]
    s2_lad = s2["ladder"]
    lkeys2 = sorted(s2_lad.keys())
    x2 = [s2_lad[k]["delta_iq_mean"] for k in lkeys2]

    for est, col, mk, lbl in (
        ("gs_0.4_smooth", "#d62728", "o", "gs_0.4_smooth"),
        ("mcal_0.707", "#9467bd", "s", "mcal_0.707"),
    ):
        ys_sm = [100.0 * s2_lad[k]["estimators"][est]["single_moffat"]["all"]["dm_vs_swarp_exact"] for k in lkeys2]
        ye_sm = [100.0 * s2_lad[k]["estimators"][est]["single_moffat"]["all"]["dm_vs_swarp_exact_err"] for k in lkeys2]
        ys_sw = [100.0 * s2_lad[k]["estimators"][est]["swarp_stacked_realistic"]["all"]["dm_vs_swarp_exact"] for k in lkeys2]
        ye_sw = [100.0 * s2_lad[k]["estimators"][est]["swarp_stacked_realistic"]["all"]["dm_vs_swarp_exact_err"] for k in lkeys2]
        ax.errorbar(x2, ys_sm, yerr=ye_sm, fmt=f"{mk}-", color=col, lw=2.1, capsize=3, label=f"{lbl}: Single-Moffat coadd")
        ax.errorbar(x2, ys_sw, yerr=ye_sw, fmt=f"{mk}--", color=col, alpha=0.65, lw=1.7, capsize=3, label=f"{lbl}: SWarp stacked")

    ax.axhspan(-0.30, 0.30, color="#2ca02c", alpha=0.10, label=r"UNIONS $|m| < 0.30\%$ budget")
    ax.axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax.set_xlabel(r"Within-Tile Seeing Spread $\Delta \mathrm{IQ}_{\rm exp}$ (arcsec)")
    ax.set_ylabel(r"Paired Balrog $\Delta m$ vs Exact Coadd PSF (%)")
    ax.set_title(r"(b) 90°-CRN Euclid DR1 Balrog $\Delta m$ Closure")
    ax.legend(frameon=False, fontsize=8.0, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel C: Mock UNIONS 4,582.4 deg^2 CS & 3x2pt |Delta S_8| / sigma before vs after SWarp stacking
    ax = axes[2]
    cats = [
        ("Coadd PSFEx\n(Burst 28)", "m40_coadd_psfex_b28_unmitigated"),
        ("Single-Moffat\n(8,856 tiles)", "m40_single_moffat_8856_analytic"),
        ("SWarp Stacked\nSingle-Exp PSF", "m40_swarp_stacked_realistic_8856_analytic"),
    ]
    x = np.arange(len(cats))
    w = 0.20
    cs_s = probes["cosmic_shear_only"]["scenarios"]
    t3_s = probes["three_by_two_5bin"]["scenarios"]

    vals_gs_cs = [abs(cs_s[f"gs_0.4_smooth__{k}"]["delta_s8_over_sigma"]) for _, k in cats]
    vals_gs_3x = [abs(t3_s[f"gs_0.4_smooth__{k}"]["delta_s8_over_sigma"]) for _, k in cats]
    vals_mc_cs = [abs(cs_s[f"mcal_0.707__{k}"]["delta_s8_over_sigma"]) for _, k in cats]
    vals_mc_3x = [abs(t3_s[f"mcal_0.707__{k}"]["delta_s8_over_sigma"]) for _, k in cats]

    ax.bar(x - 1.5 * w, vals_gs_cs, width=w, color="#1f77b4", label="gs_0.4_smooth (CS)")
    ax.bar(x - 0.5 * w, vals_gs_3x, width=w, color="#d62728", label="gs_0.4_smooth (3x2pt)")
    ax.bar(x + 0.5 * w, vals_mc_cs, width=w, color="#aec7e8", edgecolor="#1f77b4", label="mcal_0.707 (CS)")
    ax.bar(x + 1.5 * w, vals_mc_3x, width=w, color="#ff9896", edgecolor="#d62728", label="mcal_0.707 (3x2pt)")
    ax.axhline(0.10, color="k", ls="--", lw=1.4, label=r"UNIONS $0.1\sigma$ gate")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel(r"$|\Delta S_8| / \sigma_{S_8}$ (Mock 4,582 deg$^2$)")
    ax.set_title(r"(c) $M_{40}$ Cosmology Shift: Single Coadd vs SWarp Stack")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "River 1 Wave 22: Coadd Moffat-Wing ($M_{40}$) Closure via Exact SWarp Single-Exposure PSF Stacking (Strictly Euclid DR1 + Mock Fisher)",
        fontsize=12.5,
        y=1.01,
    )
    fig.tight_layout()
    FIG1_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_figure2_m31_and_fisher(s1: dict, probes: dict) -> None:
    """Figure 2: 40-CCD MegaCam static M_31 pattern, held-out xi_+(Delta M_31), and Fisher closure."""
    plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)

    p1a = s1["part1a_spin2_m31_static_and_gp"]

    # Panel A: 40-CCD MegaCam static M_31 pattern before vs after held-out 5-fold CV subtraction
    ax = axes[0]
    ccds = [r["ccd"] for r in p1a["ccd_40_summary"]]
    m1_pre = [1e3 * r["dm31_1_mean"] for r in p1a["ccd_40_summary"]]
    m1_post = [1e3 * r["dm31_1_post_static_mean"] for r in p1a["ccd_40_summary"]]
    m2_pre = [1e3 * r["dm31_2_mean"] for r in p1a["ccd_40_summary"]]
    m2_post = [1e3 * r["dm31_2_post_static_mean"] for r in p1a["ccd_40_summary"]]

    ax.plot(ccds, m1_pre, "o-", ms=4, lw=1.4, color="#d62728", alpha=0.85, label=r"Baseline $\Delta M_{31,1}$")
    ax.plot(ccds, m1_post, "s-", ms=3.5, lw=1.4, color="#1f77b4", label=r"Post-40CCD static $\Delta M_{31,1}$ (CV)")
    ax.plot(ccds, m2_pre, "^--", ms=3.5, lw=1.1, color="#ff7f0e", alpha=0.75, label=r"Baseline $\Delta M_{31,2}$")
    ax.plot(ccds, m2_post, "v--", ms=3.0, lw=1.1, color="#2ca02c", alpha=0.85, label=r"Post-40CCD static $\Delta M_{31,2}$ (CV)")
    ax.axhline(0.0, color="0.4", ls="--", lw=1.0)
    rep_c = p1a["repeatability_chrono_50_50"]
    ax.set_xlabel("MegaCam CCD Number (0-39)")
    ax.set_ylabel(r"$10^3 \times \langle \Delta M_{31} \rangle_{\rm CCD}$")
    ax.set_title(
        f"(a) 40-CCD Static $M_{{31}}$ (Chrono $r_{{CCD}}={rep_c['r_ccd_mean_m31_1']:.2f}/{rep_c['r_ccd_mean_m31_2']:.2f}$)"
    )
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Held-out 1'-60' spin-2 xi_+(Delta M_31) reduction
    ax = axes[1]
    tp = p1a["two_point_1_60_arcmin"]
    th = np.asarray(tp["baseline_psfex"]["theta_arcmin"])
    for key, col, mk, lbl in (
        ("baseline_psfex", "#d62728", "o", "Baseline PSFEx"),
        ("static_40ccd_deg3_cv", "#ff7f0e", "s", "40-CCD Static Template (5-fold CV)"),
        ("static_40ccd_plus_gp8_cv", "#1f77b4", "^", "40-CCD Static + Atmo GP8 (30% holdout)"),
    ):
        y = np.asarray(tp[key]["xi_p"]) * 1e6
        ye = np.asarray(tp[key]["xi_err"]) * 1e6
        ax.errorbar(th, y, yerr=ye, fmt=f"{mk}-", color=col, lw=2.0, ms=5, capsize=2.5, label=lbl)

    ax.axhline(0.0, color="0.4", ls="--", lw=1.0)
    ax.set_xscale("log")
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([1, 2, 5, 10, 20, 60])
    ax.set_xlabel(r"Angular Separation $\theta$ (arcmin)")
    ax.set_ylabel(r"$10^6 \times \xi_+^{\Delta M_{31}}(\theta)$ (normalized $M_{31}$ units)")
    ax.set_title(
        f"(b) Held-Out $\\xi_+^{{\\Delta M_{{31}}}}$ (-{100*p1a['xi_p_positive_sum_reduction_static_gp8']:.0f}% via Static+GP8)"
    )
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.grid(alpha=0.25, which="both")

    # Panel C: End-to-End CS & 5-bin 3x2pt |Delta S_8|/sigma & FoM ratio
    ax = axes[2]
    stages = [
        ("Unmitigated\n(Coadd+M31)", "TOTAL_unmitigated_coadd_b28_plus_m31"),
        ("SWarp M40 +\nStatic+GP8", "TOTAL_swarp_m40_plus_static_gp8_m31"),
        ("SWarp M40 +\nZhang+23", "TOTAL_swarp_m40_plus_zhang23_only"),
        ("Full Stack\n(SWarp+GP8+Z23)", "TOTAL_swarp_m40_plus_static_gp8_plus_zhang23"),
    ]
    x = np.arange(len(stages))
    w = 0.20
    cs_s = probes["cosmic_shear_only"]["scenarios"]
    t3_s = probes["three_by_two_5bin"]["scenarios"]

    v_gs_cs = [abs(cs_s[f"gs_0.4_smooth__{k}"]["delta_s8_over_sigma"]) for _, k in stages]
    v_gs_3x = [abs(t3_s[f"gs_0.4_smooth__{k}"]["delta_s8_over_sigma"]) for _, k in stages]
    v_mc_cs = [abs(cs_s[f"mcal_0.707__{k}"]["delta_s8_over_sigma"]) for _, k in stages]
    v_mc_3x = [abs(t3_s[f"mcal_0.707__{k}"]["delta_s8_over_sigma"]) for _, k in stages]

    ax.bar(x - 1.5 * w, v_gs_cs, width=w, color="#1f77b4", label="gs_0.4_smooth (CS)")
    ax.bar(x - 0.5 * w, v_gs_3x, width=w, color="#d62728", label="gs_0.4_smooth (3x2pt)")
    ax.bar(x + 0.5 * w, v_mc_cs, width=w, color="#aec7e8", edgecolor="#1f77b4", label="mcal_0.707 (CS)")
    ax.bar(x + 1.5 * w, v_mc_3x, width=w, color="#ff9896", edgecolor="#d62728", label="mcal_0.707 (3x2pt)")
    ax.axhline(0.10, color="k", ls="--", lw=1.4, label=r"UNIONS $0.1\sigma$ gate")

    # Annotate FoM retention for recommended SWarp + Zhang+23 marginalization
    fom_cs_z23 = cs_s["gs_0.4_smooth__TOTAL_swarp_m40_plus_zhang23_only"]["fom_ratio"]
    fom_3x_z23 = t3_s["gs_0.4_smooth__TOTAL_swarp_m40_plus_zhang23_only"]["fom_ratio"]
    ax.text(
        0.97,
        0.62,
        f"SWarp+Zhang+23 FoM:\nCS: {100*fom_cs_z23:.2f}%\n3x2pt: {100*fom_3x_z23:.2f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.75", alpha=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8.8)
    ax.set_ylabel(r"Total $|\Delta S_8| / \sigma_{S_8}$ (Mock 4,582 deg$^2$)")
    ax.set_title("(c) End-to-End Higher-Order PSF Closure & FoM")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "River 1 Wave 22: Spin-2 $M_{31}$ 40-CCD Static Template + GP8 & Zhang+23 Marginalization Closure (Euclid DR1 Stars + Mock Fisher)",
        fontsize=12.5,
        y=1.01,
    )
    fig.tight_layout()
    FIG2_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    s1 = json.loads(R1W22_S1_JSON.read_text())
    s2 = json.loads(R1W22_S2_JSON.read_text())
    b28_s1 = json.loads(B28_S1_JSON.read_text())
    b28_s2 = json.loads(B28_S2_JSON.read_text())

    engine, meta, cfg = build_pure_theory_5bin_engine()
    fid = cfg["fiducial_cosmology"]
    om_fid = float(fid["omega_m"])
    s8_fid = float(fid["S_8"])
    b1_fid = np.asarray(meta["b1_fid"], dtype=np.float64)

    cov_dict = engine.compute_analytic_covariance(
        omega_m=om_fid, S_8=s8_fid, b1=b1_fid, include_ssc=True, include_cng=True, area_deg2=UNIONS_AREA_DEG2
    )
    cov_full = np.asarray(cov_dict["cov_total"], dtype=np.float64)
    log(f"Built pure-theory 5-bin covariance ({cov_full.shape[0]}x{cov_full.shape[0]}, area={UNIONS_AREA_DEG2:.1f} deg^2).", t0)

    probes = {
        "cosmic_shear_only": evaluate_probe(engine, meta, cfg, cov_full, s1, s2, b28_s1, b28_s2, cosmic_shear_only=True),
        "three_by_two_5bin": evaluate_probe(engine, meta, cfg, cov_full, s1, s2, b28_s1, b28_s2, cosmic_shear_only=False),
    }

    summary = {
        "meta": {
            "wave": "river-1-wave22-higher-order-psf-m31-m40-mitigation-closure",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "blinding": "STRICTLY Euclid-DR1-pure stars (north_h225, ZERO Q1) + synthetic Balrog mocks + pure-theory 4,582.4 deg^2 Fisher. ZERO real UNIONS galaxy shear, ZERO unblinded cosmology.",
            "area_deg2": UNIONS_AREA_DEG2,
            "unions_gate_sigma": 0.10,
            "walltime_s": round(time.time() - t0, 1),
        },
        "stage1_m40_and_m31": s1,
        "stage2_balrog_m40": s2,
        "stage3_fisher_probes": probes,
        "figures": {
            "fig1_coadd_m40": str(FIG1_PATH),
            "fig2_m31_and_fisher": str(FIG2_PATH),
        },
    }
    OUT_SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    log(f"Wrote {OUT_SUMMARY_JSON}.", t0)

    make_figure1_coadd_m40(s1, s2, probes)
    make_figure2_m31_and_fisher(s1, probes)
    log(f"Wrote figures: {FIG1_PATH.name}, {FIG2_PATH.name}.", t0)

    for pname, pdict in probes.items():
        log(f"=== {pname} (N_d={pdict['n_data']}, sigma_S8={pdict['sigma_S8']:.5f}, FoM={pdict['fom_fid']:.1f}) ===", t0)
        for k, v in pdict["scenarios"].items():
            log(
                f"  {k:52s} | dS8/sig={v['delta_s8_over_sigma']:+.5f} | dOm/sig={v['delta_om_over_sigma']:+.5f} | FoM_rat={v['fom_ratio']:.4f}",
                t0,
            )


if __name__ == "__main__":
    main()
