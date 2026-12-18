#!/usr/bin/env python3
"""Curiosity Delta Burst 26 (Stage 3): End-to-End 5-Bin 3x2pt Mock Fisher & X_lens
Propagation + Publication-Quality Figures.

Propagates:
(a) Measured global SExtractor vs blank-sky mesh background over-subtraction
    (`+0.022 sigma` real SExtractor-minus-mesh; `+0.040 sigma` twin SExtractor-minus-truth;
     and our coadd global blank-sky residual) into tomographic `Delta m(S1-S4)` for
    `gs_0.4_smooth` and `mcal_0.707` (and `mcal_0.5`), and
(b) Measured real-sky lens-centric radial sky moat `<b_res(R)> / sigma_sky` around
    `frostz` `L1-L5` lenses into radial `Delta gamma_t(R) / gamma_t(R)` and effective
    `Delta X_lens(R)` on both production `R_min = 6 Mpc/h` and small `0.1-6 Mpc/h` scales.
Evaluates strictly MOCK 5-bin UNIONS 3x2pt Fisher `(S_8, Omega_m)` shifts against
UNIONS's `0.1 sigma` systematics gate and generates 2 publication-quality PNG figures.

HARD BLINDING WALL:
- Strictly pure-theory `ThreeByTwoEngine` + analytic Gaussian+SSC+cNG covariance +
  Stage 1 synthetic Balrog slopes + Stage 2 empty-sky pixel profiles.
- ZERO real UNIONS galaxy shear, ZERO real data vectors, ZERO unblinded cosmology.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.images.psf.sky_background_forensics import (  # noqa: E402
    SIGN_CONVENTION_NOTE,
    compute_fisher_bias,
    propagate_global_sky_offset_to_tomo_dm,
    propagate_radial_moat_to_gammat_and_xlens,
)

# Load pure-theory ThreeByTwoEngine from sp_validation + narcissus-river4
SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w14/papers/tomographic/3x2pt/blinded_validation")
if not SPVAL_BV.exists():
    SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation/papers/tomographic/3x2pt/blinded_validation")
NARC_R4_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river4/src")
for mod_name in [k for k in list(sys.modules) if k == "narcissus" or k.startswith("narcissus.")]:
    if mod_name != "narcissus.images.psf.sky_background_forensics":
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

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage1_balrog_sky_response.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage2_real_sky_moats.json")
W10_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave10_frostz_som_nz.json")
W12_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave12_l5_bright_som_nz_and_alpha.json")
META_5BIN_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst26_stage3_fisher_and_xlens_budget.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_burst26_pedestal_slope_and_gradient_closure.png"
FIG2_PATH = FIG_DIR / "delta_burst26_real_sky_moats_and_3x2pt_budget.png"

LENS_BINS = ("L1", "L2", "L3", "L4", "L5_unwise_bright")
SOURCE_BINS = ("S1", "S2", "S3", "S4")

# Measured SExtractor over-subtraction offsets from sextractor-background-over-subtracts-three-times-the-mesh
SEX_MINUS_MESH_REAL = 0.0219  # +/- 0.0007 sigma (positive = SExtractor over-subtracts)
SEX_MINUS_TRUTH_TWIN = 0.0404  # +/- 0.0009 sigma
SEX_REAL_MINUS_TWIN = -0.0137  # real galaxies keep +0.0137 sigma more sky than twin under SExtractor


def log(msg: str, t0: float) -> None:
    print(f"[burst26-s3 {time.time() - t0:6.1f}s] {msg}", flush=True)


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


def evaluate_regime(
    engine: ThreeByTwoEngine,
    meta: dict,
    cfg: dict,
    cov_full: np.ndarray,
    stage1: dict,
    stage2: dict,
    *,
    r_min_w_mpch: float,
    r_min_gt_mpch: float,
    t0: float,
) -> dict[str, object]:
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
    theta_min_w = np.rad2deg(r_min_w_mpch / chi_l) * 60.0
    theta_min_gt = np.rad2deg(r_min_gt_mpch / chi_l) * 60.0

    w_mask = np.zeros_like(masks["w"], dtype=bool)
    gt_mask_3d = np.zeros_like(masks["gt"], dtype=bool)
    for i in range(5):
        w_mask[i] = (engine.theta_arcmin >= theta_min_w[i]) & th_le100
        for j in range(4):
            gt_mask_3d[i, j] = (engine.theta_arcmin >= theta_min_gt[i]) & th_le100
    masks["w"] = w_mask
    masks["gt"] = gt_mask_3d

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
        return np.concatenate(
            [
                np.asarray(dv["xi_p"], dtype=np.float64)[masks["xi_p"]],
                np.asarray(dv["xi_m"], dtype=np.float64)[masks["xi_m"]],
                np.asarray(dv["gt"], dtype=np.float64)[masks["gt"]],
                np.asarray(dv["w"], dtype=np.float64)[masks["w"]],
            ]
        )

    dv_fid_dict = engine.predict_real_space(
        omega_m=om_fid,
        S_8=s8_fid,
        b1=jnp.asarray(b1_fid, dtype=jnp.float64),
        A_IA=a_ia_fid,
        dz_l=jnp.zeros(5),
        dz_s=jnp.zeros(4),
        m_s=jnp.zeros(4),
        alpha_mag=alpha_mag,
    )
    d_fid = predict_flat()
    gt_fid_3d = np.asarray(dv_fid_dict["gt"], dtype=np.float64)

    param_names = (
        ["S_8", "Omega_m"]
        + [f"b1_L{i+1}" for i in range(5)]
        + ["A_IA"]
        + [f"dz_L{i+1}" for i in range(5)]
        + [f"dz_S{i+1}" for i in range(4)]
        + [f"m_S{i+1}" for i in range(4)]
    )
    n_p = len(param_names)
    J = np.zeros((n_d, n_p), dtype=np.float64)
    eps_s8, eps_om, eps_b, eps_ia, eps_dz, eps_m = 0.005, 0.005, 0.02, 0.05, 0.003, 0.003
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
        dp[i] = eps_dz
        dm[i] = -eps_dz
        J[:, 8 + i] = (predict_flat(dz_l=dp) - predict_flat(dz_l=dm)) / (2.0 * eps_dz)
    for i in range(4):
        dp, dm = np.zeros(4), np.zeros(4)
        dp[i] = eps_dz
        dm[i] = -eps_dz
        J[:, 13 + i] = (predict_flat(dz_s=dp) - predict_flat(dz_s=dm)) / (2.0 * eps_dz)
    for i in range(4):
        mp, mm = np.zeros(4), np.zeros(4)
        mp[i] = eps_m
        mm[i] = -eps_m
        J[:, 17 + i] = (predict_flat(m_s=mp) - predict_flat(m_s=mm)) / (2.0 * eps_m)

    prior_prec = np.zeros((n_p, n_p), dtype=np.float64)
    prior_prec[7, 7] = 1.0 / (2.0 ** 2)
    for i, sig in enumerate(meta["dz_sigma_total"]):
        prior_prec[8 + i, 8 + i] = 1.0 / (float(sig) ** 2)
    for i, sb in enumerate(cfg["survey"]["source_bins"]):
        prior_prec[13 + i, 13 + i] = 1.0 / (float(sb["dz_prior_sigma"]) ** 2)
        prior_prec[17 + i, 17 + i] = 1.0 / (float(sb["m_prior_sigma"]) ** 2)

    # Fisher with Gaussian nuisance priors: F = J^T C^{-1} J + Prior
    fisher = J.T @ inv_cov @ J + prior_prec
    fcov = np.linalg.inv(fisher)
    sig_s8 = math.sqrt(float(fcov[0, 0]))
    sig_om = math.sqrt(float(fcov[1, 1]))

    def _run_fisher(delta_dv: np.ndarray) -> dict[str, float]:
        dtheta = fcov @ (J.T @ (inv_cov @ delta_dv))
        ds8 = float(dtheta[0])
        dom = float(dtheta[1])
        dchi2 = float(delta_dv @ (inv_cov @ delta_dv))
        return {
            "delta_s8": ds8,
            "sigma_s8": sig_s8,
            "delta_s8_over_sigma": ds8 / sig_s8,
            "delta_om": dom,
            "sigma_om": sig_om,
            "delta_om_over_sigma": dom / sig_om,
            "delta_chi2": dchi2,
        }

    scenarios: dict[str, object] = {}

    # 1. Global SExtractor sky oversubtraction -> tomographic Delta m(S1-S4)
    for est in ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5"):
        slopes_bin = {sb: float(stage1["part_a_pedestal_slopes"][est][sb]["dm_db_slope"]) for sb in SOURCE_BINS}
        errs_bin = {sb: float(stage1["part_a_pedestal_slopes"][est][sb]["dm_db_slope_err"]) for sb in SOURCE_BINS}
        for label, offset_sig in (
            ("sex_minus_mesh_real_0p022", SEX_MINUS_MESH_REAL),
            ("sex_minus_truth_twin_0p040", SEX_MINUS_TRUTH_TWIN),
            ("sex_real_minus_twin_m0p014", SEX_REAL_MINUS_TWIN),
        ):
            dm_map = propagate_global_sky_offset_to_tomo_dm(slopes_bin, errs_bin, offset_sig)
            m_vec = np.array([dm_map[sb][0] for sb in SOURCE_BINS], dtype=np.float64)
            ddv = predict_flat(m_s=m_vec) - d_fid
            scenarios[f"global_{est}_{label}"] = {
                "tomo_dm": {sb: {"dm": dm_map[sb][0], "err": dm_map[sb][1]} for sb in SOURCE_BINS},
                "fisher": _run_fisher(ddv),
            }

    # 2. Lens-centric radial sky moat -> Delta gamma_t(theta) & Delta X_lens(R)
    theta_eng = np.asarray(engine.theta_arcmin, dtype=np.float64)
    for est in ("gs_0.4_smooth", "mcal_0.707"):
        slope_all = float(stage1["part_a_pedestal_slopes"][est]["all"]["dm_db_slope"])
        dgt_dcq = float(stage1["part_b_gradient_curvature"][est]["dgt_dcq"])
        dgt_dgx2 = float(stage1["part_b_gradient_curvature"][est]["dgt_dgx2"])

        dgt_3d = np.zeros_like(gt_fid_3d)
        per_lens_xlens: dict[str, dict[str, float]] = {}
        for i, lname in enumerate(LENS_BINS):
            prof = stage2["all_tiles_global_sub"][lname]
            r_arc = np.asarray(prof["r_mid_arcsec"], dtype=np.float64)
            b_sig = np.asarray(prof["mean_b_sigma"], dtype=np.float64)
            # Subtract random_null to isolate true lens-centric moat
            b_rand = np.asarray(stage2["all_tiles_global_sub"]["random_null"]["mean_b_sigma"], dtype=np.float64)
            b_net = b_sig - b_rand

            xl_prod_list, xl_small_list = [], []
            for j in range(4):
                prop = propagate_radial_moat_to_gammat_and_xlens(
                    theta_eng,
                    chi_l[i],
                    r_arc,
                    b_net,
                    dm_db_slope=slope_all,
                    dgt_dcq_slope=dgt_dcq,
                    dgt_dgx2_slope=dgt_dgx2,
                    gammat_theory=gt_fid_3d[i, j],
                    r_min_mpc_h=r_min_gt_mpch,
                )
                dgt_3d[i, j] = np.asarray(prop["dgt_tot"], dtype=np.float64)
                xl_prod_list.append(float(prop["delta_xlens_prod"]))
                xl_small_list.append(float(prop["delta_xlens_small"]))
            per_lens_xlens[lname] = {
                "delta_xlens_prod": float(np.mean(xl_prod_list)),
                "delta_xlens_small": float(np.mean(xl_small_list)),
                "moat_min_sigma": float(np.nanmin(b_net)),
            }

        # Also evaluate fine small-scale radial grid 6"-1800" (0.03 - 15 Mpc/h) to resolve 19-48" moat
        th_fine_arcmin = np.geomspace(0.10, 30.0, 80)
        fine_profiles: dict[str, dict[str, object]] = {}
        for i, lname in enumerate(LENS_BINS):
            prof = stage2["all_tiles_global_sub"][lname]
            r_arc = np.asarray(prof["r_mid_arcsec"], dtype=np.float64)
            b_sig = np.asarray(prof["mean_b_sigma"], dtype=np.float64)
            b_rand = np.asarray(stage2["all_tiles_global_sub"]["random_null"]["mean_b_sigma"], dtype=np.float64)
            b_net = b_sig - b_rand

            # Anchor power-law gt(theta) to engine's gt_fid_3d at its innermost angle (S3)
            th0 = float(theta_eng[0])
            gt0 = max(float(gt_fid_3d[i, 2, 0]), 1e-4)
            gt_fine = gt0 * (th_fine_arcmin / th0) ** (-0.8)
            pf_fine = propagate_radial_moat_to_gammat_and_xlens(
                th_fine_arcmin,
                chi_l[i],
                r_arc,
                b_net,
                dm_db_slope=slope_all,
                dgt_dcq_slope=dgt_dcq,
                dgt_dgx2_slope=dgt_dgx2,
                gammat_theory=gt_fine,
                r_min_mpc_h=r_min_gt_mpch,
            )
            per_lens_xlens[lname]["delta_xlens_small_fine_0p1_6mpch"] = float(pf_fine["delta_xlens_small"])
            per_lens_xlens[lname]["max_abs_frac_dgt_small"] = float(np.max(np.abs(pf_fine["frac_dgt"])))
            fine_profiles[lname] = {
                "r_phys_mpc_h": np.asarray(pf_fine["r_phys_mpc_h"]).tolist(),
                "frac_dgt": np.asarray(pf_fine["frac_dgt"]).tolist(),
                "dgt_add": np.asarray(pf_fine["dgt_add"]).tolist(),
                "dgt_mult": np.asarray(pf_fine["dgt_mult"]).tolist(),
            }

        ddv_moat = np.concatenate(
            [
                np.zeros(int(np.sum(masks["xi_p"])), dtype=np.float64),
                np.zeros(int(np.sum(masks["xi_m"])), dtype=np.float64),
                dgt_3d[masks["gt"]],
                np.zeros(int(np.sum(masks["w"])), dtype=np.float64),
            ]
        )
        scenarios[f"lens_moat_{est}"] = {
            "per_lens_xlens": per_lens_xlens,
            "fine_radial_profiles": fine_profiles,
            "mean_delta_xlens_prod": float(np.mean([v["delta_xlens_prod"] for v in per_lens_xlens.values()])),
            "mean_delta_xlens_small": float(np.mean([v["delta_xlens_small_fine_0p1_6mpch"] for v in per_lens_xlens.values()])),
            "fisher": _run_fisher(ddv_moat),
        }

    log(f"Evaluated mock 5-bin 3x2pt Fisher regime R_min=({r_min_w_mpch}, {r_min_gt_mpch}) Mpc/h (N_d={n_d})", t0)
    return {
        "r_min_w_mpch": r_min_w_mpch,
        "r_min_gt_mpch": r_min_gt_mpch,
        "n_data": n_d,
        "sigma_s8": sig_s8,
        "sigma_om": sig_om,
        "scenarios": scenarios,
    }


def make_figure1(stage1: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: Delta m vs delta_b_img / sigma_sky
    ax = axes[0]
    styles = {
        "gs_0.4_smooth": ("#1f77b4", "o", "-", "Decoupled gs_0.4_smooth"),
        "gs_0.4_unw": ("#17becf", "s", "--", "Decoupled gs_0.4_unw"),
        "mcal_0.707": ("#d62728", "^", "-", "mcal_0.707 (unweighted)"),
        "mcal_0.707_smooth": ("#ff7f0e", "v", "--", "mcal_0.707_smooth"),
        "mcal_0.5": ("#9467bd", "D", ":", "mcal_0.5 (ShapePipe cut)"),
    }
    x_grid = np.linspace(-0.055, 0.055, 100)
    # Reference prior genshear slope (+0.079 +/- 0.021)
    ax.fill_between(x_grid, 1e3 * (0.079 - 0.021) * x_grid, 1e3 * (0.079 + 0.021) * x_grid, color="#1f77b4", alpha=0.10, label="Prior genshear (+0.079±0.021/σ)")
    for est, (col, mk, ls, lab) in styles.items():
        d = stage1["part_a_pedestal_slopes"][est]["all"]
        x = np.asarray(d["levels_sigma"])
        y = 1e3 * np.asarray(d["dm_vs_zero"])
        ye = 1e3 * np.asarray(d["dm_vs_zero_err"])
        s = d["dm_db_slope"]
        se = d["dm_db_slope_err"]
        ax.errorbar(x, y, yerr=ye, fmt=mk + ls, color=col, capsize=3, lw=1.6, ms=5, label=f"{lab}: {s:+.3f}±{se:.3f}/σ")
    ax.axvline(-SEX_MINUS_MESH_REAL, color="gray", ls="--", lw=1.0, alpha=0.8)
    ax.axvline(-SEX_MINUS_TRUTH_TWIN, color="black", ls=":", lw=1.0, alpha=0.8)
    ax.text(-SEX_MINUS_MESH_REAL, ax.get_ylim()[0] * 0.85 if ax.get_ylim()[0] < 0 else -4.0, "SEx−mesh\n(−0.022σ)", fontsize=7.5, ha="center", color="gray")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"Residual sky left in image $\delta b_{\rm img} / \sigma_{\rm sky}$  ($<0$ = over-subtraction)")
    ax.set_ylabel(r"$10^3 \times \Delta m(\delta b_{\rm img})$")
    ax.set_title("A. 90°-CRN Sky-Pedestal Closure (20 Tiles, 4.8k–12k Pairs)")
    ax.legend(fontsize=7.3, loc="upper left", frameon=True)

    # Panel B: Tomographic slopes & response/n_eff log-slopes
    ax = axes[1]
    bins_x = ["S1", "S2", "S3", "S4", "All"]
    xpos = np.arange(len(bins_x))
    width = 0.25
    for idx_e, (est, col, lab) in enumerate([
        ("gs_0.4_smooth", "#1f77b4", "gs_0.4_smooth"),
        ("mcal_0.707", "#d62728", "mcal_0.707"),
        ("mcal_0.5", "#9467bd", "mcal_0.5"),
    ]):
        vals = [stage1["part_a_pedestal_slopes"][est][b.lower() if b == "All" else b]["dm_db_slope"] for b in bins_x]
        errs = [stage1["part_a_pedestal_slopes"][est][b.lower() if b == "All" else b]["dm_db_slope_err"] for b in bins_x]
        ax.bar(xpos + (idx_e - 1) * width, vals, width=width, yerr=errs, color=col, alpha=0.85, capsize=3, label=lab)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axhline(0.079, color="#1f77b4", ls=":", lw=1.1, label="Prior genshear (+0.079)")
    ax.set_xticks(xpos)
    ax.set_xticklabels(bins_x)
    ax.set_ylabel(r"Slope $dm / d(\delta b_{\rm img} / \sigma_{\rm sky})$")
    ax.set_title("B. Tomographic $dm/d(bkg/\\sigma)$ Closure (S1–S4)")
    ax.legend(fontsize=8, loc="best")

    # Panel C: Gradient & Quadrupole Curvature shear response
    ax = axes[2]
    metrics = [
        ("dgt_dcq", r"$d\gamma_t / dc_Q$" + "\n(quad. curv.)"),
        ("dgt_dgx2", r"$d\gamma_t / dg_x^2$" + "\n(grad. quad.)"),
        ("dgt_dgx_linear", r"$d\gamma_t / dg_x$" + "\n(linear null)"),
        ("dm_dciso", r"$dm / dc_{\rm iso}$" + "\n(iso. curv.)"),
    ]
    mx = np.arange(len(metrics))
    w2 = 0.34
    for idx_e, (est, col, lab) in enumerate([("gs_0.4_smooth", "#1f77b4", "gs_0.4_smooth"), ("mcal_0.707", "#d62728", "mcal_0.707")]):
        vals = [stage1["part_b_gradient_curvature"][est][m[0]] for m in metrics]
        errs = [stage1["part_b_gradient_curvature"][est][m[0] + "_err"] for m in metrics]
        ax.bar(mx + (idx_e - 0.5) * w2, vals, width=w2, yerr=errs, color=col, alpha=0.85, capsize=3, label=lab)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(mx)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=8.5)
    ax.set_ylabel("Paired CRN Response Coefficient")
    ax.set_title("C. Local Sky Gradient & Curvature Shear Response")
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Curiosity Delta Burst 26: 90°-CRN Sky-Pedestal, Gradient & Curvature Shear-Response Closure (Euclid DR1 Balrog)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_figure2(stage2: dict, stage3: dict) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: Direct real-sky radial empty-sky residual profile
    ax = axes[0]
    curves = [
        ("random_null", "k", "--", "o", "Matched Randoms (Null)"),
        ("L1", "#1f77b4", "-", "s", "frostz L1"),
        ("L2_L3_combined", "#d62728", "-", "^", "frostz L2+L3"),
        ("L4", "#2ca02c", "-", "v", "frostz L4"),
        ("L5_unwise_bright", "#9467bd", "-", "D", "frostz L5 (unWISE)"),
        ("bright_r_lt_18p5", "#ff7f0e", "-", "P", "Bright galaxies (r<18.5)"),
    ]
    for cname, col, ls, mk, lab in curves:
        p = stage2["all_tiles_global_sub"][cname]
        r = np.asarray(p["r_mid_arcsec"])
        y = np.asarray(p["mean_b_sigma"])
        ye = np.asarray(p["err_b_sigma"])
        ax.errorbar(r, y, yerr=ye, fmt=mk + ls, color=col, capsize=2.5, lw=1.5, ms=4.5, label=lab)
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"Angular separation $R$ [arcsec]")
    ax.set_ylabel(r"Empty-sky residual $\langle b_{\rm res}(R) \rangle / \sigma_{\rm sky}$")
    ax.set_title(f"A. Real-Sky Empty-Pixel Moat Profiles ({stage2['meta']['n_tiles_total']} CFIS Tiles)")
    ax.legend(fontsize=7.6, loc="best")

    # Panel B: Propagated radial |Delta gamma_t(R) / gamma_t(R)| across 0.05 - 15 Mpc/h
    ax = axes[1]
    prod = stage3["regimes"]["prod_8_6_mpch"]["scenarios"]
    for est, ls, lab_pre in (("gs_0.4_smooth", "-", "gs_0.4"), ("mcal_0.707", "--", "mcal_0.707")):
        for lname, col, llab in (("L1", "#1f77b4", "L1"), ("L2", "#d62728", "L2"), ("L5_unwise_bright", "#9467bd", "L5")):
            fp = prod[f"lens_moat_{est}"]["fine_radial_profiles"][lname]
            rp = np.asarray(fp["r_phys_mpc_h"])
            fg = 1e3 * np.asarray(fp["frac_dgt"])
            ax.plot(rp, fg, ls=ls, color=col, lw=1.5, alpha=0.85, label=f"{lab_pre} {llab}")
    ax.axvline(6.0, color="k", ls=":", lw=1.4, label=r"Prod. cut $R_{\min}=6\,$Mpc/$h$")
    ax.axhline(0.0, color="k", lw=0.7, alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlim(0.04, 15.0)
    ax.set_xlabel(r"Physical separation $R$ [Mpc/$h$]")
    ax.set_ylabel(r"$10^3 \times \Delta \gamma_t(R) / \gamma_t(R)$ from Sky Moat")
    ax.set_title(r"B. Propagated Radial Moat Bias $\Delta\gamma_t/\gamma_t$ vs $R_{\min}$")
    ax.legend(fontsize=7.3, ncol=2, loc="best")

    # Panel C: Mock 5-bin 3x2pt Fisher |Delta S_8| / sigma & |Delta Omega_m| / sigma vs 0.1 sigma gate
    ax = axes[2]
    sc_list = [
        ("global_gs_0.4_smooth_sex_minus_mesh_real_0p022", "gs_0.4\nSEx−mesh\n(+0.022σ)"),
        ("global_gs_0.4_smooth_sex_minus_truth_twin_0p040", "gs_0.4\nSEx−truth\n(+0.040σ)"),
        ("global_mcal_0.707_sex_minus_mesh_real_0p022", "mcal_0.707\nSEx−mesh\n(+0.022σ)"),
        ("global_mcal_0.707_sex_minus_truth_twin_0p040", "mcal_0.707\nSEx−truth\n(+0.040σ)"),
        ("lens_moat_gs_0.4_smooth", "gs_0.4\nLens Moat\n(6 Mpc/h)"),
        ("lens_moat_mcal_0.707", "mcal_0.707\nLens Moat\n(6 Mpc/h)"),
    ]
    sx = np.arange(len(sc_list))
    s8_vals = [abs(prod[k]["fisher"]["delta_s8_over_sigma"]) for k, _ in sc_list]
    om_vals = [abs(prod[k]["fisher"]["delta_om_over_sigma"]) for k, _ in sc_list]
    ax.bar(sx - 0.18, s8_vals, width=0.35, color="#1f77b4", label=r"$|\Delta S_8| / \sigma$")
    ax.bar(sx + 0.18, om_vals, width=0.35, color="#ff7f0e", label=r"$|\Delta \Omega_m| / \sigma$")
    ax.axhline(0.10, color="#d62728", ls="--", lw=1.4, label="UNIONS 0.1σ gate")
    ax.set_xticks(sx)
    ax.set_xticklabels([lab for _, lab in sc_list], fontsize=7.5)
    ax.set_ylabel(r"Mock 5-Bin 3×2pt Shift [$|\Delta \theta| / \sigma$]")
    ax.set_title("C. Mock 5-Bin 3×2pt Fisher Budget (R_min = 6 Mpc/h)")
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Curiosity Delta Burst 26: Real-Sky Lens Moats, X_lens Propagation & Mock 5-Bin 3×2pt Systematics Budget",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG2_PATH, dpi=180)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    stage1 = json.loads(STAGE1_JSON.read_text())
    stage2 = json.loads(STAGE2_JSON.read_text())
    engine, meta, cfg = build_pure_theory_5bin_engine()

    fid = cfg["fiducial_cosmology"]
    om_fid = float(fid["omega_m"])
    s8_fid = float(fid["S_8"])
    b1_fid = np.asarray(meta["b1_fid"], dtype=np.float64)
    area_eff = float(np.mean(meta["area_lens_per_bin_deg2"]))

    cov_dict = engine.compute_analytic_covariance(
        omega_m=om_fid, S_8=s8_fid, b1=b1_fid, include_ssc=True, include_cng=True, area_deg2=area_eff
    )
    cov_full = np.asarray(cov_dict["cov_total"], dtype=np.float64)
    log(f"Built pure-theory 5-bin 3x2pt covariance ({cov_full.shape[0]}x{cov_full.shape[0]}, area={area_eff:.1f} deg^2)", t0)

    regimes = {
        "prod_8_6_mpch": evaluate_regime(engine, meta, cfg, cov_full, stage1, stage2, r_min_w_mpch=8.0, r_min_gt_mpch=6.0, t0=t0),
        "small_scale_8_1p5_mpch": evaluate_regime(engine, meta, cfg, cov_full, stage1, stage2, r_min_w_mpch=8.0, r_min_gt_mpch=1.5, t0=t0),
    }

    payload = {
        "meta": {
            "burst": "delta-burst26-stage3",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "blinding": "STRICTLY PURE-THEORY MOCK 5-BIN 3x2pt FISHER FORECAST; ZERO real UNIONS shear or data vectors.",
            "area_eff_deg2": area_eff,
            "fiducial_S8": s8_fid,
            "fiducial_Om": om_fid,
            "unions_gate_sigma": 0.10,
            "walltime_s": round(time.time() - t0, 1),
        },
        "regimes": regimes,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON}", t0)

    make_figure1(stage1)
    make_figure2(stage2, payload)
    log(f"Wrote figures: {FIG1_PATH.name}, {FIG2_PATH.name}", t0)

    # Print concise scorecard to log
    prod_s = regimes["prod_8_6_mpch"]["scenarios"]
    for k, v in prod_s.items():
        f = v["fisher"]
        log(
            f"  [prod {k:46s}] dS8/sig = {f['delta_s8_over_sigma']:+.4f} | "
            f"dOm/sig = {f['delta_om_over_sigma']:+.4f} | dchi2 = {f['delta_chi2']:.4f}",
            t0,
        )


if __name__ == "__main__":
    main()
