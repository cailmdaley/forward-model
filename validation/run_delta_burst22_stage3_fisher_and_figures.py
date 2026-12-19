#!/usr/bin/env python3
"""Curiosity Delta Burst 22 (Stage 3): Strictly Mock 5-Bin L5_unwise_bright
3x2pt Fisher Cosmology & X_lens Budget + Publication-Grade Figures.

HARD BLINDING WALL:
- Uses ONLY pure-theory 3x2pt predictions (ThreeByTwoEngine), analytic Gaussian+SSC+cNG
  covariance, fiducial n(z) curves, Stage 1 empirical positions/mags boost & obscuration,
  and Stage 2 synthetic Balrog lens-halo shear-response measurements.
- NEVER loads any real UNIONS galaxy shear (e1, e2), real data vectors, or unblinded cosmology.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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

from narcissus.measure.lens_obscuration_boost import (  # noqa: E402
    compute_fisher_cosmology_and_xlens_shift,
    propagate_boost_obscuration_to_gammat,
)

# Load pure-theory ThreeByTwoEngine (uses legacy narcissus.theory from narcissus-river4)
SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w12/papers/tomographic/3x2pt/blinded_validation")
NARC_R4_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river4/src")
for mod_name in [k for k in list(sys.modules) if k == "narcissus" or k.startswith("narcissus.")]:
    if mod_name != "narcissus.measure.lens_obscuration_boost":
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


def comoving_distance_mpc_h(z: float, omega_m: float) -> float:
    """Flat-LCDM comoving distance chi(z) in Mpc/h."""
    zs = np.linspace(0.0, float(z), 512)
    ez = np.sqrt(omega_m * (1.0 + zs) ** 3 + (1.0 - omega_m))
    return float(2997.92458 * np.trapezoid(1.0 / ez, zs))

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst22_stage1_boost_obscuration.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst22_stage2_balrog_lens_halo.json")
W10_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave10_frostz_som_nz.json")
W12_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave12_l5_bright_som_nz_and_alpha.json")
META_5BIN_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst22_stage3_fisher_xlens_budget.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_burst22_empirical_boost_and_obscuration.png"
FIG2_PATH = FIG_DIR / "delta_burst22_balrog_halo_and_3x2pt_xlens_budget.png"

LENS_BINS = ("L1", "L2", "L3", "L4", "L5_unwise_bright")
LENS_SHORT = ("L1", "L2", "L3", "L4", "L5 (unWISE)")
SOURCE_BINS = ("S1", "S2", "S3", "S4")


def log(msg: str, t0: float) -> None:
    print(f"[burst22-s3 {time.time() - t0:6.1f}s] {msg}", flush=True)


def build_pure_theory_5bin_engine() -> tuple[ThreeByTwoEngine, dict, dict]:
    """Construct pure-theory 5-bin (opt_4bin_strat_q70 + L5_unwise_bright) ThreeByTwoEngine."""
    cfg = load_analysis_config()
    meta = json.loads(META_5BIN_JSON.read_text())
    w10 = json.loads(W10_NZ_JSON.read_text())
    w12 = json.loads(W12_NZ_JSON.read_text())

    z_s, nz_s = load_source_nz()
    z_l = np.asarray(w10["opt_4bin_strat_q70"]["nz_curves"]["1"]["z"], dtype=np.float64)
    nz_cols = []
    for k in ("1", "2", "3", "4"):
        col = np.asarray(w10["opt_4bin_strat_q70"]["nz_curves"][k]["nz_som_deep"], dtype=np.float64)
        col = np.maximum(col, 0.0)
        col /= np.trapezoid(col, z_l)
        nz_cols.append(col)
    z_l5 = np.asarray(w12["som_nz"]["nz_curves"]["z"], dtype=np.float64)
    nz_l5_raw = np.maximum(np.asarray(w12["som_nz"]["nz_curves"]["nz_som_deep"], dtype=np.float64), 0.0)
    nz_l5 = np.interp(z_l, z_l5, nz_l5_raw, left=0.0, right=0.0)
    nz_l5 /= np.trapezoid(nz_l5, z_l)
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
        np.concatenate(
            [
                np.arange(2, 50, 1, dtype=np.float64),
                np.geomspace(50, 6000, 140, dtype=np.float64),
            ]
        )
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


def interp_log_theta(
    theta_target: np.ndarray,
    theta_src: np.ndarray,
    vals_src: np.ndarray,
    *,
    right_val: float,
) -> np.ndarray:
    """Log-theta interpolation with clean clamping at inner/outer boundaries."""
    fin = np.isfinite(theta_src) & np.isfinite(vals_src) & (theta_src > 0.0)
    if not np.any(fin):
        return np.full_like(theta_target, right_val, dtype=np.float64)
    x_t = np.log(np.maximum(theta_target, 1e-6))
    x_s = np.log(np.maximum(theta_src[fin], 1e-6))
    v_s = vals_src[fin]
    return np.interp(x_t, x_s, v_s, left=float(v_s[0]), right=right_val)


def evaluate_scale_cut_regime(
    engine: ThreeByTwoEngine,
    meta: dict,
    cfg: dict,
    cov_full: np.ndarray,
    stage1: dict,
    stage2: dict,
    *,
    r_min_w_mpch: float,
    r_min_gt_mpch: float,
    regime_label: str,
    t0: float,
) -> dict[str, object]:
    """Evaluate all 6 systematic scenarios in a given (R_min_w, R_min_gt) scale-cut regime."""
    fid = cfg["fiducial_cosmology"]
    om_fid = float(fid["omega_m"])
    s8_fid = float(fid["S_8"])
    b1_fid = np.asarray(meta["b1_fid"], dtype=np.float64)
    a_ia_fid = float(fid["A_IA"])
    alpha_mag = jnp.asarray(meta["alpha_mag_flux"], dtype=jnp.float64)
    z_means = np.asarray(meta["z_means_som_deep"], dtype=np.float64)

    # Start from production EFT mask and set custom R_min_w / R_min_gt on w and gamma_t
    masks = build_scale_cut_mask(engine.theta_arcmin, meta["z_means_som_deep"], cfg, mode="eft_1loop")
    th_le100 = engine.theta_arcmin <= 100.0
    chi_l = np.array([float(comoving_distance_mpc_h(z, om_fid)) for z in z_means], dtype=np.float64)
    theta_min_w_arcmin = np.rad2deg(r_min_w_mpch / chi_l) * 60.0
    theta_min_gt_arcmin = np.rad2deg(r_min_gt_mpch / chi_l) * 60.0

    w_mask = np.zeros_like(masks["w"], dtype=bool)
    gt_mask_3d = np.zeros_like(masks["gt"], dtype=bool)
    for i in range(5):
        w_mask[i] = (engine.theta_arcmin >= theta_min_w_arcmin[i]) & th_le100
        for j in range(4):
            gt_mask_3d[i, j] = (engine.theta_arcmin >= theta_min_gt_arcmin[i]) & th_le100
    masks["w"] = w_mask
    masks["gt"] = gt_mask_3d

    flat_mask = np.concatenate(
        [masks["xi_p"].ravel(), masks["xi_m"].ravel(), masks["gt"].ravel(), masks["w"].ravel()]
    )
    cov = cov_full[np.ix_(flat_mask, flat_mask)]
    cov = 0.5 * (cov + cov.T)
    inv_cov = np.linalg.inv(cov)
    n_d = int(cov.shape[0])

    n_xip = int(np.sum(masks["xi_p"]))
    n_xim = int(np.sum(masks["xi_m"]))
    n_gt = int(np.sum(masks["gt"]))
    n_w = int(np.sum(masks["w"]))
    gt_flat_mask = np.zeros(n_d, dtype=bool)
    gt_flat_mask[n_xip + n_xim : n_xip + n_xim + n_gt] = True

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
    gt_fid_3d = np.asarray(dv_fid_dict["gt"], dtype=np.float64)
    d_fid = predict_flat()

    # 21-parameter Fisher matrix matching production 5-bin campaign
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
    prior_prec[7, 7] = 1.0 / (2.0**2)
    for i, sig in enumerate(meta["dz_sigma_total"]):
        prior_prec[8 + i, 8 + i] = 1.0 / (float(sig) ** 2)
    for i, sb in enumerate(cfg["survey"]["source_bins"]):
        prior_prec[13 + i, 13 + i] = 1.0 / (float(sb["dz_prior_sigma"]) ** 2)
        prior_prec[17 + i, 17 + i] = 1.0 / (float(sb["m_prior_sigma"]) ** 2)

    # Interpolate Stage 1 (B_DR1, B_UNIONS_w) and Stage 2 (dm_halo, dgammat_add) onto engine.theta_arcmin
    theta_eng = np.asarray(engine.theta_arcmin, dtype=np.float64)
    b_space_3d = np.ones((5, 4, theta_eng.size), dtype=np.float64)
    b_ground_3d = np.ones((5, 4, theta_eng.size), dtype=np.float64)
    for i, lname in enumerate(LENS_BINS):
        for j, sname in enumerate(SOURCE_BINS):
            p = stage1["pairs"][f"{lname}x{sname}"]
            th_s1 = np.asarray(p["theta_arcmin"], dtype=np.float64)
            b_space_3d[i, j] = interp_log_theta(theta_eng, th_s1, np.asarray(p["b_dr1"], dtype=np.float64), right_val=1.0)
            b_ground_3d[i, j] = interp_log_theta(
                theta_eng, th_s1, np.asarray(p["b_unions_w"], dtype=np.float64), right_val=1.0
            )

    def _interp_balrog(est_key: str) -> tuple[np.ndarray, np.ndarray]:
        dm_3d = np.zeros((5, 4, theta_eng.size), dtype=np.float64)
        dg_3d = np.zeros((5, 4, theta_eng.size), dtype=np.float64)
        for i, lname in enumerate(LENS_BINS):
            pb = stage2[est_key]["per_lens_bin"][lname]
            th_s2_arcmin = np.asarray(pb["theta_arcsec"], dtype=np.float64) / 60.0
            # Zero beyond 60" (1.0') where foreground lens halo has decayed to sky background
            dm_i = np.where(
                theta_eng <= 1.0,
                interp_log_theta(theta_eng, th_s2_arcmin, np.asarray(pb["dm_halo"], dtype=np.float64), right_val=0.0),
                0.0,
            )
            dg_i = np.where(
                theta_eng <= 1.0,
                interp_log_theta(
                    theta_eng, th_s2_arcmin, np.asarray(pb["dgammat_add"], dtype=np.float64), right_val=0.0
                ),
                0.0,
            )
            for j in range(4):
                dm_3d[i, j] = dm_i
                dg_3d[i, j] = dg_i
        return dm_3d, dg_3d

    dm_gs, dg_gs = _interp_balrog("gs_0.4_smooth")
    dm_mc, dg_mc = _interp_balrog("mcal_0.707")

    scenarios_spec = [
        ("uncorrected_physical_boost", "uncorrected_boost", None, None),
        ("obscuration_biased_boost", "obscuration_biased_boost", None, None),
        ("balrog_halo_gs04_only", "balrog_halo_shear", dm_gs, dg_gs),
        ("balrog_halo_mcal0707_only", "balrog_halo_shear", dm_mc, dg_mc),
        ("combined_obscuration_plus_gs04", "combined_obscuration_and_halo", dm_gs, dg_gs),
        ("combined_obscuration_plus_mcal0707", "combined_obscuration_and_halo", dm_mc, dg_mc),
    ]

    scenarios_out: dict[str, dict[str, float | bool]] = {}
    for sname, mode, dm_arr, dg_arr in scenarios_spec:
        dgt_3d = np.zeros_like(gt_fid_3d)
        for i in range(5):
            for j in range(4):
                dgt_3d[i, j] = propagate_boost_obscuration_to_gammat(
                    gt_fid_3d[i, j],
                    b_space_3d[i, j],
                    b_ground_3d[i, j],
                    dm_halo=None if dm_arr is None else dm_arr[i, j],
                    dgammat_add=None if dg_arr is None else dg_arr[i, j],
                    mode=mode,
                )
        delta_dv = np.zeros(n_d, dtype=np.float64)
        delta_dv[gt_flat_mask] = dgt_3d[masks["gt"]]
        bud = compute_fisher_cosmology_and_xlens_shift(
            delta_dv, J, inv_cov, gt_flat_mask, d_fid, prior_prec=prior_prec
        )
        ds8_sig = float(bud.delta_sigma_params[0])
        dom_sig = float(bud.delta_sigma_params[1])
        pass_03 = (abs(ds8_sig) < 0.3) and (abs(dom_sig) < 0.3)
        scenarios_out[sname] = {
            "delta_S8": float(bud.delta_params[0]),
            "sigma_S8": float(bud.sigma_params[0]),
            "delta_S8_sigma": ds8_sig,
            "delta_Om": float(bud.delta_params[1]),
            "sigma_Om": float(bud.sigma_params[1]),
            "delta_Om_sigma": dom_sig,
            "delta_chi2": float(bud.delta_chi2),
            "delta_xlens_fixed_cosmo": float(bud.delta_xlens_fixed_cosmo),
            "sigma_xlens_fixed_cosmo": float(bud.sigma_xlens_fixed_cosmo),
            "delta_xlens_marginalized": float(bud.delta_xlens_marginalized),
            "sigma_xlens_marginalized": float(bud.sigma_xlens_marginalized),
            "pass_0p3_sigma": pass_03,
        }
        log(
            f"  [{regime_label}] {sname:35s} | dS8={ds8_sig:+.3f}sig, dOm={dom_sig:+.3f}sig, "
            f"dX_fixed={bud.delta_xlens_fixed_cosmo:+.4f}±{bud.sigma_xlens_fixed_cosmo:.4f}, "
            f"dX_marg={bud.delta_xlens_marginalized:+.4f}±{bud.sigma_xlens_marginalized:.4f}, "
            f"dchi2={bud.delta_chi2:.2f}",
            t0,
        )

    return {
        "r_min_w_mpch": r_min_w_mpch,
        "r_min_gt_mpch": r_min_gt_mpch,
        "theta_min_w_arcmin": theta_min_w_arcmin.tolist(),
        "theta_min_gt_arcmin": theta_min_gt_arcmin.tolist(),
        "n_data_total": n_d,
        "n_gt_points": n_gt,
        "scenarios": scenarios_out,
    }


def make_figure1_empirical_boost_obscuration(stage1: dict, fisher_out: dict) -> None:
    """Figure 1: Empirical UNIONS vs Euclid DR1 boost factors & MegaCam obscuration."""
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.8), sharex=True, constrained_layout=True)

    colors_s = {"S1": "#1f77b4", "S2": "#ff7f0e", "S3": "#2ca02c", "S4": "#d62728"}
    th_6 = fisher_out["regimes"]["prod_8_6_mpch"]["theta_min_gt_arcmin"]
    th_3 = fisher_out["regimes"]["stress_8_3_mpch"]["theta_min_gt_arcmin"]

    for i, (lname, lshort) in enumerate(zip(LENS_BINS, LENS_SHORT)):
        ax_top = axes[0, i]
        ax_bot = axes[1, i]

        # Top: B_DR1 (solid) vs B_UNIONS_w (dashed) for S1..S4
        for sname in SOURCE_BINS:
            p = stage1["pairs"][f"{lname}x{sname}"]
            th = np.asarray(p["theta_arcmin"])
            bd = np.asarray(p["b_dr1"])
            bu = np.asarray(p["b_unions_w"])
            c = colors_s[sname]
            ax_top.plot(th, bd, "-", color=c, lw=1.6, label=f"{sname} (DR1)" if i == 0 else None)
            ax_top.plot(th, bu, "--", color=c, lw=1.3, alpha=0.85, label=f"{sname} (UNIONS)" if i == 0 else None)

        ax_top.axhline(1.0, color="0.4", ls=":", lw=0.9)
        ax_top.axvline(th_6[i], color="k", ls="-.", lw=1.0, label="6 Mpc/h cut" if i == 0 else None)
        ax_top.axvline(th_3[i], color="0.5", ls=":", lw=1.0, label="3 Mpc/h stress" if i == 0 else None)
        ax_top.set_title(f"{lshort}")
        ax_top.set_xscale("log")
        ax_top.set_ylim(0.55, 1.85)
        ax_top.grid(True, alpha=0.25)
        if i == 0:
            ax_top.set_ylabel(r"Boost Factor $B_{ij}(\theta) = DD/DR$")

        # Bottom: MegaCam obscuration 1 - B_UNIONS/B_DR1 for S_all + S1..S4
        p_all = stage1["pairs"][f"{lname}xS_all"]
        th = np.asarray(p_all["theta_arcmin"])
        obs_all = np.asarray(p_all["obscuration_w"])
        err_all = np.asarray(p_all["obscuration_w_err"])
        ax_bot.fill_between(th, obs_all - err_all, obs_all + err_all, color="0.2", alpha=0.20)
        ax_bot.plot(th, obs_all, "k-o", ms=3.2, lw=1.7, label="S_all (w_des)" if i == 0 else None)
        for sname in SOURCE_BINS:
            p = stage1["pairs"][f"{lname}x{sname}"]
            ax_bot.plot(th, np.asarray(p["obscuration_w"]), "-", color=colors_s[sname], lw=1.1, alpha=0.8)

        ax_bot.axhline(0.0, color="0.4", ls=":", lw=0.9)
        ax_bot.axvline(th_6[i], color="k", ls="-.", lw=1.0)
        ax_bot.axvline(th_3[i], color="0.5", ls=":", lw=1.0)
        ax_bot.set_xscale("log")
        ax_bot.set_xlim(0.045, 32.0)
        ax_bot.set_ylim(-0.15, 0.55)
        ax_bot.set_xlabel(r"$\theta$ [arcmin]")
        ax_bot.grid(True, alpha=0.25)
        if i == 0:
            ax_bot.set_ylabel(r"Obscuration $1 - B^{\rm UNIONS}/B^{\rm DR1}$")

    axes[0, 0].legend(fontsize=7.2, ncol=2, loc="upper right", framealpha=0.9)
    axes[1, 0].legend(fontsize=7.8, loc="upper right", framealpha=0.9)
    fig.suptitle(
        "Curiosity Delta Burst 22: Empirical UNIONS vs Euclid DR1 (184 deg²) Boost Factors & MegaCam Lens-Light Obscuration",
        fontsize=12,
        fontweight="bold",
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_figure2_balrog_and_fisher(stage1: dict, stage2: dict, fisher_out: dict) -> None:
    """Figure 2: 20-tile Balrog lens-halo shear response & mock 5-bin 3x2pt / X_lens budget."""
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), constrained_layout=True)

    gs = stage2["gs_0.4_smooth"]["combined_L1_L5"]
    mc = stage2["mcal_0.707"]["combined_L1_L5"]
    r_arcsec = np.asarray(gs["theta_arcsec"])

    # (a) Radial completeness f_det(theta)/f_det_rand vs empirical 1 - obscuration
    ax = axes[0, 0]
    ax.errorbar(
        r_arcsec * 0.97, gs["f_det_rel"], yerr=gs["f_det_rel_err"],
        fmt="o-", color="#1f77b4", lw=1.8, ms=5, capsize=3, label="Balrog gs_0.4_smooth (decoupled 0.02\")"
    )
    ax.errorbar(
        r_arcsec * 1.03, mc["f_det_rel"], yerr=mc["f_det_rel_err"],
        fmt="s--", color="#d62728", lw=1.6, ms=5, capsize=3, label="Balrog mcal_0.707"
    )
    # Overlay empirical mean 1 - obscuration across L1-L5 x S_all
    th_emp_arcsec = np.asarray(stage1["pairs"]["L1xS_all"]["theta_arcmin"]) * 60.0
    obs_stack = np.mean([np.asarray(stage1["pairs"][f"{l}xS_all"]["ratio_unions_w_to_dr1"]) for l in LENS_BINS], axis=0)
    obs_err = np.sqrt(
        np.mean([np.asarray(stage1["pairs"][f"{l}xS_all"]["ratio_unions_w_to_dr1_err"]) ** 2 for l in LENS_BINS], axis=0)
        / 5.0
    )
    m_in = th_emp_arcsec <= 70.0
    ax.errorbar(
        th_emp_arcsec[m_in], obs_stack[m_in], yerr=obs_err[m_in],
        fmt="^:", color="0.15", lw=1.4, ms=5, capsize=3, label=r"Empirical $B^{\rm UNIONS}/B^{\rm DR1}$ (L1–L5 avg)"
    )
    ax.axhline(1.0, color="0.4", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(1.7, 75.0)
    ax.set_ylim(0.35, 1.12)
    ax.set_xlabel(r"Lens–source separation $\theta$ [arcsec]")
    ax.set_ylabel(r"Relative detection / completeness $f_{\rm det}(\theta)/f_{\rm rand}$")
    ax.set_title("(a) Lens-halo source completeness: Balrog vs Euclid DR1 sky")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right")

    # (b) Multiplicative bias shift Delta m_halo(theta)
    ax = axes[0, 1]
    ax.errorbar(
        r_arcsec * 0.97, np.asarray(gs["dm_halo"]) * 100.0, yerr=np.asarray(gs["dm_halo_err"]) * 100.0,
        fmt="o-", color="#1f77b4", lw=1.8, ms=5, capsize=3, label="gs_0.4_smooth (decoupled 0.02\")"
    )
    ax.errorbar(
        r_arcsec * 1.03, np.asarray(mc["dm_halo"]) * 100.0, yerr=np.asarray(mc["dm_halo_err"]) * 100.0,
        fmt="s--", color="#d62728", lw=1.6, ms=5, capsize=3, label="mcal_0.707"
    )
    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.axhspan(-1.0, 1.0, color="0.85", alpha=0.4, label=r"$\pm 1\%$ reference band")
    ax.set_xscale("log")
    ax.set_xlim(1.7, 75.0)
    ax.set_xlabel(r"Lens–source separation $\theta$ [arcsec]")
    ax.set_ylabel(r"Multiplicative shift $\Delta m_{\rm halo}(\theta)$ [%]")
    ax.set_title("(b) 20-tile Balrog lens-halo multiplicative shear-response shift")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # (c) Tangential additive shear leakage Delta gamma_t(theta) & cross-shear null
    ax = axes[1, 0]
    ax.errorbar(
        r_arcsec * 0.96, np.asarray(gs["dgammat_add"]) * 1e4, yerr=np.asarray(gs["dgammat_add_err"]) * 1e4,
        fmt="o-", color="#1f77b4", lw=1.8, ms=5, capsize=3, label=r"gs_0.4_smooth $\Delta\gamma_t$"
    )
    ax.errorbar(
        r_arcsec * 1.04, np.asarray(mc["dgammat_add"]) * 1e4, yerr=np.asarray(mc["dgammat_add_err"]) * 1e4,
        fmt="s--", color="#d62728", lw=1.6, ms=5, capsize=3, label=r"mcal_0.707 $\Delta\gamma_t$"
    )
    ax.errorbar(
        r_arcsec, np.asarray(gs["dgammac_add"]) * 1e4, yerr=np.asarray(gs["dgammac_add_err"]) * 1e4,
        fmt="x:", color="0.45", lw=1.1, ms=4.5, capsize=2, label=r"gs_0.4_smooth $\Delta\gamma_\times$ (null)"
    )
    ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
    ax.set_xscale("log")
    ax.set_xlim(1.7, 75.0)
    ax.set_xlabel(r"Lens–source separation $\theta$ [arcsec]")
    ax.set_ylabel(r"Additive shear leakage $\Delta\gamma_t(\theta)$ [$10^{-4}$]")
    ax.set_title("(c) Foreground lens-light tangential additive shear leakage")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="best")

    # (d) Mock 5-bin 3x2pt Fisher (Delta S_8, Delta Omega_m) & implied Delta X_lens
    ax = axes[1, 1]
    sc_keys = [
        ("uncorrected_physical_boost", "Uncorrected\nboost"),
        ("obscuration_biased_boost", "Obscuration-\nbiased boost"),
        ("balrog_halo_gs04_only", "Balrog halo\n(gs_0.4)"),
        ("balrog_halo_mcal0707_only", "Balrog halo\n(mcal_0.707)"),
        ("combined_obscuration_plus_gs04", "Combined\n(obs + gs_0.4)"),
        ("combined_obscuration_plus_mcal0707", "Combined\n(obs + mcal)"),
    ]
    x = np.arange(len(sc_keys))
    w = 0.20
    p_sc = fisher_out["regimes"]["prod_8_6_mpch"]["scenarios"]
    s_sc = fisher_out["regimes"]["stress_8_3_mpch"]["scenarios"]

    s8_p = [abs(p_sc[k]["delta_S8_sigma"]) for k, _ in sc_keys]
    om_p = [abs(p_sc[k]["delta_Om_sigma"]) for k, _ in sc_keys]
    s8_s = [abs(s_sc[k]["delta_S8_sigma"]) for k, _ in sc_keys]
    om_s = [abs(s_sc[k]["delta_Om_sigma"]) for k, _ in sc_keys]

    ax.bar(x - 1.5 * w, s8_p, width=w, color="#1f77b4", label=r"$|\Delta S_8|/\sigma$ (prod 8/6 Mpc/h)")
    ax.bar(x - 0.5 * w, om_p, width=w, color="#6baed6", label=r"$|\Delta \Omega_m|/\sigma$ (prod 8/6 Mpc/h)")
    ax.bar(x + 0.5 * w, s8_s, width=w, color="#d62728", alpha=0.85, label=r"$|\Delta S_8|/\sigma$ (stress 8/3 Mpc/h)")
    ax.bar(x + 1.5 * w, om_s, width=w, color="#fcae91", alpha=0.90, label=r"$|\Delta \Omega_m|/\sigma$ (stress 8/3 Mpc/h)")

    ax.axhline(0.30, color="k", ls="--", lw=1.3, label=r"UNIONS $0.3\sigma$ budget")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sc_keys], fontsize=8.0)
    ax.set_ylabel(r"Mock 5-bin 3x2pt cosmology shift [$|\Delta\theta|/\sigma$]")
    ax.set_title(r"(d) Mock 5-bin $L5_{\rm unwise\_bright}$ 3x2pt cosmology shift budget")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", ncol=2)

    # Annotate implied Delta X_lens for production obscured boost
    dx_p = p_sc["combined_obscuration_plus_gs04"]["delta_xlens_fixed_cosmo"]
    dx_s = s_sc["combined_obscuration_plus_gs04"]["delta_xlens_fixed_cosmo"]
    ax.text(
        0.02, 0.94,
        f"Implied $\\Delta X_{{\\rm lens}}$ (obs+gs04):\n"
        f"  6 Mpc/h: {dx_p:+.4f}\n"
        f"  3 Mpc/h: {dx_s:+.4f}",
        transform=ax.transAxes,
        va="top", ha="left", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.88, edgecolor="0.7"),
    )

    fig.suptitle(
        "Curiosity Delta Burst 22: 20-Tile Real-Sky Balrog Lens-Halo Shear Response & Mock 5-Bin 3x2pt X_lens Budget",
        fontsize=12,
        fontweight="bold",
    )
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
    log(f"Built pure-theory 5-bin 3x2pt full covariance ({cov_full.shape[0]}x{cov_full.shape[0]}, area={area_eff:.1f} deg^2)", t0)

    regimes = {
        "prod_8_6_mpch": evaluate_scale_cut_regime(
            engine, meta, cfg, cov_full, stage1, stage2,
            r_min_w_mpch=8.0, r_min_gt_mpch=6.0, regime_label="prod 8/6 Mpc/h", t0=t0
        ),
        "stress_8_3_mpch": evaluate_scale_cut_regime(
            engine, meta, cfg, cov_full, stage1, stage2,
            r_min_w_mpch=8.0, r_min_gt_mpch=3.0, regime_label="stress 8/3 Mpc/h", t0=t0
        ),
    }

    payload = {
        "meta": {
            "description": "Curiosity Delta Burst 22 Stage 3: Strictly mock 5-bin L5_unwise_bright 3x2pt Fisher cosmology & X_lens budget",
            "blinding": "STRICTLY PURE-THEORY MOCK FISHER FORECAST; ZERO real UNIONS shear or real data vectors",
            "area_eff_deg2": area_eff,
            "fiducial_S8": s8_fid,
            "fiducial_Om": om_fid,
            "budget_sigma": 0.30,
        },
        "regimes": regimes,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON}", t0)

    make_figure1_empirical_boost_obscuration(stage1, payload)
    make_figure2_balrog_and_fisher(stage1, stage2, payload)
    log(f"Wrote figures: {FIG1_PATH.name}, {FIG2_PATH.name}", t0)


if __name__ == "__main__":
    main()
