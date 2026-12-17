#!/usr/bin/env python3
"""Curiosity Delta Burst 17 (Stage 2): Strictly Mock / Pure-Theory 5-Bin UNIONS 3x2pt
Fisher (S_8, Omega_m) Shift Budget and Publication-Grade Figures.

HARD BLINDING WALL:
- Uses ONLY pure-theory 3x2pt predictions (ThreeByTwoEngine), analytic Gaussian+SSC+cNG
  covariance, fiducial n(z) curves, and Stage 1 Euclid DR1 x frostz x DESI DR1 lens
  blending measurements.
- NEVER loads any real UNIONS galaxy shear (e1, e2), real data vectors, or unblinded
  cosmology.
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

from narcissus.redshift.lens_blending_forensics import propagate_fisher_bias  # noqa: E402

# Load pure-theory ThreeByTwoEngine (uses legacy narcissus.theory from narcissus-river4)
SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w10/papers/tomographic/3x2pt/blinded_validation")
NARC_R4_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river4/src")
for mod_name in [k for k in list(sys.modules) if k == "narcissus" or k.startswith("narcissus.")]:
    if mod_name != "narcissus.redshift.lens_blending_forensics":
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

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst17_dr1_frostz_lens_blending.json")
STAGE1_NPZ = Path("/project/6001537/cmurray/holiday_watershed/delta/burst17_dr1_frostz_lens_samples.npz")
W10_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave10_frostz_som_nz.json")
W12_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave12_l5_bright_som_nz_and_alpha.json")
META_5BIN_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
)

OUT_FISHER_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst17_mock_fisher_3x2pt_budget.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_burst17_dr1_lens_blending_and_wise_crowding.png"
FIG2_PATH = FIG_DIR / "delta_burst17_desi_photoz_and_mock_3x2pt_budget.png"

BIN_NAMES = ["L1", "L2", "L3", "L4", "L5_unwise_bright"]
BIN_SHORT = ["L1", "L2", "L3", "L4", "L5\n(unWISE)"]


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def build_pure_theory_5bin_engine() -> tuple[ThreeByTwoEngine, dict, dict]:
    """Construct pure-theory 5-bin (opt_4bin_strat_q70 + L5_unwise_bright) ThreeByTwoEngine.
    Reads ONLY fiducial n(z) and JSON metadata — ZERO real data vectors or shear!
    """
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


def run_mock_fisher_budget(stage1: dict, t0: float) -> dict:
    """Propagate Stage 1 measured blend/crowding/star/boost effects into a strictly
    mock/Fisher 5-bin UNIONS 3x2pt (S_8, Omega_m) shift budget.
    """
    engine, meta, cfg = build_pure_theory_5bin_engine()
    fid = cfg["fiducial_cosmology"]
    om_fid = float(fid["omega_m"])
    s8_fid = float(fid["S_8"])
    b1_fid = np.asarray(meta["b1_fid"], dtype=np.float64)
    a_ia_fid = float(fid["A_IA"])
    alpha_mag = jnp.asarray(meta["alpha_mag_flux"], dtype=jnp.float64)

    # Production scale-cut masks (EFT 8/6 Mpc/h + theta <= 100' for w/gamma_t)
    masks = build_scale_cut_mask(
        engine.theta_arcmin,
        meta["z_means_som_deep"],
        cfg,
        mode="eft_1loop",
    )
    # Apply theta <= 100' cut on w and gamma_t matching River 2 Wave 5-6 production
    th_le100 = engine.theta_arcmin <= 100.0
    masks["w"] = masks["w"] & th_le100[None, :]
    masks["gt"] = masks["gt"] & th_le100[None, None, :]

    # Pure-theory analytic Gaussian + SSC + cNG covariance at effective overlap area
    area_eff = float(np.mean(meta["area_lens_per_bin_deg2"]))  # ~3593 deg^2
    cov_dict = engine.compute_analytic_covariance(
        omega_m=om_fid, S_8=s8_fid, b1=b1_fid, include_ssc=True, include_cng=True, area_deg2=area_eff
    )
    cov_full = np.asarray(cov_dict["cov_total"], dtype=np.float64)
    # Build flat boolean mask matching engine.flatten_dv ordering: xi_p, xi_m, gamma_t, w
    flat_mask = np.concatenate(
        [
            masks["xi_p"].ravel(),
            masks["xi_m"].ravel(),
            masks["gt"].ravel(),
            masks["w"].ravel(),
        ]
    )
    cov = cov_full[np.ix_(flat_mask, flat_mask)]
    cov = 0.5 * (cov + cov.T)
    n_d = int(cov.shape[0])
    log(f"Built pure-theory 5-bin 3x2pt covariance ({n_d}x{n_d}, area_eff={area_eff:.1f} deg^2).", t0)

    def predict_flat(
        s8: float = s8_fid,
        om: float = om_fid,
        b1: np.ndarray = b1_fid,
        a_ia: float = a_ia_fid,
        dz_l: np.ndarray | None = None,
        dz_s: np.ndarray | None = None,
        m_s: np.ndarray | None = None,
        w_scale: np.ndarray | None = None,
        gt_scale: np.ndarray | None = None,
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
        xip = np.asarray(dv["xi_p"], dtype=np.float64)
        xim = np.asarray(dv["xi_m"], dtype=np.float64)
        gt = np.asarray(dv["gt"], dtype=np.float64)
        w = np.asarray(dv["w"], dtype=np.float64)
        if w_scale is not None:
            w = w * w_scale[:, None]
        if gt_scale is not None:
            gt = gt * gt_scale
        return np.concatenate([xip[masks["xi_p"]], xim[masks["xi_m"]], gt[masks["gt"]], w[masks["w"]]])

    d_fid = predict_flat()

    # 21-parameter Fisher matrix: [S_8, Omega_m, b1_L1..L5, A_IA, dz_L1..L5, dz_S1..S4, m_S1..S4]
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

    def fd_col(col_idx: int, step: float, **kwargs_plus_minus) -> None:
        pass

    # S_8 and Omega_m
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

    # Calibrated Gaussian priors (matching production 5-bin River 2 Wave 5-6)
    prior_prec = np.zeros((n_p, n_p), dtype=np.float64)
    # Weak physical prior on A_IA (sigma = 2.0)
    prior_prec[7, 7] = 1.0 / (2.0**2)
    # Calibrated lens dz priors (SOM+DESI WZ)
    for i, sig in enumerate(meta["dz_sigma_total"]):
        prior_prec[8 + i, 8 + i] = 1.0 / (float(sig) ** 2)
    # Source dz and m priors
    for i, sb in enumerate(cfg["survey"]["source_bins"]):
        prior_prec[13 + i, 13 + i] = 1.0 / (float(sb["dz_prior_sigma"]) ** 2)
        prior_prec[17 + i, 17 + i] = 1.0 / (float(sb["m_prior_sigma"]) ** 2)

    # Extract measured per-bin Stage 1 quantities
    dz_total_uncal = np.zeros(5, dtype=np.float64)
    dz_opt_uncal = np.zeros(5, dtype=np.float64)
    dz_wise_uncal = np.zeros(5, dtype=np.float64)
    f_star = np.zeros(5, dtype=np.float64)
    f_opt_phys = np.zeros(5, dtype=np.float64)

    for i, bname in enumerate(BIN_NAMES):
        b = stage1["bins"][bname]
        f_star[i] = float(b["f_star_or_point"])
        f_opt_obs = float(b["f_blend_opt"]["ge_05pct"])
        f_opt_phys[i] = f_opt_obs * float(b["random_excess"]["opt_phys_excess_frac"])
        # Use DESI DR1 spec-z where N_DESI >= 30 (L1-L4), and Euclid DR1 space-resolved VIS+NIR
        # photo-z (zero 6'' WISE beam) for L5_unwise_bright (N_DR1=435 vs N_DESI=5)
        n_desi = int(b["desi_forensics"]["all"].get("n_spec", 0))
        src_key = "desi_forensics" if n_desi >= 30 else "euclid_dr1_phz_forensics"
        ps = b[src_key].get("population_shifts", {})
        dz_total_uncal[i] = float(ps.get("net_pop_dz_total_all_minus_iso", 0.0))
        dz_opt_uncal[i] = float(ps.get("net_pop_dz_from_opt", 0.0))
        dz_wise_uncal[i] = float(ps.get("net_pop_dz_from_wise", 0.0))

    # Build small-scale boost / lens-source contamination dilution for gamma_t(theta):
    # Physical close-pair excess adds a tiny scale-dependent dilution ~ f_opt_phys * (theta_min/theta)^0.8
    # only for adjacent/overlapping lens-source pairs (s_idx <= l_idx)
    gt_boost_scale = np.ones((5, 4, len(engine.theta_arcmin)), dtype=np.float64)
    th_factor = (engine.theta_arcmin[0] / np.maximum(engine.theta_arcmin, engine.theta_arcmin[0])) ** 0.8
    for i in range(5):
        for j in range(4):
            # Conservative physical close-pair contamination bound: 0.5% * (f_opt_phys / 0.05) at smallest theta
            eps_boost = 0.005 * (f_opt_phys[i] / 0.05) * (1.0 if j <= min(i, 3) else 0.25)
            gt_boost_scale[i, j, :] = 1.0 - eps_boost * th_factor

    # Star / point-source dilution: w -> (1 - f_star)^2 w, gamma_t -> (1 - f_star) gamma_t
    w_star_scale = (1.0 - f_star) ** 2
    gt_star_scale = (1.0 - f_star)[:, None, None] * np.ones((5, 4, len(engine.theta_arcmin)))

    # Differential post-SOM/DESI-WZ residual (10% of uncalibrated shift — conservative bound on
    # wide-vs-calibration footprint crowding variation, since SOM + DESI WZ calibrate the actual blended sky)
    dz_post_cal_res = 0.10 * dz_total_uncal

    dz_l5_only = np.zeros(5)
    dz_l5_only[4] = dz_wise_uncal[4]

    scenarios = {
        "A_uncalibrated_full_blend_and_crowd_dz": predict_flat(dz_l=dz_total_uncal) - d_fid,
        "B_uncalibrated_opt_blend_only_dz": predict_flat(dz_l=dz_opt_uncal) - d_fid,
        "C_uncalibrated_6arcsec_wise_crowd_all_bins_dz": predict_flat(dz_l=dz_wise_uncal) - d_fid,
        "C2_uncalibrated_6arcsec_wise_crowd_L5_only_dz": predict_flat(dz_l=dz_l5_only) - d_fid,
        "D_star_contamination_dilution": predict_flat(w_scale=w_star_scale, gt_scale=gt_star_scale) - d_fid,
        "E_small_scale_gt_physical_pair_boost": predict_flat(gt_scale=gt_boost_scale) - d_fid,
        "F_post_som_wz_calibrated_production_total": (
            predict_flat(dz_l=dz_post_cal_res, w_scale=w_star_scale, gt_scale=gt_star_scale * gt_boost_scale) - d_fid
        ),
    }

    # Evaluate both marginalized (with production SOM+WZ dz_L priors) and unmarginalized (fixed dz_L)
    results_marg = {}
    results_fixed_dzl = {}
    keep_no_dzl = [idx for idx, nm in enumerate(param_names) if not nm.startswith("dz_L")]
    J_nodzl = J[:, keep_no_dzl]
    P_nodzl = prior_prec[np.ix_(keep_no_dzl, keep_no_dzl)]
    names_nodzl = [param_names[idx] for idx in keep_no_dzl]

    for sname, dd in scenarios.items():
        results_marg[sname] = propagate_fisher_bias(J, cov, dd, prior_prec=prior_prec, param_names=param_names)
        results_fixed_dzl[sname] = propagate_fisher_bias(J_nodzl, cov, dd, prior_prec=P_nodzl, param_names=names_nodzl)
        rm = results_marg[sname]["shift_in_sigma"]
        rf = results_fixed_dzl[sname]["shift_in_sigma"]
        log(
            f"  [{sname:44s}] marg: dS8={rm['S_8']:+.4f}sig, dOm={rm['Omega_m']:+.4f}sig | "
            f"fixed_dzL: dS8={rf['S_8']:+.4f}sig, dOm={rf['Omega_m']:+.4f}sig",
            t0,
        )

    out = {
        "metadata": {
            "script": "scripts/run_delta_burst17_mock_fisher_and_figures.py",
            "blinding_guard": "STRICTLY_MOCK_PURE_THEORY_FISHER_ZERO_REAL_SHEAR_OR_DATA",
            "n_data_points": n_d,
            "area_eff_deg2": area_eff,
            "fiducial_S_8": s8_fid,
            "fiducial_Omega_m": om_fid,
            "fisher_sigma_S_8_marg": results_marg["F_post_som_wz_calibrated_production_total"]["sigma_theta"]["S_8"],
            "fisher_sigma_Omega_m_marg": results_marg["F_post_som_wz_calibrated_production_total"]["sigma_theta"]["Omega_m"],
            "fisher_fom_marg": results_marg["F_post_som_wz_calibrated_production_total"]["fom_2d_first_two"],
        },
        "measured_inputs_per_bin": {
            bname: {
                "f_star_or_point": float(f_star[i]),
                "f_opt_phys_excess": float(f_opt_phys[i]),
                "dz_total_uncal": float(dz_total_uncal[i]),
                "dz_opt_uncal": float(dz_opt_uncal[i]),
                "dz_wise_uncal": float(dz_wise_uncal[i]),
                "dz_post_cal_res": float(dz_post_cal_res[i]),
                "som_wz_dz_sigma": float(meta["dz_sigma_total"][i]),
            }
            for i, bname in enumerate(BIN_NAMES)
        },
        "scenarios_marginalized_dzL": results_marg,
        "scenarios_fixed_dzL": results_fixed_dzl,
    }
    OUT_FISHER_JSON.write_text(json.dumps(out, indent=2))
    log(f"Wrote {OUT_FISHER_JSON}", t0)
    return out


def make_figures(stage1: dict, fisher: dict, t0: float) -> None:
    """Generate 2 publication-grade figures in holiday_watershed/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    samp = np.load(STAGE1_NPZ)
    x = np.arange(len(BIN_NAMES))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # =========================================================================
    # Figure 1: Euclid DR1 Optical Blending, 6'' unWISE Crowding, & L5 Systematics
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel A: Optical unrecognized blending & star contamination
    ax = axes[0]
    f_opt_01 = [100.0 * stage1["bins"][b]["f_blend_opt"]["ge_01pct"] for b in BIN_NAMES]
    f_opt_05 = [100.0 * stage1["bins"][b]["f_blend_opt"]["ge_05pct"] for b in BIN_NAMES]
    f_opt_10 = [100.0 * stage1["bins"][b]["f_blend_opt"]["ge_10pct"] for b in BIN_NAMES]
    f_star = [100.0 * stage1["bins"][b]["f_star_or_point"] for b in BIN_NAMES]

    w = 0.20
    ax.bar(x - 1.5 * w, f_opt_01, width=w, color="#4C78A8", label=r"Opt. blend ($0.2''\text{–}1.5''$, $\geq 1\%$)")
    ax.bar(x - 0.5 * w, f_opt_05, width=w, color="#F58518", label=r"Opt. blend ($\geq 5\%$)")
    ax.bar(x + 0.5 * w, f_opt_10, width=w, color="#E45756", label=r"Opt. blend ($\geq 10\%$)")
    ax.bar(x + 1.5 * w, f_star, width=w, color="#54A24B", label="Point-like / star (DR1)")

    # Overlay DR1 Wide VIS<25 cross-check for >=5% optical blend
    w_bins = stage1.get("dr1_wide_vis25_crosscheck", {}).get("bins", {})
    xw, yw = [], []
    for i, b in enumerate(BIN_NAMES):
        if b in w_bins and "f_blend_opt" in w_bins[b]:
            xw.append(i - 0.5 * w)
            yw.append(100.0 * w_bins[b]["f_blend_opt"]["ge_05pct"])
    if xw:
        ax.scatter(xw, yw, marker="D", s=35, color="black", zorder=5, label=r"DR1 Wide VIS<25 ($\geq 5\%$)")

    ax.set_xticks(x)
    ax.set_xticklabels(BIN_SHORT)
    ax.set_ylabel("Fraction of matched lenses [%]")
    ax.set_title("A. Euclid DR1 Optical Blends (<1.5\") & Star Purity")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: 6'' unWISE-beam crowding & random-field close-pair excess
    ax = axes[1]
    f_w_nir25 = [100.0 * stage1["bins"][b]["f_crowd_wise_nir"]["ge_025pct"] for b in BIN_NAMES]
    f_w_vis25 = [100.0 * stage1["bins"][b]["f_crowd_wise_vis"]["ge_025pct"] for b in BIN_NAMES]
    f_w_beam10 = [100.0 * stage1["bins"][b]["f_crowd_w1_beam_nir_gt10pct"] for b in BIN_NAMES]
    f_w_beam25 = [100.0 * stage1["bins"][b]["f_crowd_w1_beam_nir_gt25pct"] for b in BIN_NAMES]

    ax.plot(x, f_w_nir25, "o-", lw=2.0, color="#72B7B2", label=r"NIR $H$ neighbor $1.5''\text{–}6''$ ($\geq 25\%$)")
    ax.plot(x, f_w_vis25, "s--", lw=1.6, color="#4C78A8", label=r"VIS neighbor $1.5''\text{–}6''$ ($\geq 25\%$)")
    ax.plot(x, f_w_beam10, "^-", lw=2.0, color="#E45756", label=r"W1-PSF-weighted NIR $\geq 10\%$")
    ax.plot(x, f_w_beam25, "v:", lw=1.8, color="#B279A2", label=r"W1-PSF-weighted NIR $\geq 25\%$")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    exc_opt = [stage1["bins"][b]["random_excess"]["opt_excess_ratio"] for b in BIN_NAMES]
    ax2.plot(x, exc_opt, "D-.", lw=1.5, color="#333333", alpha=0.85, label="Opt. excess vs randoms (right)")
    ax2.set_ylabel("Close-pair excess $N_{\\rm obs}/N_{\\rm rand}$ (0.2\"–1.5\")", color="#333333")
    ax2.axhline(1.0, color="#666666", lw=0.8, ls=":")
    ax2.set_ylim(0.0, max(max(exc_opt) * 1.35, 2.2))

    ax.set_xticks(x)
    ax.set_xticklabels(BIN_SHORT)
    ax.set_ylabel("6\" unWISE-beam crowding fraction [%]")
    ax.set_title("B. 6\" unWISE Crowding & Physical Pair Excess")
    ax.grid(axis="y", alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=7.8)

    # Panel C: L5_unwise_bright crowding vs w_sys, depth_opt, snr_w1, W1 flux boost
    ax = axes[2]
    l5_corr = stage1["bins"]["L5_unwise_bright"]["crowding_correlations"]
    prop_keys = ["w_sys", "depth_opt", "psfdepth_w1", "snr_w1", "mref", "mref_minus_m_w1", "szn", "odds"]
    prop_labels = [r"$w_{\rm sys}$", r"$\rm depth_{opt}$", r"$\rm depth_{W1}$", r"$\rm SNR_{W1}$", r"$m_{\rm ref}$", r"$m_{\rm ref}-m_{\rm W1}$", r"$\sigma_z/(1+z)$", "ODDS"]
    rhos = [l5_corr[k]["spearman_r"] if k in l5_corr else 0.0 for k in prop_keys]
    colors = ["#E45756" if abs(r) >= 0.05 else "#4C78A8" for r in rhos]
    yp = np.arange(len(prop_keys))
    ax.barh(yp, rhos, color=colors, alpha=0.88)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.axvline(0.05, color="gray", lw=0.8, ls="--")
    ax.axvline(-0.05, color="gray", lw=0.8, ls="--")
    ax.set_yticks(yp)
    ax.set_yticklabels(prop_labels)
    ax.set_xlabel("Spearman $\\rho$ with W1-beam NIR crowding ($L_5$)")
    ax.set_title("C. $L_5$ unWISE Crowding vs Systematics & Photometry")
    ax.grid(axis="x", alpha=0.25)
    lim = max(0.15, max(abs(r) for r in rhos) * 1.25)
    ax.set_xlim(-lim, lim)
    for idx_y, r in enumerate(rhos):
        ax.text(r + (0.004 if r >= 0 else -0.004), idx_y, f"{r:+.3f}", va="center", ha="left" if r >= 0 else "right", fontsize=8)

    area_dr1 = stage1["metadata"]["dr1_north_h225_area_deg2"]
    fig.suptitle(f"Curiosity Delta Burst 17 · Euclid DR1 MER/VIS ({area_dr1:.1f} deg²) × UNIONS frostz Lenses (L1–L5, Strictly Blinded)", fontsize=12, fontweight="bold")
    fig.savefig(FIG1_PATH, dpi=220)
    plt.close(fig)

    # =========================================================================
    # Figure 2: DESI DR1 Stratified Photo-z Forensics & Mock 5-Bin 3x2pt Budget
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)

    # Panel A: DESI DR1 (L1-L4) + Euclid DR1 space-resolved VIS+NIR (L5) outlier rate by crowding
    ax = axes[0]
    w = 0.25
    src_keys = ["desi_forensics" if stage1["bins"][b]["desi_forensics"]["all"].get("n_spec", 0) >= 30 else "euclid_dr1_phz_forensics" for b in BIN_NAMES]
    out_iso = [100.0 * stage1["bins"][b][sk]["isolated"].get("f_outlier", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    out_opt = [100.0 * stage1["bins"][b][sk]["opt_blended"].get("f_outlier", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    out_wise = [100.0 * stage1["bins"][b][sk]["wise_crowded_only"].get("f_outlier", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    err_iso = [100.0 * stage1["bins"][b][sk]["isolated"].get("f_outlier_err", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    err_opt = [100.0 * stage1["bins"][b][sk]["opt_blended"].get("f_outlier_err", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    err_wise = [100.0 * stage1["bins"][b][sk]["wise_crowded_only"].get("f_outlier_err", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]

    ax.bar(x - w, out_iso, width=w, yerr=err_iso, capsize=2.5, color="#4C78A8", label="Isolated")
    ax.bar(x, out_opt, width=w, yerr=err_opt, capsize=2.5, color="#E45756", label="Opt. blended (<1.5\")")
    ax.bar(x + w, out_wise, width=w, yerr=err_wise, capsize=2.5, color="#F58518", label="6\" WISE-crowded only")
    ax.set_xticks(x)
    ax.set_xticklabels(["L1\n(DESI)", "L2\n(DESI)", "L3\n(DESI)", "L4\n(DESI)", "L5\n(DR1 phz)"])
    ax.set_ylabel("Outlier rate $|\\Delta z|/(1+z) > 0.15$ [%]")
    ax.set_title("A. Outlier Rate by Blending Regime (DESI / DR1)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Net population mean-z shift Δ<z>_pop vs production SOM+WZ σ(Δz)
    ax = axes[1]
    dz_tot = [stage1["bins"][b][sk].get("population_shifts", {}).get("net_pop_dz_total_all_minus_iso", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    dz_tot_e = [stage1["bins"][b][sk].get("population_shifts", {}).get("net_pop_dz_total_err", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    dz_opt = [stage1["bins"][b][sk].get("population_shifts", {}).get("net_pop_dz_from_opt", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    dz_wise = [stage1["bins"][b][sk].get("population_shifts", {}).get("net_pop_dz_from_wise", 0.0) for b, sk in zip(BIN_NAMES, src_keys)]
    sig_cal = [fisher["measured_inputs_per_bin"][b]["som_wz_dz_sigma"] for b in BIN_NAMES]

    ax.fill_between(x, [-s for s in sig_cal], sig_cal, color="#DDDDDD", alpha=0.7, label=r"Production SOM+WZ $\pm 1\sigma(\Delta z)$")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.errorbar(x, dz_tot, yerr=dz_tot_e, fmt="o-", color="#222222", lw=2.0, capsize=3, label=r"Total $\Delta\langle z\rangle_{\rm pop}$ (all $-$ iso)")
    ax.plot(x, dz_opt, "s--", color="#E45756", lw=1.6, label='From opt. blends (<1.5")')
    ax.plot(x, dz_wise, "^:", color="#F58518", lw=1.6, label='From 6" WISE crowding')
    ax.set_xticks(x)
    ax.set_xticklabels(BIN_SHORT)
    ax.set_ylabel(r"Net population shift $\Delta\langle z_{\rm spec}\rangle_{\rm pop}$")
    ax.set_title("B. Net Population $\\Delta\\langle z\\rangle$ vs Calibration Budget")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower left", fontsize=8)

    # Panel C: Strictly Mock / Fisher 5-bin 3x2pt (S_8, Omega_m) shift budget
    ax = axes[2]
    scen_order = [
        ("A_uncalibrated_full_blend_and_crowd_dz", "Uncal. full blend+crowd $\\Delta\\langle z\\rangle$"),
        ("B_uncalibrated_opt_blend_only_dz", "Uncal. opt. blends (<1.5\") only"),
        ("C_uncalibrated_6arcsec_wise_crowd_all_bins_dz", "Uncal. 6\" WISE crowding (all bins)"),
        ("C2_uncalibrated_6arcsec_wise_crowd_L5_only_dz", "Uncal. 6\" WISE crowding ($L_5$ only)"),
        ("D_star_contamination_dilution", "DR1 star/point-source dilution"),
        ("E_small_scale_gt_physical_pair_boost", "Small-scale $\\gamma_t$ close-pair boost"),
        ("F_post_som_wz_calibrated_production_total", "Post-SOM/WZ production TOTAL"),
    ]
    ys = np.arange(len(scen_order))
    ds8_m = [fisher["scenarios_marginalized_dzL"][k]["shift_in_sigma"]["S_8"] for k, _ in scen_order]
    dom_m = [fisher["scenarios_marginalized_dzL"][k]["shift_in_sigma"]["Omega_m"] for k, _ in scen_order]
    h = 0.34
    ax.axvspan(-0.1, 0.1, color="#D8F3DC", alpha=0.8, label=r"$\pm 0.1\sigma$ non-blocker gate")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.barh(ys - h / 2, ds8_m, height=h, color="#4C78A8", label=r"$\Delta S_8 / \sigma(S_8)$")
    ax.barh(ys + h / 2, dom_m, height=h, color="#E45756", label=r"$\Delta \Omega_m / \sigma(\Omega_m)$")
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl in scen_order], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel(r"Mock 5-bin 3$\times$2pt Fisher shift [$\sigma$]")
    ax.set_title("C. Mock 5-Bin 3×2pt Shift Budget (Marg. $\\Delta z_L$)")
    ax.grid(axis="x", alpha=0.25)
    max_s = max(0.18, max(max(abs(v) for v in ds8_m), max(abs(v) for v in dom_m)) * 1.25)
    ax.set_xlim(-max_s, max_s)
    ax.legend(frameon=False, loc="lower right", fontsize=8)

    fig.suptitle("Curiosity Delta Burst 17 · DESI DR1 Photo-$z$ Forensics & Strictly Mock 5-Bin 3×2pt Fisher Impact", fontsize=12, fontweight="bold")
    fig.savefig(FIG2_PATH, dpi=220)
    plt.close(fig)
    log(f"Saved figures {FIG1_PATH} and {FIG2_PATH}", t0)


def main() -> None:
    t0 = time.time()
    assert STAGE1_JSON.exists(), f"Missing Stage 1 output: {STAGE1_JSON}"
    stage1 = json.loads(STAGE1_JSON.read_text())
    fisher = run_mock_fisher_budget(stage1, t0)
    make_figures(stage1, fisher, t0)
    log(f"Stage 2 complete in {time.time() - t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
