#!/usr/bin/env python3
"""Curiosity Delta Burst 28 (Stage 3): End-to-End Mock Cosmic-Shear & 5-Bin 3x2pt
Fisher Propagation + 2 Publication-Quality PNG Figures.

Propagates Stage 1's real-sky MegaCam PSFEx 4th-moment residuals (Delta M_40/T^2
radial kurtosis, Delta M_31 spin-2 4th-moment residual, and 1'-60' spatial
correlations) through Stage 2's calibrated S1-S4 90-deg CRN Euclid DR1 Balrog
sensitivity slopes into strictly MOCK UNIONS 4,582.4 deg^2 cosmic-shear-only
and 5-bin frostz 3x2pt Fisher (S_8, Omega_m) shifts against UNIONS's 0.1 sigma
systematics gate.

HARD BLINDING WALL:
- Strictly pure-theory ThreeByTwoEngine + analytic Gaussian+SSC+cNG covariance +
  Stage 1 star/PSF 4th-moment residuals + Stage 2 synthetic Balrog slopes.
- ZERO real UNIONS galaxy shear, ZERO real data vectors, ZERO unblinded cosmology.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from narcissus.images.psf.higher_moments_forensics import (  # noqa: E402
    SIGN_CONVENTION_NOTE,
    propagate_higher_moments_to_tomo_bias,
)

SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation-r4w14/papers/tomographic/3x2pt/blinded_validation")
if not SPVAL_BV.exists():
    SPVAL_BV = Path("/project/6001537/cmurray/holiday_watershed/sp_validation/papers/tomographic/3x2pt/blinded_validation")
NARC_R4_SRC = Path("/project/6001537/cmurray/holiday_watershed/narcissus-river4/src")
for mod_name in [k for k in list(sys.modules) if k == "narcissus" or k.startswith("narcissus.")]:
    if mod_name != "narcissus.images.psf.higher_moments_forensics":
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

STAGE1_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage1_real_sky_higher_moments.json")
STAGE2_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage2_balrog_kurtosis_closure.json")
W10_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave10_frostz_som_nz.json")
W12_NZ_JSON = Path("/project/6001537/cmurray/holiday_watershed/river4/data/wave12_l5_bright_som_nz_and_alpha.json")
META_5BIN_JSON = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.json"
)

OUT_JSON = Path("/project/6001537/cmurray/holiday_watershed/delta/burst28_stage3_fisher_closure.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG1_PATH = FIG_DIR / "delta_burst28_megacam_4th_moments_forensics.png"
FIG2_PATH = FIG_DIR / "delta_burst28_balrog_kurtosis_and_fisher_closure.png"

SOURCE_BINS = ("S1", "S2", "S3", "S4")
ESTIMATORS = ("gs_0.4_smooth", "mcal_0.707", "mcal_0.5")
UNIONS_AREA_DEG2 = 4582.4


def log(msg: str, t0: float) -> None:
    print(f"[burst28-s3 {time.time() - t0:6.1f}s] {msg}", flush=True)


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


def _build_delta_dv_add_m31(
    masks: dict[str, np.ndarray],
    theta_eng: np.ndarray,
    theta_tc: np.ndarray,
    xi_p_m31: np.ndarray,
    xi_m_m31: np.ndarray,
    alpha_by_bin: dict[str, float],
    *,
    cosmic_shear_only: bool,
) -> np.ndarray:
    """Build additive Delta xi_+/-(theta) vector from spin-2 M_31 2-point correlations."""
    xip_interp = np.interp(theta_eng, theta_tc, xi_p_m31, left=xi_p_m31[0], right=0.0)
    xim_interp = np.interp(theta_eng, theta_tc, xi_m_m31, left=xi_m_m31[0], right=0.0)
    # xi_p/xi_m arrays have shape (10, n_theta) for upper-triangular pairs (0,0),(0,1),...,(3,3)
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


def evaluate_fisher_probe(
    engine: ThreeByTwoEngine,
    meta: dict,
    cfg: dict,
    cov_full: np.ndarray,
    stage1: dict,
    stage2: dict,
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
        n_p = 11  # S8, Om, A_IA, dz_S1..4, m_S1..4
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
        n_p = 21  # S8, Om, b1_L1..5, A_IA, dz_L1..5, dz_S1..4, m_S1..4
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

    # Extract Stage 1 measured real-sky residuals
    p1a = stage1["part1a_euclid_dr1_psfex_census"]
    p1b = stage1["part1b_coadd_and_single_exp_stamps"]
    dm40_all = float(p1a["overall"]["all_clean"]["delta_m40_t2_mean"])
    dm40_coadd = float(p1b["coadd_summary"]["delta_m40_t2_mean"])

    # Worst-case seeing excursion (sharp seeing FWHM~0.55") and BFE faint-minus-bright wing steepening
    by_seeing = p1a["by_seeing"]
    dm40_sharp_seeing = float(by_seeing[0]["delta_m40_t2"]) if by_seeing else dm40_all
    by_mag = p1a["by_mag"]
    dm40_faint = float(by_mag[-1]["delta_m40_t2"]) if by_mag else dm40_all
    dm40_bright = float(by_mag[0]["delta_m40_t2"]) if by_mag else dm40_all
    dm40_bfe_stress = dm40_faint - dm40_bright

    tp = p1a["two_point_1_60_arcmin"]
    theta_tc = np.asarray(tp["theta_arcmin"], dtype=np.float64)
    # Exact unit parity verified star-by-star on real exposure 2079612:
    # ShapePipe HSM_M4_1 = <u^4 - v^4> = rho4 * m31_ours (where m31_ours = <u^4 - v^4> / rho4).
    # Converting Stage 1A xi_{HSM_M4} into m31_ours units divides by rho4_psf_med^2 (~ 2.1465^2 = 4.607).
    rho4_psf_med = float(p1a["overall"]["all_clean"]["rho4_psf_med"])
    xi_p_m31 = np.asarray(tp["xi_dm31_plus"], dtype=np.float64) / (rho4_psf_med ** 2)
    xi_m_m31 = np.asarray(tp["xi_dm31_minus"], dtype=np.float64) / (rho4_psf_med ** 2)
    theta_eng = np.asarray(engine.theta_arcmin, dtype=np.float64)

    scenarios: dict[str, Any] = {}
    for est in ESTIMATORS:
        slopes_m40 = {b: float(stage2["arm_a_radial_kurtosis"]["estimators"][est][b]["dm_d_m40_t2"]) for b in SOURCE_BINS}
        alphas_m31 = {b: float(stage2["arm_b_spin2_m31"]["estimators"][est][b]["alpha_m31_iso"]) for b in SOURCE_BINS}

        ddv_add_m31 = _build_delta_dv_add_m31(
            masks, theta_eng, theta_tc, xi_p_m31, xi_m_m31, alphas_m31, cosmic_shear_only=cosmic_shear_only
        )
        scenarios[f"{est}__spin2_m31_only"] = {
            "alpha_m31_by_bin": alphas_m31,
            "fisher": _run_fisher(ddv_add_m31),
        }

        for label, dm40_val_use in (
            ("psfex_all_dr1", dm40_all),
            ("coadd_24tile_heldout", dm40_coadd),
            ("sharp_seeing_0p55_stress", dm40_sharp_seeing),
            ("bfe_faint_minus_bright_stress", dm40_bfe_stress),
        ):
            prop = propagate_higher_moments_to_tomo_bias(dm40_val_use, slopes_m40)
            m_vec = np.asarray([prop["dm_by_bin"][b] for b in SOURCE_BINS], dtype=np.float64)
            ddv_mult = predict_flat(m_s=m_vec) - d_fid
            scenarios[f"{est}__kurtosis_{label}"] = {
                "delta_m40_t2": dm40_val_use,
                "dm_by_bin": prop["dm_by_bin"],
                "fisher": _run_fisher(ddv_mult),
            }
            if label == "psfex_all_dr1":
                scenarios[f"{est}__total_single_exp_kurt_plus_m31"] = {
                    "delta_m40_t2": dm40_val_use,
                    "dm_by_bin": prop["dm_by_bin"],
                    "fisher": _run_fisher(ddv_mult + ddv_add_m31),
                }
            if label == "coadd_24tile_heldout":
                scenarios[f"{est}__total_coadd_kurt_plus_m31"] = {
                    "delta_m40_t2": dm40_val_use,
                    "dm_by_bin": prop["dm_by_bin"],
                    "fisher": _run_fisher(ddv_mult + ddv_add_m31),
                }

    return {
        "n_data": n_d,
        "sigma_S8": sig_s8,
        "sigma_Om": sig_om,
        "scenarios": scenarios,
    }


def make_figure1(stage1: dict) -> None:
    p1a = stage1["part1a_euclid_dr1_psfex_census"]
    p1b = stage1["part1b_coadd_and_single_exp_stamps"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=180)

    # Panel A: Delta(M_40/T^2) & frac Delta rho_4 vs seeing FWHM
    ax = axes[0, 0]
    bs = p1a["by_seeing"]
    xs = [r["x_med"] for r in bs]
    ys = [1e3 * r["delta_m40_t2"] for r in bs]
    ye = [1e3 * r["delta_m40_t2_err"] for r in bs]
    ax.errorbar(xs, ys, yerr=ye, fmt="o-", color="#1f77b4", lw=2, capsize=3, label=r"Single-exp PSFEx ($\Delta(M_{40}/T^2)$)")
    c_tiles = p1b["coadd_tiles"]
    ax.scatter(
        [r["iqfinal"] for r in c_tiles],
        [1e3 * r["delta_m40_t2_med"] for r in c_tiles],
        s=28, alpha=0.65, color="#d62728", marker="s", label=f"24 CFIS coadd tiles (med $\\beta_\\star={p1b['coadd_summary']['beta_star_med']:.2f}$)"
    )
    ax.axhline(0.0, color="0.4", ls="--", lw=1)
    ax.set_xlabel("PSF FWHM (arcsec)")
    ax.set_ylabel(r"$10^3 \times \Delta(M_{40}/T^2) = 10^3 \times \Delta\rho_4 / 4$")
    ax.set_title("(a) MegaCam 4th-Moment Kurtosis Residual vs Seeing")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: Magnitude (BFE wing steepening) and g-r color
    ax = axes[0, 1]
    bm = p1a["by_mag"]
    ax.errorbar(
        [r["x_med"] for r in bm],
        [1e3 * r["delta_m40_t2"] for r in bm],
        yerr=[1e3 * r["delta_m40_t2_err"] for r in bm],
        fmt="o-", color="#2ca02c", lw=2, capsize=3, label="vs Star MAG (BFE check)"
    )
    ax.axhline(0.0, color="0.4", ls="--", lw=1)
    ax.set_xlabel("MegaCam r-band Magnitude (MAG)")
    ax.set_ylabel(r"$10^3 \times \Delta(M_{40}/T^2)$")
    ax.set_title("(b) BFE Flux Trend & Chromatic (g-r) Kurtosis Residual")
    ax2 = ax.twiny()
    bg = p1a["by_gr_color"]
    if bg:
        ax2.errorbar(
            [r["x_med"] for r in bg],
            [1e3 * r["delta_m40_t2"] for r in bg],
            yerr=[1e3 * r["delta_m40_t2_err"] for r in bg],
            fmt="s--", color="#ff7f0e", lw=1.8, capsize=3, label="vs Star (g-r) color"
        )
        ax2.set_xlabel("Star Color (g - r) [top axis]", color="#ff7f0e")
        ax2.tick_params(axis="x", colors="#ff7f0e")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="best")
    ax.grid(alpha=0.25)

    # Panel C: 40-CCD Focal-Plane Delta rho_4 & Delta M_31
    ax = axes[1, 0]
    bc = p1a["by_ccd"]
    ccds = [r["ccd"] for r in bc]
    ax.errorbar(
        ccds, [1e3 * r["delta_m40_t2"] for r in bc], yerr=[1e3 * r["delta_m40_t2_err"] for r in bc],
        fmt="o", ms=4, color="#1f77b4", label=r"$10^3 \Delta(M_{40}/T^2)$"
    )
    ax.errorbar(
        ccds, [1e3 * r["delta_m31_1"] for r in bc], yerr=[1e3 * r["delta_m31_1_err"] for r in bc],
        fmt="^", ms=4, color="#9467bd", alpha=0.85, label=r"$10^3 \Delta M_{31,1}$"
    )
    ax.errorbar(
        ccds, [1e3 * r["delta_m31_2"] for r in bc], yerr=[1e3 * r["delta_m31_2_err"] for r in bc],
        fmt="v", ms=4, color="#8c564b", alpha=0.85, label=r"$10^3 \Delta M_{31,2}$"
    )
    ax.axhline(0.0, color="0.4", ls="--", lw=1)
    ax.set_xlabel("MegaCam CCD Number (0-39)")
    ax.set_ylabel(r"$10^3 \times$ 4th-Moment Residual")
    ax.set_title("(c) 40-CCD Focal-Plane 4th-Moment Residual Profile")
    ax.legend(frameon=False, fontsize=8.5, ncol=3)
    ax.grid(alpha=0.25)

    # Panel D: 1'-60' 2-point angular correlations
    ax = axes[1, 1]
    tp = p1a["two_point_1_60_arcmin"]
    th = np.asarray(tp["theta_arcmin"])
    r40 = np.asarray(tp["rho40_m40_t2"])
    r40_e = np.asarray(tp["rho40_m40_t2_err"])
    xm31 = np.asarray(tp["xi_dm31_plus"])
    xm31_e = np.asarray(tp["xi_dm31_err"])
    xem = np.asarray(tp["xi_epsf_dm31_plus"])
    xem_e = np.asarray(tp["xi_epsf_dm31_err"])

    ax.errorbar(th, np.abs(r40), yerr=r40_e, fmt="o-", color="#1f77b4", lw=2, capsize=2, label=r"$|\rho_{40}(\theta)| = |\langle \Delta(M_{40}/T^2)^2 \rangle|$")
    ax.errorbar(th * 1.04, np.abs(xm31), yerr=xm31_e, fmt="s-", color="#d62728", lw=2, capsize=2, label=r"$|\xi_{\Delta M_{31},+}(\theta)|$")
    ax.errorbar(th * 0.96, np.abs(xem), yerr=xem_e, fmt="^--", color="#2ca02c", lw=1.6, capsize=2, label=r"$|\langle e_{\rm PSF}\,\Delta M_{31} \rangle_+(\theta)|$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Angular Separation $\theta$ (arcmin)")
    ax.set_ylabel("2-Point Correlation Amplitude")
    ax.set_title(r"(d) 1'-60' Spatial Correlations of 4th-Moment Residuals")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, which="both")

    fig.suptitle(
        "UNIONS MegaCam PSF 4th-Order Moments (Euclid DR1 Pure Stars + 24 CFIS Coadd Tiles; Zero Galaxy Shear)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIG1_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG1_PATH, dpi=180)
    plt.close(fig)


def make_figure2(stage2: dict, stage3: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0), dpi=180)
    colors = {"gs_0.4_smooth": "#1f77b4", "mcal_0.707": "#d62728", "mcal_0.5": "#2ca02c"}
    labels = {"gs_0.4_smooth": "Decoupled gs_0.4_smooth", "mcal_0.707": "Metacal mcal_0.707", "mcal_0.5": "ShapePipe mcal_0.5"}

    # Panel A: Paired Delta m vs Delta(M_40/T^2) at exact Delta T/T = 0
    ax = axes[0, 0]
    dx = np.asarray([r["delta_m40_t2"] for r in stage2["arm_a_radial_kurtosis"]["levels"]])
    for est in ESTIMATORS:
        d = stage2["arm_a_radial_kurtosis"]["estimators"][est]["all"]
        ax.errorbar(
            1e3 * dx,
            1e3 * np.asarray(d["dm_paired_by_level"]),
            yerr=1e3 * np.asarray(d["dm_paired_err_by_level"]),
            fmt="o-", lw=2, capsize=3, color=colors[est],
            label=f"{labels[est]} (slope={d['dm_d_m40_t2']:+.2f}±{d['dm_d_m40_t2_err']:.2f})",
        )
    ax.axhline(0.0, color="0.4", ls="--", lw=1)
    ax.axvline(0.0, color="0.4", ls=":", lw=1)
    ax.set_xlabel(r"$10^3 \times \Delta(M_{40}/T^2)$ at matched $T$ ($|\Delta T/T| < 10^{-5}$)")
    ax.set_ylabel(r"$10^3 \times \Delta m$ (paired vs $\beta=3.5$)")
    ax.set_title(r"(a) Balrog Multiplicative Bias vs Radial Kurtosis ($\Delta T/T=0$)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: Tomographic S1-S4 slopes dm / d(Delta M_40/T^2)
    ax = axes[0, 1]
    x_pos = np.arange(len(SOURCE_BINS))
    w = 0.25
    for idx, est in enumerate(ESTIMATORS):
        vals = [stage2["arm_a_radial_kurtosis"]["estimators"][est][b]["dm_d_m40_t2"] for b in SOURCE_BINS]
        errs = [stage2["arm_a_radial_kurtosis"]["estimators"][est][b]["dm_d_m40_t2_err"] for b in SOURCE_BINS]
        ax.bar(x_pos + (idx - 1) * w, vals, yerr=errs, width=w, capsize=3, color=colors[est], alpha=0.85, label=labels[est])
    ax.axhline(0.0, color="0.3", ls="--", lw=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(SOURCE_BINS)
    ax.set_ylabel(r"$dm / d[\Delta(M_{40}/T^2)]$")
    ax.set_title("(b) Tomographic S1-S4 Radial Kurtosis Sensitivity")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    # Panel C: Spin-2 4th-moment additive leakage alpha_{M_31} = d(Delta c)/d(Delta M_31)
    ax = axes[1, 0]
    for idx, est in enumerate(ESTIMATORS):
        vals = [stage2["arm_b_spin2_m31"]["estimators"][est][b]["alpha_m31_iso"] for b in SOURCE_BINS]
        errs = [stage2["arm_b_spin2_m31"]["estimators"][est][b]["alpha_m31_iso_err"] for b in SOURCE_BINS]
        ax.bar(x_pos + (idx - 1) * w, vals, yerr=errs, width=w, capsize=3, color=colors[est], alpha=0.85, label=labels[est])
    ax.axhline(0.0, color="0.3", ls="--", lw=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(SOURCE_BINS)
    ax.set_ylabel(r"$\alpha_{M_{31}} = d(\Delta c) / d(\Delta M_{31})$")
    ax.set_title(r"(c) Spin-2 4th-Moment Additive Leakage ($e_{\rm PSF}=0$)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    # Panel D: Mock 4,582.4 deg^2 Cosmic-Shear & 5-bin 3x2pt |Delta S_8|/sigma vs 0.1 sigma gate
    ax = axes[1, 1]
    sc_cs = stage3["probes"]["cosmic_shear_only"]["scenarios"]
    sc_32 = stage3["probes"]["three_by_two_5bin"]["scenarios"]
    keys = [
        ("kurtosis_psfex_all_dr1", "Single-exp\nPSFEx kurt"),
        ("kurtosis_coadd_24tile_heldout", "24-tile Coadd\nkurtosis"),
        ("spin2_m31_only", "Spin-2 M_31\n2pt"),
        ("total_coadd_kurt_plus_m31", "Total Coadd\n(Kurt + M_31)"),
    ]
    xk = np.arange(len(keys))
    for idx, est in enumerate(ESTIMATORS):
        y_32 = []
        y_cs = []
        for k_suf, _ in keys:
            key = f"{est}__{k_suf}"
            y_32.append(abs(sc_32[key]["fisher"]["delta_s8_over_sigma"]))
            y_cs.append(abs(sc_cs[key]["fisher"]["delta_s8_over_sigma"]))
        ax.bar(xk + (idx - 1) * w, y_32, width=w, color=colors[est], alpha=0.85, label=f"{labels[est]} (3x2pt)")
        ax.scatter(xk + (idx - 1) * w, y_cs, marker="D", s=30, color="black", zorder=5, label="Cosmic Shear only" if idx == 0 else None)
    ax.axhline(0.10, color="#d62728", ls="--", lw=1.8, label="UNIONS 0.1σ gate")
    ax.set_xticks(xk)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8.5)
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ (Mock 4,582.4 deg$^2$)")
    ax.set_title("(d) Mock Cosmic-Shear & 5-Bin 3x2pt Fisher Bias Budget")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle(
        "90°-CRN Euclid DR1 Balrog 4th-Moment Shear Closure & UNIONS 4,582.4 deg² Mock Fisher Budget",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    FIG2_PATH.parent.mkdir(parents=True, exist_ok=True)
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

    cov_dict = engine.compute_analytic_covariance(
        omega_m=om_fid, S_8=s8_fid, b1=b1_fid, include_ssc=True, include_cng=True, area_deg2=UNIONS_AREA_DEG2
    )
    cov_full = np.asarray(cov_dict["cov_total"], dtype=np.float64)
    log(f"Built pure-theory 5-bin covariance ({cov_full.shape[0]}x{cov_full.shape[0]}, area={UNIONS_AREA_DEG2:.1f} deg^2)", t0)

    probes = {
        "cosmic_shear_only": evaluate_fisher_probe(engine, meta, cfg, cov_full, stage1, stage2, cosmic_shear_only=True),
        "three_by_two_5bin": evaluate_fisher_probe(engine, meta, cfg, cov_full, stage1, stage2, cosmic_shear_only=False),
    }

    payload = {
        "meta": {
            "burst": "delta-burst28-stage3",
            "sign_convention": SIGN_CONVENTION_NOTE,
            "blinding": "STRICTLY PURE-THEORY MOCK 4,582.4 deg^2 COSMIC-SHEAR & 5-BIN 3x2pt FISHER; ZERO real UNIONS galaxy shear.",
            "area_deg2": UNIONS_AREA_DEG2,
            "fiducial_S8": s8_fid,
            "fiducial_Om": om_fid,
            "unions_gate_sigma": 0.10,
            "walltime_s": round(time.time() - t0, 1),
        },
        "probes": probes,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    log(f"Wrote {OUT_JSON}", t0)

    make_figure1(stage1)
    make_figure2(stage2, payload)
    log(f"Wrote figures: {FIG1_PATH.name}, {FIG2_PATH.name}", t0)

    for pname, pdict in probes.items():
        log(f"=== {pname} (N_d={pdict['n_data']}, sigma_S8={pdict['sigma_S8']:.5f}, sigma_Om={pdict['sigma_Om']:.5f}) ===", t0)
        for k, v in pdict["scenarios"].items():
            f = v["fisher"]
            log(
                f"  {k:50s} | dS8/sig={f['delta_s8_over_sigma']:+.5f} | dOm/sig={f['delta_om_over_sigma']:+.5f} | dchi2={f['delta_chi2']:.2e}",
                t0,
            )


if __name__ == "__main__":
    main()
