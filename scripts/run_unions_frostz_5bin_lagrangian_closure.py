"""Run River 2 Wave 7: Field-level Lagrangian bias & N-body scale-cut closure for 5-bin UNIONS frostz.

STRICTLY MOCK-ONLY: uses only the 5-bin frostz lens n(z), 4-bin source n(z), alpha_mag,
theta binning, and hybrid covariance geometry. NEVER reads or touches real UNIONS data vectors
(xi_p, xi_m, gt, w).

Usage:
    python scripts/run_unions_frostz_5bin_lagrangian_closure.py lightcones
    python scripts/run_unions_frostz_5bin_lagrangian_closure.py closure
    python scripts/run_unions_frostz_5bin_lagrangian_closure.py plot
    python scripts/run_unions_frostz_5bin_lagrangian_closure.py all
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.galaxies import lagrangian_closure as lc

BUNDLE_NPZ = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/"
    "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz"
)
ANALYSIS_CFG = Path("/project/6001537/cmurray/holiday_watershed/river4/analysis_cosmology.json")
SOURCE_NZ_TXT = Path("/project/6001537/cdaley/calibrated-all-tiles/phase2/inputs/nz_tomo.txt")

OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
OP_SPEC_NPZ = OUT_DIR / "r2_w7_crn_op_spectra.npz"
SUMMARY_JSON = OUT_DIR / "r2_w7_frostz_5bin_lagrangian_closure.json"


def load_unions_geometry() -> dict[str, object]:
    """Load strictly mock-safe UNIONS 5-bin frostz geometry (n(z), alpha_mag, theta, cov_total)."""
    cfg = json.loads(ANALYSIS_CFG.read_text())
    fid = cfg["fiducial_cosmology"]
    cosmo = theory.Cosmology(
        omega_m=fid["omega_m"],
        omega_b=fid["omega_b"],
        h=fid["h"],
        n_s=fid["n_s"],
        sigma_8=fid["sigma_8"],
        A_s=None,
        w0=fid["w0"],
        m_nu=fid["m_nu"],
    )
    # Explicitly load ONLY geometry/covariance keys; NEVER touch xi_p, xi_m, gt, w
    with np.load(BUNDLE_NPZ, allow_pickle=True) as d:
        z_l = np.asarray(d["z_l"], dtype=np.float64)
        nz_l = np.asarray(d["nz_l"], dtype=np.float64)
        alpha_mag = np.asarray(d["alpha_mag"], dtype=np.float64)
        alpha_mag_sigma = np.asarray(d["alpha_mag_sigma"], dtype=np.float64)
        theta_arcmin = np.asarray(d["theta_arcmin"], dtype=np.float64)
        cov_total = np.asarray(d["cov_total"], dtype=np.float64)

    for i in range(nz_l.shape[1]):
        nz_l[:, i] = np.clip(nz_l[:, i], 0.0, None)
        nz_l[:, i] /= np.trapezoid(nz_l[:, i], z_l)

    arr_s = np.loadtxt(SOURCE_NZ_TXT)
    z_s = arr_s[:, 0].astype(np.float64)
    nz_s = arr_s[:, 1:5].astype(np.float64)
    for i in range(4):
        nz_s[:, i] = np.clip(nz_s[:, i], 0.0, None)
        nz_s[:, i] /= np.trapezoid(nz_s[:, i], z_s)

    z_means_l = np.array([float(np.trapezoid(z_l * nz_l[:, i], z_l)) for i in range(5)])
    chi_l_mpc = np.array([float(theory.comoving_distance(cosmo, zm)) for zm in z_means_l])
    chi_l_mpch = chi_l_mpc * float(cosmo.h)
    theta_edges_deg = np.geomspace(2.5, 250.0, 21) / 60.0

    return {
        "cosmo": cosmo,
        "fid": fid,
        "z_l": z_l,
        "nz_l": nz_l,
        "z_s": z_s,
        "nz_s": nz_s,
        "alpha_mag": alpha_mag,
        "alpha_mag_sigma": alpha_mag_sigma,
        "theta_arcmin": theta_arcmin,
        "theta_edges_deg": theta_edges_deg,
        "cov_total": cov_total,
        "z_means_l": z_means_l,
        "chi_l_mpch": chi_l_mpch,
    }


def cmd_lightcones(args: argparse.Namespace) -> None:
    geom = load_unions_geometry()
    t0 = time.time()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    print(
        f"[lightcones] Painting paired CRN N-body PM lightcones: seeds={args.seeds}, "
        f"n_mesh={args.n_mesh}, box={args.box_mpc} Mpc, nside={args.nside}, lmax={args.lmax}, nthreads={nthreads}",
        flush=True,
    )
    res = lc.paint_paired_crn_operator_spectra(
        geom["cosmo"],
        geom["z_l"],
        geom["nz_l"],
        geom["z_s"],
        geom["nz_s"],
        seeds=tuple(args.seeds),
        n_mesh=args.n_mesh,
        box_size_mpc=args.box_mpc,
        chi_edges_mpc=np.linspace(0.0, 4500.0, 26),
        nside=args.nside,
        lmax=args.lmax,
        n_steps_init=4,
        shells_per_step=1,
        mesh_factor=2,
        n_blocks=8,
        nthreads=nthreads,
        fixed_amplitude=True,
        paired_phases=True,
    )
    dt = time.time() - t0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(os.environ.get("SLURM_TMPDIR", str(OUT_DIR))) / OP_SPEC_NPZ.name
    np.savez_compressed(tmp_out, **res, wall_s=np.asarray(dt))
    if tmp_out != OP_SPEC_NPZ:
        import shutil

        shutil.copy2(tmp_out, OP_SPEC_NPZ)
    print(f"[lightcones] Saved {OP_SPEC_NPZ} in {dt:.1f} s", flush=True)


def _find_2pct_rcc_scale(ell_mid: np.ndarray, r_cc: np.ndarray, chi_mpch: float) -> dict[str, float | None]:
    """Find the lowest ell (largest R = chi / ell in Mpc/h) where |r_cc(ell) - 1| > 0.02."""
    dev = np.abs(r_cc - 1.0)
    # Ignore very low ell < 25 where finite-box mode count is tiny
    sel = (ell_mid >= 25.0) & (dev > 0.02)
    if not np.any(sel):
        return {"ell_2pct": None, "R_2pct_mpch": None, "max_abs_rcc_minus_1": float(np.max(dev[ell_mid >= 25.0]))}
    first = int(np.flatnonzero(sel)[0])
    ell_c = float(ell_mid[first])
    return {
        "ell_2pct": ell_c,
        "R_2pct_mpch": float(chi_mpch / ell_c),
        "max_abs_rcc_minus_1": float(np.max(dev[ell_mid >= 25.0])),
    }


def cmd_closure(args: argparse.Namespace) -> None:
    geom = load_unions_geometry()
    with np.load(OP_SPEC_NPZ) as d:
        op_spectra = {k: np.asarray(d[k]) for k in d.files}

    cosmo = geom["cosmo"]
    chi_l_mpch = geom["chi_l_mpch"]
    alpha_mag = geom["alpha_mag"]
    theta_arcmin = geom["theta_arcmin"]
    cov_total = geom["cov_total"]

    ell_edges = np.unique(np.round(np.geomspace(15.0, float(op_spectra["ell"][-1]), 22)).astype(int))

    # 1. Measure b_eff(ell), r_cc(ell), and operator decompositions across all 4 stress scenarios
    t0 = time.time()
    print("[closure] Measuring b_eff(ell), r_cc(ell), and operator decompositions...", flush=True)
    beff_rcc_summary: dict[str, object] = {}
    for scen_name in ("moderate_coev", "steep_high_b1", "non_coev_tidal", "steep_nonlocal_mag"):
        bias = lc.UNIONS_FROSTZ_5BIN_SCENARIOS[scen_name]
        decomp = lc.decompose_rcc_operators(op_spectra, bias, alpha_mag, ell_edges=ell_edges)
        cls_full = lc.synthesize_lagrangian_3x2pt_cls(op_spectra, bias, alpha_mag, include_magnification=True)
        # Fractional magnification x nonlinear-bias cross-term in C_gg
        ell_arr = cls_full["ell"]
        frac_mag_nl = {}
        for bi in range(5):
            ell_r2 = chi_l_mpch[bi] / 2.0
            ell_r6 = chi_l_mpch[bi] / 6.0
            sel6 = (ell_arr >= 0.8 * ell_r6) & (ell_arr <= 1.2 * ell_r6)
            sel2 = (ell_arr >= 0.8 * min(ell_r2, ell_arr[-1])) & (ell_arr <= min(1.2 * ell_r2, ell_arr[-1]))
            frac_mag_nl[f"L{bi+1}"] = {
                "at_R6_mpch": float(
                    np.mean(cls_full["cl_gg_mag_x_nl"][bi, sel6] / np.maximum(cls_full["cl_gg_obs"][bi, sel6], 1e-30))
                ),
                "at_R2_mpch": float(
                    np.mean(cls_full["cl_gg_mag_x_nl"][bi, sel2] / np.maximum(cls_full["cl_gg_obs"][bi, sel2], 1e-30))
                ),
            }

        thresh_int = {
            f"L{bi+1}": _find_2pct_rcc_scale(decomp["full_intrinsic"]["ell_mid"], decomp["full_intrinsic"]["r_cc"][bi], chi_l_mpch[bi])
            for bi in range(5)
        }
        thresh_obs = {
            f"L{bi+1}": _find_2pct_rcc_scale(decomp["full_with_mag"]["ell_mid"], decomp["full_with_mag"]["r_cc"][bi], chi_l_mpch[bi])
            for bi in range(5)
        }
        beff_rcc_summary[scen_name] = {
            "ell_mid": decomp["full_intrinsic"]["ell_mid"].tolist(),
            "decomp": {
                k: {"b_eff": v["b_eff"].tolist(), "r_cc": v["r_cc"].tolist()} for k, v in decomp.items()
            },
            "rcc_2pct_intrinsic": thresh_int,
            "rcc_2pct_with_mag": thresh_obs,
            "frac_mag_x_nl_in_cl_gg": frac_mag_nl,
        }

    # 2. Build pure-JAX 3x2pt theory model
    print("[closure] Initializing pure-JAX ThreeByTwoTheoryModel...", flush=True)
    model = lc.ThreeByTwoTheoryModel(
        cosmo,
        geom["z_l"],
        geom["nz_l"],
        geom["z_s"],
        geom["nz_s"],
        alpha_mag,
        geom["theta_edges_deg"],
        lmax=2000,
        n_ell_grid=64,
    )

    # Control: matter_null exact 0-bias recovery check (WITH full UNIONS magnification incl. L5 alpha=5.43!)
    print("[closure] Running matter_null zero-bias control (with full magnification)...", flush=True)
    mock_null = lc.build_crn_mock_3x2pt_dv(
        model, op_spectra, lc.UNIONS_FROSTZ_5BIN_SCENARIOS["matter_null"], alpha_mag, include_magnification=True
    )
    mask_8_6 = lc.build_3x2pt_scale_mask(theta_arcmin, chi_l_mpch, r_min_gg_mpch=8.0, r_min_gk_mpch=6.0)
    ctrl_fit = lc.fit_3x2pt_map_and_laplace(
        model, mock_null["dv"], cov_total, mask_8_6["flat"], bias_mode="linear", b1_init=np.ones(5)
    )
    print(
        f"  matter_null control: dS8={ctrl_fit['d_S_8_sigma']:+.4f}s, dOm={ctrl_fit['d_omega_m_sigma']:+.4f}s, chi2={ctrl_fit['chi2_map']:.2e}",
        flush=True,
    )

    # 3. Full 3x2pt & 2x2pt scale-cut and bias-model closure scorecard
    # Scale cuts: R_min_gg = (12, 8, 6, 4) Mpc/h with UNIONS convention R_min_gk = 0.75 * R_min_gg
    # (12/9, 8/6, 6/4.5, 4/3 Mpc/h), plus exact production 6/6 Mpc/h
    scale_cuts = {
        "R12": (12.0, 9.0),
        "R8": (8.0, 6.0),
        "R6": (6.0, 4.5),
        "R4": (4.0, 3.0),
    }

    scorecard_3x2pt: dict[str, dict[str, dict[str, object]]] = {}
    scorecard_2x2pt: dict[str, dict[str, dict[str, object]]] = {}
    l5_mag_stress: dict[str, dict[str, object]] = {}

    for scen_name in ("moderate_coev", "steep_high_b1", "non_coev_tidal", "steep_nonlocal_mag"):
        bias = lc.UNIONS_FROSTZ_5BIN_SCENARIOS[scen_name]
        b1_init = 1.0 + bias.b1_L
        mock = lc.build_crn_mock_3x2pt_dv(model, op_spectra, bias, alpha_mag, include_magnification=True)
        scorecard_3x2pt[scen_name] = {}
        scorecard_2x2pt[scen_name] = {}
        print(f"\n[closure] === Scenario: {scen_name} ===", flush=True)

        # 3x2pt arms
        arms_3x2 = [
            ("linear", ("R12", "R8", "R6", "R4")),
            ("eft_b1_b2_coev", ("R12", "R8", "R6", "R4")),
            ("eft_free_bs", ("R8", "R6", "R4")),
            ("eft_free_bnabla", ("R8", "R6", "R4")),
            ("eft_full", ("R8", "R6", "R4")),
        ]
        for bmode, sc_list in arms_3x2:
            scorecard_3x2pt[scen_name][bmode] = {}
            for sc_key in sc_list:
                r_gg, r_gk = scale_cuts[sc_key]
                mask = lc.build_3x2pt_scale_mask(
                    theta_arcmin, chi_l_mpch, r_min_gg_mpch=r_gg, r_min_gk_mpch=r_gk, include_cosmic_shear=True
                )
                fit = lc.fit_3x2pt_map_and_laplace(
                    model, mock["dv"], cov_total, mask["flat"], bias_mode=bmode, b1_init=b1_init
                )
                scorecard_3x2pt[scen_name][bmode][sc_key] = fit
                print(
                    f"  3x2pt {bmode:16s} {sc_key:4s} (n={fit['n_data']:3d}): "
                    f"dS8={fit['d_S_8_sigma']:+6.3f}s, dOm={fit['d_omega_m_sigma']:+6.3f}s, "
                    f"chi2={fit['chi2_map']:6.2f}, FoM={fit['fom_s8_om']:7.1f}",
                    flush=True,
                )

        # 2x2pt arms (w + gamma_t only)
        arms_2x2 = [
            ("linear", ("R12", "R8", "R6", "R4")),
            ("eft_b1_b2_coev", ("R8", "R6", "R4")),
            ("eft_free_bnabla", ("R6", "R4")),
        ]
        for bmode, sc_list in arms_2x2:
            scorecard_2x2pt[scen_name][bmode] = {}
            for sc_key in sc_list:
                r_gg, r_gk = scale_cuts[sc_key]
                mask = lc.build_3x2pt_scale_mask(
                    theta_arcmin, chi_l_mpch, r_min_gg_mpch=r_gg, r_min_gk_mpch=r_gk, include_cosmic_shear=False
                )
                fit = lc.fit_3x2pt_map_and_laplace(
                    model, mock["dv"], cov_total, mask["flat"], bias_mode=bmode, b1_init=b1_init
                )
                scorecard_2x2pt[scen_name][bmode][sc_key] = fit
                print(
                    f"  2x2pt {bmode:16s} {sc_key:4s} (n={fit['n_data']:3d}): "
                    f"dS8={fit['d_S_8_sigma']:+6.3f}s, dOm={fit['d_omega_m_sigma']:+6.3f}s, "
                    f"chi2={fit['chi2_map']:6.2f}, FoM={fit['fom_s8_om']:7.1f}",
                    flush=True,
                )

    # 4. Dedicated L5_unwise_bright steep magnification (alpha_mag=5.43) x nonlinear bias test
    print("\n[closure] === L5_unwise_bright Magnification x Nonlinear Bias Stress ===", flush=True)
    for scen_name in ("steep_high_b1", "steep_nonlocal_mag"):
        bias = lc.UNIONS_FROSTZ_5BIN_SCENARIOS[scen_name]
        b1_init = 1.0 + bias.b1_L
        mock_mag = lc.build_crn_mock_3x2pt_dv(model, op_spectra, bias, alpha_mag, include_magnification=True)
        l5_mag_stress[scen_name] = {}
        for sc_key in ("R8", "R6", "R4"):
            r_gg, r_gk = scale_cuts[sc_key]
            mask = lc.build_3x2pt_scale_mask(
                theta_arcmin, chi_l_mpch, r_min_gg_mpch=r_gg, r_min_gk_mpch=r_gk, include_cosmic_shear=True
            )
            fit_marg_a5 = lc.fit_3x2pt_map_and_laplace(
                model,
                mock_mag["dv"],
                cov_total,
                mask["flat"],
                bias_mode="eft_b1_b2_coev",
                b1_init=b1_init,
                free_alpha5=True,
                alpha5_prior=(float(alpha_mag[-1]), float(geom["alpha_mag_sigma"][-1])),
            )
            # Also test neglecting L5 magnification (alpha_5 = 1 -> C_mag = 0 in theory while present in N-body mock)
            model_no_l5_mag = lc.ThreeByTwoTheoryModel(
                cosmo,
                geom["z_l"],
                geom["nz_l"],
                geom["z_s"],
                geom["nz_s"],
                np.concatenate([alpha_mag[:4], [1.0]]),
                geom["theta_edges_deg"],
                lmax=2000,
                n_ell_grid=64,
            )
            fit_no_l5_mag = lc.fit_3x2pt_map_and_laplace(
                model_no_l5_mag,
                mock_mag["dv"],
                cov_total,
                mask["flat"],
                bias_mode="eft_b1_b2_coev",
                b1_init=b1_init,
            )
            l5_mag_stress[scen_name][sc_key] = {
                "fixed_alpha5": scorecard_3x2pt[scen_name]["eft_b1_b2_coev"][sc_key],
                "marg_alpha5": fit_marg_a5,
                "neglect_l5_mag": fit_no_l5_mag,
            }
            print(
                f"  L5_mag {scen_name:18s} {sc_key}: marg_a5 dS8={fit_marg_a5['d_S_8_sigma']:+.3f}s, "
                f"dOm={fit_marg_a5['d_omega_m_sigma']:+.3f}s (a5_map={fit_marg_a5['x_map'][-1]:.3f}); "
                f"neglect_L5_mag dS8={fit_no_l5_mag['d_S_8_sigma']:+.3f}s, dOm={fit_no_l5_mag['d_omega_m_sigma']:+.3f}s",
                flush=True,
            )

    summary = {
        "meta": {
            "strictly_mock_only": True,
            "scheme": "opt_4bin_strat_q70_plus_L5_unwise_bright",
            "n_lens_bins": 5,
            "n_source_bins": 4,
            "z_means_lens": geom["z_means_l"].tolist(),
            "chi_lens_mpch": chi_l_mpch.tolist(),
            "alpha_mag": alpha_mag.tolist(),
            "alpha_mag_sigma": geom["alpha_mag_sigma"].tolist(),
            "fiducial_cosmology": geom["fid"],
            "lightcone_wall_s": float(op_spectra.get("wall_s", 0.0)),
            "closure_wall_s": float(time.time() - t0),
            "n_crn_lightcones": int(op_spectra["cl_ll_basis_runs"].shape[0]),
            "lmax_pm": int(op_spectra["ell"][-1]),
        },
        "matter_null_control": ctrl_fit,
        "beff_rcc": beff_rcc_summary,
        "scorecard_3x2pt": scorecard_3x2pt,
        "scorecard_2x2pt": scorecard_2x2pt,
        "l5_mag_stress": l5_mag_stress,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[closure] Saved {SUMMARY_JSON} in {time.time() - t0:.1f} s", flush=True)


def cmd_plot(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(SUMMARY_JSON.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    chi_l = np.asarray(data["meta"]["chi_lens_mpch"])
    z_l = np.asarray(data["meta"]["z_means_lens"])

    # ---- Figure 1: b_eff(ell) and r_cc(ell) across L1-L5 + operator decomposition ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)
    colors_bin = ["#1b9e77", "#386cb0", "#7570b3", "#e7298a", "#d95f02"]
    bin_labels = [
        f"L1 ($z={z_l[0]:.2f}$)",
        f"L2 ($z={z_l[1]:.2f}$)",
        f"L3 ($z={z_l[2]:.2f}$)",
        f"L4 ($z={z_l[3]:.2f}$)",
        f"L5$_{{\\rm unWISE}}$ ($z={z_l[4]:.2f}, \\alpha_{{\\rm mag}}=5.43$)",
    ]

    from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter

    def _format_R_axis(ax_in):
        ax_in.set_xscale("log")
        ax_in.invert_xaxis()
        ax_in.xaxis.set_major_locator(FixedLocator([50, 20, 12, 8, 6, 4, 2]))
        ax_in.xaxis.set_major_formatter(FixedFormatter(["50", "20", "12", "8", "6", "4", "2"]))
        ax_in.xaxis.set_minor_formatter(NullFormatter())

    # Panel A: b_eff(R) across L1-L5 for moderate_coev (solid) vs steep_high_b1 (dashed)
    ax = axes[0, 0]
    ell_mid = np.asarray(data["beff_rcc"]["moderate_coev"]["ell_mid"])
    for bi in range(5):
        R_mpch = chi_l[bi] / ell_mid
        sel = (R_mpch >= 1.9) & (R_mpch <= 60.0)
        b_mod = np.asarray(data["beff_rcc"]["moderate_coev"]["decomp"]["full_intrinsic"]["b_eff"][bi])
        b_stp = np.asarray(data["beff_rcc"]["steep_high_b1"]["decomp"]["full_intrinsic"]["b_eff"][bi])
        b1_mod = 1.0 + lc.UNIONS_FROSTZ_5BIN_SCENARIOS["moderate_coev"].b1_L[bi]
        b1_stp = 1.0 + lc.UNIONS_FROSTZ_5BIN_SCENARIOS["steep_high_b1"].b1_L[bi]
        ax.plot(R_mpch[sel], b_mod[sel] / b1_mod, color=colors_bin[bi], lw=2.0, label=bin_labels[bi])
        ax.plot(R_mpch[sel], b_stp[sel] / b1_stp, color=colors_bin[bi], lw=1.3, ls="--", alpha=0.8)
    ax.axhline(1.0, color="k", lw=0.9, ls=":")
    for r_cut, c_cut in ((12.0, "#777"), (8.0, "#2b8cbe"), (6.0, "#41ab5d"), (4.0, "#e31a1c")):
        ax.axvline(r_cut, color=c_cut, lw=1.0, ls="-.", alpha=0.75)
    _format_R_axis(ax)
    ax.set_xlabel(r"Comoving scale $R = \chi(\bar{z}_i) / \ell$ [$h^{-1}\mathrm{Mpc}$]")
    ax.set_ylabel(r"$b_{\rm eff}(R) / b_1^{\rm E}$ (solid: moderate, dashed: steep)")
    ax.set_title("(a) Scale-Dependent Effective Bias $b_{\\rm eff}(R)/b_1^E$ across L1–L5")
    ax.legend(fontsize=8.0, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: r_cc(R) across L1-L5 for moderate_coev vs non_coev_tidal
    ax = axes[0, 1]
    ax.axhspan(0.98, 1.02, color="#d9f0d3", alpha=0.55, label=r"$|r_{\rm cc} - 1| < 2\%$ band")
    ax.axhline(1.0, color="k", lw=0.9, ls=":")
    for bi in range(5):
        R_mpch = chi_l[bi] / ell_mid
        sel = (R_mpch >= 1.9) & (R_mpch <= 60.0)
        r_mod = np.asarray(data["beff_rcc"]["moderate_coev"]["decomp"]["full_intrinsic"]["r_cc"][bi])
        r_tid = np.asarray(data["beff_rcc"]["non_coev_tidal"]["decomp"]["full_intrinsic"]["r_cc"][bi])
        ax.plot(R_mpch[sel], r_mod[sel], color=colors_bin[bi], lw=2.0, label=bin_labels[bi])
        ax.plot(R_mpch[sel], r_tid[sel], color=colors_bin[bi], lw=1.3, ls="--", alpha=0.8)
    for r_cut, c_cut in ((8.0, "#2b8cbe"), (6.0, "#41ab5d"), (4.0, "#e31a1c")):
        ax.axvline(r_cut, color=c_cut, lw=1.0, ls="-.", alpha=0.75)
    _format_R_axis(ax)
    ax.set_ylim(0.88, 1.03)
    ax.set_xlabel(r"Comoving scale $R = \chi(\bar{z}_i) / \ell$ [$h^{-1}\mathrm{Mpc}$]")
    ax.set_ylabel(r"$r_{\rm cc}(R) = C_\ell^{gm} / \sqrt{C_\ell^{gg} C_\ell^{mm}}$")
    ax.set_title("(b) Galaxy–Matter Decorrelation $r_{\\rm cc}(R)$ (solid: co-ev, dashed: non-coev $b_{s^2}$)")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Operator decomposition of |r_cc - 1| in L1 (low-z)
    op_styles = [
        ("b1_only", r"$b_1^L$ only (advected linear)", "#386cb0", "-"),
        ("b1_b2", r"$+ b_2^L$ (quadratic)", "#4daf4a", "--"),
        ("b1_b2_bs", r"$+ b_s^L$ (non-coev tidal)", "#984ea3", "-."),
        ("full_intrinsic", r"$+ b_{\nabla^2}^L$ (full intrinsic)", "#e41a1c", "-"),
        ("full_with_mag", r"$+ \alpha_{\rm mag} \kappa_L$ (observed)", "#ff7f00", ":"),
    ]
    for ax_p, bi, title_p in (
        (axes[1, 0], 0, "(c) Operator Decomposition in L1 ($z=0.30$, steep+nonlocal)"),
        (axes[1, 1], 4, "(d) Operator Decomposition in L5$_{\\rm unWISE}$ ($z=0.90$, $\\alpha_{\\rm mag}=5.43$)"),
    ):
        R_mpch = chi_l[bi] / ell_mid
        sel = (R_mpch >= 1.9) & (R_mpch <= 60.0)
        ax_p.axhspan(0.98, 1.02, color="#d9f0d3", alpha=0.55)
        ax_p.axhline(1.0, color="k", lw=0.9, ls=":")
        for key, lbl, col, ls in op_styles:
            r_arr = np.asarray(data["beff_rcc"]["steep_nonlocal_mag"]["decomp"][key]["r_cc"][bi])
            ax_p.plot(R_mpch[sel], r_arr[sel], color=col, ls=ls, lw=2.0, label=lbl)
        for r_cut, c_cut in ((8.0, "#2b8cbe"), (6.0, "#41ab5d"), (4.0, "#e31a1c")):
            ax_p.axvline(r_cut, color=c_cut, lw=1.0, ls="-.", alpha=0.75)
        _format_R_axis(ax_p)
        ax_p.set_ylim(0.90, 1.03)
        ax_p.set_xlabel(r"Comoving scale $R = \chi(\bar{z}_i) / \ell$ [$h^{-1}\mathrm{Mpc}$]")
        ax_p.set_ylabel(r"$r_{\rm cc}(R)$")
        ax_p.set_title(title_p)
        ax_p.legend(fontsize=8.0, loc="lower left", frameon=True)
        ax_p.grid(alpha=0.25)

    fig.suptitle(
        "UNIONS 5-Bin frostz (L1–L4 + L5_unwise_bright): Field-Level N-Body Lagrangian Bias $b_{\\rm eff}(R)$ & $r_{\\rm cc}(R)$",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig1_path = FIG_DIR / "r2_w7_frostz_5bin_beff_rcc_lagrangian.png"
    fig.savefig(fig1_path, dpi=180)
    plt.close(fig)
    print(f"[plot] Saved {fig1_path}", flush=True)

    # ---- Figure 2: Pre-unblinding 3x2pt & 2x2pt Scale-Cut and Bias-Model Closure Scorecard ----
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.4), dpi=180)
    scens = [
        ("moderate_coev", "Moderate Co-ev"),
        ("steep_high_b1", "Steep High-$b_1$"),
        ("non_coev_tidal", "Non-coev $b_{s^2}$"),
        ("steep_nonlocal_mag", "Steep+$b_{s^2}$+$b_{\\nabla^2}$"),
    ]
    model_styles = [
        ("linear", "Linear ($b_1$ only)", "#d95f02", "o", ("R12", "R8", "R6", "R4"), [12, 8, 6, 4]),
        ("eft_b1_b2_coev", "1-loop $b_1+b_2$ (co-ev)", "#1b9e77", "s", ("R12", "R8", "R6", "R4"), [12, 8, 6, 4]),
        ("eft_free_bs", "1-loop $b_1+b_2+b_{s^2}$", "#7570b3", "^", ("R8", "R6", "R4"), [8, 6, 4]),
        ("eft_free_bnabla", "1-loop $b_1+b_2+b_{\\nabla^2}$", "#e7298a", "D", ("R8", "R6", "R4"), [8, 6, 4]),
    ]

    # Panels (a) & (b): Max(|dS8/sigma|, |dOm/sigma|) vs R_min for moderate_coev & steep_nonlocal_mag
    for ax_p, scen_key, title_p in (
        (axes[0, 0], "moderate_coev", "(a) 3×2pt Cosmology Shift vs $R_{\\min}$: Moderate Co-ev"),
        (axes[0, 1], "steep_nonlocal_mag", "(b) 3×2pt Cosmology Shift vs $R_{\\min}$: Steep + $b_{s^2}$ + $b_{\\nabla^2}$"),
    ):
        ax_p.axhspan(0.0, 0.3, color="#d9f0d3", alpha=0.6, label=r"UNIONS $0.3\sigma$ budget")
        ax_p.axhline(0.3, color="#1b7837", lw=1.2, ls="--")
        for bmode, lbl, col, mk, keys, rvals in model_styles:
            shifts = [
                max(
                    abs(data["scorecard_3x2pt"][scen_key][bmode][k]["d_S_8_sigma"]),
                    abs(data["scorecard_3x2pt"][scen_key][bmode][k]["d_omega_m_sigma"]),
                )
                for k in keys
            ]
            ax_p.plot(rvals, shifts, color=col, marker=mk, lw=2.2, ms=7.0, label=lbl)
        ax_p.invert_xaxis()
        ax_p.set_xticks([12, 8, 6, 4])
        ax_p.set_xticklabels(["12/9", "8/6", "6/4.5", "4/3"])
        ax_p.set_xlabel(r"Minimum scale cut $(R_{\min}^{gg},\, R_{\min}^{g\kappa})$ [$h^{-1}\mathrm{Mpc}$]")
        ax_p.set_ylabel(r"$\max(|\Delta S_8|/\sigma,\, |\Delta \Omega_m|/\sigma)$")
        ax_p.set_title(title_p)
        ax_p.legend(fontsize=8.2, loc="upper left", frameon=True)
        ax_p.grid(alpha=0.25)

    # Panel (c): Cross-scenario bar chart at key production arms (Linear 8/6 vs EFT b1+b2 6/4.5 vs EFT 4/3 vs EFT+bnabla 4/3)
    ax = axes[1, 0]
    x = np.arange(len(scens))
    width = 0.19
    comp_arms = [
        ("linear", "R8", "Linear 8/6", "#d95f02"),
        ("eft_b1_b2_coev", "R8", "1-loop $b_1+b_2$ 8/6", "#1b9e77"),
        ("eft_free_bs", "R8", "1-loop $b_1+b_2+b_{s^2}$ 8/6", "#7570b3"),
        ("eft_b1_b2_coev", "R6", "1-loop $b_1+b_2$ 6/4.5", "#e7298a"),
    ]
    ax.axhspan(0.0, 0.3, color="#d9f0d3", alpha=0.65)
    ax.axhline(0.3, color="#1b7837", lw=1.2, ls="--", label=r"$0.3\sigma$ budget")
    for idx_a, (bmode, sc_k, lbl, col) in enumerate(comp_arms):
        vals = [
            max(
                abs(data["scorecard_3x2pt"][sk][bmode][sc_k]["d_S_8_sigma"]),
                abs(data["scorecard_3x2pt"][sk][bmode][sc_k]["d_omega_m_sigma"]),
            )
            for sk, _ in scens
        ]
        bars = ax.bar(x + (idx_a - 1.5) * width, vals, width=width, color=col, alpha=0.88, label=lbl)
        for b_rect, v_num in zip(bars, vals):
            if v_num < 1.5:
                ax.text(
                    b_rect.get_x() + b_rect.get_width() / 2.0,
                    v_num + 0.08,
                    f"{v_num:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=col,
                    fontweight="bold",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in scens], fontsize=8.8)
    ax.set_ylim(0.0, 4.2)
    ax.set_ylabel(r"$\max(|\Delta S_8|/\sigma,\, |\Delta \Omega_m|/\sigma)$ (3×2pt)")
    ax.set_title("(c) Stress-Scenario Closure at 8/6 vs 6/4.5 $h^{-1}$Mpc")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): FoM(S8, Om) vs max shift Pareto (3x2pt + 2x2pt) on moderate_coev
    ax = axes[1, 1]
    ax.axvspan(0.0, 0.3, color="#d9f0d3", alpha=0.55, label=r"UNIONS $0.3\sigma$ safe zone")
    ax.axvline(0.3, color="#1b7837", lw=1.2, ls="--")
    for bmode, lbl, col, mk, keys, rvals in model_styles:
        xs = [
            max(
                abs(data["scorecard_3x2pt"]["moderate_coev"][bmode][k]["d_S_8_sigma"]),
                abs(data["scorecard_3x2pt"]["moderate_coev"][bmode][k]["d_omega_m_sigma"]),
            )
            for k in keys
        ]
        ys = [data["scorecard_3x2pt"]["moderate_coev"][bmode][k]["fom_s8_om"] for k in keys]
        ax.plot(xs, ys, color=col, marker=mk, lw=1.8, ms=7.0, label=f"3×2pt {lbl}")
        for rv, xv, yv in zip(rvals, xs, ys):
            ax.annotate(f"R{rv}", (xv, yv), textcoords="offset points", xytext=(4, 3), fontsize=7.5, color=col)
    ax.set_xlabel(r"$\max(|\Delta S_8|/\sigma,\, |\Delta \Omega_m|/\sigma)$ (Moderate Co-ev)")
    ax.set_ylabel(r"$\mathrm{FoM}(S_8, \Omega_m)$ (5-bin hybrid cov)")
    ax.set_title("(d) Precision–Accuracy Pareto: FoM vs Cosmology Bias")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "UNIONS 5-Bin frostz Pre-Unblinding Scale-Cut & Bias-Model Closure on N-Body Lagrangian Lightcones",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig2_path = FIG_DIR / "r2_w7_frostz_5bin_scalecut_bias_closure.png"
    fig.savefig(fig2_path, dpi=180)
    plt.close(fig)
    print(f"[plot] Saved {fig2_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("lightcones", "closure", "plot", "all"))
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    p.add_argument("--n-mesh", type=int, default=192)
    p.add_argument("--box-mpc", type=float, default=890.0)
    p.add_argument("--nside", type=int, default=512)
    p.add_argument("--lmax", type=int, default=1280)
    args = p.parse_args()

    if args.cmd in ("lightcones", "all"):
        cmd_lightcones(args)
    if args.cmd in ("closure", "all"):
        cmd_closure(args)
    if args.cmd in ("plot", "all"):
        cmd_plot(args)


if __name__ == "__main__":
    main()
