"""Run River 2 Wave 8: Mock 5-bin frostz x CMB lensing (5x2pt/6x2pt) & QE foreground closure.

STRICTLY MOCK-ONLY: loads ONLY UNIONS 5-bin frostz geometry (n(z), alpha_mag, theta,
hybrid covariance). NEVER reads real UNIONS shear/clustering data vectors or real CMB maps.

Usage:
    python scripts/run_unions_frostz_5bin_cmb_lensing_6x2pt_closure.py all --seeds 101 202
    python scripts/run_unions_frostz_5bin_cmb_lensing_6x2pt_closure.py plot
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import sht
from narcissus.galaxies import cmb_lensing_closure as clc

BUNDLE_NPZ = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/"
    "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz"
)
ANALYSIS_CFG = Path("/project/6001537/cmurray/holiday_watershed/river4/analysis_cosmology.json")
SOURCE_NZ_TXT = Path("/project/6001537/cdaley/calibrated-all-tiles/phase2/inputs/nz_tomo.txt")

OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
OP_SPEC_NPZ = OUT_DIR / "r2_w8_crn_6x2pt_op_spectra.npz"
CLOSURE_PART_JSON = OUT_DIR / "r2_w8_closure_part.json"
QEFG_PART_JSON = OUT_DIR / "r2_w8_qefg_part.json"
SUMMARY_JSON = OUT_DIR / "r2_w8_frostz_5bin_cmb_lensing_6x2pt_closure.json"
FIG_DEGEN = FIG_DIR / "r2_w8_frostz_5bin_6x2pt_degeneracy_closure.png"
FIG_FG = FIG_DIR / "r2_w8_frostz_5bin_cmb_qe_foreground_closure.png"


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


def _bin_1d_spec(ells: np.ndarray, arr: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * ells + 1.0
    centers, vals = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ells >= lo) & (ells < hi)
        centers.append(float(np.sum(w[sel] * ells[sel]) / np.sum(w[sel])))
        vals.append(float(np.sum(w[sel] * arr[sel]) / np.sum(w[sel])))
    return np.asarray(centers), np.asarray(vals)


def run_all(args: argparse.Namespace) -> None:
    t_start = time.time()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    geom = load_unions_geometry()
    cosmo = geom["cosmo"]
    fid = geom["fid"]
    fid_om = float(fid["omega_m"])
    fid_s8 = float(fid["sigma_8"]) * math.sqrt(fid_om / 0.3)

    # ------------------------------------------------------------------
    # 1. Load or paint paired CRN N-body PM lightcones for 6x2pt
    # ------------------------------------------------------------------
    t0 = time.time()
    if args.reuse_lightcones and OP_SPEC_NPZ.exists():
        print(f"[1/4 lightcones] Reusing existing paired CRN operator spectra: {OP_SPEC_NPZ}", flush=True)
        with np.load(OP_SPEC_NPZ) as d:
            op_res = {k: d[k] for k in d.files}
        dt_lc = float(op_res.get("wall_s", 0.0))
    else:
        print(
            f"[1/4 lightcones] Painting paired CRN N-body PM lightcones: seeds={args.seeds}, "
            f"n_mesh={args.n_mesh}, box={args.box_mpc} Mpc, nside={args.nside}, lmax={args.lmax}, nthreads={nthreads}",
            flush=True,
        )
        op_res = clc.paint_paired_crn_6x2pt_operator_spectra(
            cosmo,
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
            save_first_lightcone_maps=True,
        )
        dt_lc = time.time() - t0
        print(f"[1/4 lightcones] Done in {dt_lc:.1f} s", flush=True)

        compact_keys = [
            "ell", "chi_edges_mpc", "z_eff_shells", "w_cmb_shells", "w_proj_l", "w_proj_s",
            "cl_ll_basis", "cl_ls_basis", "cl_ss", "cl_lk_basis", "cl_sk", "cl_kk_shells",
            "cl_mm_shells",
        ]
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(os.environ.get("SLURM_TMPDIR", str(OUT_DIR)))
        tmp_npz = tmp_dir / OP_SPEC_NPZ.name
        np.savez_compressed(tmp_npz, **{k: op_res[k] for k in compact_keys}, wall_s=np.asarray(dt_lc))
        if tmp_npz != OP_SPEC_NPZ:
            shutil.copy2(tmp_npz, OP_SPEC_NPZ)
        print(f"[1/4 lightcones] Saved compact spectra to {OP_SPEC_NPZ}", flush=True)

    # Verify direct N-body r_gk vs r_gm parity on L2-L5 (L in [100, 400])
    cls_check = clc.synthesize_lagrangian_6x2pt_cls(
        op_res, clc.UNIONS_FROSTZ_5BIN_SCENARIOS["moderate_coev"], geom["alpha_mag"]
    )
    ell_c_chk = cls_check["ell"]
    sel_chk = (ell_c_chk >= 100) & (ell_c_chk <= 400)
    w_chk = 2.0 * ell_c_chk[sel_chk] + 1.0
    rgk_over_rgm = {}
    for bi in range(1, 5):
        rgm_b = float(np.sum(w_chk * cls_check["cl_gm_int"][bi, sel_chk]) / np.sum(w_chk * cls_check["cl_mm"][bi, sel_chk]))
        rgk_b = float(np.sum(w_chk * cls_check["cl_gk_int"][bi, sel_chk]) / np.sum(w_chk * cls_check["cl_mk"][bi, sel_chk]))
        rgk_over_rgm[f"L{bi+1}"] = rgk_b / rgm_b
    print(f"  N-body r_gk/r_gm parity (L2-L5, L in [100,400]): {rgk_over_rgm}", flush=True)

    # ------------------------------------------------------------------
    # 2. Build 6x2pt theory model & Planck PR4 / ACT DR6 covariances
    # ------------------------------------------------------------------
    print("[2/4 closure] Building 6x2pt model & survey N0 covariances...", flush=True)
    t1 = time.time()
    model = clc.SixByTwoTheoryModel(
        cosmo,
        geom["z_l"],
        geom["nz_l"],
        geom["z_s"],
        geom["nz_s"],
        geom["alpha_mag"],
        geom["theta_edges_deg"],
        lmax=2000,
        n_ell_grid=48,
    )
    mask_3x2_r8 = clc.build_3x2pt_scale_mask(
        geom["theta_arcmin"],
        geom["chi_l_mpch"],
        rmin_gg_mpch=8.0,
        rmin_gk_mpch=6.0,
        theta_max_lens_arcmin=100.0,
        theta_min_xip_arcmin=2.5,
        theta_min_xim_arcmin=12.0,
        n_s=4,
        include_cs=True,
    )

    specs = clc.cmb_survey_specs()
    survey_n0: dict[str, np.ndarray] = {}
    survey_covs: dict[str, np.ndarray] = {}
    survey_n0_summary: dict[str, dict[str, float]] = {}

    for sname, spec in specs.items():
        _, n0_gmv = clc.compute_cmb_survey_n0(spec, lmax_out=model.lmax, estimator="gmv", nthreads=nthreads)
        survey_n0[sname] = n0_gmv
        survey_covs[sname] = clc.build_6x2pt_covariance(
            model,
            geom["cov_total"],
            n0_gmv,
            f_sky_overlap=spec.f_sky_overlap,
            f_sky_cmb=spec.f_sky_cmb,
            f_sky_unions=0.085,
        )
        survey_n0_summary[sname] = {
            "f_sky_overlap": spec.f_sky_overlap,
            "f_sky_cmb": spec.f_sky_cmb,
            "nlev_t_uk_arcmin": spec.nlev_t_uk_arcmin,
            "fwhm_arcmin": spec.fwhm_arcmin,
            "n0_L100": float(n0_gmv[100]),
            "n0_L300": float(n0_gmv[300]),
            "n0_L600": float(n0_gmv[600]),
            "lmax_kk": spec.lmax_kk,
        }
        print(
            f"  Survey {sname}: N0(L=100)={n0_gmv[100]:.3e}, N0(L=300)={n0_gmv[300]:.3e}, "
            f"cov_min_eig={float(np.linalg.eigvalsh(survey_covs[sname])[0]):.3e}",
            flush=True,
        )

    if args.cmd != "qe_fg":
        # Pre-build CRN N-body mock 6x2pt DVs for all 4 Wave 7 stress scenarios
        scenarios = ("moderate_coev", "steep_high_b1", "non_coev_tidal", "steep_nonlocal_mag")
        mock_dvs: dict[str, dict[str, np.ndarray]] = {}
        for sc in scenarios:
            mock_dvs[sc] = clc.build_crn_mock_6x2pt_dv(
                model,
                op_res,
                clc.UNIONS_FROSTZ_5BIN_SCENARIOS[sc],
                geom["alpha_mag"],
                include_magnification=True,
            )

        # 2a. Probe comparison (3x2pt vs 5x2pt vs 6x2pt) across surveys, scenarios, and bias models
        #     Locked R_min = (8, 6) Mpc/h (respecting Pruned #20: no linear-only, no 6/4.5 or 4/3 Mpc/h)
        #     Use comoving-scale-matched lmax_kg_i = chi_i / 6 Mpc/h (capped at 400 for Planck, 600 for ACT)
        lmax_kg_matched_planck = np.minimum(geom["chi_l_mpch"] / 6.0, 400.0)
        lmax_kg_matched_act = np.minimum(geom["chi_l_mpch"] / 6.0, 600.0)
        print(
            f"  Comoving-matched lmax_kg (R_min=6 Mpc/h): Planck={np.round(lmax_kg_matched_planck, 1).tolist()}, "
            f"ACT={np.round(lmax_kg_matched_act, 1).tolist()}",
            flush=True,
        )
        closure_results: dict[str, dict] = {}
        cached_3x2: dict[tuple[str, str], dict] = {}
        for sname in ("planck_pr4", "act_dr6", "act_dr6_full_unions"):
            spec = specs[sname]
            cov_s = survey_covs[sname]
            lmax_kg_use = lmax_kg_matched_planck if sname == "planck_pr4" else lmax_kg_matched_act
            closure_results[sname] = {}
            for sc in scenarios:
                dv_sc = mock_dvs[sc]["dv"]
                b1_init = 1.0 + clc.UNIONS_FROSTZ_5BIN_SCENARIOS[sc].b1_L
                closure_results[sname][sc] = {}
                for bmode in ("eft_b1_b2_coev", "eft_free_bs"):
                    closure_results[sname][sc][bmode] = {}
                    for probe in ("3x2pt", "5x2pt", "6x2pt"):
                        if probe == "3x2pt" and (sc, bmode) in cached_3x2:
                            closure_results[sname][sc][bmode][probe] = cached_3x2[(sc, bmode)]
                            continue
                        m = model.build_probe_mask(
                            mask_3x2_r8,
                            probe=probe,
                            lmax_kg=lmax_kg_use,
                            lmax_sk=800.0 if sname == "planck_pr4" else 1000.0,
                            lmax_kk=float(spec.lmax_kk),
                        )
                        fit = clc.fit_6x2pt_map_and_laplace(
                            model, dv_sc, cov_s, m, bias_mode=bmode, b1_init=b1_init
                        )
                        entry = {
                            "n_data": fit["n_data"],
                            "chi2_data": fit["chi2_data"],
                            "delta_S_8_sigma": fit["delta_S_8_sigma"],
                            "delta_omega_m_sigma": fit["delta_omega_m_sigma"],
                            "sigma_S_8": fit["sigma_S_8"],
                            "sigma_omega_m": fit["sigma_omega_m"],
                            "fom": fit["fom"],
                            "sigma_b1_5": fit["sigma_params"]["b1_5"],
                            "sigma_b2_5": fit["sigma_params"]["b2_5"],
                            "sigma_dbs_5": fit["sigma_params"].get("dbs_5"),
                        }
                        closure_results[sname][sc][bmode][probe] = entry
                        if probe == "3x2pt":
                            cached_3x2[(sc, bmode)] = entry
                        print(
                            f"  [{sname} | {sc} | {bmode} | {probe}] dS8={fit['delta_S_8_sigma']:+.3f}s, "
                            f"dOm={fit['delta_omega_m_sigma']:+.3f}s, sigS8={fit['sigma_S_8']:.4f}, "
                            f"FoM={fit['fom']:.1f}",
                            flush=True,
                        )

        # 2b. lmax(kappa_CMB x g_l) sensitivity sweep (flat vs comoving-matched)
        lmax_kg_sweep: dict[str, dict] = {}
        for sname in ("planck_pr4", "act_dr6_full_unions"):
            spec = specs[sname]
            cov_s = survey_covs[sname]
            lmax_kg_sweep[sname] = {}
            for sc in ("moderate_coev", "steep_nonlocal_mag"):
                dv_sc = mock_dvs[sc]["dv"]
                b1_init = 1.0 + clc.UNIONS_FROSTZ_5BIN_SCENARIOS[sc].b1_L
                lmax_kg_sweep[sname][sc] = {}
                for bmode in ("eft_b1_b2_coev", "eft_free_bs"):
                    lmax_kg_sweep[sname][sc][bmode] = {}
                    for lmax_kg in (300, 400, 600, 800):
                        m = model.build_probe_mask(
                            mask_3x2_r8,
                            probe="6x2pt",
                            lmax_kg=float(lmax_kg),
                            lmax_sk=800.0 if sname == "planck_pr4" else 1000.0,
                            lmax_kk=float(spec.lmax_kk),
                        )
                        fit = clc.fit_6x2pt_map_and_laplace(
                            model, dv_sc, cov_s, m, bias_mode=bmode, b1_init=b1_init
                        )
                        lmax_kg_sweep[sname][sc][bmode][str(lmax_kg)] = {
                            "delta_S_8_sigma": fit["delta_S_8_sigma"],
                            "delta_omega_m_sigma": fit["delta_omega_m_sigma"],
                            "sigma_S_8": fit["sigma_S_8"],
                            "sigma_omega_m": fit["sigma_omega_m"],
                            "fom": fit["fom"],
                        }

        # 2c. L5_unwise_bright alpha_5 self-calibration & b_{s^2} degeneracy breaking test
        alpha5_selfcal: dict[str, dict] = {}
        dv_mod = mock_dvs["moderate_coev"]["dv"]
        b1_mod = 1.0 + clc.UNIONS_FROSTZ_5BIN_SCENARIOS["moderate_coev"].b1_L
        cached_a5_3x2: dict[tuple[str, str], dict] = {}
        for sname in ("planck_pr4", "act_dr6", "act_dr6_full_unions"):
            spec = specs[sname]
            cov_s = survey_covs[sname]
            lmax_kg_use = lmax_kg_matched_planck if sname == "planck_pr4" else lmax_kg_matched_act
            alpha5_selfcal[sname] = {}
            for prior_label, prior_sig in (("unions_prior_0.596", 0.59620), ("wide_prior_3.0", 3.0)):
                alpha5_selfcal[sname][prior_label] = {}
                for bmode in ("eft_b1_b2_coev", "eft_free_bs"):
                    alpha5_selfcal[sname][prior_label][bmode] = {}
                    for probe in ("3x2pt", "5x2pt", "6x2pt"):
                        if probe == "3x2pt" and (prior_label, bmode) in cached_a5_3x2:
                            alpha5_selfcal[sname][prior_label][bmode][probe] = cached_a5_3x2[(prior_label, bmode)]
                            continue
                        m = model.build_probe_mask(
                            mask_3x2_r8,
                            probe=probe,
                            lmax_kg=lmax_kg_use,
                            lmax_sk=800.0 if sname == "planck_pr4" else 1000.0,
                            lmax_kk=float(spec.lmax_kk),
                        )
                        fit = clc.fit_6x2pt_map_and_laplace(
                            model,
                            dv_mod,
                            cov_s,
                            m,
                            bias_mode=bmode,
                            b1_init=b1_mod,
                            free_alpha5=True,
                            alpha5_prior=(float(geom["alpha_mag"][4]), prior_sig),
                        )
                        entry = {
                            "alpha5_map": fit["map_params"]["alpha_5"],
                            "sigma_alpha5": fit["sigma_params"]["alpha_5"],
                            "sigma_b1_5": fit["sigma_params"]["b1_5"],
                            "sigma_b2_5": fit["sigma_params"]["b2_5"],
                            "sigma_dbs_5": fit["sigma_params"].get("dbs_5"),
                            "delta_S_8_sigma": fit["delta_S_8_sigma"],
                            "delta_omega_m_sigma": fit["delta_omega_m_sigma"],
                            "sigma_S_8": fit["sigma_S_8"],
                            "fom": fit["fom"],
                        }
                        alpha5_selfcal[sname][prior_label][bmode][probe] = entry
                        if probe == "3x2pt":
                            cached_a5_3x2[(prior_label, bmode)] = entry
        dt_cl = time.time() - t1
        print(f"[2/4 closure] Done in {dt_cl:.1f} s", flush=True)

        closure_payload = {
            "meta": {
                "mock_only": True,
                "seeds": list(args.seeds),
                "n_mesh": args.n_mesh,
                "box_mpc": args.box_mpc,
                "nside": args.nside,
                "lmax_pm": args.lmax,
                "n_cmb_sims": args.n_cmb_sims,
                "bk2_sign_convention": "bk2 = -bnabla (narcissus 9792725)",
                "scale_cut_3x2pt": "R_min = (8, 6) Mpc/h (locked Wave 7 / Pruned #20)",
                "z_means_l": geom["z_means_l"].tolist(),
                "alpha_mag": geom["alpha_mag"].tolist(),
                "alpha_mag_sigma": geom["alpha_mag_sigma"].tolist(),
                "fiducial_omega_m": fid_om,
                "fiducial_S_8": fid_s8,
                "wall_s_lightcones": dt_lc,
                "wall_s_closure": dt_cl,
                "rgk_over_rgm_L100_400": rgk_over_rgm,
                "lmax_kg_comoving_matched_planck": lmax_kg_matched_planck.tolist(),
                "lmax_kg_comoving_matched_act": lmax_kg_matched_act.tolist(),
            },
            "surveys": survey_n0_summary,
            "closure": closure_results,
            "lmax_kg_sweep": lmax_kg_sweep,
            "alpha5_selfcal": alpha5_selfcal,
        }
        CLOSURE_PART_JSON.write_text(json.dumps(closure_payload, indent=2))
        print(f"[2/4 closure] Wrote {CLOSURE_PART_JSON}", flush=True)
        if args.cmd == "closure":
            return

    # ------------------------------------------------------------------
    # 3. Extragalactic tSZ + CIB QE foreground closure (narcissus.fields.cmb)
    # ------------------------------------------------------------------
    print("[3/4 qe_fg] Running full-sky bias-hardened & gradient-cleaned QE foreground closure...", flush=True)
    t2 = time.time()

    if "delta_m_shells" not in op_res:
        print("  [3/4 qe_fg] Painting single N-body PM lightcone (seed=101) for 3D foreground/lens maps...", flush=True)
        fg_lc = clc.paint_paired_crn_6x2pt_operator_spectra(
            cosmo,
            geom["z_l"],
            geom["nz_l"],
            geom["z_s"],
            geom["nz_s"],
            seeds=(args.seeds[0],),
            n_mesh=args.n_mesh,
            box_size_mpc=args.box_mpc,
            chi_edges_mpc=np.linspace(0.0, 4500.0, 26),
            nside=args.nside,
            lmax=1024,
            n_steps_init=4,
            shells_per_step=1,
            mesh_factor=2,
            n_blocks=8,
            nthreads=nthreads,
            fixed_amplitude=True,
            paired_phases=False,
            save_first_lightcone_maps=True,
        )
        for k in ("delta_m_shells", "kappa_cmb_shells_map", "kappa_shells_map") + tuple(
            f"op_{name}_shells" for name in clc.SCALAR_OPS
        ):
            op_res[k] = fg_lc[k]

    # Build moderate_coev + magnification projected 5-bin lens maps and 4-bin source gamma_E alms
    w_proj_l = op_res["w_proj_l"]  # (5, S)
    w_proj_s = op_res["w_proj_s"]  # (4, S)
    bias_mod = clc.UNIONS_FROSTZ_5BIN_SCENARIOS["moderate_coev"]
    w_obs_mod = bias_mod.operator_weights(c_mag=clc.alpha_mag_to_cmag(geom["alpha_mag"]))  # (5, 6)

    npix = sht.nside2npix(args.nside)
    lens_maps = np.zeros((5, npix), dtype=np.float64)
    for bi in range(5):
        for oi, name in enumerate(clc.SCALAR_OPS):
            sh_op = op_res[f"op_{name}_shells"]  # (S, npix)
            lens_maps[bi] += w_obs_mod[bi, oi] * np.tensordot(w_proj_l[bi], sh_op, axes=(0, 0))
        lens_maps[bi] += w_obs_mod[bi, 5] * np.tensordot(w_proj_l[bi], op_res["kappa_shells_map"], axes=(0, 0))

    # Project source gamma_E alms up to lmax_out = 800
    lmax_qe_out = 800
    ell_q = np.arange(lmax_qe_out + 1, dtype=np.float64)
    k2g_q = np.zeros_like(ell_q)
    vq = ell_q >= 2
    lvq = ell_q[vq]
    k2g_q[vq] = np.sqrt((lvq + 2.0) * (lvq + 1.0) * lvq * (lvq - 1.0)) / (lvq * (lvq + 1.0))
    k2g_qj = jnp.asarray(k2g_q)
    src_gamma_alms = []
    for sj in range(4):
        sk_map = np.tensordot(w_proj_s[sj], op_res["kappa_shells_map"], axes=(0, 0))
        sk_alm = sht.map2alm(jnp.asarray(sk_map), lmax_qe_out, niter=1, nthreads=nthreads)
        src_gamma_alms.append(np.asarray(sht.almxfl(sk_alm, k2g_qj, lmax=lmax_qe_out)))
    src_gamma_alms_arr = np.stack(src_gamma_alms, axis=0)

    # Fiducial full C_L^{kappa kappa} theory spectrum for exact high-z tail
    cls_fid_th = model.predict_cls(
        jnp.asarray(fid_om),
        jnp.asarray(fid_s8),
        jnp.asarray(clc.UNIONS_FROSTZ_5BIN_B1_E_FID),
    )
    cl_kk_th_full = np.asarray(cls_fid_th["cl_kk"], dtype=np.float64)

    qe_res = clc.run_qe_foreground_closure(
        op_res["delta_m_shells"],
        op_res["kappa_cmb_shells_map"],
        lens_maps,
        src_gamma_alms_arr,
        op_res["z_eff_shells"],
        cl_kk_th_full,
        nside=args.nside,
        lmax_cmb=1024,
        lmin_cmb=20,
        lmax_out=lmax_qe_out,
        nlev_t_uk_arcmin=10.0,
        nlev_grad_uk_arcmin=20.0,
        fwhm_arcmin=2.0,
        tsz_rms_uk=14.0,
        cib_rms_uk=18.0,
        n_cmb_sims=args.n_cmb_sims,
        seed=777,
        nthreads=nthreads,
    )
    dt_qe = time.time() - t2
    print(f"[3/4 qe_fg] Reconstructions done in {dt_qe:.1f} s; propagating foreground bias to cosmology...", flush=True)

    # Summarize clean closure & binned fractional foreground bias in kappa_CMB x g_l (L1-L5)
    ell_qe = qe_res["ell"]
    bp_edges_fg = np.array([40, 100, 180, 280, 400, 550, 750], dtype=np.float64)
    clean_ratio_summary: dict[str, list[float]] = {}
    fg_frac_binned: dict[str, dict[str, dict[str, list[float]]]] = {}

    sel_clean = (ell_qe >= 40) & (ell_qe <= 400)
    w_ell = 2.0 * ell_qe + 1.0
    for est in ("plain", "psh", "prh", "gc"):
        ratios = []
        for bi in range(5):
            num = float(np.sum(w_ell[sel_clean] * qe_res["clean_kg_mean"][est][bi, sel_clean]))
            den = float(np.sum(w_ell[sel_clean] * qe_res["cl_kg_true"][bi, sel_clean]))
            ratios.append(num / den)
        clean_ratio_summary[est] = ratios

    for fc in ("tsz", "cib", "tsz_cib"):
        fg_frac_binned[fc] = {}
        for est in ("plain", "psh", "prh", "gc"):
            fg_frac_binned[fc][est] = {}
            for bi in range(5):
                bc, d_val = _bin_1d_spec(ell_qe, qe_res["delta_kg_mean"][fc][est][bi], bp_edges_fg)
                _, t_val = _bin_1d_spec(ell_qe, qe_res["cl_kg_true"][bi], bp_edges_fg)
                frac = np.where(np.abs(t_val) > 1e-30, d_val / t_val, 0.0)
                fg_frac_binned[fc][est][f"L{bi+1}"] = frac.tolist()
                if bi == 0 and fc == "tsz_cib" and est == "plain":
                    fg_ell_centers = bc.tolist()

    # Noise penalty of hardened/GC TT estimators relative to plain TT (L in [40, 400])
    n0_penalties = {}
    for est in ("plain", "psh", "prh", "gc"):
        ratio_n0 = float(np.mean(qe_res["n0"][est][sel_clean] / qe_res["n0"]["plain"][sel_clean]))
        n0_penalties[est] = ratio_n0

    # Propagate measured fractional foreground bias into 5x2pt & 6x2pt (S_8, Omega_m) shifts!
    # Compute exact Jacobian J once at the fiducial point for exact Fisher linear-response shifts
    # across all (survey, estimator, fg_case, lmax_kg), and cross-check headline tsz_cib L<=400/600 with full MAP.
    qe_cosmo_shifts: dict[str, dict] = {}
    b1_fid_arr = np.asarray(clc.UNIONS_FROSTZ_5BIN_B1_E_FID, dtype=np.float64)
    bs_coev_arr = -(4.0 / 7.0) * (b1_fid_arr - 1.0)
    b3nl_coev_arr = (32.0 / 315.0) * (b1_fid_arr - 1.0)
    cls_fid_coev = model.predict_cls(
        jnp.asarray(fid_om),
        jnp.asarray(fid_s8),
        jnp.asarray(b1_fid_arr),
        b2=jnp.zeros_like(b1_fid_arr),
        bs=jnp.asarray(bs_coev_arr),
        b3nl=jnp.asarray(b3nl_coev_arr),
    )
    cl_kg_fid_th = np.asarray(cls_fid_coev["cl_kg"], dtype=np.float64)
    cl_sk_fid_th = np.asarray(cls_fid_coev["cl_sk"], dtype=np.float64)
    dv_fid_coev = np.asarray(
        model.cls_to_dv(
            cls_fid_coev["cl_gg"],
            cls_fid_coev["cl_gE"],
            cls_fid_coev["cl_EE"],
            cls_fid_coev["cl_kg"],
            cls_fid_coev["cl_sk"],
            cls_fid_coev["cl_kk"],
        )
    )

    def _predict_coev_vec(theta: jax.Array) -> jax.Array:
        om, s8 = theta[0], theta[1]
        b1 = theta[2:7]
        b2 = theta[7:12]
        bs = -(4.0 / 7.0) * (b1 - 1.0)
        b3nl = (32.0 / 315.0) * (b1 - 1.0)
        return model.predict_dv(om, s8, b1, b2=b2, bs=bs, b3nl=b3nl)

    theta_fid_coev = jnp.asarray([fid_om, fid_s8] + b1_fid_arr.tolist() + [0.0] * 5, dtype=jnp.float64)
    J_fid_coev = np.asarray(jax.jacfwd(_predict_coev_vec)(theta_fid_coev), dtype=np.float64)
    prior_prec_coev = np.diag([0.0, 0.0] + [0.0] * 5 + [1.0 / 4.0] * 5)

    for sname in ("planck_pr4", "act_dr6_full_unions"):
        spec = specs[sname]
        qe_cosmo_shifts[sname] = {}
        for est in ("plain", "psh", "prh", "gc"):
            n0_scale = qe_res["n0"][est] / np.maximum(qe_res["n0"]["plain"], 1e-30)
            n0_est_full = survey_n0[sname].copy()
            n_m = min(len(n0_scale), len(n0_est_full))
            n0_est_full[:n_m] *= np.where(n0_scale[:n_m] > 0.0, n0_scale[:n_m], 1.0)
            cov_est = clc.build_6x2pt_covariance(
                model,
                geom["cov_total"],
                n0_est_full,
                f_sky_overlap=spec.f_sky_overlap,
                f_sky_cmb=spec.f_sky_cmb,
                f_sky_unions=0.085,
            )
            qe_cosmo_shifts[sname][est] = {}
            for fc in ("tsz", "cib", "tsz_cib"):
                dcl_kg = np.zeros_like(cl_kg_fid_th)
                dcl_sk = np.zeros_like(cl_sk_fid_th)
                for bi in range(5):
                    bc, d_v = _bin_1d_spec(ell_qe, qe_res["delta_kg_mean"][fc][est][bi], bp_edges_fg)
                    _, t_v = _bin_1d_spec(ell_qe, qe_res["cl_kg_true"][bi], bp_edges_fg)
                    frac_b = np.where(np.abs(t_v) > 1e-30, d_v / t_v, 0.0)
                    frac_ell = np.interp(model.ell_dense, bc, frac_b, left=frac_b[0], right=frac_b[-1])
                    dcl_kg[bi] = frac_ell * cl_kg_fid_th[bi]
                for sj in range(4):
                    bc, d_v = _bin_1d_spec(ell_qe, qe_res["delta_sk_mean"][fc][est][sj], bp_edges_fg)
                    _, t_v = _bin_1d_spec(ell_qe, qe_res["cl_sk_true"][sj], bp_edges_fg)
                    frac_b = np.where(np.abs(t_v) > 1e-30, d_v / t_v, 0.0)
                    frac_ell = np.interp(model.ell_dense, bc, frac_b, left=frac_b[0], right=frac_b[-1])
                    dcl_sk[sj] = frac_ell * cl_sk_fid_th[sj]

                dv_fg_only = np.asarray(
                    model.cls_to_dv(
                        cls_fid_coev["cl_gg"],
                        cls_fid_coev["cl_gE"],
                        cls_fid_coev["cl_EE"],
                        jnp.asarray(cl_kg_fid_th + dcl_kg),
                        jnp.asarray(cl_sk_fid_th + dcl_sk),
                        cls_fid_coev["cl_kk"],
                    )
                )
                delta_dv = dv_fg_only - dv_fid_coev
                qe_cosmo_shifts[sname][est][fc] = {}
                for lmax_kg in (200, 300, 400, 600, 800):
                    m6 = model.build_probe_mask(
                        mask_3x2_r8,
                        probe="6x2pt",
                        lmax_kg=float(lmax_kg),
                        lmax_sk=800.0 if sname == "planck_pr4" else 1000.0,
                        lmax_kk=float(spec.lmax_kk),
                    )
                    idx = np.flatnonzero(m6)
                    c_sub = 0.5 * (cov_est[np.ix_(idx, idx)] + cov_est[np.ix_(idx, idx)].T)
                    L_c = np.linalg.cholesky(c_sub)
                    inv_c = np.linalg.solve(L_c.T, np.linalg.solve(L_c, np.eye(len(idx))))
                    J_s = J_fid_coev[idx, :]
                    F = 0.5 * (J_s.T @ (inv_c @ J_s) + prior_prec_coev + (J_s.T @ (inv_c @ J_s) + prior_prec_coev).T)
                    cov_p = np.linalg.inv(F)
                    dtheta = cov_p @ (J_s.T @ (inv_c @ delta_dv[idx]))
                    sig_om = math.sqrt(max(float(cov_p[0, 0]), 1e-30))
                    sig_s8 = math.sqrt(max(float(cov_p[1, 1]), 1e-30))
                    fom = 1.0 / math.sqrt(max(float(np.linalg.det(cov_p[:2, :2])), 1e-30))
                    qe_cosmo_shifts[sname][est][fc][str(lmax_kg)] = {
                        "delta_S_8_sigma": float(dtheta[1] / sig_s8),
                        "delta_omega_m_sigma": float(dtheta[0] / sig_om),
                        "fom": float(fom),
                    }
            r400 = qe_cosmo_shifts[sname][est]["tsz_cib"]["400"]
            r600 = qe_cosmo_shifts[sname][est]["tsz_cib"]["600"]
            print(
                f"  [QE FG | {sname} | {est} | tsz_cib] "
                f"L<=400: dS8={r400['delta_S_8_sigma']:+.3f}s, dOm={r400['delta_omega_m_sigma']:+.3f}s | "
                f"L<=600: dS8={r600['delta_S_8_sigma']:+.3f}s, dOm={r600['delta_omega_m_sigma']:+.3f}s",
                flush=True,
            )

    qe_payload = {
        "wall_s_qe_fg": time.time() - t2,
        "qe_foreground": {
            "ell_centers": fg_ell_centers,
            "clean_closure_ratio_L40_400": clean_ratio_summary,
            "n0_penalty_vs_plain_L40_400": n0_penalties,
            "fractional_bias_binned": fg_frac_binned,
            "cosmology_shifts_6x2pt": qe_cosmo_shifts,
        },
    }
    QEFG_PART_JSON.write_text(json.dumps(qe_payload, indent=2))
    print(f"[3/4 qe_fg] Wrote {QEFG_PART_JSON}", flush=True)
    if args.cmd == "qe_fg":
        return

    summary = dict(closure_payload)
    summary["meta"]["wall_s_qe_fg"] = qe_payload["wall_s_qe_fg"]
    summary["meta"]["wall_s_total"] = time.time() - t_start
    summary["qe_foreground"] = qe_payload["qe_foreground"]
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(f"[3/4 qe_fg] Wrote summary JSON to {SUMMARY_JSON}", flush=True)

    # ------------------------------------------------------------------
    # 4. Generate 2 publication-grade figures
    # ------------------------------------------------------------------
    make_plots(summary)


def make_plots(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.labelsize": 11,
            "axes.titlesize": 11.5,
            "legend.fontsize": 9.2,
            "figure.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: 3x2pt vs 5x2pt vs 6x2pt FoM, alpha_5/b_{s^2} degeneracy & 4-scenario closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: FoM gains & cost of freeing b_{s^2} (3x2pt -> 5x2pt -> 6x2pt)
    ax = axes[0]
    probes = ["3x2pt", "5x2pt", "6x2pt"]
    x = np.arange(len(probes))
    w = 0.18
    cl = summary["closure"]
    fom_p_coev = [cl["planck_pr4"]["moderate_coev"]["eft_b1_b2_coev"][p]["fom"] for p in probes]
    fom_p_bs = [cl["planck_pr4"]["moderate_coev"]["eft_free_bs"][p]["fom"] for p in probes]
    fom_a_coev = [cl["act_dr6_full_unions"]["moderate_coev"]["eft_b1_b2_coev"][p]["fom"] for p in probes]
    fom_a_bs = [cl["act_dr6_full_unions"]["moderate_coev"]["eft_free_bs"][p]["fom"] for p in probes]

    ax.bar(x - 1.5 * w, fom_p_coev, w, label="Planck PR4 (b1+b2)", color="#2b5c8f")
    ax.bar(x - 0.5 * w, fom_p_bs, w, label="Planck PR4 (+free bs2)", color="#7aa6d6")
    ax.bar(x + 0.5 * w, fom_a_coev, w, label="ACT DR6-depth (b1+b2)", color="#c44e52")
    ax.bar(x + 1.5 * w, fom_a_bs, w, label="ACT DR6-depth (+free bs2)", color="#e89a9c")
    ax.set_xticks(x)
    ax.set_xticklabels(probes)
    ax.set_ylabel(r"$(S_8, \Omega_m)$ Figure of Merit")
    ax.set_title(r"A. FoM Gains at Locked $R_{\min}=(8,6)\,h^{-1}\mathrm{Mpc}$")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: alpha_5 self-calibration (wide prior sigma=3.0) & b_{s^2} constraint
    ax = axes[1]
    sc_a5 = summary["alpha5_selfcal"]
    sig_a5_p = [sc_a5["planck_pr4"]["wide_prior_3.0"]["eft_free_bs"][p]["sigma_alpha5"] for p in probes]
    sig_a5_a = [sc_a5["act_dr6_full_unions"]["wide_prior_3.0"]["eft_free_bs"][p]["sigma_alpha5"] for p in probes]
    sig_a5_act_part = [sc_a5["act_dr6"]["wide_prior_3.0"]["eft_free_bs"][p]["sigma_alpha5"] for p in probes]
    ax.plot(x, sig_a5_p, "o-", lw=2.2, ms=7, color="#2b5c8f", label=r"Planck PR4 ($f_{\rm ov}=0.085$)")
    ax.plot(x, sig_a5_act_part, "s--", lw=2.0, ms=6.5, color="#dd8452", label=r"ACT DR6 ($f_{\rm ov}=0.036$)")
    ax.plot(x, sig_a5_a, "^-", lw=2.2, ms=7, color="#c44e52", label=r"ACT DR6-depth ($f_{\rm ov}=0.085$)")
    ax.axhline(0.5962, color="0.35", ls=":", lw=1.4, label=r"UNIONS empirical $\sigma(\alpha_5)=0.596$")
    ax.set_xticks(x)
    ax.set_xticklabels(probes)
    ax.set_ylabel(r"Self-Calibrated $\sigma(\alpha_5)$ (Wide Prior $\sigma=3$)")
    ax.set_title(r"B. $L5$ Magnification $\alpha_5=5.43$ Self-Calibration")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: 4-scenario N-body cosmology closure (|Delta S_8| / sigma) for 3x2pt vs 6x2pt
    ax = axes[2]
    sc_names = ["moderate_coev", "non_coev_tidal", "steep_high_b1", "steep_nonlocal_mag"]
    sc_labels = ["Moderate\ncoev", "Non-coev\ntidal", "Steep\nhigh-$b_1$", "Steep\nnonlocal"]
    xs = np.arange(len(sc_names))
    ds8_3x2_bs = [abs(cl["planck_pr4"][s]["eft_free_bs"]["3x2pt"]["delta_S_8_sigma"]) for s in sc_names]
    ds8_6x2_p_bs = [abs(cl["planck_pr4"][s]["eft_free_bs"]["6x2pt"]["delta_S_8_sigma"]) for s in sc_names]
    ds8_6x2_a_bs = [abs(cl["act_dr6_full_unions"][s]["eft_free_bs"]["6x2pt"]["delta_S_8_sigma"]) for s in sc_names]
    ds8_6x2_p_coev = [abs(cl["planck_pr4"][s]["eft_b1_b2_coev"]["6x2pt"]["delta_S_8_sigma"]) for s in sc_names]

    ax.axhspan(0.0, 0.3, color="#d4edda", alpha=0.45, label=r"UNIONS $0.3\sigma$ budget")
    ax.axhline(0.3, color="#2e7d32", ls="--", lw=1.3)
    ax.plot(xs - 0.12, ds8_3x2_bs, "o", ms=7, color="0.3", label="3x2pt (+free bs2)")
    ax.plot(xs, ds8_6x2_p_bs, "s", ms=7, color="#2b5c8f", label="6x2pt Planck PR4 (+free bs2)")
    ax.plot(xs + 0.12, ds8_6x2_a_bs, "^", ms=7, color="#c44e52", label="6x2pt ACT DR6-depth (+free bs2)")
    ax.plot(xs, ds8_6x2_p_coev, "x", ms=7, mew=2.0, color="#6a3d9a", label="6x2pt Planck PR4 (b1+b2 coev)")
    ax.set_xticks(xs)
    ax.set_xticklabels(sc_labels)
    ax.set_ylabel(r"$|\Delta S_8| / \sigma(S_8)$ on Paired CRN N-Body")
    ax.set_title(r"C. 4-Scenario Bias Closure ($R_{\min}=8/6\,h^{-1}\mathrm{Mpc}$)")
    ax.set_ylim(0.0, max(0.55, max(ds8_6x2_p_coev) * 1.15))
    ax.legend(frameon=False, loc="upper left", fontsize=8.4)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        r"River 2 Wave 8: Mock 5-Bin UNIONS $\mathrm{frostz}$ $\times$ CMB Lensing (5$\times$2pt / 6$\times$2pt) Closure",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DEGEN, bbox_inches="tight")
    plt.close(fig)
    print(f"[4/4 plot] Saved {FIG_DEGEN}", flush=True)

    # ------------------------------------------------------------------
    # Figure 2: Standard vs Bias-Hardened / Gradient-Cleaned QE foreground closure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8))
    qef = summary["qe_foreground"]
    ell_c = np.asarray(qef["ell_centers"], dtype=np.float64)
    est_meta = [
        ("plain", "Plain TT QE", "#c44e52", "o", "-"),
        ("psh", "Point-source BH (PSH)", "#dd8452", "s", "--"),
        ("prh", "Profile BH (PRH)", "#2b5c8f", "^", "-."),
        ("gc", "Gradient-cleaned (GC)", "#2e7d32", "d", "-"),
    ]

    # Panel A: Fractional foreground bias in kappa_CMB x L5_unwise_bright (tSZ+CIB)
    ax = axes[0]
    ax.axhline(0.0, color="0.4", lw=1.0)
    for est, lab, col, mk, ls in est_meta:
        y = 100.0 * np.asarray(qef["fractional_bias_binned"]["tsz_cib"][est]["L5"])
        ax.plot(ell_c, y, marker=mk, ls=ls, lw=2.0, ms=6.5, color=col, label=lab)
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$\Delta C_L^{\kappa g_5} / C_L^{\kappa g_5,\mathrm{true}}$ [%]")
    ax.set_title(r"A. Combined tSZ+CIB Bias in $L5$ ($\mathrm{unWISE}$, $z\in[0.8,1.05]$)")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Bin-by-bin L1-L5 fractional bias at L ~ 300-400 (tSZ+CIB)
    ax = axes[1]
    bins = ["L1", "L2", "L3", "L4", "L5"]
    xb = np.arange(len(bins))
    # Average over bins 2..4 (L in [180, 550])
    for est, lab, col, mk, ls in est_meta:
        vals = [
            100.0 * float(np.mean(qef["fractional_bias_binned"]["tsz_cib"][est][b][2:5]))
            for b in bins
        ]
        ax.plot(xb, vals, marker=mk, ls=ls, lw=2.0, ms=6.5, color=col, label=lab)
    ax.axhline(0.0, color="0.4", lw=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(bins)
    ax.set_ylabel(r"Mean $\Delta C_L^{\kappa g} / C_L^{\kappa g}$ ($180 \leq L < 550$) [%]")
    ax.set_title(r"B. Tomographic tSZ+CIB Bias Across $L1$–$L5$")
    ax.grid(alpha=0.25)

    # Panel C: Propagated 6x2pt |Delta S_8| / sigma vs lmax(kappa_CMB x g_l)
    ax = axes[2]
    lmax_list = [200, 300, 400, 600, 800]
    ax.axhspan(0.0, 0.1, color="#c8e6c9", alpha=0.55, label=r"Target $0.1\sigma$")
    ax.axhspan(0.1, 0.3, color="#fff9c4", alpha=0.45, label=r"UNIONS $0.3\sigma$ budget")
    ax.axhline(0.3, color="#c62828", ls="--", lw=1.2)
    ax.axhline(0.1, color="#2e7d32", ls=":", lw=1.2)
    shifts_act = qef["cosmology_shifts_6x2pt"]["act_dr6_full_unions"]
    shifts_plk = qef["cosmology_shifts_6x2pt"]["planck_pr4"]
    for est, lab, col, mk, ls in est_meta:
        y_act = [abs(shifts_act[est]["tsz_cib"][str(lm)]["delta_S_8_sigma"]) for lm in lmax_list]
        y_plk = [abs(shifts_plk[est]["tsz_cib"][str(lm)]["delta_S_8_sigma"]) for lm in lmax_list]
        ax.plot(lmax_list, y_act, marker=mk, ls=ls, lw=2.1, ms=6.5, color=col, label=f"{lab} (ACT-depth)")
        ax.plot(lmax_list, y_plk, marker=mk, ls=":", lw=1.2, ms=4.5, color=col, alpha=0.65)
    ax.set_xlabel(r"Scale Cut $L_{\max}(\kappa_{\rm CMB} \times g_l)$")
    ax.set_ylabel(r"6$\times$2pt $|\Delta S_8| / \sigma(S_8)$ (tSZ + CIB)")
    ax.set_title(r"C. Propagated Cosmology Shift vs $L_{\max}(\kappa_{\rm CMB}\times g_l)$")
    ax.set_ylim(0.0, max(0.45, max(abs(shifts_act["plain"]["tsz_cib"][str(lm)]["delta_S_8_sigma"]) for lm in lmax_list) * 1.15))
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle(
        "River 2 Wave 8: Extragalactic tSZ + CIB Foregrounds in narcissus.fields.cmb Quadratic Estimators",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_FG, bbox_inches="tight")
    plt.close(fig)
    print(f"[4/4 plot] Saved {FIG_FG}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="River 2 Wave 8: 5-bin frostz x CMB lensing 6x2pt closure")
    parser.add_argument("cmd", choices=["all", "closure", "qe_fg", "merge_plot", "plot"], default="all", nargs="?")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--n-mesh", type=int, default=192)
    parser.add_argument("--box-mpc", type=float, default=890.0)
    parser.add_argument("--nside", type=int, default=512)
    parser.add_argument("--lmax", type=int, default=1280)
    parser.add_argument("--n-cmb-sims", type=int, default=12)
    parser.add_argument("--reuse-lightcones", action="store_true")
    args = parser.parse_args()

    if args.cmd == "plot":
        summary = json.loads(SUMMARY_JSON.read_text())
        make_plots(summary)
    elif args.cmd == "merge_plot":
        cl_part = json.loads(CLOSURE_PART_JSON.read_text())
        qe_part = json.loads(QEFG_PART_JSON.read_text())
        summary = dict(cl_part)
        summary["meta"]["wall_s_qe_fg"] = qe_part["wall_s_qe_fg"]
        summary["qe_foreground"] = qe_part["qe_foreground"]
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
        print(f"[merge_plot] Wrote merged summary JSON to {SUMMARY_JSON}", flush=True)
        make_plots(summary)
    else:
        run_all(args)


if __name__ == "__main__":
    main()
