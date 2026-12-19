"""River 2 Wave 9: Websky-calibrated halo mm-foregrounds & PGD sub-grid 6x2pt closure.

STRICTLY MOCK-ONLY: loads ONLY UNIONS 5-bin frostz geometry (n(z), alpha_mag, theta,
hybrid covariance). NEVER reads real UNIONS shear/clustering data vectors or real CMB maps.

Usage:
    python scripts/validate_unions_halo_mm_fg_pgd_6x2pt.py fg-realization --idx 0
    python scripts/validate_unions_halo_mm_fg_pgd_6x2pt.py pgd-closure
    python scripts/validate_unions_halo_mm_fg_pgd_6x2pt.py aggregate
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import pickle
import resource
import time

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology import theory
from narcissus.fields import cmb, lensing, nbody, sht
from narcissus.galaxies import halo_mm_fg_pgd_closure as hmc

BUNDLE_NPZ = Path(
    "/project/6001537/cmurray/holiday_watershed/river4/data/"
    "unions_3x2pt_frostz_prod_5bin_l5_unwise_bright_hybrid_cov_blinded.npz"
)
ANALYSIS_CFG = Path("/project/6001537/cmurray/holiday_watershed/river4/analysis_cosmology.json")
SOURCE_NZ_TXT = Path("/project/6001537/cdaley/calibrated-all-tiles/phase2/inputs/nz_tomo.txt")
WAVE8_JSON = Path("/project/6001537/cmurray/holiday_watershed/river2/r2_w8_frostz_5bin_cmb_lensing_6x2pt_closure.json")

TMP_DIR = Path("/project/6001537/cmurray/holiday_watershed/river2/r2_w9_tmp")
SUMMARY_JSON = Path("/project/6001537/cmurray/holiday_watershed/data/r2_w9_halo_mm_fg_pgd_6x2pt_summary.json")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
FIG_COMP = FIG_DIR / "r2_w9_halo_mm_fg_components_by_bin.png"
FIG_ILC = FIG_DIR / "r2_w9_reconstructor_ilc_cosmo_closure.png"
FIG_PGD = FIG_DIR / "r2_w9_pgd_subgrid_6x2pt_closure.png"


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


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


def _cap_and_apodized_window(nside: int, cap_deg: float = 30.0, apod_deg: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    theta, _ = hp.pix2ang(nside, np.arange(12 * nside**2))
    vis = (theta < math.radians(cap_deg)).astype(np.float64)
    x = np.clip((math.radians(cap_deg) - theta) / math.radians(apod_deg), 0.0, 1.0)
    win = x - np.sin(2.0 * math.pi * x) / (2.0 * math.pi)
    return vis, win


def _load_or_build_tables(cosmo: theory.Cosmology, z_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, object]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = TMP_DIR / "halo_battaglia_tables_cache.pkl"
    if cache_path.exists():
        data = pickle.loads(cache_path.read_bytes())
        return data["z_halo"], data["log10_m"], data["dens"], data["bias"], data["table"]

    z_halo = np.linspace(0.0, z_max + 0.1, 81)
    log10_m = np.arange(12.05, 15.6, 0.1)
    dens, bias = hmc.tinker_halo_tables(cosmo, log10_m, z_halo)
    zg = np.expm1(np.linspace(0.0, math.log1p(z_max + 0.2), 10))
    table = hmc.build_battaglia_halo_table(
        cosmo, zg, np.geomspace(5e12, 5e15, 14), np.array([1.5, 2.5, 3.5, 4.5, 6.0]), cut_r200=5.0
    )
    payload = {"z_halo": z_halo, "log10_m": log10_m, "dens": dens, "bias": bias, "table": table}
    tmp_p = TMP_DIR / f"halo_tables_{os.getpid()}.pkl"
    tmp_p.write_bytes(pickle.dumps(payload))
    tmp_p.replace(cache_path)
    return z_halo, log10_m, dens, bias, table


def stage_fg_realization(args: argparse.Namespace) -> None:
    """Run one paired CRN N-body lightcone + Websky halo mm-foregrounds + QE realization."""
    t0 = time.perf_counter()
    idx = int(args.idx)
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    geom = load_unions_geometry()
    cosmo = geom["cosmo"]
    z_l, nz_l = geom["z_l"], geom["nz_l"]
    z_s, nz_s = geom["z_s"], geom["nz_s"]
    alpha_mag = geom["alpha_mag"]

    nside = int(args.nside)
    lmax_cmb = int(args.lmax_cmb)
    lmax_out = int(args.lmax_out)
    n_mesh = int(args.n_mesh)
    box_size = float(args.box_size)
    n_shells = int(args.n_shells)
    chi_max = float(args.chi_max)
    cap_deg = float(args.cap_deg)

    # Paired CRN seed & phase sign: 4 seeds x (+1, -1) = 8 realizations
    seeds = (101, 202, 303, 404, 505, 606)
    seed = seeds[idx // 2]
    sign = 1.0 if (idx % 2 == 0) else -1.0
    print(f"=== R2W9 fg-realization idx={idx} (seed={seed}, sign={sign:+.0f}, nside={nside}, lmax_cmb={lmax_cmb}) ===", flush=True)

    chi_edges = np.linspace(0.0, chi_max, n_shells + 1, dtype=np.float64)
    windows = nbody.shell_windows(cosmo, chi_edges)
    z_eff = np.array([float(w.zeff) for w in windows], dtype=np.float64)
    z_max = float(windows[-1].za[-1])
    w_lens = jnp.asarray([float(lensing.shell_lensing_weight(w.za, w.wa, w.zeff)) for w in windows], dtype=jnp.float64)
    chi_dh, h_over_h0 = lensing.flat_lcdm_background(jnp.asarray(z_eff), float(cosmo.omega_m))
    w_cmb = hmc._cmb_shell_lensing_weights(cosmo, windows, z_cmb=hmc.Z_CMB)
    w_proj_l = hmc._shell_projection_weights(windows, z_l, nz_l)
    w_proj_s = hmc._shell_projection_weights(windows, z_s, nz_s)

    # 1. Paired CRN N-body PM lightcone shells (float32 for fast PM FFTs)
    k_tab = jnp.geomspace(1e-4, 20.0, 1024)
    pk0_tab = theory.linear_matter_power(cosmo, k_tab, 0.0)
    lat = hmc._fixed_amplitude_white_noise(seed, n_mesh)
    delta_ic = nbody.linear_field(sign * lat, box_size, k_tab, pk0_tab).astype(jnp.float32)
    del lat
    shells_raw = nbody.pm_shells(
        cosmo, delta_ic, box_size=box_size, chi_edges=chi_edges, nside=nside,
        n_steps_init=4, shells_per_step=1, mesh_factor=2, n_blocks=4,
    )
    del delta_ic
    # Note: pm_shells(..., operators=None) already returns zero-mean overdensity delta!
    delta_m = np.asarray(shells_raw, dtype=np.float32)
    del shells_raw
    gc.collect()
    print(f"  N-body PM lightcone ({n_shells} shells, z_max={z_max:.2f}): {time.perf_counter()-t0:.1f}s, RSS={_rss_mb():.0f} MB", flush=True)

    # 2. Exact Born lensing weights (zero-copy memory-safe; avoids 20 GB float64 nside=1024 tensor)
    print(f"  [diag] pre-born: RSS={_rss_mb():.0f} MB", flush=True)
    W_born = np.asarray(
        lensing.born_weights_matrix(jnp.asarray(z_eff), w_lens, chi_dh, h_over_h0, float(cosmo.omega_m)),
        dtype=np.float64,
    )
    w_lens_kappa = w_proj_l @ W_born  # (5, n_shells)
    w_src_kappa = w_proj_s @ W_born   # (4, n_shells)

    kappa_cmb_sh = np.zeros(12 * nside**2, dtype=np.float64)
    for s in range(n_shells):
        kappa_cmb_sh += float(w_cmb[s]) * delta_m[s]
    print(f"  [diag] post-kappa_cmb_sh: RSS={_rss_mb():.0f} MB", flush=True)

    # Theory full C_L^{kk} for exact high-z tail beyond z_max
    model = hmc.SixByTwoTheoryModel(
        cosmo, z_l, nz_l, z_s, nz_s, alpha_mag, geom["theta_edges_deg"], lmax=max(lmax_cmb, 2000), n_ell_grid=64
    )
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    cl_kk_full = np.asarray(
        model.predict_cls(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(hmc.UNIONS_FROSTZ_5BIN_B1_E_FID))["cl_kk"],
        dtype=np.float64,
    )
    print(f"  [diag] post-predict_cls: RSS={_rss_mb():.0f} MB", flush=True)
    cl_kk_sh = np.asarray(sht.alm2cl(sht.map2alm(jnp.asarray(kappa_cmb_sh), lmax_cmb, niter=1, nthreads=nthreads)))
    cl_tail = np.maximum(cl_kk_full[: lmax_cmb + 1] - cl_kk_sh, 0.0)
    kappa_tail = np.asarray(
        cmb.gaussian_map(jnp.asarray(cl_tail), nside, key=jax.random.key(9000 + idx), lmax=lmax_cmb, nthreads=nthreads),
        dtype=np.float64,
    )
    kappa_cmb_full = kappa_cmb_sh + kappa_tail
    del kappa_cmb_sh, kappa_tail
    print(f"  [diag] post-kappa_tail: RSS={_rss_mb():.0f} MB", flush=True)

    vis, win = _cap_and_apodized_window(nside, cap_deg=cap_deg, apod_deg=2.5)
    b1_fid = np.asarray(hmc.UNIONS_FROSTZ_5BIN_B1_E_FID, dtype=np.float64)
    c_mag = hmc.alpha_mag_to_cmag(alpha_mag)

    # 5-bin frostz lens maps (b1 * delta_m + C_mag * kappa_L) & 4-bin source gamma_E alms in the apodized cap
    lens_alms = []
    for bi in range(5):
        w_eff = b1_fid[bi] * w_proj_l[bi] + c_mag[bi] * w_lens_kappa[bi]
        g_map = np.zeros(12 * nside**2, dtype=np.float64)
        for s in range(n_shells):
            if abs(w_eff[s]) > 0.0:
                g_map += float(w_eff[s]) * delta_m[s]
        g_map = (g_map - g_map[vis > 0].mean()) * win
        lens_alms.append(np.asarray(sht.map2alm(jnp.asarray(g_map), lmax_out, niter=1, nthreads=nthreads)))
    lens_alms = np.stack(lens_alms, axis=0)

    ell_o = np.arange(lmax_out + 1, dtype=np.float64)
    k2g = np.zeros_like(ell_o)
    ok = ell_o >= 2
    lv = ell_o[ok]
    k2g[ok] = np.sqrt((lv + 2.0) * (lv + 1.0) * lv * (lv - 1.0)) / (lv * (lv + 1.0))
    src_alms = []
    for sj in range(4):
        ks_map = np.zeros(12 * nside**2, dtype=np.float64)
        for s in range(n_shells):
            if abs(w_src_kappa[sj, s]) > 0.0:
                ks_map += float(w_src_kappa[sj, s]) * delta_m[s]
        ks_map = (ks_map - ks_map[vis > 0].mean()) * win
        ks_alm = sht.map2alm(jnp.asarray(ks_map), lmax_out, niter=1, nthreads=nthreads)
        src_alms.append(np.asarray(sht.almxfl(ks_alm, jnp.asarray(k2g), lmax=lmax_out)))
    src_alms = np.stack(src_alms, axis=0)
    gc.collect()

    # 3. Paint Websky-calibrated halo mm-foregrounds shell by shell (chunked, memory-safe)
    z_halo, log10_m, dens, bias, table = _load_or_build_tables(cosmo, z_max)
    npix = 12 * nside**2
    fg_cib = np.zeros((3, npix), dtype=np.float64)
    fg_tsz = np.zeros((3, npix), dtype=np.float64)
    fg_ksz = np.zeros(npix, dtype=np.float64)
    fg_rad = {cut: np.zeros((3, npix), dtype=np.float64) for cut in hmc.RADIO_FLUX_CUTS_JY}

    n_halo_tot = n_sat_tot = n_rad_tot = n_tsz_tot = 0
    k_fg_master = jax.random.key(50_000 + idx)
    for s in range(n_shells):
        ts = time.perf_counter()
        res_s = hmc.paint_shell_halo_mm_foregrounds(
            cosmo, delta_m[s], windows[s], nside, jax.random.fold_in(k_fg_master, s), vis,
            z_halo=z_halo, log10_m200m=log10_m, tinker_dens=dens, tinker_bias=bias,
            battaglia_table=table, chunk_halos=250_000, nthreads=nthreads,
        )
        fg_cib += res_s["cib"]
        fg_tsz += res_s["tsz"]
        fg_ksz += res_s["ksz"]
        for cut in hmc.RADIO_FLUX_CUTS_JY:
            fg_rad[cut] += res_s["radio"][cut]
        n_halo_tot += int(res_s["n_halo"])
        n_sat_tot += int(res_s["n_cib_sat"])
        n_rad_tot += int(res_s["n_radio"])
        n_tsz_tot += int(res_s["n_tsz_halos"])
        del res_s
        gc.collect()
        print(
            f"    shell {s:02d}/{n_shells} (z={z_eff[s]:.2f}): cum_halos={n_halo_tot:,}, "
            f"{time.perf_counter()-ts:.1f}s, RSS={_rss_mb():.0f} MB",
            flush=True,
        )

    del delta_m
    gc.collect()

    # Remove in-cap monopole (unobservable; prevents step discontinuity at cap boundary)
    in_cap = vis > 0
    def _zero_cap(m: np.ndarray) -> np.ndarray:
        if m.ndim == 2:
            for fi in range(m.shape[0]):
                m[fi] = (m[fi] - m[fi, in_cap].mean()) * vis
            return m
        return (m - m[in_cap].mean()) * vis

    fg_maps_uK = {
        "cib": _zero_cap(fg_cib),
        "tsz": _zero_cap(fg_tsz),
        "ksz": _zero_cap(fg_ksz),
        "radio_1mJy": _zero_cap(fg_rad[1e-3]),
        "radio_5mJy": _zero_cap(fg_rad[5e-3]),
        "radio_10mJy": _zero_cap(fg_rad[10e-3]),
    }

    # 4. Run paired CRN QE closure for BOTH Planck PR4 and ACT DR6-depth specs
    specs = hmc.cmb_survey_specs()
    out_npz: dict[str, object] = {
        "idx": idx,
        "seed": seed,
        "sign": sign,
        "n_halo": n_halo_tot,
        "n_cib_sat": n_sat_tot,
        "n_radio": n_rad_tot,
        "n_tsz_halos": n_tsz_tot,
    }
    for s_idx, (sname, spec) in enumerate(specs.items()):
        tq = time.perf_counter()
        qe_res = hmc.run_halo_mm_fg_qe_realization(
            kappa_cmb_full, lens_alms, src_alms, fg_maps_uK, win, spec,
            nside=nside, lmax_cmb=lmax_cmb, lmax_out=lmax_out,
            seed=70_000 + 100 * idx + s_idx, nthreads=nthreads,
        )
        prefix = f"{sname}__"
        out_npz[prefix + "ell"] = qe_res["ell"]
        out_npz[prefix + "cl_kg_true"] = qe_res["cl_kg_true"]
        out_npz[prefix + "cl_sk_true"] = qe_res["cl_sk_true"]
        out_npz[prefix + "cl_kk_true"] = qe_res["cl_kk_true"]
        out_npz[prefix + "clean_kg_plain"] = qe_res["clean_kg_plain"]
        out_npz[prefix + "clean_sk_plain"] = qe_res["clean_sk_plain"]
        out_npz[prefix + "clean_kk_plain"] = qe_res["clean_kk_plain"]
        for k, v in qe_res["delta_kg"].items():
            out_npz[f"{prefix}dkg__{k}"] = v
        for k, v in qe_res["delta_sk"].items():
            out_npz[f"{prefix}dsk__{k}"] = v
        for k, v in qe_res["delta_kk"].items():
            out_npz[f"{prefix}dkk__{k}"] = v
        for k, v in qe_res["cl_fg_150"].items():
            out_npz[f"{prefix}clfg150__{k}"] = v
        for k, v in qe_res["n0"].items():
            out_npz[f"{prefix}n0__{k}"] = v
        print(f"  QE {sname}: {time.perf_counter()-tq:.1f}s, RSS={_rss_mb():.0f} MB", flush=True)

    out_path = TMP_DIR / f"r2_w9_fg_realization_{idx:02d}.npz"
    np.savez_compressed(out_path, **out_npz)
    print(f"=== Saved {out_path} in {time.perf_counter()-t0:.1f}s (peak RSS={_rss_mb():.0f} MB) ===", flush=True)


def stage_pgd_variant(args: argparse.Namespace) -> None:
    """Run one N-body PM/PGD variant (`0=pm_baseline`, `1=pgd_free_12c1411`, `2=pgd_subgrid_kl03`)."""
    t0 = time.perf_counter()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    geom = load_unions_geometry()
    cosmo = geom["cosmo"]
    z_l, nz_l, z_s, nz_s = geom["z_l"], geom["nz_l"], geom["z_s"], geom["nz_s"]

    variants = [
        ("pm_baseline", None),
        ("pgd_free_12c1411", hmc.VALIDATED_PGD_FREE),
        ("pgd_subgrid_kl03", hmc.VALIDATED_PGD_SUBGRID),
    ]
    vname, pgd_obj = variants[int(args.variant)]
    print(f"=== R2W9 PGD variant {args.variant}: {vname} (nthreads={nthreads}) ===", flush=True)
    nb_kw = dict(
        seeds=(101,), paired_phases=True, fixed_amplitude=True,
        n_mesh=96, box_size_mpc=540.0, n_shells=16, chi_max_mpc=4500.0,
        nside=512, lmax=1280, n_steps_init=4, shells_per_step=1, mesh_factor=2, n_blocks=4, nthreads=nthreads,
    )
    sp = hmc.paint_paired_crn_pgd_6x2pt_spectra(cosmo, z_l, nz_l, z_s, nz_s, pgd=pgd_obj, **nb_kw)
    out_path = TMP_DIR / f"r2_w9_pgd_var_{vname}.npz"
    np.savez_compressed(out_path, **sp)
    print(f"=== Saved {out_path} in {time.perf_counter()-t0:.1f}s (RSS={_rss_mb():.0f} MB) ===", flush=True)


def stage_pgd_closure(args: argparse.Namespace) -> None:
    """Fit baseline PM vs PGD sub-grid-corrected paired CRN lightcones on 5-bin 3x2pt & 6x2pt."""
    t0 = time.perf_counter()
    nthreads = int(os.environ.get("OMP_NUM_THREADS", "4"))
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    geom = load_unions_geometry()
    cosmo = geom["cosmo"]
    z_l, nz_l, z_s, nz_s = geom["z_l"], geom["nz_l"], geom["z_s"], geom["nz_s"]
    alpha_mag, theta_arcmin, cov_3x2, chi_l_mpch = (
        geom["alpha_mag"], geom["theta_arcmin"], geom["cov_total"], geom["chi_l_mpch"]
    )

    print(f"=== R2W9 PGD sub-grid 6x2pt fitting (nthreads={nthreads}) ===", flush=True)
    variants = ("pm_baseline", "pgd_free_12c1411", "pgd_subgrid_kl03")
    spectra_by_var: dict[str, dict[str, np.ndarray]] = {}
    for vname in variants:
        p = TMP_DIR / f"r2_w9_pgd_var_{vname}.npz"
        spectra_by_var[vname] = dict(np.load(p))
        print(f"  Loaded {p}", flush=True)

    # Compute matter power boost ratios C_l^{mm,PGD} / C_l^{mm,PM}
    ell = spectra_by_var["pm_baseline"]["ell"]
    ell_bins = np.array([50, 100, 200, 350, 550, 800, 1100], dtype=np.float64)
    ell_c = np.sqrt(ell_bins[:-1] * ell_bins[1:])

    def _bin_ratio(num: np.ndarray, den: np.ndarray) -> list[float]:
        out = []
        for lo, hi in zip(ell_bins[:-1], ell_bins[1:]):
            sel = (ell >= lo) & (ell < hi)
            out.append(float(np.mean(num[sel]) / max(float(np.mean(den[sel])), 1e-30)))
        return out

    pm_mm = spectra_by_var["pm_baseline"]["cl_ll_basis"][:, 0, 0, :]
    pm_ss = np.stack([spectra_by_var["pm_baseline"]["cl_ss"][j, j, :] for j in range(4)], axis=0)
    pm_kk = spectra_by_var["pm_baseline"]["cl_kk_shells"]
    power_ratios: dict[str, object] = {"ell_centers": ell_c.tolist(), "ell_edges": ell_bins.tolist()}
    for vname in ("pgd_free_12c1411", "pgd_subgrid_kl03"):
        v_mm = spectra_by_var[vname]["cl_ll_basis"][:, 0, 0, :]
        v_ss = np.stack([spectra_by_var[vname]["cl_ss"][j, j, :] for j in range(4)], axis=0)
        v_kk = spectra_by_var[vname]["cl_kk_shells"]
        power_ratios[vname] = {
            "lens_mm_over_pm": [_bin_ratio(v_mm[i], pm_mm[i]) for i in range(5)],
            "src_ss_over_pm": [_bin_ratio(v_ss[j], pm_ss[j]) for j in range(4)],
            "cmb_kk_over_pm": _bin_ratio(v_kk, pm_kk),
        }

    # Build 6x2pt theory model & covariances (Planck PR4 and ACT DR6-depth)
    model = hmc.SixByTwoTheoryModel(cosmo, z_l, nz_l, z_s, nz_s, alpha_mag, geom["theta_edges_deg"], lmax=2000, n_ell_grid=48)
    specs = hmc.cmb_survey_specs()
    covs: dict[str, np.ndarray] = {}
    for sname, spec in specs.items():
        _, n0 = hmc.compute_cmb_survey_n0(spec, lmax_out=1000, estimator="gmv", nthreads=nthreads)
        covs[sname] = hmc.build_6x2pt_covariance(
            model, cov_3x2, n0, f_sky_overlap=spec.f_sky_overlap, f_sky_cmb=spec.f_sky_cmb
        )

    lmax_kg_comov = chi_l_mpch / 6.0  # [139.2, 195.0, 256.4, 307.9, 354.7]
    mask_3x2_locked = hmc.build_3x2pt_scale_mask(theta_arcmin, chi_l_mpch, rmin_gg_mpch=8.0, rmin_gk_mpch=6.0)
    mask_3x2_tight = hmc.build_3x2pt_scale_mask(theta_arcmin, chi_l_mpch, rmin_gg_mpch=10.0, rmin_gk_mpch=8.0)

    masks = {
        "3x2pt_R8_6": model.build_probe_mask(mask_3x2_locked, probe="3x2pt"),
        "6x2pt_R8_6_comov": model.build_probe_mask(mask_3x2_locked, probe="6x2pt", lmax_kg=lmax_kg_comov, lmax_sk=1000.0, lmax_kk=1000.0),
        "6x2pt_R10_8_comov": model.build_probe_mask(mask_3x2_tight, probe="6x2pt", lmax_kg=chi_l_mpch / 8.0, lmax_sk=1000.0, lmax_kk=1000.0),
    }

    # Evaluate 1-loop b1+b2 (coev vs free_bs) cosmology recovery on Baseline PM vs PGD-corrected PM.
    # For PGD variants we measure:
    #   - `pgd_*` (operator-ratio closure: PGD's sharpened 1-halo clustering in r_gg/r_gE/r_gk
    #     with Halofit matter power, isolating nonlinear galaxy-bias & 1-halo operator closure)
    #   - `pgd_*_with_matter_boost` (also multiplying matter power by raw C_l^{PGD}/C_l^{PM},
    #     quantifying the impact of uncalibrated PGD large-scale/1-halo matter power overshoot).
    fit_specs = [
        ("pm_baseline", "pm_baseline", None),
        ("pgd_free_12c1411", "pgd_free_12c1411", None),
        ("pgd_subgrid_kl03", "pgd_subgrid_kl03", None),
        ("pgd_subgrid_kl03_with_matter_boost", "pgd_subgrid_kl03", spectra_by_var["pm_baseline"]),
    ]
    fits: dict[str, object] = {}
    for fit_key, vname, ref_sp in fit_specs:
        fits[fit_key] = {}
        for sc_name, bias_p in hmc.UNIONS_FROSTZ_5BIN_SCENARIOS.items():
            dv_obj = hmc.build_crn_mock_6x2pt_dv(
                model, spectra_by_var[vname], bias_p, alpha_mag, include_magnification=True, op_spectra_ref=ref_sp
            )
            fits[fit_key][sc_name] = {}
            for bm in ("eft_b1_b2_coev", "eft_free_bs"):
                fits[fit_key][sc_name][bm] = {}
                for sname in ("planck_pr4", "act_dr6_depth_full_unions"):
                    fits[fit_key][sc_name][bm][sname] = {}
                    for mname, mvec in masks.items():
                        if mname == "3x2pt_R8_6" and sname != "planck_pr4":
                            continue  # 3x2pt is identical regardless of CMB survey
                        fres = hmc.fit_6x2pt_map_and_laplace(
                            model, dv_obj["dv"], covs[sname], mvec, bias_model=bm, b1_init=bias_p.b1_E
                        )
                        fits[fit_key][sc_name][bm][sname][mname] = {
                            "success": fres["success"],
                            "delta_s8_sigma": fres["delta_s8_sigma"],
                            "delta_omega_m_sigma": fres["delta_omega_m_sigma"],
                            "sigma_s8": fres["sigma_s8"],
                            "sigma_omega_m": fres["sigma_omega_m"],
                            "fom_s8_om": fres["fom_s8_om"],
                            "chi2": fres["chi2"],
                            "n_data": fres["n_data"],
                        }
        print(f"  Fitted {fit_key}: {time.perf_counter()-t0:.1f}s", flush=True)

    out_path = TMP_DIR / "r2_w9_pgd_closure.json"
    out_path.write_text(
        json.dumps(
            {
                "lmax_kg_comov": lmax_kg_comov.tolist(),
                "power_ratios": power_ratios,
                "fits": fits,
                "wall_seconds": time.perf_counter() - t0,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"=== Saved {out_path} in {time.perf_counter()-t0:.1f}s ===", flush=True)


def stage_aggregate(args: argparse.Namespace) -> None:
    """Aggregate 8 foreground realizations + PGD closure, write strict JSON and 3 publication figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = time.perf_counter()
    geom = load_unions_geometry()
    cosmo = geom["cosmo"]
    z_l, nz_l, z_s, nz_s = geom["z_l"], geom["nz_l"], geom["z_s"], geom["nz_s"]
    alpha_mag, theta_arcmin, cov_3x2, chi_l_mpch = (
        geom["alpha_mag"], geom["theta_arcmin"], geom["cov_total"], geom["chi_l_mpch"]
    )
    lmax_kg_comov = chi_l_mpch / 6.0

    files = sorted(TMP_DIR.glob("r2_w9_fg_realization_*.npz"))
    if not files:
        raise FileNotFoundError(f"No realization files found in {TMP_DIR}")
    n_real = len(files)
    runs = [dict(np.load(f, allow_pickle=True)) for f in files]
    print(f"Loaded {n_real} foreground realizations from {TMP_DIR}", flush=True)

    pgd_data = json.loads((TMP_DIR / "r2_w9_pgd_closure.json").read_text())
    w8_data = json.loads(WAVE8_JSON.read_text()) if WAVE8_JSON.exists() else None

    # Build 6x2pt model & fiducial Fisher matrices for Planck PR4 and ACT DR6-depth
    model = hmc.SixByTwoTheoryModel(cosmo, z_l, nz_l, z_s, nz_s, alpha_mag, geom["theta_edges_deg"], lmax=2000, n_ell_grid=48)
    fid_om = float(cosmo.omega_m)
    fid_s8 = float(cosmo.sigma_8) * math.sqrt(fid_om / 0.3)
    b1_fid = np.asarray(hmc.UNIONS_FROSTZ_5BIN_B1_E_FID, dtype=np.float64)
    dv_fid = np.asarray(model.predict_dv(jnp.asarray(fid_om), jnp.asarray(fid_s8), jnp.asarray(b1_fid)), dtype=np.float64)
    mask_3x2 = hmc.build_3x2pt_scale_mask(theta_arcmin, chi_l_mpch, rmin_gg_mpch=8.0, rmin_gk_mpch=6.0)

    specs = hmc.cmb_survey_specs()
    lmax_grid = (400, 600, 800, 1000)

    # All foreground/estimator keys measured in stage_fg_realization
    case_keys = [
        "tsz_plain", "ksz_plain", "cib_plain",
        "radio_1mJy_plain", "radio_5mJy_plain", "radio_10mJy_plain",
        "all_1mJy_plain", "all_5mJy_plain", "all_10mJy_plain",
        "all_5mJy_fgfg", "all_5mJy_2TF",
        "all_5mJy_ps_bh", "all_1mJy_ps_bh", "all_10mJy_ps_bh",
        "all_5mJy_prof_bh", "all_5mJy_gc_ideal",
        "all_5mJy_mv_ilc", "all_5mJy_tsz_deproj_ilc", "all_5mJy_cib_deproj_ilc",
        "all_5mJy_gc_tsz_deproj", "all_5mJy_gc_tsz_cib_deproj",
    ]
    n0_est_map = {
        "tsz_plain": "plain", "ksz_plain": "plain", "cib_plain": "plain",
        "radio_1mJy_plain": "plain", "radio_5mJy_plain": "plain", "radio_10mJy_plain": "plain",
        "all_1mJy_plain": "plain", "all_5mJy_plain": "plain", "all_10mJy_plain": "plain",
        "all_5mJy_fgfg": "plain", "all_5mJy_2TF": "plain",
        "all_5mJy_ps_bh": "ps_bh", "all_1mJy_ps_bh": "ps_bh", "all_10mJy_ps_bh": "ps_bh",
        "all_5mJy_prof_bh": "prof_bh", "all_5mJy_gc_ideal": "gc_ideal",
        "all_5mJy_mv_ilc": "mv_ilc", "all_5mJy_tsz_deproj_ilc": "tsz_deproj_ilc",
        "all_5mJy_cib_deproj_ilc": "cib_deproj_ilc",
        "all_5mJy_gc_tsz_deproj": "gc_tsz_deproj", "all_5mJy_gc_tsz_cib_deproj": "gc_tsz_cib_deproj",
    }

    L_edges_plot = np.array([40, 100, 200, 350, 550, 750, 1000], dtype=np.float64)
    L_centers_plot = np.sqrt(L_edges_plot[:-1] * L_edges_plot[1:])

    fg_summary: dict[str, object] = {
        "n_realizations": n_real,
        "mean_n_halo": float(np.mean([int(r["n_halo"]) for r in runs])),
        "mean_n_cib_sat": float(np.mean([int(r["n_cib_sat"]) for r in runs])),
        "mean_n_radio": float(np.mean([int(r["n_radio"]) for r in runs])),
        "mean_n_tsz_halos": float(np.mean([int(r["n_tsz_halos"]) for r in runs])),
        "L_edges_plot": L_edges_plot.tolist(),
        "L_centers_plot": L_centers_plot.tolist(),
        "surveys": {},
    }

    for sname, spec in specs.items():
        prefix = f"{sname}__"
        ell = np.asarray(runs[0][prefix + "ell"], dtype=np.float64)
        cl_kg_true_mean = np.mean([r[prefix + "cl_kg_true"] for r in runs], axis=0)  # (5, L+1)
        clean_kg_mean = np.mean([r[prefix + "clean_kg_plain"] for r in runs], axis=0)

        # Clean unbiased recovery ratio over 40 <= L <= 400
        sel_clean = (ell >= 40) & (ell <= 400)
        clean_recovery_by_bin = [
            float(np.sum((2 * ell[sel_clean] + 1) * clean_kg_mean[b, sel_clean]) /
                  max(float(np.sum((2 * ell[sel_clean] + 1) * cl_kg_true_mean[b, sel_clean])), 1e-30))
            for b in range(5)
        ]

        # N0 penalties relative to plain TT over 40 <= L <= 800
        n0_mean = {
            ek: np.mean([r[f"{prefix}n0__{ek}"] for r in runs], axis=0)
            for ek in ("plain", "ps_bh", "prof_bh", "gc_ideal", "mv_ilc", "tsz_deproj_ilc", "cib_deproj_ilc", "gc_tsz_deproj", "gc_tsz_cib_deproj")
        }
        sel_n0 = (ell >= 40) & (ell <= 800)
        n0_ratio_vs_plain = {
            ek: float(np.median(n0_mean[ek][sel_n0] / np.maximum(n0_mean["plain"][sel_n0], 1e-30)))
            for ek in n0_mean
        }

        # Build baseline GMV covariance for propagation (matching Wave 8)
        _, n0_gmv = hmc.compute_cmb_survey_n0(spec, lmax_out=1000, estimator="gmv", nthreads=4)
        cov_base = hmc.build_6x2pt_covariance(
            model, cov_3x2, n0_gmv, f_sky_overlap=spec.f_sky_overlap, f_sky_cmb=spec.f_sky_cmb
        )

        # Precompute Fisher fits at each L_max (400, 600, 800, 1000, and comoving-matched) for 5x2pt & 6x2pt
        fisher_cache: dict[tuple[str, str], tuple[np.ndarray, dict[str, object]]] = {}
        for probe in ("5x2pt", "6x2pt"):
            for ltag, lval in [("comov", lmax_kg_comov)] + [(str(L), float(L)) for L in lmax_grid]:
                m = model.build_probe_mask(mask_3x2, probe=probe, lmax_kg=lval, lmax_sk=1000.0, lmax_kk=1000.0)
                f0 = hmc.fit_6x2pt_map_and_laplace(model, dv_fid, cov_base, m, bias_model="eft_b1_b2_coev", b1_init=b1_fid)
                fisher_cache[(probe, ltag)] = (m, f0)

        cases_out: dict[str, object] = {}
        for ck in case_keys:
            dkg_stack = np.stack([r[f"{prefix}dkg__{ck}"] for r in runs], axis=0)  # (N, 5, L+1)
            dsk_stack = np.stack([r[f"{prefix}dsk__{ck}"] for r in runs], axis=0)  # (N, 4, L+1)
            dkk_stack = np.stack([r[f"{prefix}dkk__{ck}"] for r in runs], axis=0)  # (N, L+1)

            dkg_mean = np.mean(dkg_stack, axis=0)
            dkg_sem = np.std(dkg_stack, axis=0, ddof=1) / math.sqrt(max(n_real, 1)) if n_real > 1 else np.zeros_like(dkg_mean)
            dsk_mean = np.mean(dsk_stack, axis=0)
            dkk_mean = np.mean(dkk_stack, axis=0)

            # Binned fractional bias Delta C_L^{kg} / C_L^{kg,true} per lens bin L1-L5
            frac_mean = np.zeros((5, len(L_edges_plot) - 1), dtype=np.float64)
            frac_sem = np.zeros((5, len(L_edges_plot) - 1), dtype=np.float64)
            for b in range(5):
                for bi_l, (lo, hi) in enumerate(zip(L_edges_plot[:-1], L_edges_plot[1:])):
                    sel = (ell >= lo) & (ell < hi)
                    w = 2.0 * ell[sel] + 1.0
                    ref = float(np.sum(w * cl_kg_true_mean[b, sel]))
                    per_run = np.array([float(np.sum(w * dkg_stack[ri, b, sel])) / max(ref, 1e-30) for ri in range(n_real)])
                    frac_mean[b, bi_l] = float(np.mean(per_run))
                    frac_sem[b, bi_l] = float(np.std(per_run, ddof=1) / math.sqrt(n_real)) if n_real > 1 else 0.0

            # Integrated fractional bias over 40 <= L <= 400 and 40 <= L <= 1000 per bin
            frac_40_400 = []
            frac_40_1000 = []
            for b in range(5):
                for sel_i, dst in [((ell >= 40) & (ell <= 400), frac_40_400), ((ell >= 40) & (ell <= 1000), frac_40_1000)]:
                    w = 2.0 * ell[sel_i] + 1.0
                    ref = float(np.sum(w * cl_kg_true_mean[b, sel_i]))
                    per_r = np.array([float(np.sum(w * dkg_stack[ri, b, sel_i])) / max(ref, 1e-30) for ri in range(n_real)])
                    dst.append({"mean": float(np.mean(per_r)), "sem": float(np.std(per_r, ddof=1) / math.sqrt(n_real)) if n_real > 1 else 0.0})

            # Propagated cosmology shifts (Delta S_8/sigma, Delta Omega_m/sigma) for 5x2pt & 6x2pt across L_max
            cosmo_shifts: dict[str, object] = {}
            for probe in ("5x2pt", "6x2pt"):
                cosmo_shifts[probe] = {}
                for ltag in ("comov", "400", "600", "800", "1000"):
                    m, f0 = fisher_cache[(probe, ltag)]
                    # Mean shift + realization-to-realization SEM on (Delta S_8/sigma, Delta Omega_m/sigma)
                    sh_mean = hmc.propagate_fg_bias_to_cosmology(
                        model, f0, cov_base, m, delta_cl_kg=dkg_mean, delta_cl_sk=dsk_mean, delta_cl_kk=dkk_mean
                    )
                    per_s8 = []
                    per_om = []
                    for ri in range(n_real):
                        sr = hmc.propagate_fg_bias_to_cosmology(
                            model, f0, cov_base, m,
                            delta_cl_kg=dkg_stack[ri], delta_cl_sk=dsk_stack[ri], delta_cl_kk=dkk_stack[ri],
                        )
                        per_s8.append(sr["delta_s8_sigma"])
                        per_om.append(sr["delta_omega_m_sigma"])
                    sh_mean["delta_s8_sigma_sem"] = float(np.std(per_s8, ddof=1) / math.sqrt(n_real)) if n_real > 1 else 0.0
                    sh_mean["delta_omega_m_sigma_sem"] = float(np.std(per_om, ddof=1) / math.sqrt(n_real)) if n_real > 1 else 0.0
                    cosmo_shifts[probe][ltag] = sh_mean

            cases_out[ck] = {
                "n0_ratio_vs_plain": n0_ratio_vs_plain[n0_est_map[ck]],
                "frac_kg_binned_mean": frac_mean.tolist(),
                "frac_kg_binned_sem": frac_sem.tolist(),
                "frac_kg_40_400_by_bin": frac_40_400,
                "frac_kg_40_1000_by_bin": frac_40_1000,
                "cosmo_shifts": cosmo_shifts,
            }

        # Record 150 GHz foreground D_ell at L=500 and L=1000
        dl_fg_150 = {}
        for fk in ("cib", "tsz", "ksz", "radio_1mJy", "radio_5mJy", "radio_10mJy", "all_5mJy"):
            cl_f = np.mean([r[f"{prefix}clfg150__{fk}"] for r in runs], axis=0)
            dl_f = ell * (ell + 1.0) * cl_f / (2.0 * math.pi)
            dl_fg_150[fk] = {
                "D_ell_500": float(np.mean(dl_f[(ell >= 450) & (ell <= 550)])),
                "D_ell_1000": float(np.mean(dl_f[(ell >= 900) & (ell <= 1000)])),
            }

        fg_summary["surveys"][sname] = {
            "clean_recovery_40_400_by_bin": clean_recovery_by_bin,
            "n0_ratio_vs_plain": n0_ratio_vs_plain,
            "dl_fg_150_uK2": dl_fg_150,
            "cases": cases_out,
        }

    # Write strict JSON summary
    summary = {
        "meta": {
            "wave": "river-2-wave9-halo-mm-foregrounds-and-pgd-6x2pt-closure",
            "strictly_mock_only": True,
            "euclid_dr1_only": True,
            "z_means_lens": geom["z_means_l"].tolist(),
            "chi_l_mpch": chi_l_mpch.tolist(),
            "lmax_kg_comov": lmax_kg_comov.tolist(),
            "freqs_ghz": list(hmc.FREQS_GHZ),
            "radio_flux_cuts_mJy": [1.0, 5.0, 10.0],
        },
        "halo_mm_foregrounds": fg_summary,
        "pgd_subgrid_closure": pgd_data,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {SUMMARY_JSON}", flush=True)

    # ------------------------------------------------------------------
    # Publication Figures (3 figures)
    # ------------------------------------------------------------------
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})

    # Figure 1: Component-by-component halo mm-foreground bias across L1-L5 & L_max (ACT DR6-depth 150 GHz)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    act_c = fg_summary["surveys"]["act_dr6_depth_full_unions"]["cases"]
    # Panel (a): Component breakdown on L5_unwise_bright (z~0.89) vs L
    ax = axes[0]
    comp_styles = [
        ("cib_plain", "CIB (XGPaint + sat)", "#d62728", "-o"),
        ("tsz_plain", "1-halo Battaglia tSZ", "#1f77b4", "-s"),
        ("ksz_plain", "1-halo Battaglia kSZ", "#9467bd", "-^"),
        ("radio_5mJy_plain", "Radio (<5 mJy)", "#2ca02c", "-d"),
        ("all_5mJy_plain", "All (5 mJy, Plain TT)", "#111111", "-o"),
    ]
    for ck, lbl, col, fmt in comp_styles:
        m = 100.0 * np.array(act_c[ck]["frac_kg_binned_mean"][4])
        e = 100.0 * np.array(act_c[ck]["frac_kg_binned_sem"][4])
        ax.errorbar(L_centers_plot, m, yerr=e, fmt=fmt, color=col, lw=1.8, ms=4.5, label=lbl, capsize=2)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$\Delta C_L^{\hat{\kappa} g_5} / C_L^{\kappa g_5}$ [%]")
    ax.set_title(r"150 GHz Halo Foregrounds on $L5_{\rm unWISE}$ ($z \approx 0.89$)")
    ax.legend(fontsize=8, loc="best")

    # Panel (b): Tomographic L1-L5 comparison (40 <= L <= 1000) for CIB, tSZ, Radio (1/5/10 mJy), All
    ax = axes[1]
    bins_x = np.arange(5)
    bin_lbls = [f"L{i+1}\n(z={geom['z_means_l'][i]:.2f})" for i in range(5)]
    for ck, lbl, col, off in [
        ("cib_plain", "CIB", "#d62728", -0.24),
        ("tsz_plain", "1h-tSZ", "#1f77b4", -0.08),
        ("ksz_plain", "1h-kSZ", "#9467bd", +0.08),
        ("all_5mJy_plain", "All (5 mJy)", "#111111", +0.24),
    ]:
        vals = [100.0 * act_c[ck]["frac_kg_40_1000_by_bin"][i]["mean"] for i in range(5)]
        errs = [100.0 * act_c[ck]["frac_kg_40_1000_by_bin"][i]["sem"] for i in range(5)]
        ax.bar(bins_x + off, vals, width=0.15, yerr=errs, color=col, alpha=0.85, label=lbl, capsize=2)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(bins_x)
    ax.set_xticklabels(bin_lbls, fontsize=8.5)
    ax.set_ylabel(r"Integrated $\Delta C_L^{\hat{\kappa} g_i} / C_L^{\kappa g_i}$ ($40 \leq L \leq 1000$) [%]")
    ax.set_title("Tomographic Leakage Across UNIONS 5-Bin frostz")
    ax.legend(fontsize=8, loc="best")

    # Panel (c): Q(f,f) vs 2Q(T,f) split & Radio flux cut sensitivity (1 / 5 / 10 mJy) on L5
    ax = axes[2]
    for ck, lbl, col, fmt in [
        ("all_5mJy_plain", "All 5 mJy (total)", "#111111", "-o"),
        ("all_5mJy_fgfg", r"$Q(f,f)$ trispectrum", "#e377c2", "--s"),
        ("all_5mJy_2TF", r"$2Q(T,f)$ bispectrum", "#ff7f0e", ":^"),
        ("radio_1mJy_plain", "Radio <1 mJy", "#98df8a", "-."),
        ("radio_10mJy_plain", "Radio <10 mJy", "#2ca02c", "--d"),
    ]:
        m = 100.0 * np.array(act_c[ck]["frac_kg_binned_mean"][4])
        e = 100.0 * np.array(act_c[ck]["frac_kg_binned_sem"][4])
        ax.errorbar(L_centers_plot, m, yerr=e, fmt=fmt, color=col, lw=1.6, ms=4, label=lbl, capsize=2)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$\Delta C_L^{\hat{\kappa} g_5} / C_L^{\kappa g_5}$ [%]")
    ax.set_title(r"$Q(f,f)$ vs $2Q(T,f)$ & Radio Flux Cuts ($L5$)")
    ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(FIG_COMP, dpi=160)
    plt.close(fig)

    # Figure 2: Reconstructor Hardening & Multi-frequency 90/150/220 GHz ILC (Delta S_8/sigma, Delta Omega_m/sigma)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    est_styles = [
        ("all_5mJy_plain", "150 GHz Plain TT", "#111111", "-o"),
        ("all_5mJy_ps_bh", "150 GHz PS-BH", "#d62728", "-s"),
        ("all_5mJy_prof_bh", "150 GHz Prof-BH", "#ff7f0e", "-^"),
        ("all_5mJy_mv_ilc", "90/150/220 MV-ILC", "#8c564b", "--v"),
        ("all_5mJy_tsz_deproj_ilc", "90/150/220 tSZ-deproj ILC", "#1f77b4", "--d"),
        ("all_5mJy_cib_deproj_ilc", "90/150/220 CIB-deproj ILC", "#9467bd", ":p"),
        ("all_5mJy_gc_tsz_deproj", "90/150/220 GC (tSZ-deproj grad)", "#2ca02c", "-*"),
        ("all_5mJy_gc_tsz_cib_deproj", "90/150/220 GC (tSZ+CIB-deproj)", "#17becf", "-P"),
    ]
    L_vals = [400, 600, 800, 1000]
    for ax, (sname, stitle) in zip(
        axes, [("planck_pr4", "Planck PR4 6×2pt"), ("act_dr6_depth_full_unions", "ACT DR6-Depth 6×2pt")]
    ):
        sc = fg_summary["surveys"][sname]["cases"]
        for ck, lbl, col, fmt in est_styles:
            ys = [sc[ck]["cosmo_shifts"]["6x2pt"][str(L)]["max_abs_cosmo_sigma"] for L in L_vals]
            ax.plot(L_vals, ys, fmt, color=col, lw=1.8, ms=6, label=lbl)
        ax.axhline(0.30, color="#c0392b", ls="--", lw=1.4, label=r"UNIONS $0.3\sigma$ budget")
        ax.set_xlabel(r"$L_{\max}(\kappa_{\rm CMB} \times g_i)$")
        ax.set_ylabel(r"$\max(|\Delta S_8|/\sigma, |\Delta\Omega_m|/\sigma)$")
        ax.set_title(f"{stitle}: Halo Foregrounds Hardening & Multi-Freq ILC")
        ax.set_yscale("log")
        ax.set_ylim(0.01, max(10.0, ax.get_ylim()[1]))
        ax.set_xticks(L_vals)
        ax.legend(fontsize=7.5, loc="best", ncol=1)

    fig.tight_layout()
    fig.savefig(FIG_ILC, dpi=160)
    plt.close(fig)

    # Figure 3: PGD Sub-Grid Matter Power Boost & 5-bin 3x2pt / 6x2pt Cosmology Closure
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    pr = pgd_data["power_ratios"]
    ell_c = np.array(pr["ell_centers"])

    # Panel (a): C_l^{mm,PGD} / C_l^{mm,PM} for L1, L3, L5 and CMB kappa
    ax = axes[0]
    for vname, ls, tag in [("pgd_free_12c1411", "-", "PGD free (12c1411)"), ("pgd_subgrid_kl03", "--", r"PGD subgrid ($k_l \geq 0.3\,h/{\rm Mpc}$)")]:
        ax.plot(ell_c, pr[vname]["lens_mm_over_pm"][0], ls + "o", color="#1f77b4", ms=4, label=f"L1 ({tag})")
        ax.plot(ell_c, pr[vname]["lens_mm_over_pm"][4], ls + "s", color="#d62728", ms=4, label=f"L5 ({tag})")
        ax.plot(ell_c, pr[vname]["cmb_kk_over_pm"], ls + "^", color="#2ca02c", ms=4, label=f"κ_CMB ({tag})")
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{\rm PGD} / C_\ell^{\rm PM}$")
    ax.set_title("PGD Sub-Grid Matter Power Boost (Paired CRN)")
    ax.legend(fontsize=7.2, loc="best")

    # Panels (b) & (c): |Delta S_8/sigma| and |Delta Omega_m/sigma| across 4 bias scenarios for 3x2pt vs 6x2pt
    sc_names = list(hmc.UNIONS_FROSTZ_5BIN_SCENARIOS.keys())
    sc_short = ["mod\ncoev", "non-coev\ntidal", "steep\nhigh-b1", "steep\nnonloc"]
    x = np.arange(len(sc_names))
    for ax, (bm, btitle) in zip(
        axes[1:], [("eft_b1_b2_coev", r"1-loop $b_1+b_2$ (co-evolution $b_{s^2}$)"), ("eft_free_bs", r"1-loop $b_1+b_2$ (free $b_{s^2}$)")],
    ):
        for vname, mname, sname, col, off, lbl in [
            ("pm_baseline", "6x2pt_R8_6_comov", "planck_pr4", "#1f77b4", -0.25, "PM 6x2pt R=(8,6)"),
            ("pgd_free_12c1411", "6x2pt_R8_6_comov", "planck_pr4", "#d62728", -0.08, "PGD-free 6x2pt R=(8,6)"),
            ("pgd_subgrid_kl03", "6x2pt_R8_6_comov", "planck_pr4", "#2ca02c", +0.08, "PGD-subgrid 6x2pt R=(8,6)"),
            ("pgd_free_12c1411", "6x2pt_R10_8_comov", "planck_pr4", "#ff7f0e", +0.25, "PGD-free 6x2pt R=(10,8)"),
        ]:
            vals = [
                max(
                    abs(pgd_data["fits"][vname][sc][bm][sname][mname]["delta_s8_sigma"]),
                    abs(pgd_data["fits"][vname][sc][bm][sname][mname]["delta_omega_m_sigma"]),
                )
                for sc in sc_names
            ]
            ax.bar(x + off, vals, width=0.15, color=col, alpha=0.85, label=lbl)
        ax.axhline(0.30, color="#c0392b", ls="--", lw=1.3, label=r"$0.3\sigma$ budget")
        ax.set_xticks(x)
        ax.set_xticklabels(sc_short, fontsize=8.5)
        ax.set_ylabel(r"$\max(|\Delta S_8|/\sigma, |\Delta\Omega_m|/\sigma)$")
        ax.set_title(f"Planck 6×2pt: {btitle}")
        ax.legend(fontsize=7.3, loc="best")

    fig.tight_layout()
    fig.savefig(FIG_PGD, dpi=160)
    plt.close(fig)
    print(f"Saved figures in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="River 2 Wave 9 halo mm-fg & PGD 6x2pt closure")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_fg = sub.add_parser("fg-realization")
    p_fg.add_argument("--idx", type=int, required=True)
    p_fg.add_argument("--nside", type=int, default=1024)
    p_fg.add_argument("--lmax-cmb", type=int, default=2000)
    p_fg.add_argument("--lmax-out", type=int, default=1000)
    p_fg.add_argument("--n-mesh", type=int, default=80)
    p_fg.add_argument("--box-size", type=float, default=560.0)
    p_fg.add_argument("--n-shells", type=int, default=8)
    p_fg.add_argument("--chi-max", type=float, default=4200.0)
    p_fg.add_argument("--cap-deg", type=float, default=20.0)

    p_pv = sub.add_parser("pgd-variant")
    p_pv.add_argument("--variant", type=int, required=True, choices=[0, 1, 2])
    sub.add_parser("pgd-closure")
    sub.add_parser("aggregate")

    args = p.parse_args()
    if args.cmd == "fg-realization":
        stage_fg_realization(args)
    elif args.cmd == "pgd-variant":
        stage_pgd_variant(args)
    elif args.cmd == "pgd-closure":
        stage_pgd_closure(args)
    elif args.cmd == "aggregate":
        stage_aggregate(args)


if __name__ == "__main__":
    main()
