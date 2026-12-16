#!/usr/bin/env python3
"""Real-sky DESI DR1 3D full-shape validation & joint 3D x 2D lensing benchmark.

Runs:
  1. Yamamoto FKP 3D power-spectrum multipole measurement (P_0, P_2) on public
     DESI DR1 LRG_NGC (0.4 < z < 0.6) from LSScats-v1.5, plus MAP/MCMC fit
     using `narcissus.fullshape.joint`.
  2. Joint 3D full-shape x 2D galaxy-galaxy lensing (DeltaSigma) + 3x2pt
     Fisher & MCMC degeneracy-breaking benchmarks across three regimes:
       - Spec-z DESI-like (z=0.51, sigma_NMAD=0)
       - High-z precise photo-z (z=0.70, sigma_NMAD=0.01, f_out=0.02)
       - Low-z LSx SPHEREx x Legacy Surveys (z=0.30, sigma_NMAD=0.008, f_out=0.02)
     All 2D lensing benchmarks are synthetic/forecast (any real UNIONS shear
     stays strictly blinded and untouched).
  3. Saves summary JSON and diagnostic PNGs to `--out-dir`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from astropy.io import fits
from matplotlib.patches import Ellipse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology.theory import Cosmology, comoving_distance
from narcissus.fullshape import joint


# ---------------------------------------------------------------------------
# Fast Yamamoto FKP 3D multipole estimator (CIC mesh assignment)
# ---------------------------------------------------------------------------


def _radec_z_to_xyz_mpc(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    z: np.ndarray,
    cosmo: Cosmology,
) -> np.ndarray:
    """Convert (RA, DEC, z) to Cartesian comoving coordinates in Mpc."""
    z_grid = np.linspace(0.0, float(np.max(z)) + 0.05, 512)
    chi_grid = np.asarray(comoving_distance(cosmo, jnp.asarray(z_grid)), dtype=np.float64)
    chi = np.interp(z, z_grid, chi_grid)
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    cos_dec = np.cos(dec)
    x = chi * cos_dec * np.cos(ra)
    y = chi * cos_dec * np.sin(ra)
    zc = chi * np.sin(dec)
    return np.column_stack([x, y, zc])


def _cic_paint(
    pos: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    box_size: float,
    n_grid: int,
) -> np.ndarray:
    """Cloud-In-Cell (CIC) weighted mesh assignment on a periodic cubic box."""
    grid = np.zeros((n_grid, n_grid, n_grid), dtype=np.float64)
    scaled = (pos - origin[None, :]) * (n_grid / box_size)
    idx0 = np.floor(scaled).astype(np.int64)
    frac = scaled - idx0
    i0 = idx0[:, 0] % n_grid
    j0 = idx0[:, 1] % n_grid
    k0 = idx0[:, 2] % n_grid
    i1 = (i0 + 1) % n_grid
    j1 = (j0 + 1) % n_grid
    k1 = (k0 + 1) % n_grid
    dx0, dx1 = 1.0 - frac[:, 0], frac[:, 0]
    dy0, dy1 = 1.0 - frac[:, 1], frac[:, 1]
    dz0, dz1 = 1.0 - frac[:, 2], frac[:, 2]

    for ix, wx in ((i0, dx0), (i1, dx1)):
        for iy, wy in ((j0, dy0), (j1, dy1)):
            wxy = weights * wx * wy
            for iz, wz in ((k0, dz0), (k1, dz1)):
                np.add.at(grid, (ix, iy, iz), wxy * wz)
    return grid


def measure_desi_dr1_lrg_pk(
    desi_dir: Path,
    cosmo: Cosmology,
    *,
    z_min: float = 0.4,
    z_max: float = 0.6,
    n_grid: int = 256,
    k_edges: np.ndarray | None = None,
) -> dict[str, object]:
    """Measure Yamamoto FKP P_0(k) and P_2(k) on DESI DR1 LRG_NGC."""
    dat_path = desi_dir / "LRG_NGC_clustering.dat.fits"
    ran_paths = [
        desi_dir / "LRG_NGC_0_clustering.ran.fits",
        desi_dir / "LRG_NGC_1_clustering.ran.fits",
    ]

    with fits.open(dat_path, memmap=True) as hdul:
        d = hdul[1].data
        sel = (d["Z"] >= z_min) & (d["Z"] < z_max)
        ra_g = np.asarray(d["RA"][sel], dtype=np.float64)
        dec_g = np.asarray(d["DEC"][sel], dtype=np.float64)
        z_g = np.asarray(d["Z"][sel], dtype=np.float64)
        w_comp_g = np.asarray(d["WEIGHT"][sel], dtype=np.float64)
        w_fkp_g = np.asarray(d["WEIGHT_FKP"][sel], dtype=np.float64)
        nx_g = np.asarray(d["NX"][sel], dtype=np.float64)

    ra_r_list, dec_r_list, z_r_list, w_comp_r_list, w_fkp_r_list, nx_r_list = [], [], [], [], [], []
    for rp in ran_paths:
        with fits.open(rp, memmap=True) as hdul:
            r = hdul[1].data
            sel = (r["Z"] >= z_min) & (r["Z"] < z_max)
            ra_r_list.append(np.asarray(r["RA"][sel], dtype=np.float64))
            dec_r_list.append(np.asarray(r["DEC"][sel], dtype=np.float64))
            z_r_list.append(np.asarray(r["Z"][sel], dtype=np.float64))
            w_comp_r_list.append(np.asarray(r["WEIGHT"][sel], dtype=np.float64))
            w_fkp_r_list.append(np.asarray(r["WEIGHT_FKP"][sel], dtype=np.float64))
            nx_r_list.append(np.asarray(r["NX"][sel], dtype=np.float64))

    ra_r = np.concatenate(ra_r_list)
    dec_r = np.concatenate(dec_r_list)
    z_r = np.concatenate(z_r_list)
    w_comp_r = np.concatenate(w_comp_r_list)
    w_fkp_r = np.concatenate(w_fkp_r_list)
    nx_r = np.concatenate(nx_r_list)

    # Verify DESI NX units: WEIGHT_FKP == 1 / (1 + NX * 1e4) => NX is in (h/Mpc)^3
    fkp_check = 1.0 / (1.0 + nx_g * 1e4)
    nx_is_h3 = bool(np.median(np.abs(fkp_check - w_fkp_g) / np.maximum(w_fkp_g, 1e-6)) < 0.05)
    h = float(cosmo.h)
    nx_r_mpc3 = nx_r * (h**3) if nx_is_h3 else nx_r

    w_g = w_comp_g * w_fkp_g
    w_r = w_comp_r * w_fkp_r
    alpha = float(np.sum(w_g) / np.sum(w_r))
    z_eff = float(np.sum(w_g * z_g) / np.sum(w_g))

    # FKP normalization I_2 = alpha * sum_r (w_comp_r * w_fkp_r^2 * n_r(r))
    # Note: in DESI, w_r = w_comp_r * w_fkp_r, and dN_r * alpha = n_g dV => sum_r alpha * w_r * w_fkp_r * n_r = int n^2 w_fkp^2 dV
    # Accounting for completeness weights: I_2 = alpha * sum_r (w_comp_r * w_fkp_r^2 * nx_r_mpc3)
    i2 = float(alpha * np.sum(w_comp_r * (w_fkp_r**2) * nx_r_mpc3))
    shot_num = float(np.sum(w_g**2) + (alpha**2) * np.sum(w_r**2))
    p_shot = shot_num / i2

    # Effective number density and FKP effective volume V_FKP = I_2^2 / I_4 in Mpc units
    nbar_eff = float(np.sum(w_comp_r * (w_fkp_r**2) * (nx_r_mpc3**2)) / np.sum(w_comp_r * (w_fkp_r**2) * nx_r_mpc3))
    i4 = float(alpha * np.sum(w_comp_r * (w_fkp_r**4) * (nx_r_mpc3**3)))
    v_eff = float((i2 * i2) / max(i4, 1e-30))

    # 3D Cartesian positions in Mpc
    pos_g = _radec_z_to_xyz_mpc(ra_g, dec_g, z_g, cosmo)
    pos_r = _radec_z_to_xyz_mpc(ra_r, dec_r, z_r, cosmo)

    # Bounding box with generous padding
    pos_min = np.minimum(pos_g.min(axis=0), pos_r.min(axis=0))
    pos_max = np.maximum(pos_g.max(axis=0), pos_r.max(axis=0))
    span = pos_max - pos_min
    box_size = float(np.max(span) * 1.25)
    origin = 0.5 * (pos_min + pos_max) - 0.5 * box_size

    # FKP weighted density field F(r) = n_g(r) - alpha n_r(r)
    f_grid = _cic_paint(pos_g, w_g, origin, box_size, n_grid) - alpha * _cic_paint(
        pos_r, w_r, origin, box_size, n_grid
    )

    # FFT for A_0(k)
    a0_k = np.fft.rfftn(f_grid)

    # Cell-center line-of-sight unit vectors r_hat for Yamamoto A_2(k) (Bianchi+2015)
    cell = box_size / n_grid
    coords_1d = origin[:, None] + (np.arange(n_grid) + 0.5)[None, :] * cell
    rx, ry, rz = np.meshgrid(coords_1d[0], coords_1d[1], coords_1d[2], indexing="ij")
    r_norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    r_hat = (rx / r_norm, ry / r_norm, rz / r_norm)

    # k-grid in Mpc^-1
    kx = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=cell)
    ky = 2.0 * math.pi * np.fft.fftfreq(n_grid, d=cell)
    kz = 2.0 * math.pi * np.fft.rfftfreq(n_grid, d=cell)
    kxx, kyy, kzz = np.meshgrid(kx, ky, kz, indexing="ij")
    k_mag = np.sqrt(kxx * kxx + kyy * kyy + kzz * kzz)
    k_safe = np.where(k_mag > 0.0, k_mag, 1.0)
    k_hat = (kxx / k_safe, kyy / k_safe, kzz / k_safe)

    # CIC window deconvolution W_CIC(k) = prod_i sinc(k_i * cell / (2 pi))^2
    # numpy.sinc(x) = sin(pi x) / (pi x)
    w_cic = (
        np.sinc(kxx * cell / (2.0 * math.pi)) ** 2
        * np.sinc(kyy * cell / (2.0 * math.pi)) ** 2
        * np.sinc(kzz * cell / (2.0 * math.pi)) ** 2
    )
    inv_w = 1.0 / np.maximum(w_cic, 0.2)

    # Compute A_2(k) = (3/2) sum_{i,j} k_hat_i k_hat_j FFT[r_hat_i r_hat_j F(r)] - (1/2) A_0(k)
    a2_sum = np.zeros_like(a0_k)
    for i in range(3):
        for j in range(i, 3):
            mult = 1.0 if i == j else 2.0
            q_ij = np.fft.rfftn(f_grid * r_hat[i] * r_hat[j])
            a2_sum += mult * k_hat[i] * k_hat[j] * q_ij
    a2_k = 1.5 * a2_sum - 0.5 * a0_k

    # Deconvolve CIC window
    a0_k *= inv_w
    a2_k *= inv_w

    # Real-to-complex FFT mode weights (kz == 0 and kz == nyquist count once, interior twice)
    mode_w = np.full(a0_k.shape, 2.0, dtype=np.float64)
    mode_w[:, :, 0] = 1.0
    if n_grid % 2 == 0:
        mode_w[:, :, -1] = 1.0

    p0_3d = (np.abs(a0_k) ** 2 - shot_num) / i2
    p2_3d = 5.0 * np.real(a0_k * np.conj(a2_k)) / i2

    if k_edges is None:
        k_edges = np.linspace(0.02, 0.20, 19)  # dk = 0.01 Mpc^-1
    nk = k_edges.size - 1
    k_eff = np.zeros(nk)
    p0_bin = np.zeros(nk)
    p2_bin = np.zeros(nk)
    n_modes = np.zeros(nk)

    k_flat = k_mag.ravel()
    w_flat = mode_w.ravel()
    p0_flat = p0_3d.ravel()
    p2_flat = p2_3d.ravel()

    for b in range(nk):
        m = (k_flat >= k_edges[b]) & (k_flat < k_edges[b + 1])
        ws = np.sum(w_flat[m])
        n_modes[b] = ws
        if ws > 0:
            k_eff[b] = np.sum(w_flat[m] * k_flat[m]) / ws
            p0_bin[b] = np.sum(w_flat[m] * p0_flat[m]) / ws
            p2_bin[b] = np.sum(w_flat[m] * p2_flat[m]) / ws

    return {
        "n_gal": int(ra_g.size),
        "n_ran": int(ra_r.size),
        "alpha": alpha,
        "z_min": z_min,
        "z_max": z_max,
        "z_eff": z_eff,
        "nx_is_h3": nx_is_h3,
        "i2": i2,
        "p_shot": p_shot,
        "nbar_eff_mpc3": nbar_eff,
        "v_eff_mpc3": v_eff,
        "box_size_mpc": box_size,
        "k_nyquist": math.pi * n_grid / box_size,
        "k_edges": k_edges.tolist(),
        "k_eff": k_eff.tolist(),
        "P0": p0_bin.tolist(),
        "P2": p2_bin.tolist(),
        "n_modes": n_modes.tolist(),
    }


# ---------------------------------------------------------------------------
# Joint 3D x 2D degeneracy-breaking forecast across 3 regimes
# ---------------------------------------------------------------------------


def _gaussian_nz(z: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    nz = np.exp(-0.5 * ((z - mean) / sigma) ** 2)
    return nz / np.trapezoid(nz, z)


def run_joint_regime_benchmark(
    name: str,
    *,
    z_eff: float,
    sigma_z0: float,
    f_out: float,
    b1_fid: float,
    v_3d: float,
    area_deg2: float,
    l_par_mpc: float,
    nbar_3d: float,
    n_src_arcmin2: float,
    z_src_mean: float,
    run_mcmc: bool = True,
) -> dict[str, object]:
    """Run Fisher (+ optional MCMC) degeneracy-breaking comparison for one survey regime."""
    cosmo_fid = Cosmology(
        omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06
    )
    k_bins = np.linspace(0.02, 0.20, 19)
    dk = float(k_bins[1] - k_bins[0])
    R_bins = np.geomspace(1.5, 45.0, 12)
    z_src = np.linspace(0.05, 2.0, 96)
    nz_src = _gaussian_nz(z_src, z_src_mean, 0.22)

    fid_params = joint.JointParams(
        cosmo=cosmo_fid,
        bias=joint.GalaxyBiasParams.coevolution(b1=b1_fid, b2=0.3, sigma_v=3.5),
        ia=joint.IntrinsicAlignmentParams(A_IA=0.5, eta_IA=0.0),
        photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out, kernel="gaussian"),
    )

    chi_l = float(comoving_distance(cosmo_fid, z_eff))
    v_ov = min(v_3d, area_deg2 * (math.pi / 180.0) ** 2 * chi_l**2 * l_par_mpc)

    cov_3d = joint.cov_pk_multipoles_3d(
        fid_params, k_bins, dk, z_eff, nbar_3d=nbar_3d, v_eff=v_3d, ells=(0, 2)
    )
    cov_2d = joint.cov_delta_sigma(
        fid_params,
        R_bins,
        z_eff,
        z_src,
        nz_src,
        area_deg2=area_deg2,
        l_par_mpc=l_par_mpc,
        nbar_lens_3d=nbar_3d,
        n_src_arcmin2=n_src_arcmin2,
    )
    cov_cross = joint.cov_cross_pk3d_delta_sigma(
        fid_params, k_bins, dk, R_bins, z_eff, v_3d=v_3d, v_ov=v_ov, nbar_3d=nbar_3d, ells=(0, 2)
    )
    cov_joint = joint.assemble_joint_covariance(cov_3d, cov_2d, cov_cross)
    cov_joint_nocross = joint.assemble_joint_covariance(cov_3d, cov_2d, None)

    # Free parameters: (omega_m, sigma_8, b1, b2, sigma_v)
    param_names = ("omega_m", "sigma_8", "b1", "b2", "sigma_v")
    theta_fid = np.array([0.315, 0.811, b1_fid, 0.3, 3.5])
    prior_sigma = np.array([0.08, 0.20, 1.0, 1.5, 3.0])

    def _unpack(theta):
        om, s8, b1, b2, sv = theta
        return joint.JointParams(
            cosmo=Cosmology(omega_m=om, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams.coevolution(b1=b1, b2=b2, sigma_v=sv),
            ia=joint.IntrinsicAlignmentParams(A_IA=0.5, eta_IA=0.0),
            photoz=joint.PhotoZSmearingParams(sigma_z0=sigma_z0, f_out=f_out, kernel="gaussian"),
        )

    def _m3d(theta):
        pk = joint.pk_multipoles_3d(_unpack(theta), jnp.asarray(k_bins), z_eff, fiducial_cosmo=cosmo_fid, ells=(0, 2))
        return jnp.concatenate([pk[0], pk[2]])

    def _m2d(theta):
        return joint.delta_sigma(_unpack(theta), R_bins, z_eff)

    def _mjoint(theta):
        return jnp.concatenate([_m3d(theta), _m2d(theta)])

    f_3d, _ = joint.fisher_matrix(_m3d, theta_fid, cov_3d, prior_sigma=prior_sigma)
    f_2d, _ = joint.fisher_matrix(_m2d, theta_fid, cov_2d, prior_sigma=prior_sigma)
    f_jt, _ = joint.fisher_matrix(_mjoint, theta_fid, cov_joint, prior_sigma=prior_sigma)
    f_jt_nc, _ = joint.fisher_matrix(_mjoint, theta_fid, cov_joint_nocross, prior_sigma=prior_sigma)

    sig_3d, covp_3d = joint.marginalized_errors(f_3d)
    sig_2d, covp_2d = joint.marginalized_errors(f_2d)
    sig_jt, covp_jt = joint.marginalized_errors(f_jt)
    sig_jt_nc, _ = joint.marginalized_errors(f_jt_nc)

    # Derived S_8 = sigma_8 * (omega_m / 0.3)^0.5 error via linear error propagation
    om0, s80 = theta_fid[0], theta_fid[1]
    grad_s8 = np.array([
        0.5 * s80 * ((om0 / 0.3) ** -0.5) / 0.3,
        (om0 / 0.3) ** 0.5,
        0.0,
        0.0,
        0.0,
    ])
    s8_err = {
        "3d_only": float(np.sqrt(grad_s8 @ covp_3d @ grad_s8)),
        "2d_only": float(np.sqrt(grad_s8 @ covp_2d @ grad_s8)),
        "joint": float(np.sqrt(grad_s8 @ covp_jt @ grad_s8)),
    }

    # Max 3D x 2D cross-correlation magnitude
    d_std = np.sqrt(np.diag(cov_joint))
    corr_mat = cov_joint / np.outer(d_std, d_std)
    n3 = cov_3d.shape[0]
    max_abs_rho = float(np.max(np.abs(corr_mat[:n3, n3:])))

    mcmc_summary = None
    if run_mcmc:
        data_jt = np.asarray(_mjoint(jnp.asarray(theta_fid)), dtype=np.float64)
        spec = joint.ParameterSpec(
            names=param_names,
            fiducial=theta_fid,
            unpack_fn=_unpack,
            prior_sigma=prior_sigma,
            bounds=((0.15, 0.50), (0.50, 1.20), (0.5, 4.0), (-3.0, 4.0), (0.0, 15.0)),
        )
        mcmc_res = joint.run_mh_mcmc(
            _mjoint, data_jt, cov_joint, spec, proposal_cov=covp_jt, n_steps=3000, burn_in=600, seed=42
        )
        mcmc_summary = {
            "mean": mcmc_res["mean"].tolist(),
            "std": mcmc_res["std"].tolist(),
            "acceptance_rate": float(mcmc_res["acceptance_rate"]),
        }

    return {
        "name": name,
        "z_eff": z_eff,
        "sigma_z0": sigma_z0,
        "f_out": f_out,
        "param_names": list(param_names),
        "theta_fid": theta_fid.tolist(),
        "sigma_3d": sig_3d.tolist(),
        "sigma_2d": sig_2d.tolist(),
        "sigma_joint": sig_jt.tolist(),
        "sigma_joint_no_crosscov": sig_jt_nc.tolist(),
        "cov_3d_param": covp_3d.tolist(),
        "cov_2d_param": covp_2d.tolist(),
        "cov_joint_param": covp_jt.tolist(),
        "sigma_S8": s8_err,
        "max_abs_3d2d_corr": max_abs_rho,
        "corr_3d2d_block": corr_mat[:n3, n3:].tolist(),
        "k_bins": k_bins.tolist(),
        "R_bins": R_bins.tolist(),
        "mcmc": mcmc_summary,
    }


def _plot_ellipse(ax, mean, cov2, *, color, ls="-", lw=2.0, label=None, fill_alpha=0.0):
    vals, vecs = np.linalg.eigh(cov2)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    for nsig, alpha_mult in ((1.515, 1.0), (2.486, 0.55)):  # 68% and 95% 2D CL
        w, h = 2.0 * nsig * np.sqrt(np.maximum(vals, 0.0))
        ell = Ellipse(
            xy=mean,
            width=w,
            height=h,
            angle=angle,
            edgecolor=color,
            facecolor=color if fill_alpha > 0 else "none",
            alpha=fill_alpha * alpha_mult if fill_alpha > 0 else 1.0,
            lw=lw if nsig < 2.0 else lw * 0.7,
            ls=ls,
            label=label if nsig < 2.0 else None,
        )
        ax.add_patch(ell)
        if fill_alpha > 0:
            ell_edge = Ellipse(
                xy=mean,
                width=w,
                height=h,
                angle=angle,
                edgecolor=color,
                facecolor="none",
                lw=lw if nsig < 2.0 else lw * 0.7,
                ls=ls,
            )
            ax.add_patch(ell_edge)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--desi-dir",
        type=Path,
        default=Path("/project/6001537/cdaley/desi-dr1/LSScats-v1.5"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/project/6001537/cmurray/shared_narcissus_data/fullshape_joint"),
    )
    parser.add_argument("--n-grid", type=int, default=384)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cosmo_fid = Cosmology(
        omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06
    )

    print("=== 1. Measuring DESI DR1 LRG_NGC (0.4 < z < 0.6) Yamamoto FKP P_0, P_2 ===")
    desi = measure_desi_dr1_lrg_pk(args.desi_dir, cosmo_fid, z_min=0.4, z_max=0.6, n_grid=args.n_grid)
    print(
        f"  N_gal={desi['n_gal']:,}, N_ran={desi['n_ran']:,}, z_eff={desi['z_eff']:.4f}, "
        f"V_eff={desi['v_eff_mpc3']/1e9:.3f} Gpc^3, nbar={desi['nbar_eff_mpc3']:.3e} Mpc^-3, "
        f"P_shot={desi['p_shot']:.1f} Mpc^3, k_Nyq={desi['k_nyquist']:.3f} Mpc^-1"
    )

    k_all = np.asarray(desi["k_eff"])
    p0_all = np.asarray(desi["P0"])
    p2_all = np.asarray(desi["P2"])
    # Fit range: k in [0.025, 0.16] Mpc^-1 (well below k_Nyq ~ 0.30 Mpc^-1 and above window-dominated modes)
    fit_mask = (k_all >= 0.025) & (k_all <= 0.16)
    k_fit = k_all[fit_mask]
    dk_fit = float(np.median(np.diff(np.asarray(desi["k_edges"]))))
    data_desi = np.concatenate([p0_all[fit_mask], p2_all[fit_mask]])

    # Analytic Gaussian covariance at fiducial DESI LRG1 params
    fid_lrg = joint.JointParams(
        cosmo=cosmo_fid,
        bias=joint.GalaxyBiasParams.coevolution(b1=2.0, b2=0.3, sigma_v=4.0),
    )
    cov_desi = joint.cov_pk_multipoles_3d(
        fid_lrg,
        k_fit,
        dk_fit,
        desi["z_eff"],
        nbar_3d=desi["nbar_eff_mpc3"],
        v_eff=desi["v_eff_mpc3"],
        ells=(0, 2),
    )

    # Fit (sigma_8, b1, sigma_v, c0, p_shot) to DESI DR1 LRG_NGC
    def _unpack_desi(theta):
        s8, b1, sv, c0, pshot = theta
        return joint.JointParams(
            cosmo=Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
            bias=joint.GalaxyBiasParams.coevolution(b1=b1, b2=0.3, c0=c0, sigma_v=sv, p_shot=pshot),
        )

    def _model_desi(theta):
        pk = joint.pk_multipoles_3d(_unpack_desi(theta), jnp.asarray(k_fit), desi["z_eff"], fiducial_cosmo=cosmo_fid, ells=(0, 2))
        return jnp.concatenate([pk[0], pk[2]])

    spec_desi = joint.ParameterSpec(
        names=("sigma_8", "b1", "sigma_v", "c0", "p_shot"),
        fiducial=np.array([0.811, 2.0, 4.0, 0.0, 0.0]),
        unpack_fn=_unpack_desi,
        prior_sigma=np.array([0.3, 1.0, 5.0, 50.0, 2500.0]),
        bounds=((0.4, 1.3), (0.8, 3.5), (0.0, 15.0), (-200.0, 200.0), (-8000.0, 8000.0)),
    )
    fit_desi = joint.fit_map_lbfgs(_model_desi, data_desi, cov_desi, spec_desi)
    f_desi, _ = joint.fisher_matrix(_model_desi, fit_desi["theta"], cov_desi, prior_sigma=spec_desi.prior_sigma)
    sig_desi, _ = joint.marginalized_errors(f_desi)

    best_cosmo = _unpack_desi(jnp.asarray(fit_desi["theta"])).cosmo
    fs8_best = float(joint.fsigma8(best_cosmo, desi["z_eff"]))
    fs8_planck = float(joint.fsigma8(cosmo_fid, desi["z_eff"]))
    fs8_err = fs8_best * (sig_desi[0] / fit_desi["theta"][0])
    print(
        f"  DESI DR1 LRG1 fit: chi2={fit_desi['chi2']:.2f} / dof={fit_desi['dof']} | "
        f"b1={fit_desi['theta'][1]:.3f}+/-{sig_desi[1]:.3f}, "
        f"sigma_8={fit_desi['theta'][0]:.3f}+/-{sig_desi[0]:.3f}, "
        f"fsigma8={fs8_best:.3f}+/-{fs8_err:.3f} (Planck18: {fs8_planck:.3f}), "
        f"sigma_v={fit_desi['theta'][2]:.2f} Mpc"
    )

    print("\n=== 2. Joint 3D x 2D Lensing Degeneracy-Breaking Benchmarks ===")
    regimes = [
        run_joint_regime_benchmark(
            "specz_desi_lrg",
            z_eff=0.51,
            sigma_z0=0.0,
            f_out=0.0,
            b1_fid=2.0,
            v_3d=3.5e9,
            area_deg2=4800.0,
            l_par_mpc=650.0,
            nbar_3d=2.5e-4,
            n_src_arcmin2=10.0,
            z_src_mean=0.95,
            run_mcmc=True,
        ),
        run_joint_regime_benchmark(
            "photoz_highz_sigma0p01",
            z_eff=0.70,
            sigma_z0=0.01,
            f_out=0.02,
            b1_fid=1.8,
            v_3d=6.0e9,
            area_deg2=4800.0,
            l_par_mpc=750.0,
            nbar_3d=5.0e-4,
            n_src_arcmin2=12.0,
            z_src_mean=1.15,
            run_mcmc=True,
        ),
        run_joint_regime_benchmark(
            "lsx_lowz_sigma0p008",
            z_eff=0.30,
            sigma_z0=0.008,
            f_out=0.02,
            b1_fid=1.4,
            v_3d=1.5e9,
            area_deg2=4800.0,
            l_par_mpc=500.0,
            nbar_3d=2.0e-3,
            n_src_arcmin2=10.0,
            z_src_mean=0.80,
            run_mcmc=True,
        ),
    ]
    for r in regimes:
        print(
            f"  [{r['name']}] sigma_z0={r['sigma_z0']} | "
            f"sigma(S8): 3D={r['sigma_S8']['3d_only']:.4f}, 2D={r['sigma_S8']['2d_only']:.4f}, "
            f"Joint={r['sigma_S8']['joint']:.4f} | "
            f"sigma(sigma8): 3D={r['sigma_3d'][1]:.4f} -> Joint={r['sigma_joint'][1]:.4f} | "
            f"sigma(b1): 3D={r['sigma_3d'][2]:.4f} -> Joint={r['sigma_joint'][2]:.4f} | "
            f"max|rho_3D2D|={r['max_abs_3d2d_corr']:.4f}"
        )

    # Save JSON summary
    summary = {
        "desi_dr1_lrg1": {
            "measurement": desi,
            "fit": {
                "names": list(fit_desi["names"]),
                "theta": fit_desi["theta"].tolist(),
                "sigma": sig_desi.tolist(),
                "chi2": fit_desi["chi2"],
                "dof": fit_desi["dof"],
                "fsigma8_best": fs8_best,
                "fsigma8_err": fs8_err,
                "fsigma8_planck18": fs8_planck,
                "k_fit": k_fit.tolist(),
                "model": fit_desi["model"].tolist(),
            },
        },
        "joint_regimes": regimes,
    }
    (args.out_dir / "fullshape_joint_benchmark.json").write_text(json.dumps(summary, indent=2))

    # --- Figure 1: DESI DR1 LRG1 real-sky fit ---
    nk_fit = k_fit.size
    err_desi = np.sqrt(np.diag(cov_desi))
    m_p0, m_p2 = fit_desi["model"][:nk_fit], fit_desi["model"][nk_fit:]
    d_p0, d_p2 = data_desi[:nk_fit], data_desi[nk_fit:]
    e_p0, e_p2 = err_desi[:nk_fit], err_desi[nk_fit:]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    ax1.errorbar(k_fit, k_fit * d_p0, yerr=k_fit * e_p0, fmt="o", ms=5, color="#1f77b4", label=r"DESI DR1 LRG NGC $P_0(k)$")
    ax1.plot(k_fit, k_fit * m_p0, "-", lw=2.0, color="#1f77b4", label=r"Model $P_0(k)$")
    ax1.errorbar(k_fit, k_fit * d_p2, yerr=k_fit * e_p2, fmt="s", ms=5, color="#d62728", label=r"DESI DR1 LRG NGC $P_2(k)$")
    ax1.plot(k_fit, k_fit * m_p2, "--", lw=2.0, color="#d62728", label=r"Model $P_2(k)$")
    ax1.axhline(0.0, color="0.6", lw=0.8)
    ax1.set_ylabel(r"$k\, P_\ell(k)\;[\mathrm{Mpc}^2]$")
    ax1.set_title(
        f"DESI DR1 LRG NGC ($0.4 < z < 0.6$, $z_{{\\rm eff}}={desi['z_eff']:.3f}$) — "
        f"$b_1={fit_desi['theta'][1]:.2f}\\pm{sig_desi[1]:.2f}$, "
        f"$f\\sigma_8={fs8_best:.3f}\\pm{fs8_err:.3f}$, "
        f"$\\chi^2/\\mathrm{{dof}}={fit_desi['chi2']:.1f}/{fit_desi['dof']}$"
    )
    ax1.legend(frameon=False, ncol=2, fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.axhline(0.0, color="0.5", lw=0.8)
    ax2.axhspan(-1, 1, color="0.9", zorder=0)
    ax2.plot(k_fit, (d_p0 - m_p0) / e_p0, "o-", ms=4, color="#1f77b4", label=r"$P_0$")
    ax2.plot(k_fit, (d_p2 - m_p2) / e_p2, "s--", ms=4, color="#d62728", label=r"$P_2$")
    ax2.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
    ax2.set_ylabel(r"$(d - m) / \sigma$")
    ax2.set_ylim(-3.5, 3.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out_dir / "desi_dr1_lrg1_pk_fit.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: Joint degeneracy-breaking contours (Spec-z vs sigma_NMAD=0.01) ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, reg, title in zip(
        axes,
        [regimes[0], regimes[1]],
        [
            r"Spec-$z$ DESI-like ($z=0.51$, $\sigma_{\rm NMAD}=0$)",
            r"High-$z$ Photo-$z$ ($z=0.70$, $\sigma_{\rm NMAD}=0.01$, $f_{\rm out}=0.02$)",
        ],
    ):
        # Plot (b1, sigma_8) plane: indices (2, 1)
        idx = [2, 1]
        mean_2d = np.array([reg["theta_fid"][2], reg["theta_fid"][1]])
        c3 = np.asarray(reg["cov_3d_param"])[np.ix_(idx, idx)]
        c2 = np.asarray(reg["cov_2d_param"])[np.ix_(idx, idx)]
        cj = np.asarray(reg["cov_joint_param"])[np.ix_(idx, idx)]

        _plot_ellipse(ax, mean_2d, c3, color="#1f77b4", lw=2.0, label=r"3D $P_0 + P_2$ only")
        _plot_ellipse(ax, mean_2d, c2, color="#ff7f0e", ls="--", lw=2.0, label=r"2D $\Delta\Sigma(R)$ only")
        _plot_ellipse(ax, mean_2d, cj, color="#2ca02c", lw=2.2, fill_alpha=0.25, label=r"Joint 3D + 2D (with $C_{\rm cross}$)")
        ax.plot(mean_2d[0], mean_2d[1], "k+", ms=8, mew=1.5)

        dx = max(3.2 * math.sqrt(c3[0, 0]), 3.2 * math.sqrt(cj[0, 0]), 0.12)
        dy = max(3.2 * math.sqrt(c3[1, 1]), 3.2 * math.sqrt(cj[1, 1]), 0.06)
        ax.set_xlim(mean_2d[0] - min(dx, 0.45), mean_2d[0] + min(dx, 0.45))
        ax.set_ylim(mean_2d[1] - min(dy, 0.22), mean_2d[1] + min(dy, 0.22))
        ax.set_xlabel(r"Linear galaxy bias $b_1$")
        ax.set_ylabel(r"Clustering amplitude $\sigma_8$")
        ax.set_title(title, fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(args.out_dir / "joint_degeneracy_breaking_contours.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Photo-z radial damping vs invariant DeltaSigma + 3D x 2D cross-correlation ---
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    k_plot = jnp.geomspace(0.01, 0.25, 64)
    for sz, col in [(0.0, "#1f77b4"), (0.005, "#2ca02c"), (0.01, "#ff7f0e"), (0.02, "#d62728")]:
        par = joint.JointParams(
            cosmo=cosmo_fid,
            bias=joint.GalaxyBiasParams.coevolution(b1=1.8, b2=0.3, sigma_v=3.5),
            photoz=joint.PhotoZSmearingParams(sigma_z0=sz, f_out=0.02 if sz > 0 else 0.0),
        )
        pk_p = joint.pk_multipoles_3d(par, k_plot, 0.70, ells=(0, 2))
        lbl = rf"$\sigma_{{\rm NMAD}}={sz:.3f}$" if sz > 0 else r"Spec-$z$ ($\sigma_z=0$)"
        ax_l.plot(np.asarray(k_plot), np.asarray(k_plot) * np.asarray(pk_p[0]), color=col, lw=2.0, label=lbl)
        ax_l.plot(np.asarray(k_plot), np.asarray(k_plot) * np.asarray(pk_p[2]), color=col, lw=1.4, ls="--")
    ax_l.axhline(0.0, color="0.5", lw=0.8)
    ax_l.set_xlabel(r"$k\;[\mathrm{Mpc}^{-1}]$")
    ax_l.set_ylabel(r"$k\, P_\ell(k)\;[\mathrm{Mpc}^2]$ (solid $P_0$, dashed $P_2$)")
    ax_l.set_title(r"Radial photo-$z$ damping at $z=0.70$ ($f_{\rm out}=0.02$)")
    ax_l.legend(frameon=False, fontsize=8.5)
    ax_l.grid(alpha=0.25)

    corr_block = np.asarray(regimes[1]["corr_3d2d_block"])  # (2*nk, nr)
    vmax = max(float(np.max(np.abs(corr_block))), 1e-3)
    im = ax_r.imshow(corr_block, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    nk_r = len(regimes[1]["k_bins"])
    ax_r.axhline(nk_r - 0.5, color="k", lw=1.0)
    ax_r.set_yticks([nk_r // 2, nk_r + nk_r // 2])
    ax_r.set_yticklabels([r"$P_0(k)$", r"$P_2(k)$"])
    ax_r.set_xlabel(r"$\Delta\Sigma(R)$ radial bin index ($1.5 \to 45\,\mathrm{Mpc}$)")
    ax_r.set_title(r"3D $P_\ell(k)$ $\times$ 2D $\Delta\Sigma(R)$ correlation ($\sigma_{\rm NMAD}=0.01$)")
    fig.colorbar(im, ax=ax_r, label=r"Correlation $\rho$")

    fig.tight_layout()
    fig.savefig(args.out_dir / "photoz_smearing_and_crosscov.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved benchmark JSON and 3 figures to {args.out_dir}")


if __name__ == "__main__":
    main()
