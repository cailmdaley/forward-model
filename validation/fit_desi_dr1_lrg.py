#!/usr/bin/env python3
"""Full-shape fit of DESI DR1 LRGs (NGC, 0.4 < z < 0.6) with and without the survey window.

Measures P_0, P_2, P_4 with `fullshape.estimators.power_spectrum_multipoles`, the window
multipoles Q_l(s) of the same randoms with `fullshape.estimators.window_multipoles`, and fits
(sigma_8, b_1, sigma_v, c_0, P_shot) at fixed Planck 2018 shape with `fullshape.joint`:

  - `nowindow`: theory multipoles compared to the data directly, Gaussian covariance at a
    fiducial b_1 = 2 and the catalogue's n(z);
  - `window`: theory convolved with the window (`fullshape.window.build_window_matrix`),
    Gaussian covariance evaluated at the best fit and scaled into the data's normalisation.

Both use the DESI normalisation I = alpha sum_r w_comp w_FKP^2 n(z); the window carries the
same normalisation, so Q_0(s -> 0) says how far it is from the survey's own.

The catalogues (LRG_NGC_clustering.dat.fits, LRG_NGC_{0,1}_clustering.ran.fits) are public:
https://data.desi.lbl.gov/public/dr1/survey/catalogs/dr1/LSS/iron/LSScats/v1.5/

    sbatch --account=<account> --cpus-per-task=16 --mem=96G --time=01:00:00 \
        validation/slurm/run.sh python validation/fit_desi_dr1_lrg.py --desi-dir <directory>

Writes `validation/results/desi_dr1_lrg.json` and `docs/figures/desi_dr1_lrg_window.png`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

from narcissus.cosmology.theory import Cosmology, comoving_distance
from narcissus.fullshape import joint
from narcissus.fullshape.estimators import power_spectrum_multipoles, window_multipoles
from narcissus.fullshape.window import build_window_matrix

COSMO = Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.811, A_s=None, w0=-1.0, m_nu=0.06)
Z_MIN, Z_MAX = 0.4, 0.6
K_EDGES = np.linspace(0.02, 0.20, 19)  # Mpc^-1
K_FIT = (0.025, 0.16)
COLS = ("RA", "DEC", "Z", "WEIGHT", "WEIGHT_FKP", "NX")


def load(path: Path) -> dict[str, np.ndarray]:
    with fits.open(path, memmap=True) as hdul:
        t = hdul[1].data
        sel = (t["Z"] >= Z_MIN) & (t["Z"] < Z_MAX)
        return {c: np.asarray(t[c][sel], dtype=np.float64) for c in COLS}


def to_xyz(cat: dict[str, np.ndarray]) -> np.ndarray:
    z_grid = np.linspace(0.0, Z_MAX + 0.05, 512)
    chi = np.interp(cat["Z"], z_grid, np.asarray(comoving_distance(COSMO, jnp.asarray(z_grid))))
    ra, dec = np.deg2rad(cat["RA"]), np.deg2rad(cat["DEC"])
    return np.column_stack([chi * np.cos(dec) * np.cos(ra), chi * np.cos(dec) * np.sin(ra), chi * np.sin(dec)])


def unpack(theta) -> joint.JointParams:
    s8, b1, sv, c0, pshot = theta
    return joint.JointParams(
        cosmo=Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=s8, A_s=None),
        bias=joint.GalaxyBiasParams.coevolution(b1=b1, b2=0.3, c0=c0, sigma_v=sv, p_shot=pshot),
    )


SPEC = joint.ParameterSpec(
    names=("sigma_8", "b1", "sigma_v", "c0", "p_shot"),
    fiducial=np.array([0.811, 2.0, 4.0, 0.0, 0.0]),
    unpack_fn=unpack,
    prior_sigma=np.array([0.3, 1.0, 5.0, 50.0, 2500.0]),
    bounds=((0.3, 1.3), (0.8, 3.5), (0.0, 15.0), (-200.0, 200.0), (-8000.0, 8000.0)),
)


def fit(model, data, cov, z_eff) -> dict:
    res = joint.fit_map_lbfgs(model, data, cov, SPEC)
    f, _ = joint.fisher_matrix(model, res["theta"], cov, prior_sigma=SPEC.prior_sigma)
    sig, _ = joint.marginalized_errors(f)
    theta = np.asarray(res["theta"])
    fs8 = float(joint.fsigma8(unpack(jnp.asarray(theta)).cosmo, z_eff))
    return {
        "theta": theta.tolist(),
        "sigma": np.asarray(sig).tolist(),
        "chi2": float(res["chi2"]),
        "dof": int(res["dof"]),
        "fsigma8": fs8,
        "fsigma8_err": fs8 * float(sig[0]) / float(theta[0]),
        "model": np.asarray(model(jnp.asarray(theta))).tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desi-dir", type=Path, required=True)
    ap.add_argument("--nmesh-pk", type=int, default=512)
    ap.add_argument("--nmesh-window", type=int, default=1024)
    args = ap.parse_args()
    plt.style.use("docs/assets/narcissus.mplstyle")
    h = COSMO.h
    t0 = time.time()

    g = load(args.desi_dir / "LRG_NGC_clustering.dat.fits")
    rs = [load(args.desi_dir / f"LRG_NGC_{i}_clustering.ran.fits") for i in (0, 1)]
    r = {c: np.concatenate([x[c] for x in rs]) for c in COLS}
    pos_g, pos_r = to_xyz(g), to_xyz(r)
    w_g, w_r = g["WEIGHT"] * g["WEIGHT_FKP"], r["WEIGHT"] * r["WEIGHT_FKP"]
    alpha = w_g.sum() / w_r.sum()
    nx_r = r["NX"] * h**3  # NX is in (h/Mpc)^3: WEIGHT_FKP = 1 / (1 + NX * 1e4)
    norm = float(alpha * np.sum(r["WEIGHT"] * r["WEIGHT_FKP"] ** 2 * nx_r))
    z_eff = float(np.sum(w_g * g["Z"]) / np.sum(w_g))
    i4 = float(alpha * np.sum(r["WEIGHT"] * r["WEIGHT_FKP"] ** 4 * nx_r**3))
    v_eff = norm**2 / i4
    nbar_eff = float(np.sum(r["WEIGHT"] * r["WEIGHT_FKP"] ** 2 * nx_r**2) / np.sum(r["WEIGHT"] * r["WEIGHT_FKP"] ** 2 * nx_r))
    print(f"N_gal={len(w_g):,} N_ran={len(w_r):,} alpha={alpha:.5f} z_eff={z_eff:.4f} norm={norm:.4f} Mpc^-3 "
          f"V_eff={v_eff/1e9:.3f} Gpc^3 nbar_eff={nbar_eff:.3e} Mpc^-3", flush=True)

    pk = power_spectrum_multipoles(
        jnp.asarray(pos_g), k_edges=K_EDGES, nmesh=args.nmesh_pk, weights=jnp.asarray(w_g),
        randoms_positions=jnp.asarray(pos_r), randoms_weights=jnp.asarray(w_r), norm=norm,
        ells=(0, 2, 4), los="firstpoint", resampler="tsc", interlaced=True,
    )
    k = np.asarray(pk.k)
    poles = np.asarray(pk.poles)
    p_shot = float(pk.shot_noise)
    print(f"P_l measured ({time.time()-t0:.0f} s): P_shot={p_shot:.1f} Mpc^3", flush=True)

    # Window: log-spaced shells from three mesh cells to the largest unwrapped separation.
    span = float(np.max(pos_r.max(0) - pos_r.min(0)))
    cell = 2.0 * span / args.nmesh_window
    s_edges = np.geomspace(3.0 * cell, span, 121)
    win = window_multipoles(pos_r, s_edges=s_edges, norm=norm, randoms_weights=w_r, alpha=alpha,
                            nmesh=args.nmesh_window, ells=(0, 2, 4), pair_budget=6e8)
    ok = np.isfinite(win.s) & np.isfinite(win.poles).all(0)
    s_win, q_win = win.s[ok], win.poles[:, ok]
    # Extend Q_l to s -> 0 with a straight line fitted over the first factor of three in s
    # (pair-count noise is about 0.01 per shell, so two shells alone extrapolate badly).
    near = s_win < 3.0 * s_win[0]
    coef = np.polyfit(s_win[near], q_win[:, near].T, 1)  # (2, n_ell): slope, intercept
    s_lo = np.geomspace(0.5, s_win[0], 9)[:-1]
    q_lo = coef[1][:, None] + coef[0][:, None] * s_lo[None, :]
    s_win = np.concatenate([s_lo, s_win])
    q_win = np.concatenate([q_lo, q_win], axis=1)
    q00 = float(q_win[0, 0])
    print(f"Window measured ({time.time()-t0:.0f} s): cell={win.cellsize:.2f} Mpc, Q_0(s->0)={q00:.4f}, "
          f"Q_2(s0)={q_win[1,0]:.4f}, Q_4(s0)={q_win[2,0]:.4f}", flush=True)

    fit_mask = (k >= K_FIT[0]) & (k <= K_FIT[1])
    k_fit = k[fit_mask]
    nk = k_fit.size
    dk = float(np.median(np.diff(K_EDGES)))
    data = np.concatenate([poles[0][fit_mask], poles[1][fit_mask]])

    k_in = np.geomspace(1e-3, 0.4, 300)
    wmat = build_window_matrix(jnp.asarray(k_fit), jnp.asarray(k_in), jnp.asarray(s_win), jnp.asarray(q_win),
                               ells_out=(0, 2), ells_in=(0, 2, 4), q_ells=(0, 2, 4))

    def model_nowindow(theta):
        p = joint.pk_multipoles_3d(unpack(theta), jnp.asarray(k_fit), z_eff, fiducial_cosmo=COSMO, ells=(0, 2))
        return jnp.concatenate([p[0], p[2]])

    def model_window(theta):
        p = joint.pk_multipoles_3d(unpack(theta), jnp.asarray(k_in), z_eff, fiducial_cosmo=COSMO, ells=(0, 2, 4))
        return wmat.apply(jnp.stack([p[0], p[2], p[4]])).ravel()

    def gaussian_cov(theta, scale, nbar):
        return scale**2 * joint.cov_pk_multipoles_3d(unpack(jnp.asarray(theta)), k_fit, dk, z_eff,
                                                     nbar_3d=nbar, v_eff=v_eff, ells=(0, 2))

    fid = joint.JointParams(cosmo=COSMO, bias=joint.GalaxyBiasParams.coevolution(b1=2.0, b2=0.3, sigma_v=4.0))
    cov_fid = joint.cov_pk_multipoles_3d(fid, k_fit, dk, z_eff, nbar_3d=nbar_eff, v_eff=v_eff, ells=(0, 2))

    fits_out = {"nowindow": fit(model_nowindow, data, cov_fid, z_eff)}
    # Window: Gaussian covariance of the true spectrum at the best fit, in the data's
    # normalisation (signal and shot noise both scale by Q_0(0)); iterate the fit twice.
    theta = np.asarray(SPEC.fiducial)
    for _ in range(3):
        cov_w = gaussian_cov(theta, q00, q00 / p_shot)
        res = fit(model_window, data, cov_w, z_eff)
        theta = np.asarray(res["theta"])
    fits_out["window"] = res
    fits_out["window_fiducial_cov"] = fit(model_window, data, cov_fid, z_eff)
    fs8_planck = float(joint.fsigma8(COSMO, z_eff))
    for name, f in fits_out.items():
        th, sg = f["theta"], f["sigma"]
        print(f"{name:20s} chi2={f['chi2']:.1f}/{f['dof']}  sigma8={th[0]:.3f}+/-{sg[0]:.3f}  b1={th[1]:.3f}+/-{sg[1]:.3f}  "
              f"sigma_v={th[2]:.2f}  fsigma8={f['fsigma8']:.3f}+/-{f['fsigma8_err']:.3f} (Planck {fs8_planck:.3f}, "
              f"{(f['fsigma8']-fs8_planck)/f['fsigma8_err']:+.1f} sigma)", flush=True)

    out = {
        "sample": {"n_gal": int(len(w_g)), "n_ran": int(len(w_r)), "alpha": alpha, "z_eff": z_eff, "norm": norm,
                   "v_eff_mpc3": v_eff, "nbar_eff_mpc3": nbar_eff, "p_shot": p_shot},
        "pk": {"k": k.tolist(), "k_edges": K_EDGES.tolist(), "P0": poles[0].tolist(), "P2": poles[1].tolist(),
               "P4": poles[2].tolist()},
        "window": {"s": win.s.tolist(), "Q": win.poles.tolist(), "cellsize": win.cellsize, "Q0_at_0": q00},
        "k_fit": k_fit.tolist(),
        "cov_window_diag": np.diag(cov_w).tolist(),
        "cov_fiducial_diag": np.diag(cov_fid).tolist(),
        "fsigma8_planck18": fs8_planck,
        "fits": fits_out,
    }
    Path("validation/results/desi_dr1_lrg.json").write_text(json.dumps(out, indent=1))

    fig, (ax, axq) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    err = np.sqrt(np.diag(cov_w))
    for i, (lab, c) in enumerate((("$P_0$", "C0"), ("$P_2$", "C1"))):
        sl = slice(i * nk, (i + 1) * nk)
        ax.errorbar(k_fit, k_fit * data[sl], k_fit * err[sl], fmt="o", ms=4, color=c, label=f"DESI {lab}")
        ax.plot(k_fit, k_fit * np.asarray(fits_out["window"]["model"])[sl], "-", color=c,
                label=f"windowed fit" if i == 0 else None)
        ax.plot(k_fit, k_fit * np.asarray(fits_out["nowindow"]["model"])[sl], ":", color=c,
                label=f"fit without window" if i == 0 else None)
    fw, fn = fits_out["window"], fits_out["nowindow"]
    ax.set_xlabel(r"$k$ [Mpc$^{-1}$]")
    ax.set_ylabel(r"$k P_\ell(k)$ [Mpc$^2$]")
    ax.set_title(rf"$f\sigma_8$: {fn['fsigma8']:.3f}$\pm${fn['fsigma8_err']:.3f} without window, "
                 rf"{fw['fsigma8']:.3f}$\pm${fw['fsigma8_err']:.3f} with (Planck {fs8_planck:.3f})", fontsize=10)
    ax.legend(fontsize=8)
    for i, ell in enumerate((0, 2, 4)):
        axq.plot(win.s, win.poles[i], label=rf"$Q_{ell}$")
    axq.axhline(1.0, color="0.5", lw=0.8, ls="--")
    axq.set_xscale("log")
    axq.set_xlabel(r"$s$ [Mpc]")
    axq.set_ylabel(r"$Q_\ell(s)$ (DESI $n(z)$ normalisation)")
    axq.set_title(rf"Window of the randoms: $Q_0(s\to 0) = {q00:.3f}$", fontsize=10)
    axq.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("docs/figures/desi_dr1_lrg_window.png", dpi=150)
    print(f"done ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()
